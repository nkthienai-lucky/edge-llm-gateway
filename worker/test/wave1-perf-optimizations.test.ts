import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearHealthCacheForTest,
  loadProviderHealth,
  recordProviderOutcome,
} from "../src/circuit-breaker";
import { canonicalCacheKey } from "../src/canonical";
import { clearExperimentsCacheForTest } from "../src/experiments";
import worker from "../src/index";
import { clearPromptCacheForTest } from "../src/prompts";
import { estimateInputTokens } from "../src/ratelimit";
import { redactPiiText, redactSecrets } from "../src/redact";
import {
  clearModalWarmCacheForTest,
  isModalWarm,
  resolveRoutingContext,
  selectCandidates,
} from "../src/router";
import {
  NONE_SCHEMA_HASH,
  computeResponseFormatHash,
  computeSchemaHash,
} from "../src/schema-check";
import {
  buildSemanticVectorId,
  extractSingleTurnSemanticText,
  lookupSemanticCache,
} from "../src/semantic-cache";
import { executeWithFailover } from "../src/stream";
import { storeExactCache } from "../src/cache";
import type { AuthContext, Env, ProviderCandidate } from "../src/types";

const BASE_ENV: Partial<Env> = {
  GROQ_API_KEY: "gsk_wave1_test",
  GEMINI_API_KEY: "gem_wave1_test",
  MODAL_VLLM_BASE_URL: "https://wave1-modal.modal.run",
  MODAL_HEALTH_PREWARM: "true",
  DEFAULT_ROUTE_MODE: "auto:fastest",
  ENABLE_SEMANTIC_CACHE: "true",
  SEMANTIC_CACHE_THRESHOLD: "0.91",
};

async function callWorker(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<Response> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(req, { ...env, ...BASE_ENV, ...overrideEnv }, ctx);
  await waitOnExecutionContext(ctx);
  return res;
}

async function createVirtualKey(): Promise<string> {
  const res = await callWorker(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: "wave1-test-key",
        scopes: ["chat", "embed", "mcp"],
        allowed_routes: [
          "auto:fastest",
          "auto:smart",
          "auto:quota",
          "auto:distilled",
          "explicit",
        ],
        rpm_limit: 200,
        rpd_limit: 2000,
        tpm_limit: 500000,
      }),
    }),
  );
  expect(res.status).toBe(201);
  const body = (await res.json()) as { raw_key: string };
  return body.raw_key;
}

function makeCompletionJson(content: string): string {
  return JSON.stringify({
    id: "chatcmpl-wave1",
    object: "chat.completion",
    created: 1733270400,
    model: "openai/gpt-oss-20b",
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 15, completion_tokens: 10, total_tokens: 25 },
  });
}

describe("Wave 1: Edge Worker Zero-Copy & CPU/D1 Optimizations", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    clearModalWarmCacheForTest();
    clearExperimentsCacheForTest();
    clearPromptCacheForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM exact_cache"),
      env.DB.prepare("DELETE FROM provider_health"),
      env.DB.prepare("DELETE FROM rate_limit_windows"),
      env.DB.prepare("DELETE FROM request_logs"),
      env.DB.prepare("DELETE FROM hourly_rollups"),
      env.DB.prepare("DELETE FROM api_keys"),
    ]);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("1. SSE zero-copy pass-through preserves raw frames, handles >96KiB usage extraction, and normalizes non-standard frame #1", async () => {
    const encoder = new TextEncoder();
    const candidates: ProviderCandidate[] = [
      { provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 },
    ];

    // 1a. >96 KiB stream with trailing usage chunk extracts usage & skips cache without buffering
    const hugeContent = "A".repeat(52_000);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({ id: "big-1", object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: hugeContent } }] })}\n\n`,
              ),
            );
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({ id: "big-2", object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: hugeContent } }] })}\n\n`,
              ),
            );
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({ id: "big-3", object: "chat.completion.chunk", choices: [], usage: { prompt_tokens: 21, completion_tokens: 34 } })}\n\n`,
              ),
            );
            controller.close(); // EOF without [DONE]
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }),
    );

    let recordedTokens: { prompt: number; completion: number } | null = null;
    const onCacheable = vi.fn();
    const res1 = await executeWithFailover(
      candidates,
      {
        model: "auto:fastest",
        messages: [{ role: "user", content: "big stream" }],
        stream: true,
      },
      { ...env, ...BASE_ENV },
      {
        ttftTimeoutMs: 500,
        idleChunkTimeoutMs: 500,
        onComplete: (meta) => {
          recordedTokens = {
            prompt: meta.promptTokens,
            completion: meta.completionTokens,
          };
        },
        onCacheableCompletion: onCacheable,
      },
    );
    const text1 = await res1.text();
    expect(text1.endsWith("data: [DONE]\n\n")).toBe(true);
    expect(text1).toContain(hugeContent);
    expect(onCacheable).not.toHaveBeenCalled();
    expect(recordedTokens).toEqual({ prompt: 21, completion: 34 });

    // 1b. Non-standard HTTP frame #1 ("response" without "choices") falls back to processSseFrame normalization
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(
              encoder.encode('data: {"response":"Xin chao"}\n\n'),
            );
            controller.enqueue(
              encoder.encode('data: {"response":"","usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'),
            );
            controller.close();
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }),
    );

    const res2 = await executeWithFailover(
      candidates,
      {
        model: "auto:fastest",
        messages: [{ role: "user", content: "non-standard sse" }],
        stream: true,
      },
      { ...env, ...BASE_ENV },
      {
        ttftTimeoutMs: 500,
        idleChunkTimeoutMs: 500,
        onComplete: () => {},
      },
    );
    const text2 = await res2.text();
    expect(text2).toContain('"object":"chat.completion.chunk"');
    expect(text2).toContain('"content":"Xin chao"');
    expect(text2).toContain("data: [DONE]");
  });

  it("2. reuses L2 embedding vector on MISS (env.AI.run called ONCE) and emits gw.semantic_top_score", async () => {
    const rawKey = await createVirtualKey();
    const queryVec = [0.11, 0.22, 0.33, 0.44];
    const aiRun = vi.fn(async () => ({ data: [queryVec] }));
    const vecQuery = vi.fn(async () => ({
      count: 1,
      matches: [
        {
          id: "sc_near_miss",
          score: 0.89,
          metadata: { exact_cache_key: "miss_below_091" },
        },
      ],
    }));
    const vecUpsert = vi.fn(async (_vectors: VectorizeVector[]) => ({
      count: 1,
      ids: ["sc_1"],
    }));

    const telemetrySpans: Array<{ url: string; bodyText: string }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("grafana.net")) {
          telemetrySpans.push({ url, bodyText: String(init?.body ?? "") });
          return new Response("{}", { status: 200 });
        }
        return new Response(makeCompletionJson("Fresh MISS answer"), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );

    const res = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [
            {
              role: "user",
              content: "Tell me how edge semantic vector reuse saves Workers AI neurons.",
            },
          ],
        }),
      }),
      {
        AI: { run: aiRun } as unknown as Ai,
        VEC: { query: vecQuery, upsert: vecUpsert } as unknown as VectorizeIndex,
        GRAFANA_OTLP_ENDPOINT: "https://otlp-gateway-prod-ap-southeast-1.grafana.net/otlp",
        GRAFANA_INSTANCE_ID: "12345",
        GRAFANA_API_TOKEN: "glc_test_tok",
      },
    );

    expect(res.status).toBe(200);
    expect(res.headers.get("x-gw-cache-status")).toBe("MISS");
    // Embedding generated ONCE for lookup and reused for Vectorize upsert!
    expect(aiRun).toHaveBeenCalledTimes(1);
    expect(vecQuery).toHaveBeenCalledTimes(1);
    expect(vecUpsert).toHaveBeenCalledTimes(1);
    expect(
      (vecUpsert.mock.calls[0][0] as Array<{ values: number[] }>)[0].values,
    ).toEqual(queryVec);

    const traceSpan = telemetrySpans.find((s) => s.url.endsWith("/v1/traces"));
    expect(traceSpan).toBeDefined();
    expect(traceSpan!.bodyText).toContain("gw.semantic_top_score");
    expect(traceSpan!.bodyText).toContain("0.89");

    // Verify system prompt omission when prompt_ref != "none"
    expect(
      extractSingleTurnSemanticText(
        {
          messages: [
            { role: "system", content: "You are a strict JSON extractor." },
            { role: "user", content: "Extract customer name and total amount." },
          ],
        },
        true,
      ),
    ).toBe("Extract customer name and total amount.");
  });

  it("3. enforces 0.95 structured L2 floor vs 0.91 chat threshold", async () => {
    const nowSec = Math.floor(Date.now() / 1000);
    const chatKey = "chat_091_key_" + "a".repeat(50);
    const jsonKey = "json_095_key_" + "b".repeat(50);

    await storeExactCache(env as unknown as Env, {
      cacheKey: chatKey,
      tenantId: "ten_default",
      modelUsed: "openai/gpt-oss-20b",
      provider: "groq",
      responseJson: makeCompletionJson("Chat L2 hit at 0.92"),
      promptTokens: 10,
      completionTokens: 5,
      nowSec,
      expiresAt: nowSec + 3600,
    });

    const responseFormat = {
      type: "json_schema",
      json_schema: {
        name: "order",
        strict: true,
        schema: {
          type: "object",
          additionalProperties: false,
          required: ["id"],
          properties: { id: { type: "integer" } },
        },
      },
    };
    const structuredSchemaHash = await computeSchemaHash(
      responseFormat.json_schema.schema,
    );

    await storeExactCache(env as unknown as Env, {
      cacheKey: jsonKey,
      tenantId: "ten_default",
      modelUsed: "openai/gpt-oss-20b",
      provider: "groq",
      responseJson: makeCompletionJson('{"id":7}'),
      promptTokens: 10,
      completionTokens: 5,
      nowSec,
      expiresAt: nowSec + 3600,
      responseFormat,
    });

    const mockAi = {
      run: vi.fn(async () => ({ data: [[0.5, 0.5, 0.5]] })),
    } as unknown as Ai;

    // 3a. Chat (schemaHash = NONE_SCHEMA_HASH) hits at score 0.92 (>= 0.91)
    const chatVec = {
      query: vi.fn(async () => ({
        count: 1,
        matches: [
          {
            id: buildSemanticVectorId("ten_default", chatKey),
            score: 0.92,
            metadata: { exact_cache_key: chatKey, expires_at: nowSec + 3600 },
          },
        ],
      })),
    } as unknown as VectorizeIndex;

    const chatHit = await lookupSemanticCache(
      {
        ...(env as unknown as Env),
        AI: mockAi,
        VEC: chatVec,
        SEMANTIC_CACHE_THRESHOLD: "0.91",
      },
      {
        queryText: "General chat query above sixteen chars",
        tenantId: "ten_default",
        modelGroup: "auto:fastest",
        promptRef: "none",
        schemaHash: NONE_SCHEMA_HASH,
        experimentVariant: "none",
        nowSec,
      },
    );
    expect(chatHit?.payload.cacheKey).toBe(chatKey);
    expect(chatHit?.score).toBe(0.92);

    // 3b. Structured JSON misses at score 0.93 (< 0.95 floor even though >= 0.91)
    const jsonMissVec = {
      query: vi.fn(async () => ({
        count: 1,
        matches: [
          {
            id: buildSemanticVectorId("ten_default", jsonKey),
            score: 0.93,
            metadata: { exact_cache_key: jsonKey, expires_at: nowSec + 3600 },
          },
        ],
      })),
    } as unknown as VectorizeIndex;

    const jsonMiss = await lookupSemanticCache(
      {
        ...(env as unknown as Env),
        AI: mockAi,
        VEC: jsonMissVec,
        SEMANTIC_CACHE_THRESHOLD: "0.91",
      },
      {
        queryText: "Extract order JSON above sixteen chars",
        tenantId: "ten_default",
        modelGroup: "auto:fastest",
        promptRef: "none",
        schemaHash: structuredSchemaHash,
        experimentVariant: "none",
        nowSec,
      },
    );
    expect(jsonMiss).toBeNull();

    // 3c. Structured JSON hits at score 0.95 (>= 0.95 floor)
    const jsonHitVec = {
      query: vi.fn(async () => ({
        count: 1,
        matches: [
          {
            id: buildSemanticVectorId("ten_default", jsonKey),
            score: 0.95,
            metadata: { exact_cache_key: jsonKey, expires_at: nowSec + 3600 },
          },
        ],
      })),
    } as unknown as VectorizeIndex;

    const jsonHit = await lookupSemanticCache(
      {
        ...(env as unknown as Env),
        AI: mockAi,
        VEC: jsonHitVec,
        SEMANTIC_CACHE_THRESHOLD: "0.91",
      },
      {
        queryText: "Extract order JSON above sixteen chars",
        tenantId: "ten_default",
        modelGroup: "auto:fastest",
        promptRef: "none",
        schemaHash: structuredSchemaHash,
        experimentVariant: "none",
        nowSec,
      },
    );
    expect(jsonHit?.payload.cacheKey).toBe(jsonKey);
  });

  it("4. migration 0006 provider_health.warm_until persists cross-POP Modal warmth across isolate resets", async () => {
    // Verify migration 0006 column exists via PRAGMA table_info
    const tableInfo = await env.DB.prepare("PRAGMA table_info(provider_health)").all<{
      name: string;
    }>();
    expect(tableInfo.results?.map((c) => c.name)).toContain("warm_until");

    const nowSec = 1796400000;
    await recordProviderOutcome(env.DB, "modal-vllm", true, 120, null, null, nowSec);
    await recordProviderOutcome(env.DB, "groq", true, 80, null, null, nowSec);

    // Simulate brand-new POP isolate (no modalWarmCache, no healthCache)
    clearModalWarmCacheForTest();
    clearHealthCacheForTest();

    const healthMap = await loadProviderHealth(env.DB, nowSec + 15);
    expect(healthMap.get("modal-vllm")?.warm_until).toBe(nowSec + 90);
    expect(healthMap.get("groq")?.warm_until).toBe(0);

    const testEnv = { ...(env as unknown as Env), ...BASE_ENV };
    expect(
      isModalWarm(testEnv, (nowSec + 15) * 1000, healthMap, nowSec + 15),
    ).toBe(true);
    expect(
      isModalWarm(testEnv, (nowSec + 95) * 1000, healthMap, nowSec + 95),
    ).toBe(false);

    const auth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "k1",
      scopes: ["chat"],
      allowedRoutes: [],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };
    const distilledCtx = resolveRoutingContext(
      new Request("http://gateway.local/v1/chat/completions", { method: "POST" }),
      { model: "auto:distilled", messages: [{ role: "user", content: "hi" }] },
      auth,
      testEnv,
    );
    const warmCandidates = selectCandidates(
      distilledCtx,
      healthMap,
      testEnv,
      nowSec + 15,
    );
    expect(warmCandidates[0]?.provider).toBe("modal-vllm");
  });

  it("5. preserves exact parity on estimateInputTokens, memoized NONE_SCHEMA_HASH, and redact fast pre-checks", async () => {
    const complexPayload = {
      model: "auto:smart",
      temperature: 0,
      messages: [
        { role: "system", content: "Line1\nLine2 \"quoted\" \\backslash" },
        { role: "user", content: "Xin chào Việt Nam! 🚀" },
      ],
      tools: [{ type: "function", function: { name: "ping", parameters: {} } }],
    };
    expect(estimateInputTokens(complexPayload)).toBe(
      Math.ceil(JSON.stringify(complexPayload).length / 3.2),
    );
    expect(await computeResponseFormatHash(undefined)).toBe(NONE_SCHEMA_HASH);
    expect(await computeResponseFormatHash(null)).toBe(NONE_SCHEMA_HASH);
    expect(await computeSchemaHash(null)).toBe(NONE_SCHEMA_HASH);
    expect(
      await canonicalCacheKey({
        tenant_scope: "ten_default",
        messages: [{ role: "user", content: "ascii only" }],
      }),
    ).toMatch(/^[0-9a-f]{64}$/);

    // Fast pre-check parity on clean vs sensitive strings
    const clean = "Just a normal Vietnamese sentence without secrets or PII.";
    expect(redactSecrets(clean)).toBe(clean);
    expect(redactPiiText(clean)).toBe(clean);
    expect(redactSecrets("Authorization: Bearer super_secret_token_123")).toBe(
      "Authorization: Bearer [REDACTED]",
    );
    expect(redactPiiText("Call +84901234567 or email user@example.com")).toBe(
      "Call [REDACTED_PHONE] or email [REDACTED_EMAIL]",
    );
  });

  it("6. handles >4 KiB bypassed SSE split usage, literal '[DONE]' in content, and initial comment probe", async () => {
    const testEnv = { ...env, ...BASE_ENV } as Env;
    const candidate: ProviderCandidate = {
      provider: "groq",
      model: "openai/gpt-oss-20b",
      score: 0.2,
    };

    // Case A: > 5 KiB bypassed SSE stream where usage JSON is split across trailing chunks + literal "[DONE]" in content
    const longFiller = "x".repeat(4500);
    const enc = new TextEncoder();
    let capturedTelemetry: any = null;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        const usageStream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(
              enc.encode(
                `data: ${JSON.stringify({ id: "c1", object: "chat.completion.chunk", created: 1, model: "openai/gpt-oss-20b", choices: [{ index: 0, delta: { content: `${longFiller} [DONE]` } }] })}\n\n`,
              ),
            );
            // Split final usage frame right inside "usage"
            controller.enqueue(enc.encode('data: {"id":"c1","choices":[],"us'));
            controller.enqueue(
              enc.encode('age":{"prompt_tokens":321,"completion_tokens":45}}\n\n'),
            );
            controller.close();
          },
        });
        return new Response(usageStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }),
    );

    const resA = await executeWithFailover(
      [candidate],
      {
        model: "auto:fastest",
        messages: [{ role: "user", content: "hi" }],
        stream: true,
      },
      testEnv,
      {
        ttftTimeoutMs: 5000,
        idleChunkTimeoutMs: 5000,
        requestId: "req-split-usage",
        routeMode: "auto:fastest",
        cacheStatus: "BYPASS",
        promptRef: "none",
        experimentRef: null,
        sessionId: null,
        privacyStrict: false,
        estPromptTokens: 5,
        onComplete: (meta) => {
          capturedTelemetry = meta;
        },
      },
    );
    const textA = await resA.text();
    // Should still append real `data: [DONE]\n\n` because "[DONE]" inside JSON content must not fake EOF
    expect(textA.trimEnd().endsWith("data: [DONE]")).toBe(true);
    expect(capturedTelemetry?.promptTokens).toBe(321);
    expect(capturedTelemetry?.completionTokens).toBe(45);

    // Case B: Initial SSE keepalive comment chunk followed by Workers-AI-style {"response":"hi"} frame on chunk 2
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        const commentThenResponseStream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(enc.encode(": keepalive\n\n"));
            controller.enqueue(enc.encode('data: {"response":"Xin"}\n\n'));
            controller.enqueue(enc.encode("data: [DONE]\n\n"));
            controller.close();
          },
        });
        return new Response(commentThenResponseStream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }),
    );
    const resB = await executeWithFailover(
      [candidate],
      {
        model: "auto:fastest",
        messages: [{ role: "user", content: "hi" }],
        stream: true,
      },
      testEnv,
      {
        ttftTimeoutMs: 5000,
        idleChunkTimeoutMs: 5000,
        requestId: "req-comment-probe",
        routeMode: "auto:fastest",
        cacheStatus: "BYPASS",
        promptRef: "none",
        experimentRef: null,
        sessionId: null,
        privacyStrict: false,
        estPromptTokens: 5,
        onComplete: () => {},
      },
    );
    const textB = await resB.text();
    expect(textB).toContain('"choices":[{"index":0,"delta":{"content":"Xin"}');
    expect(textB).toContain("data: [DONE]");
  });
});
