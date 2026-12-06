import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_EXACT_CACHE_TTL_SEC,
  MAX_CACHE_RESPONSE_BYTES,
  buildCacheHitResponse,
  evaluateCacheability,
  lookupExactCache,
  storeExactCache,
} from "../src/cache";
import { canonicalCacheKey } from "../src/canonical";
import {
  clearHealthCacheForTest,
  loadProviderHealth,
  recordProviderOutcome,
} from "../src/circuit-breaker";
import worker from "../src/index";
import { computeResponseFormatHash } from "../src/schema-check";
import { executeWithFailover } from "../src/stream";
import type {
  AuthContext,
  ChatCompletionRequest,
  Env,
  ProviderCandidate,
} from "../src/types";

function makeAuth(overrides: Partial<AuthContext> = {}): AuthContext {
  return {
    tenantId: "ten_default",
    tenantPlan: "free",
    privacyMode: "standard",
    dailyBudgetUsd: 0,
    apiKeyId: "key_test_1",
    scopes: ["chat", "embed", "mcp"],
    allowedRoutes: ["auto:fastest", "auto:smart", "auto:quota", "auto:distilled", "explicit"],
    rpmLimit: 60,
    rpdLimit: 1000,
    tpmLimit: 100000,
    isInternal: false,
    ...overrides,
  };
}

function makeChatBody(
  overrides: Partial<ChatCompletionRequest> = {},
): ChatCompletionRequest {
  return {
    model: "auto:fastest",
    messages: [{ role: "user", content: "Xin chao, tom tat van ban nay." }],
    temperature: 0,
    ...overrides,
  };
}

function makeCompletionJson(
  content: string,
  extra: {
    id?: string;
    model?: string;
    tool_calls?: unknown[];
    finish_reason?: string;
    prompt_tokens?: number;
    completion_tokens?: number;
  } = {},
): string {
  const message: Record<string, unknown> = {
    role: "assistant",
    content: extra.tool_calls ? null : content,
  };
  if (extra.tool_calls) {
    message.tool_calls = extra.tool_calls;
  }
  const promptTokens = extra.prompt_tokens ?? 12;
  const completionTokens = extra.completion_tokens ?? 8;
  return JSON.stringify({
    id: extra.id ?? "chatcmpl-test-1",
    object: "chat.completion",
    created: 1733270400,
    model: extra.model ?? "llama-3.3-70b-versatile",
    choices: [
      {
        index: 0,
        message,
        finish_reason: extra.finish_reason ?? (extra.tool_calls ? "tool_calls" : "stop"),
      },
    ],
    usage: {
      prompt_tokens: promptTokens,
      completion_tokens: completionTokens,
      total_tokens: promptTokens + completionTokens,
    },
  });
}

async function callAdmin(
  path: string,
  init: RequestInit = {},
  overrideEnv: Partial<Env> = {},
): Promise<Response> {
  const ctx = createExecutionContext();
  const mergedEnv: Env = {
    ...(env as unknown as Env),
    ...overrideEnv,
  };
  const headers = new Headers(init.headers);
  if (!headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${env.ADMIN_TOKEN}`);
  }
  const res = await worker.fetch(
    new Request(`http://gateway.local${path}`, { ...init, headers }),
    mergedEnv,
    ctx,
  );
  await waitOnExecutionContext(ctx);
  return res;
}

describe("Task 2: L1 Exact Cache, Streaming Capture <= 32 KB, /admin/cache/purge & M1 Carryovers", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM exact_cache"),
      env.DB.prepare("DELETE FROM provider_health"),
    ]);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("1. evaluateCacheability enforces temperature <= 0.05, n=1, bypass, privacy strict, and exact-only", () => {
    const auth = makeAuth();
    const baseReq = new Request("http://gateway.local/v1/chat/completions", {
      method: "POST",
    });

    expect(evaluateCacheability(baseReq, makeChatBody(), auth)).toEqual({
      allowRead: true,
      allowWrite: true,
      allowSemantic: true,
      cacheControl: "default",
    });

    // temperature > 0.05 or < 0 bypasses read & write
    expect(
      evaluateCacheability(baseReq, makeChatBody({ temperature: 0.1 }), auth),
    ).toEqual({
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    });

    expect(
      evaluateCacheability(baseReq, makeChatBody({ temperature: -0.1 }), auth),
    ).toEqual({
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    });

    // n !== 1 bypasses read & write
    expect(evaluateCacheability(baseReq, makeChatBody({ n: 2 }), auth)).toEqual({
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    });

    // X-GW-Cache: bypass & body.cache === "bypass"
    expect(
      evaluateCacheability(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: { "X-GW-Cache": "bypass" },
        }),
        makeChatBody(),
        auth,
      ),
    ).toEqual({
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    });

    expect(
      evaluateCacheability(baseReq, makeChatBody({ cache: "bypass" }), auth),
    ).toEqual({
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    });

    // X-Data-Privacy: strict & auth.privacyMode === "strict"
    expect(
      evaluateCacheability(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: { "X-Data-Privacy": "strict" },
        }),
        makeChatBody(),
        auth,
      ),
    ).toEqual({
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    });

    expect(
      evaluateCacheability(
        baseReq,
        makeChatBody(),
        makeAuth({ privacyMode: "strict" }),
      ),
    ).toEqual({
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    });

    // X-GW-Cache: exact-only disables semantic cache while keeping L1 read/write
    expect(
      evaluateCacheability(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: { "X-GW-Cache": "exact-only" },
        }),
        makeChatBody(),
        auth,
      ),
    ).toEqual({
      allowRead: true,
      allowWrite: true,
      allowSemantic: false,
      cacheControl: "exact-only",
    });

    expect(
      evaluateCacheability(baseReq, makeChatBody({ cache: "exact-only" }), auth),
    ).toEqual({
      allowRead: true,
      allowWrite: true,
      allowSemantic: false,
      cacheControl: "exact-only",
    });

    // Cache-Control: no-store directive bypasses read & write; lookalikes do not
    for (const headerVal of ["no-store", "private, no-store", "NO-STORE"]) {
      expect(
        evaluateCacheability(
          new Request("http://gateway.local/v1/chat/completions", {
            method: "POST",
            headers: { "Cache-Control": headerVal },
          }),
          makeChatBody(),
          auth,
        ),
      ).toEqual({
        allowRead: false,
        allowWrite: false,
        allowSemantic: false,
        cacheControl: "bypass",
      });
    }

    for (const lookalikeVal of ["x-no-store", "no-store-extra"]) {
      expect(
        evaluateCacheability(
          new Request("http://gateway.local/v1/chat/completions", {
            method: "POST",
            headers: { "Cache-Control": lookalikeVal },
          }),
          makeChatBody(),
          auth,
        ),
      ).toEqual({
        allowRead: true,
        allowWrite: true,
        allowSemantic: true,
        cacheControl: "default",
      });
    }
  });

  it("2. isolates L1 cache across tenantId, response_format, and experimentVariant", async () => {
    const typedEnv = env as unknown as Env;
    const messages = [{ role: "user", content: "Extract order JSON" }];
    const schemaA = {
      type: "json_schema",
      json_schema: {
        name: "order_a",
        schema: {
          type: "object",
          required: ["customer_name"],
          properties: { customer_name: { type: "string" } },
        },
      },
    };
    const schemaB = {
      type: "json_schema",
      json_schema: {
        name: "order_b",
        schema: {
          type: "object",
          required: ["total_vnd"],
          properties: { total_vnd: { type: "integer" } },
        },
      },
    };

    const keyTenantA = await canonicalCacheKey({
      tenant_scope: "ten_alpha",
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      prompt_ref: null,
      experiment_variant: "exp1:control",
      response_format: schemaA,
      messages,
      temperature: 0,
    });
    const keyTenantB = await canonicalCacheKey({
      tenant_scope: "ten_beta",
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      prompt_ref: null,
      experiment_variant: "exp1:control",
      response_format: schemaA,
      messages,
      temperature: 0,
    });
    const keySchemaB = await canonicalCacheKey({
      tenant_scope: "ten_alpha",
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      prompt_ref: null,
      experiment_variant: "exp1:control",
      response_format: schemaB,
      messages,
      temperature: 0,
    });
    const keyVariantB = await canonicalCacheKey({
      tenant_scope: "ten_alpha",
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      prompt_ref: null,
      experiment_variant: "exp1:treatment",
      response_format: schemaA,
      messages,
      temperature: 0,
    });

    expect(new Set([keyTenantA, keyTenantB, keySchemaB, keyVariantB]).size).toBe(4);

    const nowSec = 1733270400;
    const stored = await storeExactCache(typedEnv, {
      cacheKey: keyTenantA,
      tenantId: "ten_alpha",
      modelUsed: "llama-3.3-70b-versatile",
      provider: "groq",
      responseJson: makeCompletionJson(JSON.stringify({ customer_name: "An" })),
      promptTokens: 15,
      completionTokens: 5,
      nowSec,
      responseFormat: schemaA,
    });
    expect(stored).toBe(true);

    // Cross-tenant lookup with keyTenantA MUST NOT hit for ten_beta
    expect(
      await lookupExactCache(typedEnv, keyTenantA, "ten_beta", nowSec + 10),
    ).toBeNull();
    // Different schema or experiment keys miss cleanly
    expect(
      await lookupExactCache(typedEnv, keySchemaB, "ten_alpha", nowSec + 10),
    ).toBeNull();
    expect(
      await lookupExactCache(typedEnv, keyVariantB, "ten_alpha", nowSec + 10),
    ).toBeNull();
    // Expired entry misses cleanly
    expect(
      await lookupExactCache(
        typedEnv,
        keyTenantA,
        "ten_alpha",
        nowSec + DEFAULT_EXACT_CACHE_TTL_SEC + 1,
      ),
    ).toBeNull();

    // Matching tenant + unexpired hits and increments hit_count
    const ctx = createExecutionContext();
    const hit = await lookupExactCache(
      typedEnv,
      keyTenantA,
      "ten_alpha",
      nowSec + 10,
      ctx,
    );
    await waitOnExecutionContext(ctx);
    expect(hit).not.toBeNull();
    expect(hit?.tenantId).toBe("ten_alpha");

    const row = await env.DB.prepare(
      "SELECT hit_count FROM exact_cache WHERE cache_key = ?1",
    )
      .bind(keyTenantA)
      .first<{ hit_count: number }>();
    expect(row?.hit_count).toBe(1);
  });

  it("3. rejects malformed JSON, > 32 KB payloads, schema validation failures, non-200, and > 32 KB streams", async () => {
    const typedEnv = env as unknown as Env;
    const nowSec = 1733270400;
    const schemaFormat = {
      type: "json_schema",
      json_schema: {
        name: "order",
        schema: {
          type: "object",
          required: ["customer_name", "total_vnd"],
          properties: {
            customer_name: { type: "string" },
            total_vnd: { type: "integer" },
          },
          additionalProperties: false,
        },
      },
    };

    // Malformed outer JSON
    expect(
      await storeExactCache(typedEnv, {
        cacheKey: "bad-json",
        tenantId: "ten_default",
        modelUsed: "m",
        provider: "groq",
        responseJson: "{not-json",
        promptTokens: 1,
        completionTokens: 1,
        nowSec,
      }),
    ).toBe(false);

    // Exceeds MAX_CACHE_RESPONSE_BYTES (32,768 bytes)
    const oversized = makeCompletionJson("x".repeat(MAX_CACHE_RESPONSE_BYTES + 100));
    expect(
      await storeExactCache(typedEnv, {
        cacheKey: "too-big",
        tenantId: "ten_default",
        modelUsed: "m",
        provider: "groq",
        responseJson: oversized,
        promptTokens: 1,
        completionTokens: 1,
        nowSec,
      }),
    ).toBe(false);

    // Fails json_schema validation (missing required total_vnd)
    expect(
      await storeExactCache(typedEnv, {
        cacheKey: "bad-schema",
        tenantId: "ten_default",
        modelUsed: "m",
        provider: "groq",
        responseJson: makeCompletionJson(JSON.stringify({ customer_name: "An" })),
        promptTokens: 1,
        completionTokens: 1,
        nowSec,
        responseFormat: schemaFormat,
      }),
    ).toBe(false);

    // Fails json_schema validation (assistant content is not JSON)
    expect(
      await storeExactCache(typedEnv, {
        cacheKey: "bad-content-json",
        tenantId: "ten_default",
        modelUsed: "m",
        provider: "groq",
        responseJson: makeCompletionJson("plain text not json"),
        promptTokens: 1,
        completionTokens: 1,
        nowSec,
        responseFormat: schemaFormat,
      }),
    ).toBe(false);

    const countRow = await env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM exact_cache",
    ).first<{ cnt: number }>();
    expect(countRow?.cnt).toBe(0);

    // Stream > 32,768 bytes and non-200 never invoke onCacheableCompletion
    const candidates: ProviderCandidate[] = [
      { provider: "groq", model: "llama-3.3-70b-versatile", score: 1 },
    ];
    const testEnv: Env = { ...typedEnv, GROQ_API_KEY: "gsk_test" };
    const onCacheable = vi.fn();

    // Case A: non-200 upstream error
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("bad request", { status: 400 })),
    );
    await expect(
      executeWithFailover(
        candidates,
        makeChatBody({ stream: false }),
        testEnv,
        {
          ttftTimeoutMs: 500,
          idleChunkTimeoutMs: 500,
          onComplete: () => {},
          onCacheableCompletion: onCacheable,
        },
      ),
    ).rejects.toThrow();
    expect(onCacheable).not.toHaveBeenCalled();

    // Case B: stream exceeding 32,768 bytes stops buffering and never invokes onCacheableCompletion
    const encoder = new TextEncoder();
    const bigChunk = "a".repeat(20000);
    const bigSse =
      `data: ${JSON.stringify({ choices: [{ index: 0, delta: { role: "assistant", content: bigChunk }, finish_reason: null }] })}\n\n` +
      `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: bigChunk }, finish_reason: "stop" }] })}\n\n` +
      `data: [DONE]\n\n`;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          new ReadableStream({
            start(ctrl) {
              ctrl.enqueue(encoder.encode(bigSse));
              ctrl.close();
            },
          }),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ),
      ),
    );
    const bigStreamRes = await executeWithFailover(
      candidates,
      makeChatBody({ stream: true }),
      testEnv,
      {
        ttftTimeoutMs: 500,
        idleChunkTimeoutMs: 500,
        onComplete: () => {},
        onCacheableCompletion: onCacheable,
      },
    );
    await bigStreamRes.text();
    expect(onCacheable).not.toHaveBeenCalled();

    // Case C: stream <= 32,768 bytes completing cleanly with [DONE] invokes onCacheableCompletion (including tool_calls)
    const toolSse =
      `data: ${JSON.stringify({ id: "chatcmpl-s1", choices: [{ index: 0, delta: { role: "assistant", tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "get_order", arguments: '{"id":' } }] }, finish_reason: null }] })}\n\n` +
      `data: ${JSON.stringify({ id: "chatcmpl-s1", choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: '42}' } }] }, finish_reason: "tool_calls" }], usage: { prompt_tokens: 10, completion_tokens: 6 } })}\n\n` +
      `data: [DONE]\n\n`;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          new ReadableStream({
            start(ctrl) {
              ctrl.enqueue(encoder.encode(toolSse));
              ctrl.close();
            },
          }),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ),
      ),
    );
    const smallStreamRes = await executeWithFailover(
      candidates,
      makeChatBody({ stream: true }),
      testEnv,
      {
        ttftTimeoutMs: 500,
        idleChunkTimeoutMs: 500,
        onComplete: () => {},
        onCacheableCompletion: onCacheable,
      },
    );
    await smallStreamRes.text();
    expect(onCacheable).toHaveBeenCalledTimes(1);
    const captured = onCacheable.mock.calls[0][0];
    expect(captured.promptTokens).toBe(10);
    expect(captured.completionTokens).toBe(6);
    expect(captured.modelUsed).toBe("llama-3.3-70b-versatile");
    expect(captured.provider).toBe("groq");
    const parsedCaptured = JSON.parse(captured.responseJson);
    expect(parsedCaptured.choices[0].message.tool_calls[0]).toEqual({
      id: "call_1",
      type: "function",
      function: { name: "get_order", arguments: '{"id":42}' },
    });

    // Case D: stream with upstream error chunk or malformed JSON aborts capture even if [DONE] arrives
    onCacheable.mockClear();
    const errorChunkSse =
      `data: ${JSON.stringify({ id: "chatcmpl-err", choices: [{ index: 0, delta: { content: "partial" }, finish_reason: null }] })}\n\n` +
      `data: ${JSON.stringify({ error: { message: "upstream failure", code: "server_error" } })}\n\n` +
      `data: [DONE]\n\n`;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          new ReadableStream({
            start(ctrl) {
              ctrl.enqueue(encoder.encode(errorChunkSse));
              ctrl.close();
            },
          }),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ),
      ),
    );
    const errChunkRes = await executeWithFailover(
      candidates,
      makeChatBody({ stream: true }),
      testEnv,
      {
        ttftTimeoutMs: 500,
        idleChunkTimeoutMs: 500,
        onComplete: () => {},
        onCacheableCompletion: onCacheable,
      },
    );
    await errChunkRes.text();
    expect(onCacheable).not.toHaveBeenCalled();

    const malformedChunkSse =
      `data: ${JSON.stringify({ id: "chatcmpl-bad", choices: [{ index: 0, delta: { content: "partial" }, finish_reason: null }] })}\n\n` +
      `data: {corrupted-json\n\n` +
      `data: [DONE]\n\n`;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          new ReadableStream({
            start(ctrl) {
              ctrl.enqueue(encoder.encode(malformedChunkSse));
              ctrl.close();
            },
          }),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ),
      ),
    );
    const badChunkRes = await executeWithFailover(
      candidates,
      makeChatBody({ stream: true }),
      testEnv,
      {
        ttftTimeoutMs: 500,
        idleChunkTimeoutMs: 500,
        onComplete: () => {},
        onCacheableCompletion: onCacheable,
      },
    );
    await badChunkRes.text();
    expect(onCacheable).not.toHaveBeenCalled();
  });

  it("4. buildCacheHitResponse emits JSON or OpenAI SSE chunks + [DONE] with diagnostic headers and tool_calls", async () => {
    const cached = {
      cacheKey: "k1",
      tenantId: "ten_default",
      vectorId: null,
      modelUsed: "llama-3.3-70b-versatile",
      provider: "groq",
      responseJson: makeCompletionJson("Xin chao!", {
        prompt_tokens: 14,
        completion_tokens: 4,
      }),
      promptTokens: 14,
      completionTokens: 4,
      expiresAt: 1733274000,
    };

    const jsonRes = buildCacheHitResponse(
      cached,
      false,
      "HIT-L1",
      "req-123",
      "auto:fastest",
      "json-extract@v2",
      "exp-1:treatment",
      3,
    );
    expect(jsonRes.status).toBe(200);
    expect(jsonRes.headers.get("Content-Type")).toContain("application/json");
    expect(jsonRes.headers.get("X-GW-Request-Id")).toBe("req-123");
    expect(jsonRes.headers.get("X-GW-Provider")).toBe("cache");
    expect(jsonRes.headers.get("X-GW-Model-Used")).toBe("llama-3.3-70b-versatile");
    expect(jsonRes.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(jsonRes.headers.get("X-GW-TTFT-Ms")).toBe("3");
    expect(jsonRes.headers.get("X-GW-Prompt-Version")).toBe("json-extract@v2");
    expect(jsonRes.headers.get("X-GW-Experiment")).toBe("exp-1:treatment");
    expect(await jsonRes.text()).toBe(cached.responseJson);

    // Streaming SSE synthesis including tool_calls preservation
    const cachedWithTools = {
      ...cached,
      responseJson: makeCompletionJson("", {
        tool_calls: [
          {
            id: "call_99",
            type: "function",
            function: { name: "lookup", arguments: '{"q":"pho"}' },
          },
        ],
      }),
    };
    const sseRes = buildCacheHitResponse(
      cachedWithTools,
      true,
      "HIT-L2",
      "req-456",
      "auto:smart",
      null,
      null,
    );
    expect(sseRes.status).toBe(200);
    expect(sseRes.headers.get("Content-Type")).toContain("text/event-stream");
    expect(sseRes.headers.get("X-GW-Cache-Status")).toBe("HIT-L2");
    expect(sseRes.headers.get("X-GW-Provider")).toBe("cache");
    expect(sseRes.headers.get("X-GW-Prompt-Version")).toBeNull();
    expect(sseRes.headers.get("X-GW-Experiment")).toBeNull();

    const sseBody = await sseRes.text();
    expect(sseBody).toContain("data: [DONE]\n\n");
    const frames = sseBody
      .trim()
      .split("\n\n")
      .map((f) => f.replace(/^data:\s*/, ""));
    expect(frames[frames.length - 1]).toBe("[DONE]");
    const firstChunk = JSON.parse(frames[0]);
    expect(firstChunk.object).toBe("chat.completion.chunk");
    expect(firstChunk.model).toBe("llama-3.3-70b-versatile");
    expect(firstChunk.choices[0].delta.role).toBe("assistant");
    expect(firstChunk.choices[0].delta.tool_calls[0].index).toBe(0);
    expect(firstChunk.choices[0].delta.tool_calls[0].id).toBe("call_99");
  });

  it("5. Upstash optional path enforces SSRF validation, redirect: error, timeout, and falls back cleanly to D1", async () => {
    const typedEnv = env as unknown as Env;
    const nowSec = 1733270400;
    const key = "upstash-test-key";
    const payloadJson = makeCompletionJson("From D1 fallback");

    // Seed D1 directly first
    await storeExactCache(typedEnv, {
      cacheKey: key,
      tenantId: "ten_default",
      modelUsed: "llama-3.3-70b-versatile",
      provider: "groq",
      responseJson: payloadJson,
      promptTokens: 5,
      completionTokens: 5,
      nowSec,
    });

    // SSRF URL must NEVER invoke fetch() and must degrade safely to D1
    const ssrfFetch = vi.fn();
    vi.stubGlobal("fetch", ssrfFetch);
    const ssrfEnv: Env = {
      ...typedEnv,
      UPSTASH_REDIS_REST_URL: "http://127.0.0.1:6379",
      UPSTASH_REDIS_REST_TOKEN: "upstash_tok",
    };
    const ssrfFallbackHit = await lookupExactCache(
      ssrfEnv,
      key,
      "ten_default",
      nowSec + 10,
    );
    expect(ssrfFetch).not.toHaveBeenCalled();
    expect(ssrfFallbackHit?.responseJson).toBe(payloadJson);

    // Valid HTTPS Upstash error/timeout degrades safely to D1
    const failingFetch = vi.fn().mockRejectedValue(new Error("timeout"));
    vi.stubGlobal("fetch", failingFetch);
    const validUpstashEnv: Env = {
      ...typedEnv,
      UPSTASH_REDIS_REST_URL: "https://us1-fast-redis.upstash.io",
      UPSTASH_REDIS_REST_TOKEN: "upstash_tok",
    };
    const errorFallbackHit = await lookupExactCache(
      validUpstashEnv,
      key,
      "ten_default",
      nowSec + 10,
    );
    expect(failingFetch).toHaveBeenCalledTimes(1);
    const [fetchUrl, fetchInit] = failingFetch.mock.calls[0];
    expect(fetchUrl).toBe(
      `https://us1-fast-redis.upstash.io/get/${encodeURIComponent(`gw:l1:${key}`)}`,
    );
    expect(fetchInit.redirect).toBe("error");
    expect(fetchInit.signal).toBeDefined();
    expect(errorFallbackHit?.responseJson).toBe(payloadJson);

    // Valid Upstash hit returns Upstash payload without needing D1 data match
    const upstashEntry = {
      cacheKey: "upstash-only-key",
      tenantId: "ten_default",
      vectorId: null,
      modelUsed: "gemini-2.5-flash",
      provider: "gemini",
      responseJson: makeCompletionJson("From Upstash L1"),
      promptTokens: 7,
      completionTokens: 3,
      expiresAt: nowSec + 3600,
    };
    const hitFetch = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ result: JSON.stringify(upstashEntry) }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", hitFetch);
    const upstashHit = await lookupExactCache(
      validUpstashEnv,
      "upstash-only-key",
      "ten_default",
      nowSec + 10,
    );
    expect(upstashHit?.provider).toBe("gemini");
    expect(upstashHit?.responseJson).toBe(upstashEntry.responseJson);

    // storeExactCache writes SETEX to valid Upstash
    const setexFetch = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ result: "OK" }), { status: 200 }),
    );
    vi.stubGlobal("fetch", setexFetch);
    const stored = await storeExactCache(validUpstashEnv, {
      cacheKey: "upstash-write-key",
      tenantId: "ten_default",
      modelUsed: "groq-model",
      provider: "groq",
      responseJson: makeCompletionJson("Stored in Upstash"),
      promptTokens: 3,
      completionTokens: 2,
      nowSec,
    });
    expect(stored).toBe(true);
    expect(setexFetch).toHaveBeenCalledTimes(1);
    const [, setInit] = setexFetch.mock.calls[0];
    expect(setInit.redirect).toBe("error");
    expect(setInit.signal).toBeDefined();
    const setBody = JSON.parse(String(setInit.body));
    expect(setBody[0]).toBe("SETEX");
    expect(setBody[1]).toBe("gw:l1:upstash-write-key");
  });

  it("6. POST /admin/cache/purge clears exact_cache by filter, chunks VEC.deleteByIds, and resets circuit breakers", async () => {
    const typedEnv = env as unknown as Env;
    const nowSec = Math.floor(Date.now() / 1000);

    // Non-POST returns 405
    const methodRes = await callAdmin("/admin/cache/purge", { method: "GET" });
    expect(methodRes.status).toBe(405);

    // Seed exact_cache rows across two tenants with vector_ids
    await storeExactCache(typedEnv, {
      cacheKey: "k_alpha_1",
      tenantId: "ten_alpha",
      vectorId: "vec_alpha_1",
      modelUsed: "m",
      provider: "groq",
      responseJson: makeCompletionJson("a1"),
      promptTokens: 1,
      completionTokens: 1,
      nowSec,
    });
    await storeExactCache(typedEnv, {
      cacheKey: "k_alpha_2",
      tenantId: "ten_alpha",
      vectorId: "vec_alpha_2",
      modelUsed: "m",
      provider: "groq",
      responseJson: makeCompletionJson("a2"),
      promptTokens: 1,
      completionTokens: 1,
      nowSec,
    });
    await storeExactCache(typedEnv, {
      cacheKey: "k_beta_1",
      tenantId: "ten_beta",
      vectorId: "vec_beta_1",
      modelUsed: "m",
      provider: "groq",
      responseJson: makeCompletionJson("b1"),
      promptTokens: 1,
      completionTokens: 1,
      nowSec,
    });

    // Open circuit breaker on groq and populate isolate cache
    for (let i = 0; i < 3; i++) {
      await recordProviderOutcome(env.DB, "groq", false, null, "http_503", null, nowSec);
    }
    const healthBefore = await loadProviderHealth(env.DB, nowSec);
    expect(healthBefore.get("groq")?.circuit_state).toBe("OPEN");

    const deleteByIds = vi.fn().mockResolvedValue({ count: 1 });
    const mockVec = { deleteByIds } as unknown as VectorizeIndex;

    // Purge single cache_key with purge_vectorize: true
    const purgeKeyRes = await callAdmin(
      "/admin/cache/purge",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cache_key: "k_alpha_1",
          purge_vectorize: true,
        }),
      },
      { VEC: mockVec },
    );
    expect(purgeKeyRes.status).toBe(200);
    const purgeKeyJson = (await purgeKeyRes.json()) as {
      purged_rows: number;
      purged_vectors: number;
    };
    expect(purgeKeyJson.purged_rows).toBe(1);
    expect(purgeKeyJson.purged_vectors).toBe(1);
    expect(deleteByIds).toHaveBeenCalledWith(["vec_alpha_1"]);

    // Purge by tenant_id + reset_circuit_breakers
    deleteByIds.mockClear();
    const purgeTenantRes = await callAdmin(
      "/admin/cache/purge",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tenant_id: "ten_alpha",
          purge_vectorize: true,
          reset_circuit_breakers: true,
        }),
      },
      { VEC: mockVec },
    );
    expect(purgeTenantRes.status).toBe(200);
    expect(deleteByIds).toHaveBeenCalledWith(["vec_alpha_2"]);

    // Verify ten_beta still exists
    const remaining = await env.DB.prepare(
      "SELECT cache_key FROM exact_cache",
    ).all<{ cache_key: string }>();
    expect((remaining.results ?? []).map((r) => r.cache_key)).toEqual(["k_beta_1"]);

    // Verify circuit breaker reset both in D1 and isolate cache
    const healthAfter = await loadProviderHealth(env.DB, nowSec);
    expect(healthAfter.get("groq")?.circuit_state).toBe("CLOSED");
    expect(healthAfter.get("groq")?.consecutive_failures).toBe(0);
    expect(healthAfter.get("groq")?.cooldown_until).toBe(0);
    expect(healthAfter.get("groq")?.last_error_code).toBeNull();

    // Purge all with empty body
    const purgeAllRes = await callAdmin("/admin/cache/purge", {
      method: "POST",
    });
    expect(purgeAllRes.status).toBe(200);
    const afterAll = await env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM exact_cache",
    ).first<{ cnt: number }>();
    expect(afterAll?.cnt).toBe(0);

    // Purge also sends Upstash DEL (gw:l1:<key>) for matching D1 rows AND explicit Upstash-only cache_key
    await storeExactCache(typedEnv, {
      cacheKey: "k_upstash_d1",
      tenantId: "ten_gamma",
      modelUsed: "m",
      provider: "groq",
      responseJson: makeCompletionJson("g1"),
      promptTokens: 1,
      completionTokens: 1,
      nowSec,
    });

    const upstashDelFetch = vi.fn().mockImplementation(async () =>
      new Response(JSON.stringify({ result: 1 }), { status: 200 }),
    );
    vi.stubGlobal("fetch", upstashDelFetch);

    const upstashPurgeTenantRes = await callAdmin(
      "/admin/cache/purge",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tenant_id: "ten_gamma" }),
      },
      {
        UPSTASH_REDIS_REST_URL: "https://us1-fast-redis.upstash.io",
        UPSTASH_REDIS_REST_TOKEN: "upstash_tok",
      },
    );
    expect(upstashPurgeTenantRes.status).toBe(200);
    expect(upstashDelFetch).toHaveBeenCalledTimes(1);
    const [delUrl1, delInit1] = upstashDelFetch.mock.calls[0];
    expect(delUrl1).toBe("https://us1-fast-redis.upstash.io");
    expect(delInit1.redirect).toBe("error");
    expect(JSON.parse(String(delInit1.body))).toEqual([
      "DEL",
      "gw:l1:k_upstash_d1",
    ]);

    // Explicit cache_key not present in D1 still issues Upstash DEL
    upstashDelFetch.mockClear();
    const upstashOnlyPurgeRes = await callAdmin(
      "/admin/cache/purge",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cache_key: "k_upstash_only" }),
      },
      {
        UPSTASH_REDIS_REST_URL: "https://us1-fast-redis.upstash.io",
        UPSTASH_REDIS_REST_TOKEN: "upstash_tok",
      },
    );
    expect(upstashOnlyPurgeRes.status).toBe(200);
    expect(upstashDelFetch).toHaveBeenCalledTimes(1);
    const [, delInit2] = upstashDelFetch.mock.calls[0];
    expect(JSON.parse(String(delInit2.body))).toEqual([
      "DEL",
      "gw:l1:k_upstash_only",
    ]);
  });

  it("7. M1 carryovers: scheduled() chunks Vectorize deletes by 1000 up to 5000 (expired + LRU), and Workers AI sets totalMs & releases reader lock", async () => {
    const nowSec = Math.floor(Date.now() / 1000);
    const expiredAt = nowSec - 60;

    // Seed 1,250 expired rows + 50,002 live rows using recursive CTEs
    await env.DB.batch([
      env.DB.prepare(
        `WITH RECURSIVE cnt(x) AS (
           SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 1250
         )
         INSERT INTO exact_cache (
           cache_key, tenant_id, vector_id, model_used, provider,
           response_json, prompt_tokens, completion_tokens, hit_count, created_at, expires_at
         )
         SELECT 'exp_' || x, 'ten_default', 'vec_exp_' || x, 'm', 'groq', '{}', 1, 1, 0, ?1, ?2 FROM cnt`,
      ).bind(nowSec - 100, expiredAt),
      env.DB.prepare(
        `WITH RECURSIVE cnt(x) AS (
           SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 50002
         )
         INSERT INTO exact_cache (
           cache_key, tenant_id, vector_id, model_used, provider,
           response_json, prompt_tokens, completion_tokens, hit_count, created_at, expires_at
         )
         SELECT 'live_' || x, 'ten_default', 'vec_live_' || x, 'm', 'groq', '{}', 1, 1, x, ?1 + x, ?2 FROM cnt`,
      ).bind(nowSec - 60000, nowSec + 3600),
    ]);

    const deleteByIds = vi.fn().mockResolvedValue({ count: 1 });
    const mockVec = { deleteByIds } as unknown as VectorizeIndex;
    const ctx = createExecutionContext();
    await worker.scheduled(
      {} as ScheduledController,
      { ...(env as unknown as Env), VEC: mockVec },
      ctx,
    );
    await waitOnExecutionContext(ctx);

    // 1250 expired + 2 over-50k LRU = 1252 vector IDs -> chunked into [1000, 252]
    const allDeletedIds = deleteByIds.mock.calls.flatMap((call) => call[0] as string[]);
    expect(deleteByIds.mock.calls.length).toBe(2);
    expect(deleteByIds.mock.calls[0][0].length).toBe(1000);
    expect(deleteByIds.mock.calls[1][0].length).toBe(252);
    expect(allDeletedIds).toContain("vec_exp_1");
    expect(allDeletedIds).toContain("vec_exp_1250");
    expect(allDeletedIds).toContain("vec_live_1");
    expect(allDeletedIds).toContain("vec_live_2");

    const remainingCount = await env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM exact_cache",
    ).first<{ cnt: number }>();
    expect(remainingCount?.cnt).toBe(50000);

    // Workers AI non-streaming totalMs = Date.now() - requestStartMs (exceeds attempt2 ttftMs after candidate1 delay)
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(
        () =>
          new Promise((resolve) =>
            setTimeout(
              () => resolve(new Response("upstream failed", { status: 503 })),
              40,
            ),
          ),
      ),
    );

    const telemetryRecords: Array<{ ttftMs: number | null; totalMs: number }> = [];
    const mockAi = {
      run: vi.fn().mockResolvedValue({ response: "Workers AI reply" }),
    } as unknown as Ai;

    const nonStreamRes = await executeWithFailover(
      [
        { provider: "groq", model: "llama-3.3-70b-versatile", score: 1 },
        { provider: "workers-ai", model: "@cf/meta/llama-3.3-70b-instruct-fp8-fast", score: 2 },
      ],
      makeChatBody({ stream: false }),
      { ...(env as unknown as Env), GROQ_API_KEY: "gsk_test", AI: mockAi },
      {
        ttftTimeoutMs: 500,
        idleChunkTimeoutMs: 500,
        onComplete: (rec) => telemetryRecords.push(rec),
      },
    );
    expect(nonStreamRes.status).toBe(200);
    expect(telemetryRecords.length).toBe(1);
    expect(telemetryRecords[0].totalMs).toBeGreaterThanOrEqual(30);
    expect(telemetryRecords[0].totalMs).toBeGreaterThanOrEqual(
      telemetryRecords[0].ttftMs ?? 0,
    );

    // Workers AI streaming TTFT timeout releases reader lock cleanly
    const hangingAiStream = new ReadableStream<Uint8Array>({
      start() {
        // never enqueue or close -> triggers TTFT timeout
      },
    });
    const hangingAi = {
      run: vi.fn().mockResolvedValue(hangingAiStream),
    } as unknown as Ai;

    await expect(
      executeWithFailover(
        [{ provider: "workers-ai", model: "@cf/meta/llama-3.3-70b-instruct-fp8-fast", score: 1 }],
        makeChatBody({ stream: true }),
        { ...(env as unknown as Env), AI: hangingAi },
        {
          ttftTimeoutMs: 30,
          idleChunkTimeoutMs: 50,
          onComplete: () => {},
        },
      ),
    ).rejects.toThrow();
    expect(hangingAiStream.locked).toBe(false);
  });

  it("8. I-7 & I-9: isolates commercialSafe/json_object/modifiers in cache and rejects error/no-choices payloads in storeExactCache", async () => {
    const typedEnv = env as unknown as Env;
    const auth = makeAuth();
    const baseReq = new Request("http://gateway.local/v1/chat/completions", {
      method: "POST",
    });

    // I-7: Non-canonical generation modifiers bypass cache
    const modifierPayloads: Array<Partial<ChatCompletionRequest>> = [
      { top_p: 0.9 },
      { stop: ["\n"] },
      { presence_penalty: 0.2 },
      { frequency_penalty: 0.2 },
      { logit_bias: { "123": -5 } },
      { logprobs: true },
      { top_logprobs: 2 },
      { seed: 42 },
      { parallel_tool_calls: false },
      { reasoning_effort: "low" },
      { max_tokens: 100, max_completion_tokens: 50 },
    ];
    for (const mod of modifierPayloads) {
      expect(
        evaluateCacheability(baseReq, makeChatBody(mod), auth),
      ).toMatchObject({
        allowRead: false,
        allowWrite: false,
        allowSemantic: false,
        cacheControl: "bypass",
      });
    }

    // max_completion_tokens alone (or equal to max_tokens) remains cacheable
    expect(
      evaluateCacheability(baseReq, makeChatBody({ max_completion_tokens: 64 }), auth),
    ).toMatchObject({ allowRead: true, allowWrite: true, cacheControl: "default" });
    expect(
      evaluateCacheability(
        baseReq,
        makeChatBody({ max_tokens: 64, max_completion_tokens: 64 }),
        auth,
      ),
    ).toMatchObject({ allowRead: true, allowWrite: true, cacheControl: "default" });

    // I-7: distinct response_format hashes for json_object vs text vs null
    const noneHash = await computeResponseFormatHash(undefined);
    const jsonObjectHash = await computeResponseFormatHash({ type: "json_object" });
    const textFormatHash = await computeResponseFormatHash({ type: "text" });
    expect(new Set([noneHash, jsonObjectHash, textFormatHash]).size).toBe(3);

    // I-7: commercialSafe isolates L1 cache key across standard vs X-Commercial-Safe: true
    const keyRes = await callAdmin("/admin/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "l1-commercial-iso",
        scopes: ["chat"],
        allowed_routes: ["auto:fastest"],
        rpm_limit: 50,
        rpd_limit: 500,
      }),
    });
    expect(keyRes.status).toBe(201);
    const { raw_key: rawKey } = (await keyRes.json()) as { raw_key: string };

    const fetchMock = vi.fn(async () =>
      new Response(makeCompletionJson("ok-answer"), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const stdReq = () =>
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [{ role: "user", content: "Commercial safe cache isolation prompt" }],
        }),
      });
    const commReq = () =>
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-Commercial-Safe": "true",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [{ role: "user", content: "Commercial safe cache isolation prompt" }],
        }),
      });

    const ctx1 = createExecutionContext();
    const r1 = await worker.fetch(
      stdReq(),
      { ...(env as unknown as Env), GROQ_API_KEY: "gsk_test" },
      ctx1,
    );
    await waitOnExecutionContext(ctx1);
    expect(r1.headers.get("x-gw-cache-status")).toBe("MISS");

    const ctx2 = createExecutionContext();
    const r2 = await worker.fetch(
      commReq(),
      { ...(env as unknown as Env), GROQ_API_KEY: "gsk_test" },
      ctx2,
    );
    await waitOnExecutionContext(ctx2);
    expect(r2.headers.get("x-gw-cache-status")).toBe("MISS");
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // I-9: storeExactCache refuses error payloads or missing choices
    const nowSec = Math.floor(Date.now() / 1000);
    expect(
      await storeExactCache(typedEnv, {
        cacheKey: "err-payload-1",
        tenantId: "ten_default",
        modelUsed: "m",
        provider: "groq",
        responseJson: JSON.stringify({ error: { message: "bad" }, choices: [] }),
        promptTokens: 1,
        completionTokens: 1,
        nowSec,
      }),
    ).toBe(false);
    expect(
      await storeExactCache(typedEnv, {
        cacheKey: "no-choices-1",
        tenantId: "ten_default",
        modelUsed: "m",
        provider: "groq",
        responseJson: JSON.stringify({ id: "x", status: "ok" }),
        promptTokens: 1,
        completionTokens: 1,
        nowSec,
      }),
    ).toBe(false);

    // I-10: Cache-Control: no-store bypasses L1 & L2 cache reads/writes cleanly
    fetchMock.mockClear();
    const noStoreReq = () =>
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "Cache-Control": "private, no-store",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [{ role: "user", content: "Commercial safe cache isolation prompt" }],
        }),
      });
    const ctxNoStore = createExecutionContext();
    const rNoStore = await worker.fetch(
      noStoreReq(),
      { ...(env as unknown as Env), GROQ_API_KEY: "gsk_test" },
      ctxNoStore,
    );
    await waitOnExecutionContext(ctxNoStore);
    expect(rNoStore.headers.get("x-gw-cache-status")).toBe("BYPASS");
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Fresh uncached prompt with Cache-Control: no-store must not populate L1 cache (allowWrite: false)
    fetchMock.mockClear();
    const freshPrompt = "Fresh uncached prompt for no-store allowWrite check";
    const ctxFreshNoStore = createExecutionContext();
    const rFreshNoStore = await worker.fetch(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [{ role: "user", content: freshPrompt }],
        }),
      }),
      { ...(env as unknown as Env), GROQ_API_KEY: "gsk_test" },
      ctxFreshNoStore,
    );
    await waitOnExecutionContext(ctxFreshNoStore);
    expect(rFreshNoStore.headers.get("x-gw-cache-status")).toBe("BYPASS");
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const ctxFreshFollowup = createExecutionContext();
    const rFreshFollowup = await worker.fetch(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [{ role: "user", content: freshPrompt }],
        }),
      }),
      { ...(env as unknown as Env), GROQ_API_KEY: "gsk_test" },
      ctxFreshFollowup,
    );
    await waitOnExecutionContext(ctxFreshFollowup);
    expect(rFreshFollowup.headers.get("x-gw-cache-status")).toBe("MISS");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
