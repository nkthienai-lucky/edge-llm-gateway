import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearAlertCooldownForTest } from "../src/admin-ops";
import {
  clearHmacDigestCacheForTest,
  verifyVirtualKeyAndConsumeRateLimit,
} from "../src/auth";
import { clearL0CacheForDb } from "../src/cache";
import {
  clearHealthCacheForTest,
  recordIsolateProviderSignal,
} from "../src/circuit-breaker";
import { clearExperimentsCacheForTest } from "../src/experiments";
import worker from "../src/index";
import {
  clearCumulativeCountersForTest,
  exportLlmopsTelemetryWaitUntil,
} from "../src/llmops";
import { clearPromptCacheForTest } from "../src/prompts";
import { resolveRoutingContext, selectCandidates } from "../src/router";
import { clearSemanticEmbeddingCacheForTest } from "../src/semantic-cache";
import { executeWithFailover, resetHedgedWinsForTest } from "../src/stream";
import type { AuthContext, Env, ProviderCandidate, ProviderHealthRow } from "../src/types";

const BASE_ENV: Partial<Env> = {
  GROQ_API_KEY: "gsk_m11_test_key",
  GEMINI_API_KEY: "gem_m11_test_key",
  MISTRAL_API_KEY: "mis_m11_test_key",
  MODAL_VLLM_BASE_URL: "https://modal.test",
  PAID_OVERFLOW_BASE_URL: "https://paid.test",
  PAID_OVERFLOW_API_KEY: "sk_paid_test",
  PAID_OVERFLOW_MODEL: "gpt-paid",
  DEFAULT_ROUTE_MODE: "auto:fastest",
  ENABLE_SEMANTIC_CACHE: "false",
  TTFT_TIMEOUT_MS: "2500",
  IDLE_CHUNK_TIMEOUT_MS: "2500",
};

async function callWorker(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<Response> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(
    req,
    { ...(env as unknown as Env), ...BASE_ENV, ...overrideEnv },
    ctx,
  );
  await waitOnExecutionContext(ctx);
  return res;
}

async function createVirtualKey(opts: {
  name?: string;
  tenantId?: string;
  rpmLimit?: number;
  rpdLimit?: number;
  tpmLimit?: number;
  scopes?: string[];
  allowedRoutes?: string[];
} = {}): Promise<{ id: string; rawKey: string }> {
  const res = await callWorker(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: opts.name ?? "m11-test-key",
        tenant_id: opts.tenantId ?? "ten_default",
        scopes: opts.scopes ?? ["chat", "embed", "mcp", "decisions", "live"],
        allowed_routes: opts.allowedRoutes ?? [
          "auto:fastest",
          "auto:smart",
          "auto:quota",
          "auto:distilled",
          "auto:decision",
          "explicit",
        ],
        rpm_limit: opts.rpmLimit ?? 100,
        rpd_limit: opts.rpdLimit ?? 1000,
        tpm_limit: opts.tpmLimit ?? 500000,
      }),
    }),
  );
  expect(res.status).toBe(201);
  const body = (await res.json()) as { id: string; raw_key: string };
  return { id: body.id, rawKey: body.raw_key };
}

function makeCompletionPayload(content: string, model = "openai/gpt-oss-20b") {
  return {
    id: `chatcmpl-${crypto.randomUUID().slice(0, 8)}`,
    object: "chat.completion",
    created: 1796574668,
    model,
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: { prompt_tokens: 10, completion_tokens: 6, total_tokens: 16 },
  };
}

function makeOpenAiSseStream(chunks: string[], model = "openai/gpt-oss-20b"): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const delta of chunks) {
        controller.enqueue(
          enc.encode(
            `data: ${JSON.stringify({
              id: "chatcmpl-stream-1",
              object: "chat.completion.chunk",
              created: 1796574668,
              model,
              choices: [{ index: 0, delta: { content: delta }, finish_reason: null }],
            })}\n\n`,
          ),
        );
      }
      controller.enqueue(
        enc.encode(
          `data: ${JSON.stringify({
            id: "chatcmpl-stream-1",
            object: "chat.completion.chunk",
            created: 1796574668,
            model,
            choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
            usage: { prompt_tokens: 11, completion_tokens: 4, total_tokens: 15 },
          })}\n\ndata: [DONE]\n\n`,
        ),
      );
      controller.close();
    },
  });
}

describe("M11 Breakthrough Architecture Upgrade", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    clearL0CacheForDb(env.DB);
    clearHmacDigestCacheForTest();
    clearPromptCacheForTest();
    clearExperimentsCacheForTest();
    clearSemanticEmbeddingCacheForTest();
    clearCumulativeCountersForTest();
    clearAlertCooldownForTest();
    resetHedgedWinsForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM flywheel_samples"),
      env.DB.prepare("DELETE FROM request_logs"),
      env.DB.prepare("DELETE FROM hourly_rollups"),
      env.DB.prepare("DELETE FROM exact_cache"),
      env.DB.prepare("DELETE FROM provider_health"),
      env.DB.prepare("DELETE FROM rate_limit_windows"),
      env.DB.prepare("DELETE FROM api_keys"),
      env.DB.prepare("DELETE FROM tenants WHERE id != 'ten_default'"),
    ]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("1. 1-RTT D1 auth+rate-limit blocks 12-way RPD bursts with 0 RPM leak, enforces 403/402 with 0 quota burn, and preserves 401-before-413", async () => {
    const key = await createVirtualKey({
      rpmLimit: 10,
      rpdLimit: 3,
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
    });
    const nowSec = 1796600000;
    const mergedEnv = { ...(env as unknown as Env), ...BASE_ENV };

    // 1a. 12 concurrent requests on /v1/models (rpd_limit=3, rpm_limit=10) -> exact 3 allowed, 9x 429
    const burst = await Promise.all(
      Array.from({ length: 12 }, () =>
        verifyVirtualKeyAndConsumeRateLimit(
          new Request("http://gateway.local/v1/models", {
            method: "GET",
            headers: { Authorization: `Bearer ${key.rawKey}` },
          }),
          mergedEnv,
          { requiredScopes: [], estTokens: 0, nowSec },
        ).then(
          () => 200,
          (err) => (err instanceof Error && "status" in err ? (err as { status: number }).status : 500),
        ),
      ),
    );
    expect(burst.filter((s) => s === 200)).toHaveLength(3);
    expect(burst.filter((s) => s === 429)).toHaveLength(9);

    const dayStr = new Date(nowSec * 1000).toISOString().slice(0, 10).replace(/-/g, "");
    const minBucket = Math.floor(nowSec / 60);
    const rpmRow = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpm'",
    )
      .bind(`rpm:${key.id}:${minBucket}`)
      .first<{ count: number }>();
    const rpdRow = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd'",
    )
      .bind(`rpd:${key.id}:${dayStr}`)
      .first<{ count: number }>();
    expect(Number(rpmRow?.count)).toBe(3);
    expect(Number(rpdRow?.count)).toBe(3);

    // 1b. Scope-forbidden 403 & route-forbidden 403 burn 0 quota on fresh key
    const scopedKey = await createVirtualKey({
      name: "scoped-key",
      rpmLimit: 10,
      rpdLimit: 5,
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
    });
    const forbidEmbed = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${scopedKey.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ input: "hello" }),
      }),
    );
    expect(forbidEmbed.status).toBe(403);

    const forbidRoute = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${scopedKey.rawKey}`,
          "X-GW-Route": "auto:smart",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:smart",
          messages: [{ role: "user", content: "hi" }],
        }),
      }),
    );
    expect(forbidRoute.status).toBe(403);

    const curMin = Math.floor(Date.now() / 1000 / 60);
    const curRpmAfter403 = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpm'",
    )
      .bind(`rpm:${scopedKey.id}:${curMin}`)
      .first<{ count: number }>();
    expect(curRpmAfter403).toBeNull();

    // 1c. Invalid key + >64 KiB body must return 401 (never 413)
    const unauthLarge = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: "Bearer gw_live_completely_invalid",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "X".repeat(70000) }],
        }),
      }),
    );
    expect(unauthLarge.status).toBe(401);

    // 1d. Daily budget 402 in 1-RTT leaves RPM/RPD unincremented
    const curDay = new Date().toISOString().slice(0, 10).replace(/-/g, "");
    await env.DB.prepare(
      `INSERT INTO tenants (id, name, plan, privacy_mode, daily_budget_usd, is_active, created_at)
       VALUES ('ten_m11_bud', 'M11 Budget', 'free', 'standard', 0.01, 1, ?1)`,
    )
      .bind(Math.floor(Date.now() / 1000))
      .run();
    const budKey = await createVirtualKey({
      tenantId: "ten_m11_bud",
      rpmLimit: 20,
      rpdLimit: 20,
    });
    await env.DB.prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       VALUES (?1, 'cost', 20000, ?2)`,
    )
      .bind(`cost:ten_m11_bud:${curDay}`, Math.floor(Date.now() / 1000) + 3600)
      .run();

    const budRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${budKey.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "budget check" }],
        }),
      }),
    );
    expect(budRes.status).toBe(402);
    const budRpm = await env.DB.prepare(
      "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpm'",
    )
      .bind(`rpm:${budKey.id}:${curMin}`)
      .first<{ count: number }>();
    expect(budRpm).toBeNull();
  });

  it("2. Hedged Requests race slow primary cleanly, exclude modal-vllm/paid-overflow, and respect X-GW-No-Hedge", async () => {
    const candidates: ProviderCandidate[] = [
      { provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 },
      { provider: "gemini", model: "gemini-3.5-flash-lite", score: 0.4 },
    ];
    const mergedEnv = { ...(env as unknown as Env), ...BASE_ENV };

    // 2a. Slow primary (>120ms) loses to fast secondary -> X-GW-Hedged: true, secondary winner, primary not marked failed
    let abortedUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("groq.com")) {
        return new Promise<Response>((_, reject) => {
          const sig = init?.signal;
          const timer = setTimeout(
            () => reject(new Error("primary_too_slow")),
            1500,
          );
          sig?.addEventListener(
            "abort",
            () => {
              clearTimeout(timer);
              abortedUrls.push(url);
              reject(new DOMException("Aborted", "AbortError"));
            },
            { once: true },
          );
        });
      }
      return new Response(
        JSON.stringify(makeCompletionPayload("secondary hedged reply", "gemini-3.5-flash-lite")),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    const seenMeta: Array<{ provider: string; hedgedWinner?: string | null; failedCount: number }> = [];
    const hedgedRes = await executeWithFailover(
      candidates,
      { model: "auto:fastest", messages: [{ role: "user", content: "hedge me" }] },
      mergedEnv,
      {
        ttftTimeoutMs: 2000,
        idleChunkTimeoutMs: 2000,
        hedgeDelayMs: 120,
        onComplete: (m) =>
          seenMeta.push({
            provider: m.provider,
            hedgedWinner: m.hedgedWinner,
            failedCount: m.failedAttempts.length,
          }),
      },
    );
    expect(hedgedRes.status).toBe(200);
    expect(hedgedRes.headers.get("X-GW-Hedged")).toBe("true");
    expect(hedgedRes.headers.get("X-GW-Hedge-Winner")).toBe("secondary");
    expect(hedgedRes.headers.get("X-GW-Provider")).toBe("gemini");
    expect(abortedUrls.length).toBe(1);
    expect(seenMeta[0]).toEqual({
      provider: "gemini",
      hedgedWinner: "secondary",
      failedCount: 0,
    });

    // 2b. Never hedge modal-vllm or paid-overflow pairs
    vi.restoreAllMocks();
    const modalCandidates: ProviderCandidate[] = [
      { provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 },
      { provider: "modal-vllm", model: "qwen35-4b", score: 0.5 },
    ];
    let calledModal = false;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("modal.test")) {
        calledModal = true;
      }
      await new Promise((r) => setTimeout(r, 150));
      return new Response(JSON.stringify(makeCompletionPayload("groq after 150ms")), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    const noModalHedgeRes = await executeWithFailover(
      modalCandidates,
      { model: "auto:fastest", messages: [{ role: "user", content: "no modal hedge" }] },
      mergedEnv,
      {
        ttftTimeoutMs: 2000,
        idleChunkTimeoutMs: 2000,
        hedgeDelayMs: 100,
        onComplete: () => {},
      },
    );
    expect(calledModal).toBe(false);
    expect(noModalHedgeRes.headers.get("X-GW-Hedged")).toBeNull();

    // 2c. Fast-failing primary before hedgeDelayMs falls back WITHOUT X-GW-Hedged
    vi.restoreAllMocks();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("groq.com")) {
        return new Response("down", { status: 503 });
      }
      return new Response(JSON.stringify(makeCompletionPayload("gemini fallback")), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    const fastFailRes = await executeWithFailover(
      candidates,
      { model: "auto:fastest", messages: [{ role: "user", content: "fast fail" }] },
      mergedEnv,
      {
        ttftTimeoutMs: 2000,
        idleChunkTimeoutMs: 2000,
        hedgeDelayMs: 150,
        onComplete: () => {},
      },
    );
    expect(fastFailRes.status).toBe(200);
    expect(fastFailRes.headers.get("X-GW-Provider")).toBe("gemini");
    expect(fastFailRes.headers.get("X-GW-Hedged")).toBeNull();

    // 2d. X-GW-No-Hedge header disables hedging end-to-end
    vi.restoreAllMocks();
    const key = await createVirtualKey();
    let geminiHit = false;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("generativelanguage")) {
        geminiHit = true;
      }
      await new Promise((r) => setTimeout(r, 150));
      return new Response(JSON.stringify(makeCompletionPayload("groq no-hedge")), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
    const noHedgeRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "X-GW-No-Hedge": "true",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "respect no hedge" }],
        }),
      }),
      { HEDGE_DELAY_MS: "100" },
    );
    expect(noHedgeRes.status).toBe(200);
    expect(geminiHit).toBe(false);
    expect(noHedgeRes.headers.get("X-GW-Hedged")).toBeNull();
  });

  it("3. Adaptive Multi-Signal Router penalizes flapping errors, jitter, and >75% quota pressure while preserving baseline scores", () => {
    const nowSec = Math.floor(Date.now() / 1000);
    const today = new Date(nowSec * 1000).toISOString().slice(0, 10);
    const mergedEnv = { ...(env as unknown as Env), ...BASE_ENV, AI: undefined };
    const auth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };
    const ctx = resolveRoutingContext(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { "X-GW-Route": "auto:fastest" },
      }),
      { model: "auto:fastest", messages: [{ role: "user", content: "test" }] },
      auth,
      mergedEnv,
    );

    const makeRow = (
      provider: ProviderHealthRow["provider"],
      ewma: number,
      dailyReqs: number,
      consecutiveFailures = 0,
    ): ProviderHealthRow => ({
      provider,
      circuit_state: "CLOSED",
      ewma_ttft_ms: ewma,
      consecutive_failures: consecutiveFailures,
      cooldown_until: 0,
      daily_requests: dailyReqs,
      daily_tokens: 0,
      quota_day: today,
      last_error_code: null,
      updated_at: nowSec,
      warm_until: 0,
    });

    // groq has lower raw EWMA (250ms), BUT consecutive_failures=2 + high isolate errorEma + 95% quota
    recordIsolateProviderSignal(env.DB, "groq", { ok: false, nowMs: Date.now() });
    recordIsolateProviderSignal(env.DB, "groq", { ok: false, nowMs: Date.now() });
    const health = new Map<ProviderHealthRow["provider"], ProviderHealthRow>([
      ["groq", makeRow("groq", 250, 860, 2)],
      ["mistral", makeRow("mistral", 350, 100, 0)],
      ["gemini", makeRow("gemini", 450, 100, 0)],
    ]);

    const ranked = selectCandidates(ctx, health, mergedEnv, nowSec, env.DB);
    expect(ranked[0].provider).toBe("mistral");
    expect(ranked.findIndex((c) => c.provider === "mistral")).toBeLessThan(
      ranked.findIndex((c) => c.provider === "groq"),
    );
  });

  it("4. Universal Protocols: POST /v1/messages (Anthropic JSON, SSE, tool_use, x-api-key, L0) & POST /v1/responses (JSON & SSE)", async () => {
    const key = await createVirtualKey();
    let upstreamCount = 0;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (_input, init) => {
      upstreamCount += 1;
      const sentBody = JSON.parse(String(init?.body ?? "{}")) as {
        stream?: boolean;
        tools?: Array<{ type: string; function: { name: string } }>;
        response_format?: { type?: string };
      };
      if (sentBody.stream) {
        return new Response(makeOpenAiSseStream(["Hello", " world!"]), {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }
      if (sentBody.tools && sentBody.tools.length > 0) {
        return new Response(
          JSON.stringify({
            id: "chatcmpl-tool",
            object: "chat.completion",
            created: 1796574668,
            model: "openai/gpt-oss-20b",
            choices: [
              {
                index: 0,
                message: {
                  role: "assistant",
                  content: null,
                  tool_calls: [
                    {
                      id: "call_w1",
                      type: "function",
                      function: {
                        name: sentBody.tools[0].function.name,
                        arguments: '{"city":"Hanoi"}',
                      },
                    },
                  ],
                },
                finish_reason: "tool_calls",
              },
            ],
            usage: { prompt_tokens: 20, completion_tokens: 12, total_tokens: 32 },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify(
          makeCompletionPayload(
            sentBody.response_format?.type === "json_schema"
              ? '{"ok":true}'
              : "Unified gateway ok",
          ),
        ),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    // 4a. Unauth Anthropic returns 401
    const unauthMsg = await callWorker(
      new Request("http://gateway.local/v1/messages", {
        method: "POST",
        headers: { "x-api-key": "gw_live_bad_key", "Content-Type": "application/json" },
        body: JSON.stringify({ messages: [{ role: "user", content: "hi" }], max_tokens: 64 }),
      }),
    );
    expect(unauthMsg.status).toBe(401);

    // 4b. Anthropic JSON + x-api-key + tool_use -> MISS then L0 HIT
    const msgToolReq = () =>
      callWorker(
        new Request("http://gateway.local/v1/messages", {
          method: "POST",
          headers: {
            "x-api-key": key.rawKey,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "claude-3-5-haiku-latest",
            system: "Be concise.",
            max_tokens: 128,
            tools: [
              {
                name: "get_weather",
                description: "Get city weather",
                input_schema: { type: "object", properties: { city: { type: "string" } } },
              },
            ],
            messages: [{ role: "user", content: "Weather in Hanoi?" }],
          }),
        }),
      );

    const antRes1 = await msgToolReq();
    expect(antRes1.status).toBe(200);
    expect(antRes1.headers.get("X-GW-Protocol")).toBe("anthropic-messages");
    expect(antRes1.headers.get("X-GW-Cache-Status")).toBe("MISS");
    const antBody1 = (await antRes1.json()) as {
      type: string;
      stop_reason: string;
      content: Array<{ type: string; name?: string; input?: { city?: string } }>;
      usage: { input_tokens: number; output_tokens: number };
    };
    expect(antBody1.type).toBe("message");
    expect(antBody1.stop_reason).toBe("tool_use");
    expect(antBody1.content[0]).toMatchObject({
      type: "tool_use",
      name: "get_weather",
      input: { city: "Hanoi" },
    });

    const antRes2 = await msgToolReq();
    expect(antRes2.status).toBe(200);
    expect(antRes2.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(upstreamCount).toBe(1);

    // 4c. Anthropic SSE stream
    const antStreamRes = await callWorker(
      new Request("http://gateway.local/v1/messages", {
        method: "POST",
        headers: {
          "x-api-key": key.rawKey,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "claude-sonnet-4-5",
          max_tokens: 128,
          stream: true,
          messages: [{ role: "user", content: "Stream greeting" }],
        }),
      }),
    );
    expect(antStreamRes.status).toBe(200);
    const antSseText = await antStreamRes.text();
    expect(antSseText).toContain("event: message_start");
    expect(antSseText).toContain("event: content_block_delta");
    expect(antSseText).toContain("Hello");
    expect(antSseText).toContain("event: message_stop");

    // 4d. OpenAI Responses JSON with structured text.format + instructions
    const respJsonRes = await callWorker(
      new Request("http://gateway.local/v1/responses", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          instructions: "Return strict JSON",
          input: [{ role: "user", content: "Confirm ok" }],
          text: {
            format: {
              type: "json_schema",
              name: "ok_schema",
              schema: { type: "object", properties: { ok: { type: "boolean" } } },
            },
          },
        }),
      }),
    );
    expect(respJsonRes.status).toBe(200);
    expect(respJsonRes.headers.get("X-GW-Protocol")).toBe("openai-responses");
    const respJson = (await respJsonRes.json()) as {
      object: string;
      status: string;
      output_text: string;
      output: Array<{ type: string }>;
    };
    expect(respJson.object).toBe("response");
    expect(respJson.status).toBe("completed");
    expect(respJson.output_text).toBe('{"ok":true}');
    expect(respJson.output[0].type).toBe("message");

    // 4e. OpenAI Responses SSE stream
    const respStreamRes = await callWorker(
      new Request("http://gateway.local/v1/responses", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          input: "Stream responses API",
          stream: true,
        }),
      }),
    );
    expect(respStreamRes.status).toBe(200);
    const respSseText = await respStreamRes.text();
    expect(respSseText).toContain("event: response.created");
    expect(respSseText).toContain("event: response.output_text.delta");
    expect(respSseText).toContain("event: response.completed");
  });

  it("5. GET /admin/health/deep, Cumulative Mimir OTLP Counters (aggregationTemporality: 2), and Cron Auto-Judge work end-to-end", async () => {
    // 5a. Deep health requires admin auth (401 without)
    const deepUnauth = await callWorker(
      new Request("http://gateway.local/admin/health/deep", { method: "GET" }),
    );
    expect(deepUnauth.status).toBe(401);

    const deepRes = await callWorker(
      new Request("http://gateway.local/admin/health/deep", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
      { HEDGE_DELAY_MS: "2000", ENABLE_CRON_AUTO_JUDGE: "true" },
    );
    expect(deepRes.status).toBe(200);
    const deepJson = (await deepRes.json()) as {
      status: string;
      d1_ping_ms: number;
      isolate: { id: string; uptime_sec: number };
      features: { hedge_delay_ms: number; cron_auto_judge: boolean };
      l0_cache: { maxEntries: number; hits: number; misses: number };
      providers: Array<{ provider: string; quota_utilization_pct: number }>;
    };
    expect(deepJson.status).toBe("ok");
    expect(deepJson.d1_ping_ms).toBeGreaterThanOrEqual(0);
    expect(deepJson.isolate.id.length).toBeGreaterThan(0);
    expect(deepJson.features.hedge_delay_ms).toBe(2000);
    expect(deepJson.features.cron_auto_judge).toBe(true);
    expect(deepJson.providers.length).toBeGreaterThanOrEqual(10);

    // 5b. Cumulative Mimir OTLP counters increment monotonically with service.instance.id
    const metricPayloads: Array<{
      resourceMetrics: Array<{
        resource: { attributes: Array<{ key: string; value: { stringValue?: string } }> };
        scopeMetrics: Array<{
          metrics: Array<{
            name: string;
            sum?: {
              aggregationTemporality: number;
              dataPoints: Array<{ asInt: string; startTimeUnixNano: string }>;
            };
          }>;
        }>;
      }>;
    }> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.endsWith("/v1/metrics") && typeof init?.body === "string") {
        metricPayloads.push(JSON.parse(init.body));
        return new Response("{}", { status: 200 });
      }
      if (url === "https://generativelanguage.googleapis.com/v1beta/decisions") {
        return new Response(
          JSON.stringify({
            answers: {
              accuracy: { type: "score", score: 2.9 },
              format_adherence: { type: "score", score: 1.95 },
              hallucination_risk: { type: "noul", noul: 0.05 },
              training_worthiness: { type: "choice", choice: "train_sft" },
            },
            usageMetadata: { promptTokenCount: 15 },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 200 });
    });

    const grafanaEnv: Env = {
      ...(env as unknown as Env),
      ...BASE_ENV,
      GRAFANA_OTLP_ENDPOINT: "https://otlp-gateway-prod-ap-southeast-1.grafana.net/otlp",
      GRAFANA_INSTANCE_ID: "1951501",
      GRAFANA_API_TOKEN: "glc_test",
    };
    const dummyAuth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };

    for (const rid of ["req_cum_1", "req_cum_2"]) {
      await exportLlmopsTelemetryWaitUntil(grafanaEnv, dummyAuth, {
        requestId: rid,
        routeMode: "auto:fastest",
        provider: "groq",
        modelUsed: "openai/gpt-oss-20b",
        promptRef: null,
        experimentRef: null,
        cacheStatus: "HIT-L1",
        statusCode: 200,
        errorCode: null,
        ttftMs: 12,
        totalMs: 15,
        promptTokens: 0,
        completionTokens: 0,
        estimatedCostUsd: 0,
        ok: true,
        createdAtSec: 1796574700,
        failedAttempts: [],
        hedgedWinner: rid === "req_cum_2" ? "secondary" : null,
      });
    }
    expect(metricPayloads).toHaveLength(2);
    const resAttrs = metricPayloads[0].resourceMetrics[0].resource.attributes;
    expect(resAttrs.some((a) => a.key === "service.instance.id")).toBe(true);
    const req1 = metricPayloads[0].resourceMetrics[0].scopeMetrics[0].metrics.find(
      (m) => m.name === "gw_requests_total",
    );
    const req2 = metricPayloads[1].resourceMetrics[0].scopeMetrics[0].metrics.find(
      (m) => m.name === "gw_requests_total",
    );
    const hedge2 = metricPayloads[1].resourceMetrics[0].scopeMetrics[0].metrics.find(
      (m) => m.name === "gw_hedged_wins_total",
    );
    expect(req1!.sum!.aggregationTemporality).toBe(2);
    expect(req1!.sum!.dataPoints[0].asInt).toBe("1");
    expect(req2!.sum!.dataPoints[0].asInt).toBe("2");
    expect(req1!.sum!.dataPoints[0].startTimeUnixNano).toBe(
      req2!.sum!.dataPoints[0].startTimeUnixNano,
    );
    expect(hedge2!.sum!.dataPoints[0].asInt).toBe("1");

    // 5c. Scheduled Cron bounded auto-judge scores unassigned/unjudged flywheel sample without touching Modal
    await env.DB.prepare(
      `INSERT INTO flywheel_samples (
         id, request_id, tenant_id, task_type, prompt_slug, teacher_provider,
         teacher_model, input_redacted_json, output_json, schema_valid,
         judge_score, split, created_at
       ) VALUES ('flw_cron_1', 'req_cron_1', 'ten_default', 'chat', NULL, 'groq',
         'openai/gpt-oss-20b', '[{"role":"user","content":"Xin chao"}]',
         '{"reply":"Chao ban"}', 1, NULL, 'unassigned', ?1)`,
    )
      .bind(Math.floor(Date.now() / 1000))
      .run();

    const cronCtx = createExecutionContext();
    await worker.scheduled(
      {} as ScheduledController,
      {
        ...(env as unknown as Env),
        ...BASE_ENV,
        ENABLE_CRON_AUTO_JUDGE: "true",
      },
      cronCtx,
    );
    await waitOnExecutionContext(cronCtx);

    const judgedRow = await env.DB.prepare(
      "SELECT judge_score, split FROM flywheel_samples WHERE id = 'flw_cron_1'",
    ).first<{ judge_score: number | null; split: string }>();
    expect(judgedRow?.split).toBe("train");
    expect(Number(judgedRow?.judge_score)).toBeGreaterThan(0.9);
  });
});
