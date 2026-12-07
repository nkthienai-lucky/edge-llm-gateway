import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearHealthCacheForTest } from "../src/circuit-breaker";
import worker from "../src/index";
import {
  clearModalWarmCacheForTest,
  defaultModelForProvider,
  isModalPrewarmEnabled,
  prewarmModalHealthWaitUntil,
  resolveRoutingContext,
  selectCandidates,
} from "../src/router";
import type { AuthContext, Env, ProviderHealthRow, ProviderId } from "../src/types";

const BASE_TEST_ENV: Partial<Env> = {
  GROQ_API_KEY: "gsk_test_prewarm",
  GEMINI_API_KEY: "gem_test_prewarm",
  MODAL_VLLM_BASE_URL: "https://my-app--vllm.modal.run",
  MODAL_VLLM_AUTH_TOKEN: "modal_secret_tok",
  MODAL_HEALTH_PREWARM: "true",
  DEFAULT_ROUTE_MODE: "auto:fastest",
  TTFT_TIMEOUT_MS: "500",
  IDLE_CHUNK_TIMEOUT_MS: "500",
};

function makeAuth(): AuthContext {
  return {
    tenantId: "ten_1",
    tenantPlan: "free",
    privacyMode: "standard",
    dailyBudgetUsd: 0,
    apiKeyId: "key_1",
    scopes: ["chat"],
    allowedRoutes: [],
    rpmLimit: 60,
    rpdLimit: 1000,
    tpmLimit: 100000,
    isInternal: false,
  };
}

async function createTestKey(): Promise<string> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: "modal-prewarm-test-key",
        scopes: ["chat"],
        allowed_routes: ["auto:fastest", "auto:smart", "auto:quota", "auto:distilled", "explicit"],
        rpm_limit: 100,
        rpd_limit: 1000,
        tpm_limit: 200000,
      }),
    }),
    { ...env, ...BASE_TEST_ENV },
    ctx,
  );
  await waitOnExecutionContext(ctx);
  expect(res.status).toBe(201);
  const body = (await res.json()) as { raw_key: string };
  return body.raw_key;
}

describe("Task 6: Edge MODAL_HEALTH_PREWARM non-blocking prewarm & cold-skip", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    clearModalWarmCacheForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM request_logs"),
      env.DB.prepare("DELETE FROM hourly_rollups"),
      env.DB.prepare("DELETE FROM provider_health"),
      env.DB.prepare("DELETE FROM rate_limit_windows"),
      env.DB.prepare("DELETE FROM api_keys"),
    ]);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("skips cold modal-vllm on request #1 while warming /health in waitUntil, then routes request #2 to warm modal-vllm", async () => {
    const apiKey = await createTestKey();
    const fetchCalls: Array<{ url: string; method: string; auth: string | null; redirect?: string }> = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const headers = new Headers(init?.headers);
        fetchCalls.push({
          url,
          method: init?.method ?? "GET",
          auth: headers.get("authorization"),
          redirect: init?.redirect,
        });

        if (url === "https://my-app--vllm.modal.run/health") {
          return new Response(
            JSON.stringify({ status: "ok", gpu: "L4", snapshot_warm: true }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url === "https://api.groq.com/openai/v1/chat/completions") {
          return new Response(
            JSON.stringify({
              id: "groq-fallback-1",
              object: "chat.completion",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Teacher fallback reply" },
                  finish_reason: "stop",
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (url === "https://my-app--vllm.modal.run/v1/chat/completions") {
          return new Response(
            JSON.stringify({
              id: "modal-warm-2",
              object: "chat.completion",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Modal warm reply" },
                  finish_reason: "stop",
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        throw new Error(`Unexpected fetch URL: ${url}`);
      }),
    );

    // Request #1: modal-vllm is cold -> immediately falls back to Teacher (groq),
    // never calls modal-vllm /v1/chat/completions, and fires async /health prewarm.
    const ctx1 = createExecutionContext();
    const res1 = await worker.fetch(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        },
        body: JSON.stringify({
          model: "auto:distilled",
          messages: [{ role: "user", content: "Request 1 cold modal" }],
        }),
      }),
      { ...env, ...BASE_TEST_ENV },
      ctx1,
    );
    await waitOnExecutionContext(ctx1);

    expect(res1.status).toBe(200);
    expect(res1.headers.get("x-gw-provider")).toBe("groq");

    const healthCall = fetchCalls.find(
      (c) => c.url === "https://my-app--vllm.modal.run/health",
    );
    expect(healthCall).toBeDefined();
    expect(healthCall?.method).toBe("GET");
    expect(healthCall?.auth).toBe("Bearer modal_secret_tok");
    expect(healthCall?.redirect).toBe("error");
    expect(
      fetchCalls.some(
        (c) => c.url === "https://my-app--vllm.modal.run/v1/chat/completions",
      ),
    ).toBe(false);

    // Request #2: modalWarmCache is now warm (30s TTL) -> routes directly to modal-vllm
    const ctx2 = createExecutionContext();
    const res2 = await worker.fetch(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        },
        body: JSON.stringify({
          model: "auto:distilled",
          messages: [{ role: "user", content: "Request 2 warm modal" }],
        }),
      }),
      { ...env, ...BASE_TEST_ENV },
      ctx2,
    );
    await waitOnExecutionContext(ctx2);

    expect(res2.status).toBe(200);
    expect(res2.headers.get("x-gw-provider")).toBe("modal-vllm");
    expect(
      fetchCalls.filter(
        (c) => c.url === "https://my-app--vllm.modal.run/health",
      ),
    ).toHaveLength(1);
  });

  it("ignores SSRF-invalid MODAL_VLLM_BASE_URL in prewarm and keeps modal-vllm skipped when /health fails", async () => {
    const fetchMock = vi.fn(async () => new Response("Service Unavailable", { status: 503 }));
    vi.stubGlobal("fetch", fetchMock);

    // 1. SSRF-invalid URL (private IP / non-HTTPS) must never invoke fetch
    const ssrfEnv = {
      ...env,
      ...BASE_TEST_ENV,
      MODAL_VLLM_BASE_URL: "http://127.0.0.1:8000",
    } as Env;
    expect(isModalPrewarmEnabled(ssrfEnv)).toBe(true);
    await expect(prewarmModalHealthWaitUntil(ssrfEnv)).resolves.toBe(false);
    expect(fetchMock).not.toHaveBeenCalled();

    // 2. HTTP 503 on /health keeps modal-vllm cold & skipped on subsequent auto:distilled request
    const apiKey = await createTestKey();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url === "https://my-app--vllm.modal.run/health") {
          return new Response("warming", { status: 503 });
        }
        if (url === "https://api.groq.com/openai/v1/chat/completions") {
          return new Response(
            JSON.stringify({
              id: "groq-2",
              object: "chat.completion",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Groq ok" },
                  finish_reason: "stop",
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        throw new Error(`Unexpected fetch URL: ${url}`);
      }),
    );

    const ctx1 = createExecutionContext();
    const res1 = await worker.fetch(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        },
        body: JSON.stringify({
          model: "auto:distilled",
          messages: [{ role: "user", content: "Health 503 test 1" }],
        }),
      }),
      { ...env, ...BASE_TEST_ENV },
      ctx1,
    );
    await waitOnExecutionContext(ctx1);
    expect(res1.status).toBe(200);
    expect(res1.headers.get("x-gw-provider")).toBe("groq");

    const ctx2 = createExecutionContext();
    const res2 = await worker.fetch(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        },
        body: JSON.stringify({
          model: "auto:distilled",
          messages: [{ role: "user", content: "Health 503 test 2" }],
        }),
      }),
      { ...env, ...BASE_TEST_ENV },
      ctx2,
    );
    await waitOnExecutionContext(ctx2);
    expect(res2.status).toBe(200);
    expect(res2.headers.get("x-gw-provider")).toBe("groq");
  });

  it("still honors explicit modal-vllm:<model> routing even when MODAL_HEALTH_PREWARM is true and cold", async () => {
    const apiKey = await createTestKey();
    const fetchUrls: string[] = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        fetchUrls.push(url);
        return new Response(
          JSON.stringify({
            id: "modal-explicit-1",
            object: "chat.completion",
            choices: [
              {
                index: 0,
                message: { role: "assistant", content: "Explicit modal reply" },
                finish_reason: "stop",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }),
    );

    const ctx = createExecutionContext();
    const res = await worker.fetch(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          "X-GW-No-Fallback": "true",
        },
        body: JSON.stringify({
          model: "modal-vllm:default",
          messages: [{ role: "user", content: "Explicit route test" }],
        }),
      }),
      { ...env, ...BASE_TEST_ENV },
      ctx,
    );
    await waitOnExecutionContext(ctx);

    expect(res.status).toBe(200);
    expect(res.headers.get("x-gw-provider")).toBe("modal-vllm");
    expect(fetchUrls).toEqual(["https://my-app--vllm.modal.run/v1/chat/completions"]);
  });

  it("keeps modal-vllm in auto:distilled when it is the sole configured candidate, even while cold", () => {
    const modalOnlyEnv: Env = {
      ...env,
      GROQ_API_KEY: "",
      GEMINI_API_KEY: "",
      MISTRAL_API_KEY: "",
      SAMBANOVA_API_KEY: "",
      NVIDIA_NIM_API_KEY: "",
      OPENROUTER_API_KEY: "",
      CEREBRAS_API_KEY: "",
      CF_WORKERS_AI_CHAT_MODEL: "",
      CF_BYO_LORA_ID: "",
      MODAL_VLLM_BASE_URL: "https://my-app--vllm.modal.run",
      MODAL_HEALTH_PREWARM: "true",
    };
    const req = new Request("http://gateway.local/v1/chat/completions", {
      method: "POST",
    });
    const ctx = resolveRoutingContext(
      req,
      { model: "auto:distilled", messages: [{ role: "user", content: "hi" }] },
      makeAuth(),
      modalOnlyEnv,
    );
    const candidates = selectCandidates(
      ctx,
      new Map(),
      modalOnlyEnv,
      1796300000,
    );
    expect(candidates.map((c) => c.provider)).toEqual(["modal-vllm"]);
  });

  it("does not trigger prewarm for auto:fastest, auto:smart, MODAL_HEALTH_PREWARM=false, or OPEN modal-vllm breaker", async () => {
    const apiKey = await createTestKey();
    const fetchUrls: string[] = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        fetchUrls.push(url);
        return new Response(
          JSON.stringify({
            id: "groq-1",
            object: "chat.completion",
            choices: [
              {
                index: 0,
                message: { role: "assistant", content: "Groq ok" },
                finish_reason: "stop",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }),
    );

    // 1. auto:fastest, auto:smart, and auto:quota do NOT wake Modal
    for (const mode of ["auto:fastest", "auto:smart", "auto:quota"] as const) {
      const ctx = createExecutionContext();
      const res = await worker.fetch(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${apiKey}`,
            "Content-Type": "application/json",
            "Cache-Control": "no-store",
          },
          body: JSON.stringify({
            model: mode,
            messages: [{ role: "user", content: `Test ${mode}` }],
          }),
        }),
        { ...env, ...BASE_TEST_ENV },
        ctx,
      );
      await waitOnExecutionContext(ctx);
      expect(res.status).toBe(200);
    }
    expect(fetchUrls.some((u) => u.endsWith("/health"))).toBe(false);

    // 2. MODAL_HEALTH_PREWARM="false" disables prewarm and returns false
    const disabledEnv = { ...env, ...BASE_TEST_ENV, MODAL_HEALTH_PREWARM: "false" } as Env;
    expect(isModalPrewarmEnabled(disabledEnv)).toBe(false);
    await expect(prewarmModalHealthWaitUntil(disabledEnv)).resolves.toBe(false);

    // 3. OPEN modal-vllm breaker skips prewarm even on auto:distilled
    const futureCooldown = Math.floor(Date.now() / 1000) + 120;
    await env.DB.prepare(
      `INSERT INTO provider_health (
        provider, circuit_state, ewma_ttft_ms, consecutive_failures,
        cooldown_until, daily_requests, daily_tokens, quota_day, last_error_code, updated_at
      ) VALUES ('modal-vllm', 'OPEN', 500, 3, ?1, 0, 0, '2026-12-04', '503', ?2)`,
    )
      .bind(futureCooldown, Math.floor(Date.now() / 1000))
      .run();
    clearHealthCacheForTest();

    const ctxOpen = createExecutionContext();
    const resOpen = await worker.fetch(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          "Cache-Control": "no-store",
        },
        body: JSON.stringify({
          model: "auto:distilled",
          messages: [{ role: "user", content: "Open breaker test" }],
        }),
      }),
      { ...env, ...BASE_TEST_ENV },
      ctxOpen,
    );
    await waitOnExecutionContext(ctxOpen);
    expect(resOpen.status).toBe(200);
    expect(fetchUrls.some((u) => u.endsWith("/health"))).toBe(false);
  });

  it("normalizes /v1 and /v1/chat/completions suffixes for /health prewarm, deduplicates concurrent probes, and skips cold modal in auto:quota", async () => {
    const healthUrls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        healthUrls.push(String(input));
        return new Response(JSON.stringify({ status: "ok" }), { status: 200 });
      }),
    );

    const v1Env = {
      ...env,
      ...BASE_TEST_ENV,
      MODAL_VLLM_BASE_URL: "https://my-app--vllm.modal.run/v1/",
    } as Env;

    // Concurrent prewarms for same base URL deduplicate into 1 fetch
    const [r1, r2] = await Promise.all([
      prewarmModalHealthWaitUntil(v1Env),
      prewarmModalHealthWaitUntil(v1Env),
    ]);
    expect(r1).toBe(true);
    expect(r2).toBe(true);
    expect(healthUrls).toEqual(["https://my-app--vllm.modal.run/health"]);

    // Subsequent cold check with /v1/chat/completions suffix after cache clear hits /health
    clearModalWarmCacheForTest();
    const fullPathEnv = {
      ...env,
      ...BASE_TEST_ENV,
      MODAL_VLLM_BASE_URL: "https://my-app--vllm.modal.run/v1/chat/completions",
    } as Env;
    await expect(prewarmModalHealthWaitUntil(fullPathEnv)).resolves.toBe(true);
    expect(healthUrls).toEqual([
      "https://my-app--vllm.modal.run/health",
      "https://my-app--vllm.modal.run/health",
    ]);

    // auto:quota skips cold modal-vllm when other candidates exist, and includes it when warm
    clearModalWarmCacheForTest();
    const quotaEnv: Env = {
      ...env,
      ...BASE_TEST_ENV,
      GEMINI_API_KEY: "",
      MISTRAL_API_KEY: "",
      SAMBANOVA_API_KEY: "",
      NVIDIA_NIM_API_KEY: "",
      OPENROUTER_API_KEY: "",
      CF_WORKERS_AI_CHAT_MODEL: "",
      GROQ_API_KEY: "gsk_quota",
    };
    const nowSec = 1796300000;
    const quotaDay = new Date(nowSec * 1000).toISOString().slice(0, 10);
    const healthMap = new Map<ProviderId, ProviderHealthRow>([
      [
        "groq",
        {
          provider: "groq",
          circuit_state: "CLOSED",
          ewma_ttft_ms: 400,
          consecutive_failures: 0,
          cooldown_until: 0,
          daily_requests: 100, // 100/900 > 0
          daily_tokens: 0,
          quota_day: quotaDay,
          last_error_code: null,
          updated_at: nowSec,
        },
      ],
      [
        "modal-vllm",
        {
          provider: "modal-vllm",
          circuit_state: "CLOSED",
          ewma_ttft_ms: 400,
          consecutive_failures: 0,
          cooldown_until: 0,
          daily_requests: 0, // 0/200 = 0 (would sort first if not cold-skipped!)
          daily_tokens: 0,
          quota_day: quotaDay,
          last_error_code: null,
          updated_at: nowSec,
        },
      ],
    ]);

    const quotaCtx = resolveRoutingContext(
      new Request("http://gateway.local/v1/chat/completions", { method: "POST" }),
      { model: "auto:quota", messages: [{ role: "user", content: "hi" }] },
      makeAuth(),
      quotaEnv,
    );
    const coldQuota = selectCandidates(quotaCtx, healthMap, quotaEnv, nowSec);
    expect(coldQuota.map((c) => c.provider)).toEqual(["groq"]);

    await expect(prewarmModalHealthWaitUntil(quotaEnv)).resolves.toBe(true);
    const warmQuota = selectCandidates(quotaCtx, healthMap, quotaEnv, nowSec);
    expect(warmQuota.map((c) => c.provider)).toEqual(["modal-vllm", "groq"]);
  });

  it("propagates MODAL_VLLM_LORA_NAME (or 'default' when unset) through warm auto:distilled and auto:quota selection", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ status: "ok" }), { status: 200 })),
    );

    const nowSec = 1796300000;
    const quotaDay = new Date(nowSec * 1000).toISOString().slice(0, 10);
    const healthMap = new Map<ProviderId, ProviderHealthRow>([
      [
        "groq",
        {
          provider: "groq",
          circuit_state: "CLOSED",
          ewma_ttft_ms: 400,
          consecutive_failures: 0,
          cooldown_until: 0,
          daily_requests: 100,
          daily_tokens: 0,
          quota_day: quotaDay,
          last_error_code: null,
          updated_at: nowSec,
        },
      ],
      [
        "modal-vllm",
        {
          provider: "modal-vllm",
          circuit_state: "CLOSED",
          ewma_ttft_ms: 400,
          consecutive_failures: 0,
          cooldown_until: 0,
          daily_requests: 0,
          daily_tokens: 0,
          quota_day: quotaDay,
          last_error_code: null,
          updated_at: nowSec,
        },
      ],
    ]);

    const unsetEnv: Env = {
      ...env,
      ...BASE_TEST_ENV,
      GEMINI_API_KEY: "",
      MISTRAL_API_KEY: "",
      SAMBANOVA_API_KEY: "",
      NVIDIA_NIM_API_KEY: "",
      OPENROUTER_API_KEY: "",
      CF_WORKERS_AI_CHAT_MODEL: "",
      CF_BYO_LORA_ID: "",
      GROQ_API_KEY: "gsk_prewarm_lora",
      MODAL_VLLM_LORA_NAME: undefined,
    };
    const loraEnv: Env = {
      ...unsetEnv,
      MODAL_VLLM_LORA_NAME: "qwen35-4b-bf16-dpo",
    };

    await expect(prewarmModalHealthWaitUntil(unsetEnv)).resolves.toBe(true);

    for (const mode of ["auto:distilled", "auto:quota"] as const) {
      expect(defaultModelForProvider("modal-vllm", mode, unsetEnv)).toBe("default");
      expect(defaultModelForProvider("modal-vllm", mode, loraEnv)).toBe(
        "qwen35-4b-bf16-dpo",
      );

      const req = new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
      });
      const unsetCandidates = selectCandidates(
        resolveRoutingContext(
          req,
          { model: mode, messages: [{ role: "user", content: "hi" }] },
          makeAuth(),
          unsetEnv,
        ),
        healthMap,
        unsetEnv,
        nowSec,
      );
      expect(unsetCandidates[0]).toMatchObject({
        provider: "modal-vllm",
        model: "default",
      });

      const loraCandidates = selectCandidates(
        resolveRoutingContext(
          req,
          { model: mode, messages: [{ role: "user", content: "hi" }] },
          makeAuth(),
          loraEnv,
        ),
        healthMap,
        loraEnv,
        nowSec,
      );
      expect(loraCandidates[0]).toMatchObject({
        provider: "modal-vllm",
        model: "qwen35-4b-bf16-dpo",
      });
    }
  });
});
