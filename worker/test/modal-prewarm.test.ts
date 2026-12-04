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
  isModalPrewarmEnabled,
  prewarmModalHealthWaitUntil,
  resolveRoutingContext,
  selectCandidates,
} from "../src/router";
import type { Env } from "../src/types";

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
        allowed_routes: ["auto:fastest", "auto:distilled", "explicit"],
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
      {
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
      },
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
});
