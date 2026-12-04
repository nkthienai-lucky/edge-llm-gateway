import { env, createExecutionContext, waitOnExecutionContext } from "cloudflare:test";
import { describe, expect, it, vi } from "vitest";
import worker from "../src/index";
import { GatewayError, errorResponse, parseJsonBody } from "../src/errors";

const EXPECTED_TABLES = [
  "tenants",
  "api_keys",
  "rate_limit_windows",
  "exact_cache",
  "provider_health",
  "prompts",
  "experiments",
  "request_logs",
  "hourly_rollups",
  "flywheel_samples",
  "model_versions",
];

async function callWorker(
  req: Request,
  overrideEnv: Partial<typeof env> = {},
): Promise<Response> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(req, { ...env, ...overrideEnv }, ctx);
  await waitOnExecutionContext(ctx);
  return res;
}

describe("Task 1: /health, fail-closed gate, unified error envelope, and D1 migrations", () => {
  it("1. GET /health returns 200 with status ok and region asia-southeast1 even when ADMIN_TOKEN is blank", async () => {
    const res = await callWorker(new Request("http://gateway.local/health"), {
      ADMIN_TOKEN: "   ",
      KEY_PEPPER: "",
    });
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toContain("application/json");
    const body = await res.json();
    expect(body).toEqual({
      status: "ok",
      region: "asia-southeast1",
    });
  });

  it("2. /v1/* and /admin/* fail closed with 503 service_misconfigured when ADMIN_TOKEN or KEY_PEPPER is empty or whitespace", async () => {
    const misconfiguredCases: Array<Partial<typeof env>> = [
      { ADMIN_TOKEN: "" },
      { ADMIN_TOKEN: "   " },
      { KEY_PEPPER: "" },
      { KEY_PEPPER: " \t\n " },
    ];

    for (const override of misconfiguredCases) {
      const chatRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          body: "{}",
        }),
        override,
      );
      expect(chatRes.status).toBe(503);
      expect(chatRes.headers.get("x-gw-request-id")).toBeTruthy();
      const chatBody = (await chatRes.json()) as {
        error: { code: string; type: string; request_id: string; message: string };
      };
      expect(chatBody.error.code).toBe("service_misconfigured");
      expect(chatBody.error.type).toBe("gateway_error");
      expect(chatBody.error.request_id).toBe(chatRes.headers.get("x-gw-request-id"));

      const adminRes = await callWorker(
        new Request("http://gateway.local/admin/overview", { method: "GET" }),
        override,
      );
      expect(adminRes.status).toBe(503);
      const adminBody = (await adminRes.json()) as {
        error: { code: string; type: string; request_id: string };
      };
      expect(adminBody.error.code).toBe("service_misconfigured");
      expect(adminBody.error.type).toBe("gateway_error");

      const exactAdminRes = await callWorker(
        new Request("http://gateway.local/admin", { method: "GET" }),
        override,
      );
      expect(exactAdminRes.status).toBe(503);

      const exactV1Res = await callWorker(
        new Request("http://gateway.local/v1", { method: "GET" }),
        override,
      );
      expect(exactV1Res.status).toBe(503);
    }
  });

  it("3. enforces 401 unauthorized before 404 on /v1, /v1/*, /admin, and /admin/* when secrets are valid but auth is missing", async () => {
    const chatRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        body: "{}",
      }),
    );
    expect(chatRes.status).toBe(401);
    const chatBody = (await chatRes.json()) as {
      error: { code: string; type: string; request_id: string };
    };
    expect(chatBody.error.code).toBe("unauthorized");
    expect(chatBody.error.type).toBe("gateway_error");

    const exactV1Res = await callWorker(
      new Request("http://gateway.local/v1", { method: "GET" }),
    );
    expect(exactV1Res.status).toBe(401);

    const unknownV1Res = await callWorker(
      new Request("http://gateway.local/v1/nonexistent", { method: "GET" }),
    );
    expect(unknownV1Res.status).toBe(401);
    const unknownV1Body = (await unknownV1Res.json()) as {
      error: { code: string };
    };
    expect(unknownV1Body.error.code).toBe("unauthorized");

    const exactAdminRes = await callWorker(
      new Request("http://gateway.local/admin", { method: "GET" }),
    );
    expect(exactAdminRes.status).toBe(401);

    const unknownAdminRes = await callWorker(
      new Request("http://gateway.local/admin/nonexistent", { method: "GET" }),
    );
    expect(unknownAdminRes.status).toBe(401);
    const unknownAdminBody = (await unknownAdminRes.json()) as {
      error: { code: string };
    };
    expect(unknownAdminBody.error.code).toBe("unauthorized");
  });

  it("4. parseJsonBody enforces MAX_REQUEST_BYTES (413 payload_too_large) and rejects invalid JSON (400 invalid_request)", async () => {
    // Oversized via streamed UTF-8 multi-byte payload without Content-Length header
    const multiByteBody = JSON.stringify({ text: "ệ".repeat(25000) }); // > 65536 bytes
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(multiByteBody));
        controller.close();
      },
    });
    const oversizedReq = new Request("http://gateway.local/v1/chat/completions", {
      method: "POST",
      body: stream,
    });
    await expect(parseJsonBody(oversizedReq, 65536)).rejects.toMatchObject({
      status: 413,
      code: "payload_too_large",
    });

    // Oversized via Content-Length header
    const headerOversizedReq = new Request("http://gateway.local/v1/chat/completions", {
      method: "POST",
      headers: { "content-length": "65537" },
      body: "{}",
    });
    await expect(parseJsonBody(headerOversizedReq, 65536)).rejects.toBeInstanceOf(
      GatewayError,
    );
    await expect(
      parseJsonBody(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: { "content-length": "65537" },
          body: "{}",
        }),
        65536,
      ),
    ).rejects.toMatchObject({ status: 413, code: "payload_too_large" });

    // Malformed JSON
    const badJsonReq = new Request("http://gateway.local/v1/chat/completions", {
      method: "POST",
      body: "{not-valid-json",
    });
    await expect(parseJsonBody(badJsonReq, 65536)).rejects.toMatchObject({
      status: 400,
      code: "invalid_request",
    });

    // Valid JSON within limit
    const okReq = new Request("http://gateway.local/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "auto:fastest", messages: [] }),
    });
    await expect(parseJsonBody<{ model: string }>(okReq, 65536)).resolves.toEqual({
      model: "auto:fastest",
      messages: [],
    });

    // Non-finite or non-positive maxBytes must fail closed
    for (const invalidMax of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      const req = new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { "content-length": "2" },
        body: "{}",
      });
      await expect(parseJsonBody(req, invalidMax)).rejects.toMatchObject({
        status: 500,
        code: "internal_error",
      });
    }

    // errorResponse redacts non-GatewayError messages and sets Retry-After when specified
    const leakedErrRes = errorResponse(
      new Error("upstream failed with Bearer sk-secret-123"),
      "req-err-1",
    );
    expect(leakedErrRes.status).toBe(500);
    expect(leakedErrRes.headers.get("x-gw-request-id")).toBe("req-err-1");
    const leakedBody = (await leakedErrRes.json()) as {
      error: { code: string; message: string; type: string; request_id: string };
    };
    expect(leakedBody.error.code).toBe("internal_error");
    expect(leakedBody.error.message).not.toContain("sk-secret-123");

    const retryRes = errorResponse(
      new GatewayError(429, "rate_limit_exceeded", "Slow down", 18),
      "req-err-2",
    );
    expect(retryRes.status).toBe(429);
    expect(retryRes.headers.get("retry-after")).toBe("18");
  });

  it("5. all 4 D1 migrations are applied with all 11 tables and ten_default seeded", async () => {
    const result = await env.DB.prepare(
      "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '_cf_%' AND name != 'd1_migrations' ORDER BY name",
    ).all<{ name: string }>();

    const tableNames = result.results.map((r) => r.name);
    for (const table of EXPECTED_TABLES) {
      expect(tableNames).toContain(table);
    }
    expect(tableNames.length).toBe(11);

    const tenant = await env.DB.prepare(
      "SELECT id, name, plan, privacy_mode, daily_budget_usd, is_active FROM tenants WHERE id = 'ten_default'",
    ).first<{
      id: string;
      name: string;
      plan: string;
      privacy_mode: string;
      daily_budget_usd: number;
      is_active: number;
    }>();
    expect(tenant).toEqual({
      id: "ten_default",
      name: "Default Tenant",
      plan: "free",
      privacy_mode: "standard",
      daily_budget_usd: 0,
      is_active: 1,
    });
  });

  it("6. scheduled cron prunes expired rate limits, exact_cache, >7d request_logs, and resets stale provider daily quotas", async () => {
    const fixedNowMs = Date.parse("2026-12-03T12:00:10.000Z");
    const nowSpy = vi.spyOn(Date, "now").mockReturnValue(fixedNowMs);
    try {
      const nowSec = Math.floor(fixedNowMs / 1000);
      const todayUtc = new Date(nowSec * 1000).toISOString().slice(0, 10);
      const yesterdayUtc = new Date((nowSec - 86400) * 1000)
        .toISOString()
        .slice(0, 10);

      await env.DB.batch([
        env.DB.prepare(
          "INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at) VALUES (?1, 'rpm', 5, ?2)",
        ).bind("rpm:expired", nowSec - 60),
        env.DB.prepare(
          "INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at) VALUES (?1, 'rpm', 2, ?2)",
        ).bind("rpm:active", nowSec + 3600),
        env.DB.prepare(
          "INSERT INTO exact_cache (cache_key, tenant_id, vector_id, model_used, provider, response_json, prompt_tokens, completion_tokens, hit_count, created_at, expires_at) VALUES (?1, 'ten_default', 'sc_ten_default_abc123', 'm', 'groq', '{}', 1, 1, 0, ?2, ?3)",
        ).bind("cache:expired", nowSec - 120, nowSec - 10),
        env.DB.prepare(
          "INSERT INTO exact_cache (cache_key, tenant_id, vector_id, model_used, provider, response_json, prompt_tokens, completion_tokens, hit_count, created_at, expires_at) VALUES (?1, 'ten_default', 'sc_ten_default_keep', 'm', 'groq', '{}', 1, 1, 0, ?2, ?3)",
        ).bind("cache:active", nowSec - 10, nowSec + 3600),
        env.DB.prepare(
          "INSERT INTO request_logs (id, tenant_id, api_key_id, route_mode, provider, model_used, cache_status, status_code, ttft_ms, total_ms, prompt_tokens, completion_tokens, estimated_cost_usd, created_at) VALUES (?1, 'ten_default', 'key_1', 'auto:fastest', 'groq', 'm', 'MISS', 200, 10, 20, 1, 1, 0, ?2)",
        ).bind("log_old", nowSec - 8 * 86400),
        env.DB.prepare(
          "INSERT INTO request_logs (id, tenant_id, api_key_id, route_mode, provider, model_used, cache_status, status_code, ttft_ms, total_ms, prompt_tokens, completion_tokens, estimated_cost_usd, created_at) VALUES (?1, 'ten_default', 'key_1', 'auto:fastest', 'groq', 'm', 'MISS', 200, 10, 20, 1, 1, 0, ?2)",
        ).bind("log_recent", nowSec - 3600),
        env.DB.prepare(
          "INSERT INTO provider_health (provider, circuit_state, ewma_ttft_ms, consecutive_failures, cooldown_until, daily_requests, daily_tokens, quota_day, last_error_code, updated_at) VALUES (?1, 'CLOSED', 200, 0, 0, 42, 9000, ?2, NULL, ?3)",
        ).bind("groq", yesterdayUtc, nowSec - 86400),
        env.DB.prepare(
          "INSERT INTO provider_health (provider, circuit_state, ewma_ttft_ms, consecutive_failures, cooldown_until, daily_requests, daily_tokens, quota_day, last_error_code, updated_at) VALUES (?1, 'CLOSED', 150, 0, 0, 7, 300, ?2, NULL, ?3)",
        ).bind("workers-ai", todayUtc, nowSec - 60),
      ]);

      const deletedVectorIds: string[][] = [];
      const mockVec = {
        deleteByIds: async (ids: string[]) => {
          deletedVectorIds.push(ids);
          return { mutationId: "mut_1" };
        },
      } as unknown as VectorizeIndex;

      const ctx = createExecutionContext();
      await worker.scheduled(
        { cron: "0 */6 * * *", scheduledTime: nowSec * 1000, noRetry() {} },
        { ...env, VEC: mockVec },
        ctx,
      );
      await waitOnExecutionContext(ctx);

      expect(deletedVectorIds).toEqual([["sc_ten_default_abc123"]]);

      const rlRows = await env.DB.prepare(
        "SELECT scope_key FROM rate_limit_windows ORDER BY scope_key",
      ).all<{ scope_key: string }>();
      expect(rlRows.results.map((r) => r.scope_key)).toEqual(["rpm:active"]);

      const cacheRows = await env.DB.prepare(
        "SELECT cache_key FROM exact_cache ORDER BY cache_key",
      ).all<{ cache_key: string }>();
      expect(cacheRows.results.map((r) => r.cache_key)).toEqual(["cache:active"]);

      const logRows = await env.DB.prepare(
        "SELECT id FROM request_logs ORDER BY id",
      ).all<{ id: string }>();
      expect(logRows.results.map((r) => r.id)).toEqual(["log_recent"]);

      const groqHealth = await env.DB.prepare(
        "SELECT daily_requests, daily_tokens, quota_day FROM provider_health WHERE provider = 'groq'",
      ).first<{ daily_requests: number; daily_tokens: number; quota_day: string }>();
      expect(groqHealth).toEqual({
        daily_requests: 0,
        daily_tokens: 0,
        quota_day: todayUtc,
      });

      const workersAiHealth = await env.DB.prepare(
        "SELECT daily_requests, daily_tokens, quota_day FROM provider_health WHERE provider = 'workers-ai'",
      ).first<{ daily_requests: number; daily_tokens: number; quota_day: string }>();
      expect(workersAiHealth).toEqual({
        daily_requests: 7,
        daily_tokens: 300,
        quota_day: todayUtc,
      });
    } finally {
      nowSpy.mockRestore();
    }
  });

  it("7. scheduled() still completes D1 cleanup when VEC.deleteByIds throws", async () => {
    const fixedNowMs = Date.parse("2026-12-03T12:00:10.000Z");
    const nowSpy = vi.spyOn(Date, "now").mockReturnValue(fixedNowMs);
    try {
      const nowSec = Math.floor(fixedNowMs / 1000);
      await env.DB.batch([
        env.DB.prepare("DELETE FROM rate_limit_windows"),
        env.DB.prepare("DELETE FROM exact_cache"),
        env.DB.prepare(
          "INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at) VALUES (?1, 'rpm', 3, ?2)",
        ).bind("rpm:vec_err_expired", nowSec - 60),
        env.DB.prepare(
          "INSERT INTO exact_cache (cache_key, tenant_id, vector_id, model_used, provider, response_json, prompt_tokens, completion_tokens, hit_count, created_at, expires_at) VALUES (?1, 'ten_default', 'sc_err_1', 'm', 'groq', '{}', 1, 1, 0, ?2, ?3)",
        ).bind("cache:vec_err_expired", nowSec - 120, nowSec - 10),
      ]);

      const failingVec = {
        deleteByIds: vi.fn().mockRejectedValue(new Error("Vectorize down")),
      } as unknown as VectorizeIndex;

      const ctx = createExecutionContext();
      await worker.scheduled(
        { cron: "0 */6 * * *", scheduledTime: nowSec * 1000, noRetry() {} },
        { ...env, VEC: failingVec },
        ctx,
      );
      await waitOnExecutionContext(ctx);

      expect(failingVec.deleteByIds).toHaveBeenCalledTimes(1);
      const rlCnt = await env.DB.prepare(
        "SELECT COUNT(*) AS cnt FROM rate_limit_windows WHERE scope_key = 'rpm:vec_err_expired'",
      ).first<{ cnt: number }>();
      const cacheCnt = await env.DB.prepare(
        "SELECT COUNT(*) AS cnt FROM exact_cache WHERE cache_key = 'cache:vec_err_expired'",
      ).first<{ cnt: number }>();
      expect(rlCnt?.cnt).toBe(0);
      expect(cacheCnt?.cnt).toBe(0);
    } finally {
      nowSpy.mockRestore();
    }
  });
});
