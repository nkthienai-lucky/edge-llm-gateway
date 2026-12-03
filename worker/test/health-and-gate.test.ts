import { env, createExecutionContext, waitOnExecutionContext } from "cloudflare:test";
import { describe, expect, it } from "vitest";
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
    }
  });

  it("3. enforces 401 unauthorized before 404 on /v1/* and /admin/* when secrets are valid but auth is missing", async () => {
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

    const unknownV1Res = await callWorker(
      new Request("http://gateway.local/v1/nonexistent", { method: "GET" }),
    );
    expect(unknownV1Res.status).toBe(401);
    const unknownV1Body = (await unknownV1Res.json()) as {
      error: { code: string };
    };
    expect(unknownV1Body.error.code).toBe("unauthorized");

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
});
