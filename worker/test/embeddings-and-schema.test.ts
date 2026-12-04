import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { describe, expect, it, vi } from "vitest";
import { GatewayError } from "../src/errors";
import worker from "../src/index";
import {
  computeSchemaHash,
  extractJsonSchemaFromResponseFormat,
  validateJsonAgainstSchema,
} from "../src/schema-check";
import type { Env } from "../src/types";

async function callWorker(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<Response> {
  const ctx = createExecutionContext();
  const mergedEnv: Env = {
    ...(env as unknown as Env),
    ...overrideEnv,
  };
  const res = await worker.fetch(req, mergedEnv, ctx);
  await waitOnExecutionContext(ctx);
  return res;
}

async function createVirtualKey(opts: {
  name: string;
  scopes?: string[];
  rpm_limit?: number;
  rpd_limit?: number;
}): Promise<{ id: string; raw_key: string }> {
  const res = await callWorker(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: opts.name,
        scopes: opts.scopes ?? ["chat", "embed", "mcp"],
        rpm_limit: opts.rpm_limit ?? 60,
        rpd_limit: opts.rpd_limit ?? 1000,
      }),
    }),
  );
  expect(res.status).toBe(201);
  return (await res.json()) as { id: string; raw_key: string };
}

describe("Task 1: Edge JSON Schema validator & POST /v1/embeddings", () => {
  it("1. validateJsonAgainstSchema validates Vietnamese order schema, nested items/enum, additionalProperties: false, and recursion depth cap", () => {
    const orderSchema: Record<string, unknown> = {
      type: "object",
      additionalProperties: false,
      required: ["customer_name", "quantity", "total_vnd"],
      properties: {
        customer_name: { type: "string" },
        quantity: { type: "integer" },
        total_vnd: { type: "number" },
        vip: { type: "boolean" },
        note: { type: ["string", "null"] },
        status: { type: "string", enum: ["pending", "paid", "cancelled"] },
        items: {
          type: "array",
          items: {
            type: "object",
            additionalProperties: false,
            required: ["sku", "qty"],
            properties: {
              sku: { type: "string" },
              qty: { type: "integer" },
            },
          },
        },
      },
    };

    expect(
      validateJsonAgainstSchema(
        {
          customer_name: "Anh Minh",
          quantity: 2,
          total_vnd: 350000,
          vip: true,
          note: null,
          status: "pending",
          items: [{ sku: "TRA-01", qty: 2 }],
        },
        orderSchema,
      ),
    ).toEqual({ valid: true });

    // Missing required key
    const missingRequired = validateJsonAgainstSchema(
      { customer_name: "Anh Minh", quantity: 2 },
      orderSchema,
    );
    expect(missingRequired.valid).toBe(false);
    expect(missingRequired.reason).toBeTruthy();

    // Wrong integer (float / string)
    expect(
      validateJsonAgainstSchema(
        { customer_name: "Anh Minh", quantity: 2.5, total_vnd: 350000 },
        orderSchema,
      ).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema(
        { customer_name: "Anh Minh", quantity: "2", total_vnd: 350000 },
        orderSchema,
      ).valid,
    ).toBe(false);

    // Wrong string / boolean / array / enum
    expect(
      validateJsonAgainstSchema(
        { customer_name: 123, quantity: 2, total_vnd: 350000 },
        orderSchema,
      ).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema(
        { customer_name: "Anh Minh", quantity: 2, total_vnd: 350000, vip: "yes" },
        orderSchema,
      ).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema(
        {
          customer_name: "Anh Minh",
          quantity: 2,
          total_vnd: 350000,
          items: "not-an-array",
        },
        orderSchema,
      ).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema(
        {
          customer_name: "Anh Minh",
          quantity: 2,
          total_vnd: 350000,
          status: "shipped",
        },
        orderSchema,
      ).valid,
    ).toBe(false);

    // Nested array item violation
    expect(
      validateJsonAgainstSchema(
        {
          customer_name: "Anh Minh",
          quantity: 2,
          total_vnd: 350000,
          items: [{ sku: "TRA-01", qty: 1.2 }],
        },
        orderSchema,
      ).valid,
    ).toBe(false);

    // additionalProperties: false enforcement (root and nested)
    expect(
      validateJsonAgainstSchema(
        {
          customer_name: "Anh Minh",
          quantity: 2,
          total_vnd: 350000,
          unexpected: "hack",
        },
        orderSchema,
      ).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema(
        {
          customer_name: "Anh Minh",
          quantity: 2,
          total_vnd: 350000,
          items: [{ sku: "TRA-01", qty: 2, extra: true }],
        },
        orderSchema,
      ).valid,
    ).toBe(false);

    // Bounded recursion depth (<= 16 passes, > 16 fails closed)
    let deepSchemaOk: Record<string, unknown> = { type: "string" };
    let deepValueOk: unknown = "leaf";
    for (let i = 0; i < 16; i += 1) {
      deepSchemaOk = { type: "object", properties: { next: deepSchemaOk } };
      deepValueOk = { next: deepValueOk };
    }
    expect(validateJsonAgainstSchema(deepValueOk, deepSchemaOk).valid).toBe(true);

    const deepSchemaTooDeep: Record<string, unknown> = {
      type: "object",
      properties: { next: deepSchemaOk },
    };
    const deepValueTooDeep: unknown = { next: deepValueOk };
    const tooDeepRes = validateJsonAgainstSchema(
      deepValueTooDeep,
      deepSchemaTooDeep,
    );
    expect(tooDeepRes.valid).toBe(false);
    expect(tooDeepRes.reason).toMatch(/depth/i);

    // extractJsonSchemaFromResponseFormat helper
    expect(
      extractJsonSchemaFromResponseFormat({
        type: "json_schema",
        json_schema: { name: "order", strict: true, schema: orderSchema },
      }),
    ).toEqual(orderSchema);
    expect(extractJsonSchemaFromResponseFormat({ type: "json_object" })).toBeNull();
    expect(extractJsonSchemaFromResponseFormat(null)).toBeNull();
  });

  it("2. computeSchemaHash returns 64-char lowercase SHA-256 hex, distinguishes null vs schema, and is key-order invariant", async () => {
    const nullHash = await computeSchemaHash(null);
    expect(nullHash).toMatch(/^[0-9a-f]{64}$/);

    const schemaA: Record<string, unknown> = {
      type: "object",
      required: ["customer_name", "total_vnd"],
      properties: {
        total_vnd: { type: "integer" },
        customer_name: { type: "string" },
      },
    };
    const schemaB: Record<string, unknown> = {
      properties: {
        customer_name: { type: "string" },
        total_vnd: { type: "integer" },
      },
      required: ["customer_name", "total_vnd"],
      type: "object",
    };
    const schemaDifferent: Record<string, unknown> = {
      type: "object",
      required: ["customer_name"],
      properties: {
        customer_name: { type: "string" },
      },
    };

    const hashA = await computeSchemaHash(schemaA);
    const hashB = await computeSchemaHash(schemaB);
    const hashDiff = await computeSchemaHash(schemaDifferent);

    expect(hashA).toMatch(/^[0-9a-f]{64}$/);
    expect(hashA).not.toBe(nullHash);
    expect(hashA).toBe(hashB);
    expect(hashA).not.toBe(hashDiff);

    let tooDeepNormSchema: Record<string, unknown> = { type: "string" };
    for (let i = 0; i < 33; i += 1) {
      tooDeepNormSchema = { next: tooDeepNormSchema };
    }
    await expect(computeSchemaHash(tooDeepNormSchema)).rejects.toMatchObject({
      name: "GatewayError",
      status: 400,
      code: "invalid_request",
      message: "JSON schema exceeds maximum normalization depth",
    });
  });

  it("3. POST /v1/embeddings enforces auth/scopes/method/input, invokes Workers AI with fallback, normalizes OpenAI output, and fails closed when AI is unbound", async () => {
    // Unauthenticated -> 401
    const unauth = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        body: JSON.stringify({ input: "hello" }),
      }),
    );
    expect(unauth.status).toBe(401);

    const chatOnlyKey = await createVirtualKey({
      name: "chat-only",
      scopes: ["chat"],
    });
    const embedKey = await createVirtualKey({
      name: "embed-key",
      scopes: ["embed"],
    });

    // Wrong HTTP method -> 405
    const wrongMethod = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "GET",
        headers: { Authorization: `Bearer ${embedKey.raw_key}` },
      }),
    );
    expect(wrongMethod.status).toBe(405);
    const wrongMethodBody = (await wrongMethod.json()) as {
      error: { code: string };
    };
    expect(wrongMethodBody.error.code).toBe("method_not_allowed");

    // Missing 'embed' scope -> 403 route_forbidden
    const forbidden = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${chatOnlyKey.raw_key}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ input: "hello" }),
      }),
    );
    expect(forbidden.status).toBe(403);
    const forbiddenBody = (await forbidden.json()) as {
      error: { code: string };
    };
    expect(forbiddenBody.error.code).toBe("route_forbidden");

    // Invalid inputs & non-string model -> 400 invalid_request
    const badPayloads: unknown[] = [
      {},
      { input: "" },
      { input: "   " },
      { input: [] },
      { input: ["valid", ""] },
      { input: [123] },
      { input: 42 },
      { input: Array.from({ length: 33 }, (_, i) => `item-${i}`) },
      { input: "valid", model: 123 },
    ];
    for (const payload of badPayloads) {
      const badRes = await callWorker(
        new Request("http://gateway.local/v1/embeddings", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${embedKey.raw_key}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify(payload),
        }),
        {
          AI: {
            run: vi.fn(),
          } as unknown as Ai,
        },
      );
      expect(badRes.status).toBe(400);
      const errBody = (await badRes.json()) as { error: { code: string } };
      expect(errBody.error.code).toBe("invalid_request");
    }

    // Unbound env.AI -> 502 provider_unconfigured
    const unboundRes = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${embedKey.raw_key}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ input: "hello world" }),
      }),
      { AI: undefined },
    );
    expect(unboundRes.status).toBe(502);
    const unboundBody = (await unboundRes.json()) as {
      error: { code: string };
    };
    expect(unboundBody.error.code).toBe("provider_unconfigured");

    // Happy path with default model @cf/qwen/qwen3-embedding-0.6b
    const aiRunPrimary = vi.fn().mockResolvedValue({
      data: [[0.11, 0.22, 0.33]],
    });
    const okRes = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${embedKey.raw_key}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ input: "Xin chào Việt Nam" }),
      }),
      { AI: { run: aiRunPrimary } as unknown as Ai },
    );
    expect(okRes.status).toBe(200);
    expect(okRes.headers.get("content-type")).toContain("application/json");
    const requestId = okRes.headers.get("x-gw-request-id");
    expect(requestId).toBeTruthy();

    expect(aiRunPrimary).toHaveBeenCalledTimes(1);
    expect(aiRunPrimary).toHaveBeenCalledWith("@cf/qwen/qwen3-embedding-0.6b", {
      text: ["Xin chào Việt Nam"],
    });

    const okJson = (await okRes.json()) as {
      object: string;
      data: Array<{ object: string; index: number; embedding: number[] }>;
      model: string;
      usage: { prompt_tokens: number; total_tokens: number };
    };
    expect(okJson.object).toBe("list");
    expect(okJson.model).toBe("@cf/qwen/qwen3-embedding-0.6b");
    expect(okJson.data).toEqual([
      { object: "embedding", index: 0, embedding: [0.11, 0.22, 0.33] },
    ]);
    expect(okJson.usage.prompt_tokens).toBeGreaterThan(0);
    expect(okJson.usage.total_tokens).toBe(okJson.usage.prompt_tokens);

    // Telemetry recorded in request_logs
    const logRow = await env.DB.prepare(
      `SELECT route_mode, provider, model_used, cache_status, status_code
       FROM request_logs
       WHERE id = ?1`,
    )
      .bind(requestId)
      .first<{
        route_mode: string;
        provider: string;
        model_used: string;
        cache_status: string;
        status_code: number;
      }>();
    expect(logRow).toEqual({
      route_mode: "explicit",
      provider: "workers-ai",
      model_used: "@cf/qwen/qwen3-embedding-0.6b",
      cache_status: "BYPASS",
      status_code: 200,
    });

    // Fallback to @cf/baai/bge-m3 when primary rejects + handles raw number[][]
    const aiRunFallback = vi
      .fn()
      .mockRejectedValueOnce(new Error("upstream primary failure"))
      .mockResolvedValueOnce([
        [0.5, 0.6],
        [0.7, 0.8],
      ]);
    const fallbackRes = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${embedKey.raw_key}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:smart",
          input: ["first", "second"],
        }),
      }),
      { AI: { run: aiRunFallback } as unknown as Ai },
    );
    expect(fallbackRes.status).toBe(200);
    expect(aiRunFallback).toHaveBeenNthCalledWith(
      1,
      "@cf/qwen/qwen3-embedding-0.6b",
      { text: ["first", "second"] },
    );
    expect(aiRunFallback).toHaveBeenNthCalledWith(2, "@cf/baai/bge-m3", {
      text: ["first", "second"],
    });
    const fallbackJson = (await fallbackRes.json()) as {
      model: string;
      data: Array<{ object: string; index: number; embedding: number[] }>;
    };
    expect(fallbackJson.model).toBe("@cf/baai/bge-m3");
    expect(fallbackJson.data).toEqual([
      { object: "embedding", index: 0, embedding: [0.5, 0.6] },
      { object: "embedding", index: 1, embedding: [0.7, 0.8] },
    ]);

    // Explicit caller model does NOT fall back and never leaks upstream secret/stack
    const aiRunExplicitFail = vi
      .fn()
      .mockRejectedValue(new Error("SECRET_TOKEN_XYZ leaked from upstream"));
    const explicitFailRes = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${embedKey.raw_key}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "@cf/baai/bge-small-en-v1.5",
          input: "no fallback",
        }),
      }),
      { AI: { run: aiRunExplicitFail } as unknown as Ai },
    );
    expect(explicitFailRes.status).toBe(502);
    expect(aiRunExplicitFail).toHaveBeenCalledTimes(1);
    const explicitFailText = await explicitFailRes.text();
    expect(explicitFailText).not.toContain("SECRET_TOKEN_XYZ");
  });

  it("4. enforces atomic RPM rate limiting on POST /v1/embeddings", async () => {
    const nowSpy = vi
      .spyOn(Date, "now")
      .mockReturnValue(Date.parse("2026-12-03T12:00:10.000Z"));
    try {
      const limitedKey = await createVirtualKey({
        name: "embed-rpm-limited",
        scopes: ["embed"],
        rpm_limit: 2,
        rpd_limit: 100,
      });

      const aiRun = vi.fn().mockResolvedValue({ data: [[0.1, 0.2]] });
      const makeReq = () =>
        new Request("http://gateway.local/v1/embeddings", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${limitedKey.raw_key}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ input: "rate limit check" }),
        });

      const r1 = await callWorker(makeReq(), {
        AI: { run: aiRun } as unknown as Ai,
      });
      expect(r1.status).toBe(200);

      const r2 = await callWorker(makeReq(), {
        AI: { run: aiRun } as unknown as Ai,
      });
      expect(r2.status).toBe(200);

      const r3 = await callWorker(makeReq(), {
        AI: { run: aiRun } as unknown as Ai,
      });
      expect(r3.status).toBe(429);
      expect(r3.headers.get("retry-after")).toBeTruthy();
      const errBody = (await r3.json()) as { error: { code: string } };
      expect(errBody.error.code).toBe("rate_limit_exceeded");
      expect(aiRun).toHaveBeenCalledTimes(2);
    } finally {
      nowSpy.mockRestore();
    }
  });

  it("5. rejects unauthenticated GET /v1/embeddings with 401 and does not burn TPM or inflate hourly_rollups.sum_tokens on 502 all_providers_failed", async () => {
    const unauthGet = await callWorker(
      new Request("http://gateway.local/v1/embeddings", { method: "GET" }),
    );
    expect(unauthGet.status).toBe(401);

    const failKey = await createVirtualKey({
      name: "embed-fail-no-tpm",
      scopes: ["embed"],
      rpm_limit: 20,
      rpd_limit: 500,
    });

    const beforeRollup = await env.DB.prepare(
      `SELECT COALESCE(SUM(sum_tokens), 0) AS total_tokens,
              COALESCE(SUM(error_count), 0) AS total_errors
       FROM hourly_rollups`,
    ).first<{ total_tokens: number; total_errors: number }>();

    const aiFailBoth = vi.fn().mockRejectedValue(new Error("AI outage"));
    const failRes = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${failKey.raw_key}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          input: "This embedding request will fail with 502 and must not burn TPM tokens",
        }),
      }),
      { AI: { run: aiFailBoth } as unknown as Ai },
    );
    expect(failRes.status).toBe(502);
    const failJson = (await failRes.json()) as { error: { code: string } };
    expect(failJson.error.code).toBe("all_providers_failed");

    const tpmRows = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt
       FROM rate_limit_windows
       WHERE scope_key LIKE ?1 AND window_type = 'tpm'`,
    )
      .bind(`tpm:${failKey.id}:%`)
      .first<{ cnt: number }>();
    expect(tpmRows?.cnt).toBe(0);

    const afterRollup = await env.DB.prepare(
      `SELECT COALESCE(SUM(sum_tokens), 0) AS total_tokens,
              COALESCE(SUM(error_count), 0) AS total_errors
       FROM hourly_rollups`,
    ).first<{ total_tokens: number; total_errors: number }>();
    expect(afterRollup?.total_tokens).toBe(beforeRollup?.total_tokens ?? 0);
    expect(afterRollup?.total_errors).toBe((beforeRollup?.total_errors ?? 0) + 1);
  });

  it("6. validates malformed schemas cleanly and supports object/array enum deep equality", () => {
    expect(
      validateJsonAgainstSchema("a", { type: 123 as unknown as string }).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema({}, { required: "not-array" }).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema({}, { required: [123] }).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema({}, { properties: "bad" }).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema({ a: 1 }, { properties: { a: "bad" } }).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema([1], { items: "bad" }).valid,
    ).toBe(false);
    expect(
      validateJsonAgainstSchema("x", { enum: "bad" }).valid,
    ).toBe(false);

    const enumSchema: Record<string, unknown> = {
      enum: [
        { role: "user", tags: [1, 2], zero: -0 },
        ["a", "b"],
      ],
    };
    expect(
      validateJsonAgainstSchema(
        { zero: 0, tags: [1, 2], role: "user" },
        enumSchema,
      ).valid,
    ).toBe(true);
    expect(validateJsonAgainstSchema(["a", "b"], enumSchema).valid).toBe(true);
    expect(
      validateJsonAgainstSchema({ role: "user", tags: [1, 3], zero: 0 }, enumSchema)
        .valid,
    ).toBe(false);
  });
});
