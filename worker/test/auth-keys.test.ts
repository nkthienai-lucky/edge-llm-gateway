import { env, createExecutionContext, waitOnExecutionContext } from "cloudflare:test";
import { describe, expect, it } from "vitest";
import worker from "../src/index";
import {
  constantTimeEqual,
  hmacKeyHash,
  verifyAdminAuth,
  verifyVirtualKey,
} from "../src/auth";
import type { Env } from "../src/types";

async function callWorker(
  req: Request,
  overrideEnv: Partial<typeof env> = {},
): Promise<Response> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(req, { ...env, ...overrideEnv }, ctx);
  await waitOnExecutionContext(ctx);
  return res;
}

describe("Task 2: HMAC-SHA256 virtual key auth & /admin/keys control plane", () => {
  it("1. enforces admin auth (401 without/invalid token, 503 on whitespace ADMIN_TOKEN, 401 before 404)", async () => {
    const missingAuth = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: "cli-test" }),
      }),
    );
    expect(missingAuth.status).toBe(401);
    const missingBody = (await missingAuth.json()) as {
      error: { code: string; type: string; request_id: string };
    };
    expect(missingBody.error.code).toBe("unauthorized");

    const wrongAuth = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: "Bearer wrong-admin-token",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ name: "cli-test" }),
      }),
    );
    expect(wrongAuth.status).toBe(401);

    const blankAdmin = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: "Bearer    ",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ name: "cli-test" }),
      }),
      { ADMIN_TOKEN: "   " },
    );
    expect(blankAdmin.status).toBe(503);
    const blankBody = (await blankAdmin.json()) as {
      error: { code: string };
    };
    expect(blankBody.error.code).toBe("service_misconfigured");

    const unknownAuthedAdmin = await callWorker(
      new Request("http://gateway.local/admin/nonexistent", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(unknownAuthedAdmin.status).toBe(404);
  });

  it("2. POST /admin/keys creates a gw_live_ key (len 40) and stores only HMAC-SHA256 hash in D1", async () => {
    const res = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "integration-key",
          rpm_limit: 30,
          rpd_limit: 600,
          tpm_limit: 50000,
        }),
      }),
    );

    expect(res.status).toBe(201);
    expect(res.headers.get("x-gw-request-id")).toBeTruthy();

    const body = (await res.json()) as {
      id: string;
      tenant_id: string;
      name: string;
      raw_key: string;
      key_prefix: string;
      key_hash?: string;
      rpm_limit: number;
      rpd_limit: number;
      tpm_limit: number;
      is_active: boolean;
    };

    expect(body.id).toBeTruthy();
    expect(body.tenant_id).toBe("ten_default");
    expect(body.name).toBe("integration-key");
    expect(body.raw_key).toMatch(/^gw_live_[0-9A-Za-z]{32}$/);
    expect(body.raw_key.length).toBe(40);
    expect(body.key_prefix.startsWith("gw_live_")).toBe(true);
    expect(body.key_prefix.length).toBeLessThan(body.raw_key.length);
    expect(body.raw_key.startsWith(body.key_prefix)).toBe(true);
    expect(body.key_hash).toBeUndefined();
    expect(body.rpm_limit).toBe(30);
    expect(body.rpd_limit).toBe(600);
    expect(body.tpm_limit).toBe(50000);
    expect(body.is_active).toBe(true);

    const dbRow = await env.DB.prepare(
      "SELECT id, key_prefix, key_hash FROM api_keys WHERE id = ?1",
    )
      .bind(body.id)
      .first<{ id: string; key_prefix: string; key_hash: string }>();

    expect(dbRow).not.toBeNull();
    expect(dbRow!.key_prefix).toBe(body.key_prefix);
    expect(dbRow!.key_hash).toMatch(/^[0-9a-f]{64}$/);
    expect(dbRow!.key_hash).not.toContain(body.raw_key);

    const expectedHash = await hmacKeyHash(env.KEY_PEPPER!, body.raw_key);
    expect(dbRow!.key_hash).toBe(expectedHash);
  });

  it("3. GET /admin/keys lists keys with key_prefix only and never exposes key_hash or raw_key", async () => {
    const createRes = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ name: "list-check-key" }),
      }),
    );
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as {
      id: string;
      raw_key: string;
      key_prefix: string;
    };

    const listRes = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(listRes.status).toBe(200);
    const rawText = await listRes.text();
    expect(rawText).not.toContain(created.raw_key);
    expect(rawText).not.toContain("key_hash");

    const parsed = JSON.parse(rawText) as {
      keys: Array<{
        id: string;
        name: string;
        key_prefix: string;
        key_hash?: string;
        raw_key?: string;
      }>;
    };
    const found = parsed.keys.find((k) => k.id === created.id);
    expect(found).toBeDefined();
    expect(found!.key_prefix).toBe(created.key_prefix);
    expect(found!.key_hash).toBeUndefined();
    expect(found!.raw_key).toBeUndefined();
  });

  it("4. verifyVirtualKey accepts created key, rejects tampered/revoked/expired keys, and supports X-Internal-Token", async () => {
    const createRes = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "auth-verify-key",
          scopes: ["chat", "mcp"],
          allowed_routes: ["auto:fastest", "auto:smart"],
          rpm_limit: 25,
          rpd_limit: 250,
          tpm_limit: 25000,
        }),
      }),
    );
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as { id: string; raw_key: string };

    // Valid virtual key
    const authCtx = await verifyVirtualKey(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${created.raw_key}` },
      }),
      env as unknown as Env,
    );
    expect(authCtx).toEqual({
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: created.id,
      scopes: ["chat", "mcp"],
      allowedRoutes: ["auto:fastest", "auto:smart"],
      rpmLimit: 25,
      rpdLimit: 250,
      tpmLimit: 25000,
      isInternal: false,
    });

    // Valid virtual key on unknown /v1 route passes 401 and hits 404
    const unknownV1Authed = await callWorker(
      new Request("http://gateway.local/v1/nonexistent", {
        method: "GET",
        headers: { Authorization: `Bearer ${created.raw_key}` },
      }),
    );
    expect(unknownV1Authed.status).toBe(404);

    // Tampered virtual key
    const tampered =
      created.raw_key.slice(0, -1) +
      (created.raw_key.endsWith("a") ? "b" : "a");
    await expect(
      verifyVirtualKey(
        new Request("http://gateway.local/v1/chat/completions", {
          headers: { Authorization: `Bearer ${tampered}` },
        }),
        env as unknown as Env,
      ),
    ).rejects.toMatchObject({ status: 401, code: "unauthorized" });

    // Revoke via DELETE /admin/keys/:id -> 200, subsequent auth -> 401
    const delRes = await callWorker(
      new Request(`http://gateway.local/admin/keys/${created.id}`, {
        method: "DELETE",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(delRes.status).toBe(200);

    await expect(
      verifyVirtualKey(
        new Request("http://gateway.local/v1/chat/completions", {
          headers: { Authorization: `Bearer ${created.raw_key}` },
        }),
        env as unknown as Env,
      ),
    ).rejects.toMatchObject({ status: 401, code: "unauthorized" });

    // Expired key -> 401
    const pastEpoch = Math.floor(Date.now() / 1000) - 60;
    const expiredCreateRes = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "expired-key",
          expires_at: pastEpoch,
        }),
      }),
    );
    expect(expiredCreateRes.status).toBe(201);
    const expiredCreated = (await expiredCreateRes.json()) as {
      raw_key: string;
    };

    await expect(
      verifyVirtualKey(
        new Request("http://gateway.local/v1/chat/completions", {
          headers: { Authorization: `Bearer ${expiredCreated.raw_key}` },
        }),
        env as unknown as Env,
      ),
    ).rejects.toMatchObject({ status: 401, code: "unauthorized" });

    // X-Internal-Token support when INTERNAL_TOKEN is non-blank
    const envWithInternal: Env = {
      ...(env as unknown as Env),
      INTERNAL_TOKEN: "internal-service-secret-123",
    };
    const internalCtx = await verifyVirtualKey(
      new Request("http://gateway.local/v1/chat/completions", {
        headers: { "X-Internal-Token": "internal-service-secret-123" },
      }),
      envWithInternal,
    );
    expect(internalCtx).toEqual({
      tenantId: "ten_default",
      tenantPlan: "internal",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "internal",
      scopes: ["chat", "embed", "mcp", "decisions", "live"],
      allowedRoutes: [
        "auto:fastest",
        "auto:smart",
        "auto:quota",
        "auto:distilled",
        "auto:decision",
        "explicit",
      ],
      rpmLimit: 1000,
      rpdLimit: 10000,
      tpmLimit: 1000000,
      isInternal: true,
    });

    // Wrong X-Internal-Token -> 401
    await expect(
      verifyVirtualKey(
        new Request("http://gateway.local/v1/chat/completions", {
          headers: { "X-Internal-Token": "wrong-internal-token" },
        }),
        envWithInternal,
      ),
    ).rejects.toMatchObject({ status: 401, code: "unauthorized" });

    // Blank INTERNAL_TOKEN ignores X-Internal-Token and rejects -> 401
    await expect(
      verifyVirtualKey(
        new Request("http://gateway.local/v1/chat/completions", {
          headers: { "X-Internal-Token": "   " },
        }),
        { ...(env as unknown as Env), INTERNAL_TOKEN: "   " },
      ),
    ).rejects.toMatchObject({ status: 401, code: "unauthorized" });

    // verifyAdminAuth succeeds on valid token and rejects invalid
    await expect(
      verifyAdminAuth(
        new Request("http://gateway.local/admin/keys", {
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        }),
        env as unknown as Env,
      ),
    ).resolves.toBeUndefined();
  });

  it("5. constantTimeEqual handles different lengths, empty strings, and equal strings", async () => {
    expect(await constantTimeEqual("abc", "abcd")).toBe(false);
    expect(await constantTimeEqual("", "a")).toBe(false);
    expect(await constantTimeEqual("x", "x")).toBe(true);
    expect(await constantTimeEqual("", "")).toBe(true);
    expect(await constantTimeEqual("secret-token-1", "secret-token-2")).toBe(
      false,
    );
  });

  it("6. validates /admin/keys inputs, 404/405 responses, future expiry, and /v1 + /mcp HTTP gate", async () => {
    const emptyNameRes = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ name: "   " }),
      }),
    );
    expect(emptyNameRes.status).toBe(400);

    const badTenantRes = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ name: "bad-tenant", tenant_id: "ten_missing" }),
      }),
    );
    expect(badTenantRes.status).toBe(400);

    const methodNotAllowed = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "PATCH",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(methodNotAllowed.status).toBe(405);

    const deleteMissing = await callWorker(
      new Request("http://gateway.local/admin/keys/key_does_not_exist", {
        method: "DELETE",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(deleteMissing.status).toBe(404);

    // Future expires_at is accepted
    const futureEpoch = Math.floor(Date.now() / 1000) + 3600;
    const futureCreateRes = await callWorker(
      new Request("http://gateway.local/admin/keys", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ name: "future-key", expires_at: futureEpoch }),
      }),
    );
    expect(futureCreateRes.status).toBe(201);
    const futureCreated = (await futureCreateRes.json()) as { raw_key: string };
    const futureCtx = await verifyVirtualKey(
      new Request("http://gateway.local/v1/chat/completions", {
        headers: { Authorization: `Bearer ${futureCreated.raw_key}` },
      }),
      env as unknown as Env,
    );
    expect(futureCtx.isInternal).toBe(false);

    // /mcp unauthenticated -> 401; authenticated via X-Internal-Token -> passes auth (200 JSON-RPC -32600);
    // unknown /v1/nonexistent authenticated via X-Internal-Token -> 404 (401 before 404)
    const mcpNoAuth = await callWorker(
      new Request("http://gateway.local/mcp", { method: "POST", body: "{}" }),
      { INTERNAL_TOKEN: "svc-token-xyz" },
    );
    expect(mcpNoAuth.status).toBe(401);

    const mcpInternalAuth = await callWorker(
      new Request("http://gateway.local/mcp", {
        method: "POST",
        headers: { "X-Internal-Token": "svc-token-xyz" },
        body: "{}",
      }),
      { INTERNAL_TOKEN: "svc-token-xyz" },
    );
    expect(mcpInternalAuth.status).toBe(200);
    const mcpInternalBody = (await mcpInternalAuth.json()) as {
      error: { code: number };
    };
    expect(mcpInternalBody.error.code).toBe(-32600);

    const v1InternalNotFound = await callWorker(
      new Request("http://gateway.local/v1/nonexistent", {
        method: "GET",
        headers: { "X-Internal-Token": "svc-token-xyz" },
      }),
      { INTERNAL_TOKEN: "svc-token-xyz" },
    );
    expect(v1InternalNotFound.status).toBe(404);

    // Pepper sensitivity check
    const hashA = await hmacKeyHash("pepper-1", futureCreated.raw_key);
    const hashB = await hmacKeyHash("pepper-2", futureCreated.raw_key);
    expect(hashA).not.toBe(hashB);

    // Safe integer bounds on limits and expires_at
    for (const badPayload of [
      { name: "unsafe-rpm", rpm_limit: Number.MAX_SAFE_INTEGER + 1 },
      { name: "huge-tpm", tpm_limit: 100_000_001 },
      { name: "huge-exp", expires_at: 32_503_680_001 },
    ]) {
      const badRes = await callWorker(
        new Request("http://gateway.local/admin/keys", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify(badPayload),
        }),
      );
      expect(badRes.status).toBe(400);
    }
  });
});
