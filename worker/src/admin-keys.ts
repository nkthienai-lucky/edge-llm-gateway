import { hmacKeyHash, parseCsvList } from "./auth";
import { GatewayError, parseJsonBody } from "./errors";
import type { Env } from "./types";

const BASE62_ALPHABET =
  "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const RAW_KEY_PREFIX = "gw_live_";
const RAW_KEY_RANDOM_LEN = 32;
const KEY_PREFIX_LEN = 12; // "gw_live_" + 4 random chars
const DEFAULT_MAX_REQUEST_BYTES = 65536;

interface CreateKeyRequestBody {
  name?: unknown;
  tenant_id?: unknown;
  scopes?: unknown;
  allowed_routes?: unknown;
  rpm_limit?: unknown;
  rpd_limit?: unknown;
  tpm_limit?: unknown;
  expires_at?: unknown;
}

interface ApiKeyListRow {
  id: string;
  tenant_id: string;
  name: string;
  key_prefix: string;
  scopes: string;
  allowed_routes: string;
  rpm_limit: number;
  rpd_limit: number;
  tpm_limit: number;
  is_active: number;
  last_used_at: number | null;
  expires_at: number | null;
  created_at: number;
}

function generateBase62Secret(length: number): string {
  // Largest multiple of 62 <= 255 is 248; reject >= 248 to eliminate modulo bias.
  const limit = 248;
  let result = "";
  const buf = new Uint8Array(length * 2);

  while (result.length < length) {
    crypto.getRandomValues(buf);
    for (let i = 0; i < buf.length && result.length < length; i++) {
      if (buf[i] < limit) {
        result += BASE62_ALPHABET[buf[i] % 62];
      }
    }
  }
  return result;
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
    },
  });
}

function parseMaxRequestBytes(env: Env): number {
  const parsed = Number(env.MAX_REQUEST_BYTES);
  return Number.isFinite(parsed) && parsed > 0
    ? Math.floor(parsed)
    : DEFAULT_MAX_REQUEST_BYTES;
}

function normalizeStringList(
  value: unknown,
  fieldName: string,
  fallback: string[],
): string[] {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value === "string") {
    const items = parseCsvList(value);
    if (items.length === 0) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Field '${fieldName}' must not be empty.`,
      );
    }
    return items;
  }
  if (Array.isArray(value)) {
    const items: string[] = [];
    for (const item of value) {
      if (typeof item !== "string" || item.trim().length === 0) {
        throw new GatewayError(
          400,
          "invalid_request",
          `Field '${fieldName}' must contain non-empty strings.`,
        );
      }
      items.push(item.trim());
    }
    if (items.length === 0) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Field '${fieldName}' must not be empty.`,
      );
    }
    return items;
  }
  throw new GatewayError(
    400,
    "invalid_request",
    `Field '${fieldName}' must be a string or array of strings.`,
  );
}

const MAX_KEY_LIMIT = 100_000_000;
const MAX_EXPIRES_AT_EPOCH = 32_503_680_000; // Year 3000 UTC

function normalizePositiveInt(
  value: unknown,
  fieldName: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  if (
    typeof value !== "number" ||
    !Number.isSafeInteger(value) ||
    value <= 0 ||
    value > MAX_KEY_LIMIT
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Field '${fieldName}' must be a safe positive integer <= ${MAX_KEY_LIMIT}.`,
    );
  }
  return value;
}

async function createApiKey(req: Request, env: Env): Promise<Response> {
  if (typeof env.KEY_PEPPER !== "string" || env.KEY_PEPPER.trim().length === 0) {
    throw new GatewayError(
      503,
      "service_misconfigured",
      "Gateway is missing required security configuration.",
    );
  }

  const body = await parseJsonBody<CreateKeyRequestBody>(
    req,
    parseMaxRequestBytes(env),
  );
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  if (typeof body.name !== "string" || body.name.trim().length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'name' is required and must be a non-empty string.",
    );
  }
  const name = body.name.trim();
  if (name.length > 128) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'name' must be at most 128 characters.",
    );
  }

  const tenantId =
    body.tenant_id === undefined
      ? "ten_default"
      : typeof body.tenant_id === "string" && body.tenant_id.trim().length > 0
        ? body.tenant_id.trim()
        : null;
  if (!tenantId) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'tenant_id' must be a non-empty string.",
    );
  }

  const scopes = normalizeStringList(body.scopes, "scopes", [
    "chat",
    "embed",
    "mcp",
    "decisions",
    "live",
  ]);
  const allowedRoutes = normalizeStringList(
    body.allowed_routes,
    "allowed_routes",
    ["auto:fastest", "auto:smart", "auto:quota", "auto:distilled", "auto:decision"],
  );
  const rpmLimit = normalizePositiveInt(body.rpm_limit, "rpm_limit", 20);
  const rpdLimit = normalizePositiveInt(body.rpd_limit, "rpd_limit", 500);
  const tpmLimit = normalizePositiveInt(body.tpm_limit, "tpm_limit", 40000);

  let expiresAt: number | null = null;
  if (body.expires_at !== undefined && body.expires_at !== null) {
    if (
      typeof body.expires_at !== "number" ||
      !Number.isSafeInteger(body.expires_at) ||
      body.expires_at < 0 ||
      body.expires_at > MAX_EXPIRES_AT_EPOCH
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'expires_at' must be a non-negative Unix epoch safe integer or null.",
      );
    }
    expiresAt = body.expires_at;
  }

  const tenant = await env.DB.prepare(
    "SELECT id FROM tenants WHERE id = ?1 AND is_active = 1 LIMIT 1",
  )
    .bind(tenantId)
    .first<{ id: string }>();
  if (!tenant) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Active tenant '${tenantId}' does not exist.`,
    );
  }

  const keyId = `key_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
  const rawKey = `${RAW_KEY_PREFIX}${generateBase62Secret(RAW_KEY_RANDOM_LEN)}`;
  const keyPrefix = rawKey.slice(0, KEY_PREFIX_LEN);
  const keyHash = await hmacKeyHash(env.KEY_PEPPER, rawKey);
  const createdAt = Math.floor(Date.now() / 1000);

  await env.DB.prepare(
    `INSERT INTO api_keys (
       id, tenant_id, name, key_prefix, key_hash,
       scopes, allowed_routes, rpm_limit, rpd_limit, tpm_limit,
       is_active, expires_at, created_at
     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 1, ?11, ?12)`,
  )
    .bind(
      keyId,
      tenantId,
      name,
      keyPrefix,
      keyHash,
      scopes.join(","),
      allowedRoutes.join(","),
      rpmLimit,
      rpdLimit,
      tpmLimit,
      expiresAt,
      createdAt,
    )
    .run();

  return jsonResponse(
    {
      id: keyId,
      tenant_id: tenantId,
      name,
      key_prefix: keyPrefix,
      raw_key: rawKey,
      scopes,
      allowed_routes: allowedRoutes,
      rpm_limit: rpmLimit,
      rpd_limit: rpdLimit,
      tpm_limit: tpmLimit,
      is_active: true,
      expires_at: expiresAt,
      created_at: createdAt,
    },
    201,
  );
}

async function listApiKeys(env: Env, url: URL): Promise<Response> {
  const tenantId = url.searchParams.get("tenant_id")?.trim() ?? "";

  const stmt =
    tenantId.length > 0
      ? env.DB.prepare(
          `SELECT id, tenant_id, name, key_prefix, scopes, allowed_routes,
                  rpm_limit, rpd_limit, tpm_limit, is_active, last_used_at, expires_at, created_at
           FROM api_keys
           WHERE tenant_id = ?1
           ORDER BY created_at DESC, id ASC`,
        ).bind(tenantId)
      : env.DB.prepare(
          `SELECT id, tenant_id, name, key_prefix, scopes, allowed_routes,
                  rpm_limit, rpd_limit, tpm_limit, is_active, last_used_at, expires_at, created_at
           FROM api_keys
           ORDER BY created_at DESC, id ASC`,
        );

  const result = await stmt.all<ApiKeyListRow>();
  const keys = result.results.map((row) => ({
    id: row.id,
    tenant_id: row.tenant_id,
    name: row.name,
    key_prefix: row.key_prefix,
    scopes: parseCsvList(row.scopes),
    allowed_routes: parseCsvList(row.allowed_routes),
    rpm_limit: row.rpm_limit,
    rpd_limit: row.rpd_limit,
    tpm_limit: row.tpm_limit,
    is_active: row.is_active === 1,
    last_used_at: row.last_used_at,
    expires_at: row.expires_at,
    created_at: row.created_at,
  }));

  return jsonResponse({ keys }, 200);
}

async function revokeApiKey(env: Env, keyId: string): Promise<Response> {
  const existing = await env.DB.prepare(
    "SELECT id FROM api_keys WHERE id = ?1 LIMIT 1",
  )
    .bind(keyId)
    .first<{ id: string }>();

  if (!existing) {
    throw new GatewayError(404, "not_found", "API key not found.");
  }

  await env.DB.prepare("UPDATE api_keys SET is_active = 0 WHERE id = ?1")
    .bind(keyId)
    .run();

  return jsonResponse(
    {
      id: keyId,
      revoked: true,
      is_active: false,
    },
    200,
  );
}

/**
 * Handles /admin/keys and /admin/keys/:id control-plane operations.
 */
export async function handleAdminKeys(
  req: Request,
  env: Env,
  url: URL,
): Promise<Response> {
  const { pathname } = url;

  if (pathname === "/admin/keys") {
    if (req.method === "POST") {
      return createApiKey(req, env);
    }
    if (req.method === "GET") {
      return listApiKeys(env, url);
    }
    throw new GatewayError(
      405,
      "method_not_allowed",
      `Method ${req.method} is not allowed on /admin/keys.`,
    );
  }

  if (pathname.startsWith("/admin/keys/")) {
    const keyId = pathname.slice("/admin/keys/".length);
    if (!keyId || keyId.includes("/")) {
      throw new GatewayError(404, "not_found", "Route not found.");
    }
    if (req.method === "DELETE") {
      return revokeApiKey(env, keyId);
    }
    throw new GatewayError(
      405,
      "method_not_allowed",
      `Method ${req.method} is not allowed on /admin/keys/:id.`,
    );
  }

  throw new GatewayError(404, "not_found", "Route not found.");
}
