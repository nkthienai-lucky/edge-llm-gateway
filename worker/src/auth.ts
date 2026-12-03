import { GatewayError } from "./errors";
import type { AuthContext, Env, PrivacyMode, TenantPlan } from "./types";

const encoder = new TextEncoder();

interface ApiKeyAuthRow {
  api_key_id: string;
  tenant_id: string;
  scopes: string;
  allowed_routes: string;
  rpm_limit: number;
  rpd_limit: number;
  tpm_limit: number;
  key_active: number;
  expires_at: number | null;
  tenant_plan: string;
  privacy_mode: string;
  daily_budget_usd: number;
  tenant_active: number;
}

function unauthorizedError(): GatewayError {
  return new GatewayError(
    401,
    "unauthorized",
    "Missing or invalid authorization credentials.",
  );
}

function extractBearerToken(req: Request): string | null {
  const header = req.headers.get("authorization");
  if (!header) {
    return null;
  }
  const match = /^Bearer\s+(.+)$/i.exec(header.trim());
  if (!match) {
    return null;
  }
  const token = match[1].trim();
  return token.length > 0 ? token : null;
}

export function parseCsvList(raw: string): string[] {
  return raw
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item.length > 0);
}

function normalizeTenantPlan(plan: string): TenantPlan {
  if (plan === "pro" || plan === "internal") {
    return plan;
  }
  return "free";
}

function normalizePrivacyMode(mode: string): PrivacyMode {
  return mode === "strict" ? "strict" : "standard";
}

/**
 * Compares two strings in constant time by hashing both with SHA-256 and
 * XORing all 32 digest bytes without early exit.
 */
export async function constantTimeEqual(a: string, b: string): Promise<boolean> {
  const [digestA, digestB] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(a)),
    crypto.subtle.digest("SHA-256", encoder.encode(b)),
  ]);
  const bytesA = new Uint8Array(digestA);
  const bytesB = new Uint8Array(digestB);

  let diff = 0;
  for (let i = 0; i < bytesA.length; i++) {
    diff |= bytesA[i] ^ bytesB[i];
  }
  return diff === 0;
}

/**
 * Computes lowercase hex HMAC-SHA256(pepper, rawKey) for virtual key lookup.
 */
export async function hmacKeyHash(
  pepper: string,
  rawKey: string,
): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    encoder.encode(pepper),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signature = await crypto.subtle.sign(
    "HMAC",
    key,
    encoder.encode(rawKey),
  );
  const bytes = new Uint8Array(signature);
  let hex = "";
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

/**
 * Verifies Authorization: Bearer <ADMIN_TOKEN> for /admin/* endpoints.
 */
export async function verifyAdminAuth(req: Request, env: Env): Promise<void> {
  if (typeof env.ADMIN_TOKEN !== "string" || env.ADMIN_TOKEN.trim().length === 0) {
    throw new GatewayError(
      503,
      "service_misconfigured",
      "Gateway is missing required security configuration.",
    );
  }

  const token = extractBearerToken(req);
  if (!token) {
    throw unauthorizedError();
  }

  const matches = await constantTimeEqual(token, env.ADMIN_TOKEN);
  if (!matches) {
    throw unauthorizedError();
  }
}

/**
 * Verifies either X-Internal-Token (when configured) or Bearer gw_live_* virtual key.
 */
export async function verifyVirtualKey(
  req: Request,
  env: Env,
): Promise<AuthContext> {
  if (typeof env.KEY_PEPPER !== "string" || env.KEY_PEPPER.trim().length === 0) {
    throw new GatewayError(
      503,
      "service_misconfigured",
      "Gateway is missing required security configuration.",
    );
  }

  const internalHeader = req.headers.get("x-internal-token");
  const configuredInternal =
    typeof env.INTERNAL_TOKEN === "string" && env.INTERNAL_TOKEN.trim().length > 0
      ? env.INTERNAL_TOKEN
      : null;

  if (configuredInternal !== null && internalHeader !== null && internalHeader.length > 0) {
    const internalMatches = await constantTimeEqual(
      internalHeader,
      configuredInternal,
    );
    if (!internalMatches) {
      throw unauthorizedError();
    }
    return {
      tenantId: "ten_default",
      tenantPlan: "internal",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "internal",
      scopes: ["chat", "embed", "mcp"],
      allowedRoutes: [
        "auto:fastest",
        "auto:smart",
        "auto:quota",
        "auto:distilled",
        "explicit",
      ],
      rpmLimit: 1000,
      rpdLimit: 10000,
      tpmLimit: 1000000,
      isInternal: true,
    };
  }

  const rawKey = extractBearerToken(req);
  if (!rawKey) {
    throw unauthorizedError();
  }

  const keyHash = await hmacKeyHash(env.KEY_PEPPER, rawKey);
  const row = await env.DB.prepare(
    `SELECT
       k.id AS api_key_id,
       k.tenant_id,
       k.scopes,
       k.allowed_routes,
       k.rpm_limit,
       k.rpd_limit,
       k.tpm_limit,
       k.is_active AS key_active,
       k.expires_at,
       t.plan AS tenant_plan,
       t.privacy_mode,
       t.daily_budget_usd,
       t.is_active AS tenant_active
     FROM api_keys k
     JOIN tenants t ON t.id = k.tenant_id
     WHERE k.key_hash = ?1
     LIMIT 1`,
  )
    .bind(keyHash)
    .first<ApiKeyAuthRow>();

  if (!row || row.key_active !== 1 || row.tenant_active !== 1) {
    throw unauthorizedError();
  }

  const nowSec = Math.floor(Date.now() / 1000);
  if (row.expires_at !== null && row.expires_at <= nowSec) {
    throw unauthorizedError();
  }

  return {
    tenantId: row.tenant_id,
    tenantPlan: normalizeTenantPlan(row.tenant_plan),
    privacyMode: normalizePrivacyMode(row.privacy_mode),
    dailyBudgetUsd: row.daily_budget_usd,
    apiKeyId: row.api_key_id,
    scopes: parseCsvList(row.scopes),
    allowedRoutes: parseCsvList(row.allowed_routes),
    rpmLimit: row.rpm_limit,
    rpdLimit: row.rpd_limit,
    tpmLimit: row.tpm_limit,
    isInternal: false,
  };
}
