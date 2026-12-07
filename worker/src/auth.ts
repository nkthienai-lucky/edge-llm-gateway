import { GatewayError } from "./errors";
import type { RateLimitSnapshot } from "./ratelimit";
import {
  TEXT_ENCODER,
  bytesToHex,
  getUtcDayCompact,
  setBoundedMapEntry,
} from "./utils";
import type { AuthContext, Env, PrivacyMode, TenantPlan } from "./types";

export type PrefetchedRateLimitState = RateLimitSnapshot;

const SECONDS_PER_MINUTE = 60;
const SECONDS_PER_DAY = 86400;
const HMAC_DIGEST_CACHE_MAX = 128;
const MAX_BEARER_TOKEN_LEN = 256;
const VALID_BEARER_TOKEN_RE = /^[\x21-\x7e]+$/;
const hmacKeyCache = new Map<string, CryptoKey>();
const hmacDigestCache = new Map<string, string>();

export function clearHmacDigestCacheForTest(): void {
  hmacDigestCache.clear();
}

function evictInvalidHmacDigest(pepper: string, rawKey: string): void {
  hmacDigestCache.delete(`${pepper}\0${rawKey}`);
}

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

function extractBearerToken(
  req: Request,
  allowApiKeyHeader = false,
): string | null {
  const authHeader = req.headers.get("authorization");
  let token: string | null = null;
  if (authHeader) {
    const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
    if (!match) {
      return null;
    }
    token = match[1].trim();
  } else if (allowApiKeyHeader) {
    const apiKeyHeader = req.headers.get("x-api-key");
    if (!apiKeyHeader) {
      return null;
    }
    token = apiKeyHeader.trim();
  } else {
    return null;
  }

  if (
    token.length === 0 ||
    token.length > MAX_BEARER_TOKEN_LEN ||
    !VALID_BEARER_TOKEN_RE.test(token)
  ) {
    return null;
  }
  return token;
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
    crypto.subtle.digest("SHA-256", TEXT_ENCODER.encode(a)),
    crypto.subtle.digest("SHA-256", TEXT_ENCODER.encode(b)),
  ]);
  const bytesA = new Uint8Array(digestA);
  const bytesB = new Uint8Array(digestB);

  let diff = 0;
  for (let i = 0; i < bytesA.length; i++) {
    diff |= bytesA[i] ^ bytesB[i];
  }
  return diff === 0;
}

async function getHmacCryptoKey(pepper: string): Promise<CryptoKey> {
  let key = hmacKeyCache.get(pepper);
  if (!key) {
    key = await crypto.subtle.importKey(
      "raw",
      TEXT_ENCODER.encode(pepper),
      { name: "HMAC", hash: "SHA-256" },
      false,
      ["sign"],
    );
    setBoundedMapEntry(hmacKeyCache, pepper, key, 16);
  }
  return key;
}

/**
 * Computes lowercase hex HMAC-SHA256(pepper, rawKey) for virtual key lookup,
 * using a bounded per-isolate LRU cache to avoid repeating WebCrypto work
 * while keeping D1 key status (`is_active` / `expires_at`) 100% live.
 */
export async function hmacKeyHash(
  pepper: string,
  rawKey: string,
): Promise<string> {
  const cacheKey = `${pepper}\0${rawKey}`;
  const cached = hmacDigestCache.get(cacheKey);
  if (cached !== undefined) {
    hmacDigestCache.delete(cacheKey);
    hmacDigestCache.set(cacheKey, cached);
    return cached;
  }

  const key = await getHmacCryptoKey(pepper);
  const signature = await crypto.subtle.sign(
    "HMAC",
    key,
    TEXT_ENCODER.encode(rawKey),
  );
  const digest = bytesToHex(new Uint8Array(signature));
  setBoundedMapEntry(hmacDigestCache, cacheKey, digest, HMAC_DIGEST_CACHE_MAX);
  return digest;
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

function mapApiKeyRowToAuthContext(row: ApiKeyAuthRow): AuthContext {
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

function tryVerifyInternalToken(
  req: Request,
  env: Env,
): Promise<AuthContext | null> {
  const internalHeader = req.headers.get("x-internal-token");
  const configuredInternal =
    typeof env.INTERNAL_TOKEN === "string" && env.INTERNAL_TOKEN.trim().length > 0
      ? env.INTERNAL_TOKEN
      : null;

  if (configuredInternal === null || internalHeader === null || internalHeader.length === 0) {
    return Promise.resolve(null);
  }

  return constantTimeEqual(internalHeader, configuredInternal).then((matches) => {
    if (!matches) {
      throw unauthorizedError();
    }
    return {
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
    } satisfies AuthContext;
  });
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

  const internalAuth = await tryVerifyInternalToken(req, env);
  if (internalAuth) {
    return internalAuth;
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
    if (!row) {
      evictInvalidHmacDigest(env.KEY_PEPPER, rawKey);
    }
    throw unauthorizedError();
  }

  const nowSec = Math.floor(Date.now() / 1000);
  if (row.expires_at !== null && row.expires_at <= nowSec) {
    throw unauthorizedError();
  }

  return mapApiKeyRowToAuthContext(row);
}

interface ApiKeyAuthWithRateLimitRow extends ApiKeyAuthRow {
  current_rpm: number | null;
  current_rpd: number | null;
  current_tpm: number | null;
  window_micro_usd: number | null;
}

/**
 * Verifies virtual key credentials and prefetches the tenant/key's current
 * RPM, RPD, TPM, and daily shadow cost counters in a single D1 scalar-subquery
 * `SELECT` round-trip.
 */
export async function verifyVirtualKeyWithRateLimit(
  req: Request,
  env: Env,
  nowSec = Math.floor(Date.now() / 1000),
  allowApiKeyHeader = false,
): Promise<{ auth: AuthContext; rateLimitSnapshot?: RateLimitSnapshot }> {
  if (typeof env.KEY_PEPPER !== "string" || env.KEY_PEPPER.trim().length === 0) {
    throw new GatewayError(
      503,
      "service_misconfigured",
      "Gateway is missing required security configuration.",
    );
  }

  const internalAuth = await tryVerifyInternalToken(req, env);
  if (internalAuth) {
    return { auth: internalAuth };
  }

  const rawKey = extractBearerToken(req, allowApiKeyHeader);
  if (!rawKey) {
    throw unauthorizedError();
  }

  const keyHash = await hmacKeyHash(env.KEY_PEPPER, rawKey);
  const ts = Number.isFinite(nowSec) ? Math.floor(nowSec) : Math.floor(Date.now() / 1000);
  const minuteBucket = Math.floor(ts / SECONDS_PER_MINUTE);
  const utcDay = getUtcDayCompact(ts);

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
       t.is_active AS tenant_active,
       COALESCE(
         (SELECT w.count
          FROM rate_limit_windows w
          WHERE w.scope_key = ('rpm:' || k.id || ':' || ?3) AND w.window_type = 'rpm'
          LIMIT 1),
         0
       ) AS current_rpm,
       COALESCE(
         (SELECT w.count
          FROM rate_limit_windows w
          WHERE w.scope_key = ('rpd:' || k.id || ':' || ?2) AND w.window_type = 'rpd'
          LIMIT 1),
         0
       ) AS current_rpd,
       CASE WHEN k.tpm_limit > 0 THEN COALESCE(
         (SELECT w.count
          FROM rate_limit_windows w
          WHERE w.scope_key = ('tpm:' || k.id || ':' || ?3) AND w.window_type = 'tpm'
          LIMIT 1),
         0
       ) ELSE 0 END AS current_tpm,
       CASE WHEN t.daily_budget_usd > 0 THEN COALESCE(
         (SELECT w.count
          FROM rate_limit_windows w
          WHERE w.scope_key = ('cost:' || k.tenant_id || ':' || ?2) AND w.window_type = 'cost'
          LIMIT 1),
         0
       ) ELSE 0 END AS window_micro_usd
     FROM api_keys k
     JOIN tenants t ON t.id = k.tenant_id
     WHERE k.key_hash = ?1
     LIMIT 1`,
  )
    .bind(keyHash, utcDay, String(minuteBucket))
    .first<ApiKeyAuthWithRateLimitRow>();

  if (!row || row.key_active !== 1 || row.tenant_active !== 1) {
    if (!row) {
      evictInvalidHmacDigest(env.KEY_PEPPER, rawKey);
    }
    throw unauthorizedError();
  }

  if (row.expires_at !== null && row.expires_at <= ts) {
    throw unauthorizedError();
  }

  return {
    auth: mapApiKeyRowToAuthContext(row),
    rateLimitSnapshot: {
      minuteBucket,
      utcDay,
      currentRpm: Number(row.current_rpm ?? 0),
      currentRpd: Number(row.current_rpd ?? 0),
      currentTpm: Number(row.current_tpm ?? 0),
      windowMicroUsd: Number(row.window_micro_usd ?? 0),
    },
  };
}

export interface OneRttAuthRateLimitOptions {
  requiredScopes: readonly string[];
  routeModeForGuard?: string | null;
  estTokens: number;
  nowSec?: number;
  allowApiKeyHeader?: boolean;
  blockStrictPrivacyTenant?: boolean;
  onRateLimited?: (auth: AuthContext, err: GatewayError) => void;
}

/**
 * Collapses virtual-key authentication, scope/route checks, TPM/budget guards,
 * and atomic conditional RPM+RPD increments into a SINGLE D1 batch round-trip.
 * Rejected requests (`401`, `403`, `402`, `429` RPM, `429` RPD) never consume
 * unrelated quota counters.
 */
export async function verifyVirtualKeyAndConsumeRateLimit(
  req: Request,
  env: Env,
  opts: OneRttAuthRateLimitOptions,
): Promise<{
  auth: AuthContext;
  rateLimitSnapshot?: RateLimitSnapshot;
  rateLimitConsumed: boolean;
}> {
  if (typeof env.KEY_PEPPER !== "string" || env.KEY_PEPPER.trim().length === 0) {
    throw new GatewayError(
      503,
      "service_misconfigured",
      "Gateway is missing required security configuration.",
    );
  }

  const internalAuth = await tryVerifyInternalToken(req, env);
  if (internalAuth) {
    return { auth: internalAuth, rateLimitConsumed: false };
  }

  const rawKey = extractBearerToken(req, Boolean(opts.allowApiKeyHeader));
  if (!rawKey) {
    throw unauthorizedError();
  }

  const keyHash = await hmacKeyHash(env.KEY_PEPPER, rawKey);
  const rawNow = opts.nowSec ?? Math.floor(Date.now() / 1000);
  const ts = Number.isFinite(rawNow) ? Math.floor(rawNow) : Math.floor(Date.now() / 1000);
  const minuteBucket = Math.floor(ts / SECONDS_PER_MINUTE);
  const minuteOffset =
    ((ts % SECONDS_PER_MINUTE) + SECONDS_PER_MINUTE) % SECONDS_PER_MINUTE;
  const minuteRetryAfterSec = SECONDS_PER_MINUTE - minuteOffset;
  const dayBucket = Math.floor(ts / SECONDS_PER_DAY);
  const nextUtcMidnight = (dayBucket + 1) * SECONDS_PER_DAY;
  const dayRetryAfterSec = nextUtcMidnight - ts;
  const utcDay = getUtcDayCompact(dayBucket * SECONDS_PER_DAY);
  const minuteExpiresAt = (minuteBucket + 2) * SECONDS_PER_MINUTE;
  const rpdExpiresAt = nextUtcMidnight + 3600;
  const safeEstTokens =
    Number.isFinite(opts.estTokens) && opts.estTokens > 0
      ? Math.ceil(opts.estTokens)
      : 0;
  const reqScope1 = opts.requiredScopes[0] ?? "";
  const reqScope2 = opts.requiredScopes[1] ?? "";
  const routeGuard = opts.routeModeForGuard ?? "";
  const blockStrictTenant = opts.blockStrictPrivacyTenant ? 1 : 0;
  const minuteBucketStr = String(minuteBucket);

  const [authRes, rpmBatchRes, rpdBatchRes, rpdReadRes] = await env.DB.batch([
    env.DB.prepare(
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
         t.is_active AS tenant_active,
         COALESCE(
           (SELECT w.count
            FROM rate_limit_windows w
            WHERE w.scope_key = ('rpm:' || k.id || ':' || ?3) AND w.window_type = 'rpm'
            LIMIT 1),
           0
         ) AS current_rpm,
         COALESCE(
           (SELECT w.count
            FROM rate_limit_windows w
            WHERE w.scope_key = ('rpd:' || k.id || ':' || ?2) AND w.window_type = 'rpd'
            LIMIT 1),
           0
         ) AS current_rpd,
         CASE WHEN k.tpm_limit > 0 THEN COALESCE(
           (SELECT w.count
            FROM rate_limit_windows w
            WHERE w.scope_key = ('tpm:' || k.id || ':' || ?3) AND w.window_type = 'tpm'
            LIMIT 1),
           0
         ) ELSE 0 END AS current_tpm,
         CASE WHEN t.daily_budget_usd > 0 THEN COALESCE(
           (SELECT w.count
            FROM rate_limit_windows w
            WHERE w.scope_key = ('cost:' || k.tenant_id || ':' || ?2) AND w.window_type = 'cost'
            LIMIT 1),
           0
         ) ELSE 0 END AS window_micro_usd
       FROM api_keys k
       JOIN tenants t ON t.id = k.tenant_id
       WHERE k.key_hash = ?1
       LIMIT 1`,
    ).bind(keyHash, utcDay, minuteBucketStr),

    env.DB.prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       SELECT ('rpm:' || k.id || ':' || ?2), 'rpm', 1, ?3
       FROM api_keys k
       JOIN tenants t ON t.id = k.tenant_id
       WHERE k.key_hash = ?1
         AND k.is_active = 1
         AND t.is_active = 1
         AND (?10 = 0 OR t.privacy_mode != 'strict')
         AND (k.expires_at IS NULL OR k.expires_at > ?4)
         AND k.rpm_limit > 0
         AND k.rpd_limit > 0
         AND (?5 = ''
           OR instr(',' || replace(k.scopes, ' ', '') || ',', ',' || ?5 || ',') > 0
           OR (?6 != '' AND instr(',' || replace(k.scopes, ' ', '') || ',', ',' || ?6 || ',') > 0))
         AND (?7 = ''
           OR trim(k.allowed_routes) = ''
           OR instr(',' || replace(k.allowed_routes, ' ', '') || ',', ',' || ?7 || ',') > 0)
         AND (k.tpm_limit <= 0 OR COALESCE(
           (SELECT w.count FROM rate_limit_windows w WHERE w.scope_key = ('tpm:' || k.id || ':' || ?2) AND w.window_type = 'tpm' LIMIT 1),
           0
         ) + ?8 <= k.tpm_limit)
         AND (t.daily_budget_usd <= 0 OR (COALESCE(
           (SELECT w.count FROM rate_limit_windows w WHERE w.scope_key = ('cost:' || k.tenant_id || ':' || ?9) AND w.window_type = 'cost' LIMIT 1),
           0
         ) / 1000000.0) < t.daily_budget_usd)
         AND COALESCE(
           (SELECT w.count FROM rate_limit_windows w WHERE w.scope_key = ('rpd:' || k.id || ':' || ?9) AND w.window_type = 'rpd' LIMIT 1),
           0
         ) < k.rpd_limit
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = rate_limit_windows.count + 1
       WHERE rate_limit_windows.count < (
         SELECT k2.rpm_limit FROM api_keys k2 WHERE k2.key_hash = ?1 AND k2.is_active = 1 LIMIT 1
       )
       RETURNING count`,
    ).bind(
      keyHash,
      minuteBucketStr,
      minuteExpiresAt,
      ts,
      reqScope1,
      reqScope2,
      routeGuard,
      safeEstTokens,
      utcDay,
      blockStrictTenant,
    ),

    env.DB.prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       SELECT ('rpd:' || k.id || ':' || ?2), 'rpd', 1, ?3
       FROM api_keys k
       WHERE k.key_hash = ?1 AND changes() > 0
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = rate_limit_windows.count + 1
       WHERE rate_limit_windows.count < (
         SELECT k2.rpd_limit FROM api_keys k2 WHERE k2.key_hash = ?1 AND k2.is_active = 1 LIMIT 1
       )
       RETURNING count`,
    ).bind(keyHash, utcDay, rpdExpiresAt),

    env.DB.prepare(
      `SELECT w.count
       FROM api_keys k
       JOIN rate_limit_windows w
         ON w.scope_key = ('rpd:' || k.id || ':' || ?2) AND w.window_type = 'rpd'
       WHERE k.key_hash = ?1
       LIMIT 1`,
    ).bind(keyHash, utcDay),
  ]);

  const row = (authRes?.results?.[0] as ApiKeyAuthWithRateLimitRow | undefined) ?? null;
  if (!row || row.key_active !== 1 || row.tenant_active !== 1 || (row.expires_at !== null && row.expires_at <= ts)) {
    if (!row) {
      evictInvalidHmacDigest(env.KEY_PEPPER, rawKey);
    }
    throw unauthorizedError();
  }

  const auth = mapApiKeyRowToAuthContext(row);

  if (
    opts.requiredScopes.length > 0 &&
    !opts.requiredScopes.some((scope) => auth.scopes.includes(scope))
  ) {
    const scopeCode =
      opts.requiredScopes[0] === "decisions" || opts.requiredScopes[0] === "live"
        ? "scope_forbidden"
        : "route_forbidden";
    throw new GatewayError(
      403,
      scopeCode,
      `API key does not have required '${opts.requiredScopes.join("' or '")}' scope.`,
    );
  }

  if (
    opts.blockStrictPrivacyTenant &&
    auth.privacyMode === "strict"
  ) {
    throw new GatewayError(
      403,
      "privacy_blocked",
      "Endpoint is blocked under strict data privacy unless GEMINI_DECISION_COMMERCIAL_SAFE is enabled.",
    );
  }

  if (
    routeGuard.length > 0 &&
    auth.allowedRoutes.length > 0 &&
    !auth.allowedRoutes.includes(routeGuard)
  ) {
    throw new GatewayError(
      403,
      "route_forbidden",
      `Route mode '${routeGuard}' is not allowed for this API key.`,
    );
  }

  const rpmRow = rpmBatchRes?.results?.[0] as { count?: number } | undefined;
  const rpdRow = rpdBatchRes?.results?.[0] as { count?: number } | undefined;

  if (typeof rpmRow?.count === "number" && typeof rpdRow?.count === "number") {
    return { auth, rateLimitConsumed: true };
  }

  const currentRpd = Number(row.current_rpd ?? 0);
  const currentTpm = Number(row.current_tpm ?? 0);
  const windowMicroUsd = Number(row.window_micro_usd ?? 0);
  const postRpd = Number((rpdReadRes?.results?.[0] as { count?: number } | undefined)?.count ?? currentRpd);

  const throwRateLimit = (err: GatewayError): never => {
    opts.onRateLimited?.(auth, err);
    throw err;
  };

  if (auth.rpmLimit <= 0) {
    return throwRateLimit(
      new GatewayError(
        429,
        "rate_limit_exceeded",
        `Virtual key RPM limit exceeded. Retry after ${minuteRetryAfterSec}s.`,
        minuteRetryAfterSec,
      ),
    );
  }
  if (auth.rpdLimit <= 0 || currentRpd >= auth.rpdLimit || postRpd >= auth.rpdLimit) {
    return throwRateLimit(
      new GatewayError(
        429,
        "rate_limit_exceeded",
        `Virtual key RPD limit exceeded. Retry after ${dayRetryAfterSec}s.`,
        dayRetryAfterSec,
      ),
    );
  }
  if (auth.tpmLimit > 0 && currentTpm + safeEstTokens > auth.tpmLimit) {
    return throwRateLimit(
      new GatewayError(
        429,
        "rate_limit_exceeded",
        `Virtual key TPM limit exceeded. Retry after ${minuteRetryAfterSec}s.`,
        minuteRetryAfterSec,
      ),
    );
  }
  if (auth.dailyBudgetUsd > 0 && windowMicroUsd / 1_000_000 >= auth.dailyBudgetUsd) {
    throw new GatewayError(
      402,
      "budget_exceeded",
      "Tenant daily shadow budget exceeded.",
    );
  }

  return throwRateLimit(
    new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPM limit exceeded. Retry after ${minuteRetryAfterSec}s.`,
      minuteRetryAfterSec,
    ),
  );
}
