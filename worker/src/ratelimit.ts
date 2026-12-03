import { GatewayError } from "./errors";
import type { AuthContext } from "./types";

const CHARS_PER_TOKEN_ESTIMATE = 3.2;
const SECONDS_PER_MINUTE = 60;
const SECONDS_PER_DAY = 86400;
const RPD_EXPIRY_GRACE_SECONDS = 3600;

interface WindowContext {
  minuteScopeRpm: string;
  minuteScopeTpm: string;
  minuteExpiresAt: number;
  minuteRetryAfterSec: number;
  dayScopeRpd: string;
  utcMidnight: number;
  nextUtcMidnight: number;
  rpdExpiresAt: number;
  dayRetryAfterSec: number;
}

function normalizeNowSec(nowSec: number): number {
  return Number.isFinite(nowSec)
    ? Math.floor(nowSec)
    : Math.floor(Date.now() / 1000);
}

function utcDateYYYYMMDD(utcMidnightSec: number): string {
  return new Date(utcMidnightSec * 1000)
    .toISOString()
    .slice(0, 10)
    .replace(/-/g, "");
}

function getWindowContext(apiKeyId: string, nowSec: number): WindowContext {
  const ts = normalizeNowSec(nowSec);
  const minuteBucket = Math.floor(ts / SECONDS_PER_MINUTE);
  const minuteOffset =
    ((ts % SECONDS_PER_MINUTE) + SECONDS_PER_MINUTE) % SECONDS_PER_MINUTE;
  const minuteRetryAfterSec = SECONDS_PER_MINUTE - minuteOffset;

  const dayBucket = Math.floor(ts / SECONDS_PER_DAY);
  const utcMidnight = dayBucket * SECONDS_PER_DAY;
  const nextUtcMidnight = (dayBucket + 1) * SECONDS_PER_DAY;

  return {
    minuteScopeRpm: `rpm:${apiKeyId}:${minuteBucket}`,
    minuteScopeTpm: `tpm:${apiKeyId}:${minuteBucket}`,
    // Keep expired windows around briefly so cron cleanup never races active edges.
    minuteExpiresAt: (minuteBucket + 2) * SECONDS_PER_MINUTE,
    minuteRetryAfterSec,
    dayScopeRpd: `rpd:${apiKeyId}:${utcDateYYYYMMDD(utcMidnight)}`,
    utcMidnight,
    nextUtcMidnight,
    rpdExpiresAt: nextUtcMidnight + RPD_EXPIRY_GRACE_SECONDS,
    dayRetryAfterSec: nextUtcMidnight - ts,
  };
}

function buildAtomicCounterIncrement(
  db: D1Database,
  scopeKey: string,
  windowType: "rpm" | "rpd",
  expiresAt: number,
  limit: number,
): D1PreparedStatement {
  return db
    .prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       VALUES (?1, ?2, 1, ?3)
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = count + 1
       WHERE rate_limit_windows.count < ?4
       RETURNING count`,
    )
    .bind(scopeKey, windowType, expiresAt, limit);
}

/**
 * Estimates input token count using ~3.2 chars/token, returning a safe
 * non-negative integer even for unserializable or empty payloads.
 */
export function estimateInputTokens(body: unknown): number {
  if (body === null || body === undefined) {
    return 0;
  }

  let serialized: string | undefined;
  try {
    serialized = JSON.stringify(body);
  } catch {
    return 0;
  }

  if (typeof serialized !== "string" || serialized.length === 0) {
    return 0;
  }

  const estimate = Math.ceil(serialized.length / CHARS_PER_TOKEN_ESTIMATE);
  if (!Number.isFinite(estimate) || estimate <= 0) {
    return 0;
  }
  return Math.min(estimate, Number.MAX_SAFE_INTEGER);
}

/**
 * Atomically checks and increments RPM and RPD counters (plus optional TPM and
 * daily shadow budget reads when enabled) in a single D1 `db.batch()` round-trip.
 */
export async function checkAndIncrementRateLimit(
  db: D1Database,
  auth: AuthContext,
  estTokens: number,
  nowSec: number,
): Promise<void> {
  const win = getWindowContext(auth.apiKeyId, nowSec);

  if (auth.rpmLimit <= 0) {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPM limit exceeded. Retry after ${win.minuteRetryAfterSec}s.`,
      win.minuteRetryAfterSec,
    );
  }

  // Enforce RPM before touching RPD so 429 RPM bursts do not burn daily RPD or extra D1 writes.
  const rpmRow = await buildAtomicCounterIncrement(
    db,
    win.minuteScopeRpm,
    "rpm",
    win.minuteExpiresAt,
    auth.rpmLimit,
  ).first<{ count?: number }>();

  if (!rpmRow || typeof rpmRow.count !== "number") {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPM limit exceeded. Retry after ${win.minuteRetryAfterSec}s.`,
      win.minuteRetryAfterSec,
    );
  }

  if (auth.rpdLimit <= 0) {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPD limit exceeded. Retry after ${win.dayRetryAfterSec}s.`,
      win.dayRetryAfterSec,
    );
  }

  const statements: D1PreparedStatement[] = [
    buildAtomicCounterIncrement(
      db,
      win.dayScopeRpd,
      "rpd",
      win.rpdExpiresAt,
      auth.rpdLimit,
    ),
  ];

  let tpmResultIndex = -1;
  if (auth.tpmLimit > 0) {
    tpmResultIndex = statements.length;
    statements.push(
      db
        .prepare(
          `SELECT count
           FROM rate_limit_windows
           WHERE scope_key = ?1 AND window_type = 'tpm'
           LIMIT 1`,
        )
        .bind(win.minuteScopeTpm),
    );
  }

  let budgetResultIndex = -1;
  if (auth.dailyBudgetUsd > 0) {
    budgetResultIndex = statements.length;
    statements.push(
      db
        .prepare(
          `SELECT COALESCE(SUM(estimated_cost_usd), 0) AS total_cost
           FROM request_logs
           WHERE tenant_id = ?1 AND created_at >= ?2 AND created_at < ?3`,
        )
        .bind(auth.tenantId, win.utcMidnight, win.nextUtcMidnight),
    );
  }

  const results = await db.batch(statements);

  const rpdRows = results[0]?.results ?? [];
  if (rpdRows.length === 0) {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPD limit exceeded. Retry after ${win.dayRetryAfterSec}s.`,
      win.dayRetryAfterSec,
    );
  }

  if (tpmResultIndex !== -1) {
    const currentTpm = Number(
      (results[tpmResultIndex]?.results?.[0] as { count?: number } | undefined)
        ?.count ?? 0,
    );
    const safeEstTokens =
      Number.isFinite(estTokens) && estTokens > 0 ? Math.ceil(estTokens) : 0;
    if (currentTpm + safeEstTokens > auth.tpmLimit) {
      throw new GatewayError(
        429,
        "rate_limit_exceeded",
        `Virtual key TPM limit exceeded. Retry after ${win.minuteRetryAfterSec}s.`,
        win.minuteRetryAfterSec,
      );
    }
  }

  if (budgetResultIndex !== -1) {
    const todaySpent = Number(
      (
        results[budgetResultIndex]?.results?.[0] as
          | { total_cost?: number }
          | undefined
      )?.total_cost ?? 0,
    );
    if (todaySpent >= auth.dailyBudgetUsd) {
      throw new GatewayError(
        402,
        "budget_exceeded",
        "Tenant daily shadow budget exceeded.",
      );
    }
  }
}

/**
 * Atomically adds actual consumed tokens to the current minute's TPM window.
 * Shadow cost (`estimatedCostUsd`) is persisted separately via `request_logs`.
 */
export async function recordActualTokens(
  db: D1Database,
  auth: AuthContext,
  totalTokens: number,
  estimatedCostUsd: number,
  nowSec: number,
): Promise<void> {
  void estimatedCostUsd;
  const safeTokens =
    Number.isFinite(totalTokens) && totalTokens > 0 ? Math.ceil(totalTokens) : 0;
  if (safeTokens === 0) {
    return;
  }

  const win = getWindowContext(auth.apiKeyId, nowSec);
  await db
    .prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       VALUES (?1, 'tpm', ?2, ?3)
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = count + excluded.count`,
    )
    .bind(win.minuteScopeTpm, safeTokens, win.minuteExpiresAt)
    .run();
}
