import { GatewayError } from "./errors";
import { getUtcDayCompact } from "./utils";
import type { AuthContext } from "./types";

const CHARS_PER_TOKEN_ESTIMATE = 3.2;
const SECONDS_PER_MINUTE = 60;
const SECONDS_PER_DAY = 86400;
const RPD_EXPIRY_GRACE_SECONDS = 3600;
const MAX_TOKEN_ESTIMATE_DEPTH = 32;
const NEEDS_JSON_ESCAPE_RE = /["\\\x00-\x1f]/;
const CIRCULAR_OR_UNSERIALIZABLE = new Error("unserializable");

export interface RateLimitSnapshot {
  minuteBucket: number;
  utcDay: string;
  currentRpm?: number;
  currentRpd: number;
  currentTpm: number;
  windowMicroUsd: number;
}

export type PrefetchedRateLimitState = RateLimitSnapshot;

interface WindowContext {
  minuteBucket: number;
  utcDay: string;
  minuteScopeRpm: string;
  minuteScopeTpm: string;
  minuteExpiresAt: number;
  minuteRetryAfterSec: number;
  dayScopeRpd: string;
  dayScopeCost: string;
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
  return getUtcDayCompact(utcMidnightSec);
}

function getWindowContext(
  apiKeyId: string,
  tenantId: string,
  nowSec: number,
): WindowContext {
  const ts = normalizeNowSec(nowSec);
  const minuteBucket = Math.floor(ts / SECONDS_PER_MINUTE);
  const minuteOffset =
    ((ts % SECONDS_PER_MINUTE) + SECONDS_PER_MINUTE) % SECONDS_PER_MINUTE;
  const minuteRetryAfterSec = SECONDS_PER_MINUTE - minuteOffset;

  const dayBucket = Math.floor(ts / SECONDS_PER_DAY);
  const utcMidnight = dayBucket * SECONDS_PER_DAY;
  const nextUtcMidnight = (dayBucket + 1) * SECONDS_PER_DAY;
  const utcDay = utcDateYYYYMMDD(utcMidnight);

  return {
    minuteBucket,
    utcDay,
    minuteScopeRpm: `rpm:${apiKeyId}:${minuteBucket}`,
    minuteScopeTpm: `tpm:${apiKeyId}:${minuteBucket}`,
    // Keep expired windows around briefly so cron cleanup never races active edges.
    minuteExpiresAt: (minuteBucket + 2) * SECONDS_PER_MINUTE,
    minuteRetryAfterSec,
    dayScopeRpd: `rpd:${apiKeyId}:${utcDay}`,
    dayScopeCost: `cost:${tenantId}:${utcDay}`,
    utcMidnight,
    nextUtcMidnight,
    rpdExpiresAt: nextUtcMidnight + RPD_EXPIRY_GRACE_SECONDS,
    dayRetryAfterSec: nextUtcMidnight - ts,
  };
}

function buildAtomicRpmIncrementGuardedByRpd(
  db: D1Database,
  rpmScopeKey: string,
  rpmExpiresAt: number,
  rpmLimit: number,
  rpdScopeKey: string,
  rpdLimit: number,
): D1PreparedStatement {
  return db
    .prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       SELECT ?1, 'rpm', 1, ?2
       WHERE COALESCE(
         (SELECT count FROM rate_limit_windows WHERE scope_key = ?4 AND window_type = 'rpd' LIMIT 1),
         0
       ) < ?5
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = rate_limit_windows.count + 1
       WHERE rate_limit_windows.count < ?3
       RETURNING count`,
    )
    .bind(rpmScopeKey, rpmExpiresAt, rpmLimit, rpdScopeKey, rpdLimit);
}

/**
 * Conditionally increments the daily RPD counter in the same `db.batch(...)`
 * transaction as the minute RPM increment. Relying on SQLite `changes() > 0`
 * (and `WHERE` to avoid INSERT..SELECT..ON CONFLICT parsing ambiguity) ensures
 * 429 RPM bursts never consume daily RPD quota while saving a D1 round-trip.
 */
function buildConditionalRpdIncrement(
  db: D1Database,
  scopeKey: string,
  expiresAt: number,
  limit: number,
): D1PreparedStatement {
  return db
    .prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       SELECT ?1, 'rpd', 1, ?2
       WHERE changes() > 0
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = rate_limit_windows.count + 1
       WHERE rate_limit_windows.count < ?3
       RETURNING count`,
    )
    .bind(scopeKey, expiresAt, limit);
}

/**
 * Estimates input token count using ~3.2 chars/token, returning a safe
 * non-negative integer even for unserializable or empty payloads.
 */
function estimateJsonStringLength(str: string): number {
  return NEEDS_JSON_ESCAPE_RE.test(str)
    ? JSON.stringify(str).length
    : str.length + 2;
}

function estimateSerializedJsonLength(
  val: unknown,
  seen: Set<object>,
  depth = 0,
): number {
  if (depth > MAX_TOKEN_ESTIMATE_DEPTH) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request JSON nesting depth exceeds maximum allowed limit.",
    );
  }
  if (val === null) {
    return 4;
  }
  switch (typeof val) {
    case "string":
      return estimateJsonStringLength(val);
    case "number":
      return Number.isFinite(val) ? String(val).length : 4;
    case "boolean":
      return val ? 4 : 5;
    case "bigint":
      throw CIRCULAR_OR_UNSERIALIZABLE;
    case "object": {
      const obj = val as object;
      if (typeof (obj as { toJSON?: unknown }).toJSON === "function") {
        const s = JSON.stringify(obj);
        return typeof s === "string" ? s.length : 0;
      }
      if (seen.has(obj)) {
        throw CIRCULAR_OR_UNSERIALIZABLE;
      }
      seen.add(obj);
      let len = 2;
      if (Array.isArray(obj)) {
        for (let i = 0; i < obj.length; i += 1) {
          if (i > 0) {
            len += 1;
          }
          const item = obj[i];
          if (
            item === undefined ||
            item === null ||
            typeof item === "function" ||
            typeof item === "symbol"
          ) {
            len += 4;
          } else {
            len += estimateSerializedJsonLength(item, seen, depth + 1);
          }
        }
      } else {
        const rec = obj as Record<string, unknown>;
        const keys = Object.keys(rec);
        let first = true;
        for (let i = 0; i < keys.length; i += 1) {
          const k = keys[i];
          const prop = rec[k];
          if (
            prop === undefined ||
            typeof prop === "function" ||
            typeof prop === "symbol"
          ) {
            continue;
          }
          if (!first) {
            len += 1;
          }
          first = false;
          len += estimateJsonStringLength(k) + 1 + estimateSerializedJsonLength(prop, seen, depth + 1);
        }
      }
      seen.delete(obj);
      return len;
    }
    default:
      return 0;
  }
}

/**
 * Estimates input token count using ~3.2 chars/token without allocating a
 * full serialized JSON string, returning 0 on null/empty/unserializable inputs.
 */
export function estimateInputTokens(body: unknown): number {
  if (
    body === null ||
    body === undefined ||
    typeof body === "function" ||
    typeof body === "symbol"
  ) {
    return 0;
  }

  let serializedLen: number;
  try {
    serializedLen = estimateSerializedJsonLength(body, new Set<object>());
  } catch (err) {
    if (err instanceof GatewayError) {
      throw err;
    }
    return 0;
  }

  if (serializedLen <= 0) {
    return 0;
  }

  const estimate = Math.ceil(serializedLen / CHARS_PER_TOKEN_ESTIMATE);
  if (!Number.isFinite(estimate) || estimate <= 0) {
    return 0;
  }
  return Math.min(estimate, Number.MAX_SAFE_INTEGER);
}

/**
 * Estimates shadow request cost in USD from provider, model, and token counts
 * using conservative per-1M-token pricing for daily budget enforcement.
 */
export function estimateRequestCostUsd(
  provider: string,
  model: string,
  promptTokens: number,
  completionTokens: number,
): number {
  if (provider === "cache" || provider === "none") {
    return 0;
  }
  const safePrompt =
    Number.isFinite(promptTokens) && promptTokens > 0 ? promptTokens : 0;
  const safeCompletion =
    Number.isFinite(completionTokens) && completionTokens > 0
      ? completionTokens
      : 0;
  if (safePrompt === 0 && safeCompletion === 0) {
    return 0;
  }

  const normalizedModel = model.toLowerCase();
  let inputPer1M: number;
  let outputPer1M: number;

  switch (provider) {
    case "groq":
      if (normalizedModel.includes("70b")) {
        [inputPer1M, outputPer1M] = [0.59, 0.79];
      } else if (
        normalizedModel.includes("27b") ||
        normalizedModel.includes("32b")
      ) {
        [inputPer1M, outputPer1M] = [0.2, 0.6];
      } else {
        [inputPer1M, outputPer1M] = [0.08, 0.12];
      }
      break;
    case "gemini":
      if (normalizedModel.includes("pro")) {
        [inputPer1M, outputPer1M] = [1.25, 10.0];
      } else if (normalizedModel.includes("lite")) {
        [inputPer1M, outputPer1M] = [0.1, 0.4];
      } else {
        [inputPer1M, outputPer1M] = [0.15, 0.6];
      }
      break;
    case "mistral":
      [inputPer1M, outputPer1M] = normalizedModel.includes("large")
        ? [2.0, 6.0]
        : [0.1, 0.3];
      break;
    case "sambanova":
      [inputPer1M, outputPer1M] = [0.2, 0.6];
      break;
    case "nvidia-nim":
      [inputPer1M, outputPer1M] = [0.15, 0.45];
      break;
    case "openrouter":
      [inputPer1M, outputPer1M] = [0.2, 0.6];
      break;
    case "cerebras-opt":
      [inputPer1M, outputPer1M] = [0.1, 0.3];
      break;
    case "workers-ai":
      [inputPer1M, outputPer1M] =
        normalizedModel.includes("embedding") || normalizedModel.includes("bge")
          ? [0.02, 0]
          : [0.05, 0.1];
      break;
    case "cf-byo-lora":
      [inputPer1M, outputPer1M] = [0.08, 0.16];
      break;
    case "modal-vllm":
      [inputPer1M, outputPer1M] = [0.1, 0.25];
      break;
    case "custom-openai":
    case "proxyllm":
      [inputPer1M, outputPer1M] = [0.2, 0.6];
      break;
    case "paid-overflow":
      [inputPer1M, outputPer1M] = [3.0, 15.0];
      break;
    default:
      [inputPer1M, outputPer1M] = [0.15, 0.45];
      break;
  }

  return (
    (safePrompt * inputPer1M + safeCompletion * outputPer1M) / 1_000_000
  );
}

/**
 * Checks RPD, TPM, and daily shadow budget with a read-only batch before
 * atomically incrementing RPM and RPD counters so rejected requests never burn
 * unrelated quota windows.
 */
export async function checkAndIncrementRateLimit(
  db: D1Database,
  auth: AuthContext,
  estTokens: number,
  nowSec: number,
  preloadedSnapshot?: RateLimitSnapshot,
): Promise<void> {
  const win = getWindowContext(auth.apiKeyId, auth.tenantId, nowSec);
  const safeEstTokens =
    Number.isFinite(estTokens) && estTokens > 0 ? Math.ceil(estTokens) : 0;

  if (auth.rpmLimit <= 0) {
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

  let currentRpd: number;
  let currentTpm = 0;
  let windowMicroUsd = 0;

  if (
    preloadedSnapshot &&
    preloadedSnapshot.minuteBucket === win.minuteBucket &&
    preloadedSnapshot.utcDay === win.utcDay
  ) {
    currentRpd = preloadedSnapshot.currentRpd;
    currentTpm = preloadedSnapshot.currentTpm;
    windowMicroUsd = preloadedSnapshot.windowMicroUsd;
  } else {
    const readStatements: D1PreparedStatement[] = [
      db
        .prepare(
          `SELECT count
           FROM rate_limit_windows
           WHERE scope_key = ?1 AND window_type = 'rpd'
           LIMIT 1`,
        )
        .bind(win.dayScopeRpd),
    ];

    let tpmReadIndex = -1;
    if (auth.tpmLimit > 0) {
      tpmReadIndex = readStatements.length;
      readStatements.push(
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

    let costWindowIndex = -1;
    if (auth.dailyBudgetUsd > 0) {
      costWindowIndex = readStatements.length;
      readStatements.push(
        db
          .prepare(
            `SELECT count
             FROM rate_limit_windows
             WHERE scope_key = ?1 AND window_type = 'cost'
             LIMIT 1`,
          )
          .bind(win.dayScopeCost),
      );
    }

    const readResults = await db.batch(readStatements);

    currentRpd = Number(
      (readResults[0]?.results?.[0] as { count?: number } | undefined)?.count ?? 0,
    );
    if (tpmReadIndex !== -1) {
      currentTpm = Number(
        (readResults[tpmReadIndex]?.results?.[0] as { count?: number } | undefined)
          ?.count ?? 0,
      );
    }
    if (costWindowIndex !== -1) {
      windowMicroUsd = Number(
        (
          readResults[costWindowIndex]?.results?.[0] as
            | { count?: number }
            | undefined
        )?.count ?? 0,
      );
    }
  }

  if (currentRpd >= auth.rpdLimit) {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPD limit exceeded. Retry after ${win.dayRetryAfterSec}s.`,
      win.dayRetryAfterSec,
    );
  }

  if (auth.tpmLimit > 0 && currentTpm + safeEstTokens > auth.tpmLimit) {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key TPM limit exceeded. Retry after ${win.minuteRetryAfterSec}s.`,
      win.minuteRetryAfterSec,
    );
  }

  if (auth.dailyBudgetUsd > 0) {
    const todaySpent = windowMicroUsd / 1_000_000;
    if (todaySpent >= auth.dailyBudgetUsd) {
      throw new GatewayError(
        402,
        "budget_exceeded",
        "Tenant daily shadow budget exceeded.",
      );
    }
  }

  if (
    preloadedSnapshot &&
    preloadedSnapshot.minuteBucket === win.minuteBucket &&
    preloadedSnapshot.utcDay === win.utcDay &&
    typeof preloadedSnapshot.currentRpm === "number" &&
    preloadedSnapshot.currentRpm >= auth.rpmLimit
  ) {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPM limit exceeded. Retry after ${win.minuteRetryAfterSec}s.`,
      win.minuteRetryAfterSec,
    );
  }

  // Enforce RPM (gated on RPD headroom inside SQLite) and conditional RPD in
  // 1 D1 batch round-trip so neither RPM 429 bursts burn RPD nor concurrent RPD
  // 429 bursts burn RPM, while Stmt 3 reads RPD count for exact Retry-After.
  const [rpmBatchRes, rpdBatchRes, rpdReadRes] = await db.batch([
    buildAtomicRpmIncrementGuardedByRpd(
      db,
      win.minuteScopeRpm,
      win.minuteExpiresAt,
      auth.rpmLimit,
      win.dayScopeRpd,
      auth.rpdLimit,
    ),
    buildConditionalRpdIncrement(
      db,
      win.dayScopeRpd,
      win.rpdExpiresAt,
      auth.rpdLimit,
    ),
    db
      .prepare(
        `SELECT count
         FROM rate_limit_windows
         WHERE scope_key = ?1 AND window_type = 'rpd'
         LIMIT 1`,
      )
      .bind(win.dayScopeRpd),
  ]);

  const rpmRow = rpmBatchRes?.results?.[0] as { count?: number } | undefined;
  if (!rpmRow || typeof rpmRow.count !== "number") {
    const rpdReadCount = Number(
      (rpdReadRes?.results?.[0] as { count?: number } | undefined)?.count ?? 0,
    );
    if (rpdReadCount >= auth.rpdLimit) {
      throw new GatewayError(
        429,
        "rate_limit_exceeded",
        `Virtual key RPD limit exceeded. Retry after ${win.dayRetryAfterSec}s.`,
        win.dayRetryAfterSec,
      );
    }
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPM limit exceeded. Retry after ${win.minuteRetryAfterSec}s.`,
      win.minuteRetryAfterSec,
    );
  }

  const rpdRow = rpdBatchRes?.results?.[0] as { count?: number } | undefined;
  if (!rpdRow || typeof rpdRow.count !== "number") {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPD limit exceeded. Retry after ${win.dayRetryAfterSec}s.`,
      win.dayRetryAfterSec,
    );
  }
}

export function buildRecordActualTokensStatement(
  db: D1Database,
  auth: AuthContext,
  totalTokens: number,
  nowSec: number,
): D1PreparedStatement | null {
  const safeTokens =
    Number.isFinite(totalTokens) && totalTokens > 0 ? Math.ceil(totalTokens) : 0;
  if (safeTokens === 0) {
    return null;
  }

  const win = getWindowContext(auth.apiKeyId, auth.tenantId, nowSec);
  return db
    .prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       VALUES (?1, 'tpm', ?2, ?3)
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = count + excluded.count`,
    )
    .bind(win.minuteScopeTpm, safeTokens, win.minuteExpiresAt);
}

/**
 * Atomically adds actual consumed tokens to the current minute's TPM window.
 */
export async function recordActualTokens(
  db: D1Database,
  auth: AuthContext,
  totalTokens: number,
  estimatedCostUsd: number,
  nowSec: number,
): Promise<void> {
  void estimatedCostUsd;
  const stmt = buildRecordActualTokensStatement(db, auth, totalTokens, nowSec);
  if (stmt) {
    await stmt.run();
  }
}

export function buildRecordShadowCostStatement(
  db: D1Database,
  tenantId: string,
  estimatedCostUsd: number,
  nowSec: number,
): D1PreparedStatement | null {
  if (!Number.isFinite(estimatedCostUsd) || estimatedCostUsd <= 0) {
    return null;
  }
  const microUsd = Math.max(1, Math.round(estimatedCostUsd * 1_000_000));
  const ts = normalizeNowSec(nowSec);
  const dayBucket = Math.floor(ts / SECONDS_PER_DAY);
  const utcMidnight = dayBucket * SECONDS_PER_DAY;
  const nextUtcMidnight = (dayBucket + 1) * SECONDS_PER_DAY;
  const scopeKey = `cost:${tenantId}:${utcDateYYYYMMDD(utcMidnight)}`;

  return db
    .prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       VALUES (?1, 'cost', ?2, ?3)
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = count + excluded.count`,
    )
    .bind(scopeKey, microUsd, nextUtcMidnight);
}

/**
 * Persists unsampled daily shadow spend in micro-USD (`window_type = 'cost'`)
 * so `daily_budget_usd` remains enforced even when `DETAIL_LOG_SAMPLE_RATE = 0`.
 */
export async function recordShadowCost(
  db: D1Database,
  tenantId: string,
  estimatedCostUsd: number,
  nowSec: number,
): Promise<void> {
  const stmt = buildRecordShadowCostStatement(db, tenantId, estimatedCostUsd, nowSec);
  if (stmt) {
    await stmt.run();
  }
}
