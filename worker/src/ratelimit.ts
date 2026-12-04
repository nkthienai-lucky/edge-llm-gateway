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
  return new Date(utcMidnightSec * 1000)
    .toISOString()
    .slice(0, 10)
    .replace(/-/g, "");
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
  let logsCostIndex = -1;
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
    logsCostIndex = readStatements.length;
    readStatements.push(
      db
        .prepare(
          `SELECT COALESCE(SUM(estimated_cost_usd), 0) AS total_cost
           FROM request_logs
           WHERE tenant_id = ?1 AND created_at >= ?2 AND created_at < ?3`,
        )
        .bind(auth.tenantId, win.utcMidnight, win.nextUtcMidnight),
    );
  }

  const readResults = await db.batch(readStatements);

  const currentRpd = Number(
    (readResults[0]?.results?.[0] as { count?: number } | undefined)?.count ?? 0,
  );
  if (currentRpd >= auth.rpdLimit) {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPD limit exceeded. Retry after ${win.dayRetryAfterSec}s.`,
      win.dayRetryAfterSec,
    );
  }

  if (tpmReadIndex !== -1) {
    const currentTpm = Number(
      (readResults[tpmReadIndex]?.results?.[0] as { count?: number } | undefined)
        ?.count ?? 0,
    );
    if (currentTpm + safeEstTokens > auth.tpmLimit) {
      throw new GatewayError(
        429,
        "rate_limit_exceeded",
        `Virtual key TPM limit exceeded. Retry after ${win.minuteRetryAfterSec}s.`,
        win.minuteRetryAfterSec,
      );
    }
  }

  if (costWindowIndex !== -1 && logsCostIndex !== -1) {
    const windowMicroUsd = Number(
      (
        readResults[costWindowIndex]?.results?.[0] as
          | { count?: number }
          | undefined
      )?.count ?? 0,
    );
    const logsTotalUsd = Number(
      (
        readResults[logsCostIndex]?.results?.[0] as
          | { total_cost?: number }
          | undefined
      )?.total_cost ?? 0,
    );
    const todaySpent = Math.max(windowMicroUsd / 1_000_000, logsTotalUsd);
    if (todaySpent >= auth.dailyBudgetUsd) {
      throw new GatewayError(
        402,
        "budget_exceeded",
        "Tenant daily shadow budget exceeded.",
      );
    }
  }

  // Enforce RPM before touching RPD so 429 RPM bursts never burn daily RPD.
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

  const rpdRow = await buildAtomicCounterIncrement(
    db,
    win.dayScopeRpd,
    "rpd",
    win.rpdExpiresAt,
    auth.rpdLimit,
  ).first<{ count?: number }>();

  if (!rpdRow || typeof rpdRow.count !== "number") {
    throw new GatewayError(
      429,
      "rate_limit_exceeded",
      `Virtual key RPD limit exceeded. Retry after ${win.dayRetryAfterSec}s.`,
      win.dayRetryAfterSec,
    );
  }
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
  const safeTokens =
    Number.isFinite(totalTokens) && totalTokens > 0 ? Math.ceil(totalTokens) : 0;
  if (safeTokens === 0) {
    return;
  }

  const win = getWindowContext(auth.apiKeyId, auth.tenantId, nowSec);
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
  if (!Number.isFinite(estimatedCostUsd) || estimatedCostUsd <= 0) {
    return;
  }
  const microUsd = Math.max(1, Math.round(estimatedCostUsd * 1_000_000));
  const ts = normalizeNowSec(nowSec);
  const dayBucket = Math.floor(ts / SECONDS_PER_DAY);
  const utcMidnight = dayBucket * SECONDS_PER_DAY;
  const nextUtcMidnight = (dayBucket + 1) * SECONDS_PER_DAY;
  const scopeKey = `cost:${tenantId}:${utcDateYYYYMMDD(utcMidnight)}`;

  await db
    .prepare(
      `INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
       VALUES (?1, 'cost', ?2, ?3)
       ON CONFLICT(scope_key, window_type) DO UPDATE SET
         count = count + excluded.count`,
    )
    .bind(scopeKey, microUsd, nextUtcMidnight)
    .run();
}
