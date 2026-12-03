import type { CircuitState, ProviderHealthRow, ProviderId } from "./types";

export const HEALTH_CACHE_TTL_SEC = 15;
export const BASE_COOLDOWN_SEC = 60;
export const MAX_COOLDOWN_SEC = 300;
export const FAILURE_THRESHOLD = 3;
export const EWMA_ALPHA = 0.25;
export const DEFAULT_EWMA_TTFT_MS = 500;

export const ALL_PROVIDER_IDS: readonly ProviderId[] = [
  "groq",
  "gemini",
  "mistral",
  "sambanova",
  "nvidia-nim",
  "openrouter",
  "workers-ai",
  "cf-byo-lora",
  "modal-vllm",
  "cerebras-opt",
];

let healthCache: Map<ProviderId, ProviderHealthRow> | null = null;
let healthCacheLoadedAtSec = -1;
let healthCacheDb: D1Database | null = null;

export function normalizeNowSec(nowSec: number): number {
  return Number.isFinite(nowSec)
    ? Math.floor(nowSec)
    : Math.floor(Date.now() / 1000);
}

export function utcDateYYYYMMDD(nowSec: number): string {
  const ts = normalizeNowSec(nowSec);
  return new Date(ts * 1000).toISOString().slice(0, 10);
}

export function clearHealthCacheForTest(): void {
  healthCache = null;
  healthCacheLoadedAtSec = -1;
  healthCacheDb = null;
}

function defaultHealthRow(
  provider: ProviderId,
  today: string,
  nowSec: number,
): ProviderHealthRow {
  return {
    provider,
    circuit_state: "CLOSED",
    ewma_ttft_ms: DEFAULT_EWMA_TTFT_MS,
    consecutive_failures: 0,
    cooldown_until: 0,
    daily_requests: 0,
    daily_tokens: 0,
    quota_day: today,
    last_error_code: null,
    updated_at: nowSec,
  };
}

function normalizeRowForToday(
  row: ProviderHealthRow,
  today: string,
): ProviderHealthRow {
  if (row.quota_day === today) {
    return { ...row };
  }
  return {
    ...row,
    daily_requests: 0,
    daily_tokens: 0,
    quota_day: today,
  };
}

function projectRowForTime(
  row: ProviderHealthRow,
  today: string,
  nowSec: number,
): ProviderHealthRow {
  const normalized = normalizeRowForToday(row, today);
  if (normalized.circuit_state === "OPEN" && nowSec >= normalized.cooldown_until) {
    normalized.circuit_state = "HALF_OPEN";
  }
  return normalized;
}

function cloneProjectedMap(
  source: Map<ProviderId, ProviderHealthRow>,
  today: string,
  nowSec: number,
): Map<ProviderId, ProviderHealthRow> {
  const out = new Map<ProviderId, ProviderHealthRow>();
  for (const [provider, row] of source.entries()) {
    out.set(provider, projectRowForTime(row, today, nowSec));
  }
  return out;
}

function isProviderId(value: string): value is ProviderId {
  return (ALL_PROVIDER_IDS as readonly string[]).includes(value);
}

/**
 * Loads provider circuit-breaker and EWMA health state with a strict <=15s
 * in-isolate cache and automatic UTC day counter rollover.
 */
export async function loadProviderHealth(
  db: D1Database,
  nowSec: number,
): Promise<Map<ProviderId, ProviderHealthRow>> {
  const ts = normalizeNowSec(nowSec);
  const today = utcDateYYYYMMDD(ts);

  if (
    healthCache !== null &&
    healthCacheDb === db &&
    ts >= healthCacheLoadedAtSec &&
    ts - healthCacheLoadedAtSec < HEALTH_CACHE_TTL_SEC
  ) {
    return cloneProjectedMap(healthCache, today, ts);
  }

  const queryResult = await db
    .prepare(
      `SELECT provider, circuit_state, ewma_ttft_ms, consecutive_failures,
              cooldown_until, daily_requests, daily_tokens, quota_day,
              last_error_code, updated_at
       FROM provider_health`,
    )
    .all<ProviderHealthRow>();

  const fresh = new Map<ProviderId, ProviderHealthRow>();
  for (const provider of ALL_PROVIDER_IDS) {
    fresh.set(provider, defaultHealthRow(provider, today, ts));
  }

  for (const row of queryResult.results ?? []) {
    if (!isProviderId(row.provider)) {
      continue;
    }
    fresh.set(row.provider, normalizeRowForToday(row, today));
  }

  healthCache = fresh;
  healthCacheLoadedAtSec = ts;
  healthCacheDb = db;

  return cloneProjectedMap(fresh, today, ts);
}

function computeNextCooldownSec(
  prev: ProviderHealthRow,
  effectiveState: CircuitState,
  retryAfterSec: number | null,
): number {
  const retryFloor =
    retryAfterSec !== null && Number.isFinite(retryAfterSec) && retryAfterSec > 0
      ? Math.floor(retryAfterSec)
      : 0;

  if (effectiveState === "HALF_OPEN") {
    const previousDuration =
      prev.cooldown_until > prev.updated_at &&
      prev.cooldown_until - prev.updated_at <= MAX_COOLDOWN_SEC
        ? prev.cooldown_until - prev.updated_at
        : BASE_COOLDOWN_SEC;
    return Math.min(
      MAX_COOLDOWN_SEC,
      Math.max(BASE_COOLDOWN_SEC, previousDuration * 2, retryFloor),
    );
  }

  return Math.max(BASE_COOLDOWN_SEC, retryFloor);
}

/**
 * Records an upstream provider outcome, transitions the circuit breaker
 * state machine in D1, and updates the isolate cache immediately.
 */
export async function recordProviderOutcome(
  db: D1Database,
  provider: ProviderId,
  ok: boolean,
  ttftMs: number | null,
  errorCode: string | null,
  retryAfterSec: number | null,
  nowSec: number,
): Promise<void> {
  const ts = normalizeNowSec(nowSec);
  const today = utcDateYYYYMMDD(ts);

  const existing = await db
    .prepare(
      `SELECT provider, circuit_state, ewma_ttft_ms, consecutive_failures,
              cooldown_until, daily_requests, daily_tokens, quota_day,
              last_error_code, updated_at
       FROM provider_health
       WHERE provider = ?1
       LIMIT 1`,
    )
    .bind(provider)
    .first<ProviderHealthRow>();

  const prev = existing
    ? normalizeRowForToday(existing, today)
    : defaultHealthRow(provider, today, ts);

  const effectiveState: CircuitState =
    prev.circuit_state === "OPEN" && ts >= prev.cooldown_until
      ? "HALF_OPEN"
      : prev.circuit_state;

  let nextRow: ProviderHealthRow;

  if (ok) {
    const nextEwma =
      ttftMs !== null && Number.isFinite(ttftMs) && ttftMs >= 0
        ? EWMA_ALPHA * ttftMs + (1 - EWMA_ALPHA) * prev.ewma_ttft_ms
        : prev.ewma_ttft_ms;

    nextRow = {
      provider,
      circuit_state: "CLOSED",
      ewma_ttft_ms: nextEwma,
      consecutive_failures: 0,
      cooldown_until: 0,
      daily_requests: prev.daily_requests + 1,
      daily_tokens: prev.daily_tokens,
      quota_day: today,
      last_error_code: null,
      updated_at: ts,
    };
  } else {
    const nextFailures = prev.consecutive_failures + 1;
    const shouldOpen =
      effectiveState === "HALF_OPEN" ||
      effectiveState === "OPEN" ||
      nextFailures >= FAILURE_THRESHOLD;

    if (shouldOpen) {
      const cooldownSec = computeNextCooldownSec(
        prev,
        effectiveState,
        retryAfterSec,
      );
      const nextCooldownUntil =
        effectiveState === "OPEN"
          ? Math.max(prev.cooldown_until, ts + cooldownSec)
          : ts + cooldownSec;
      const nextUpdatedAt =
        effectiveState === "OPEN" && nextCooldownUntil <= prev.cooldown_until
          ? prev.updated_at
          : ts;

      nextRow = {
        provider,
        circuit_state: "OPEN",
        ewma_ttft_ms: prev.ewma_ttft_ms,
        consecutive_failures: nextFailures,
        cooldown_until: nextCooldownUntil,
        daily_requests: prev.daily_requests,
        daily_tokens: prev.daily_tokens,
        quota_day: today,
        last_error_code: errorCode,
        updated_at: nextUpdatedAt,
      };
    } else {
      nextRow = {
        provider,
        circuit_state: "CLOSED",
        ewma_ttft_ms: prev.ewma_ttft_ms,
        consecutive_failures: nextFailures,
        cooldown_until: 0,
        daily_requests: prev.daily_requests,
        daily_tokens: prev.daily_tokens,
        quota_day: today,
        last_error_code: errorCode,
        updated_at: ts,
      };
    }
  }

  await db
    .prepare(
      `INSERT INTO provider_health (
         provider, circuit_state, ewma_ttft_ms, consecutive_failures,
         cooldown_until, daily_requests, daily_tokens, quota_day,
         last_error_code, updated_at
       ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
       ON CONFLICT(provider) DO UPDATE SET
         circuit_state = excluded.circuit_state,
         ewma_ttft_ms = excluded.ewma_ttft_ms,
         consecutive_failures = excluded.consecutive_failures,
         cooldown_until = excluded.cooldown_until,
         daily_requests = excluded.daily_requests,
         daily_tokens = excluded.daily_tokens,
         quota_day = excluded.quota_day,
         last_error_code = excluded.last_error_code,
         updated_at = excluded.updated_at`,
    )
    .bind(
      nextRow.provider,
      nextRow.circuit_state,
      nextRow.ewma_ttft_ms,
      nextRow.consecutive_failures,
      nextRow.cooldown_until,
      nextRow.daily_requests,
      nextRow.daily_tokens,
      nextRow.quota_day,
      nextRow.last_error_code,
      nextRow.updated_at,
    )
    .run();

  // Synchronously update isolate cache if active so same-isolate calls observe
  // transitions immediately without waiting for TTL expiry or extra D1 reads.
  if (healthCache !== null && healthCacheDb === db) {
    healthCache.set(provider, { ...nextRow });
  }
}
