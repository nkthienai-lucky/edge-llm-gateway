import type { CircuitState, ProviderHealthRow, ProviderId } from "./types";

export const HEALTH_CACHE_TTL_SEC = 15;
export const BASE_COOLDOWN_SEC = 60;
export const MAX_COOLDOWN_SEC = 300;
export const FAILURE_THRESHOLD = 3;
export const EWMA_ALPHA = 0.25;
export const DEFAULT_EWMA_TTFT_MS = 500;
export const MODAL_WARM_TTL_SEC = 90;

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
  "custom-openai",
  "proxyllm",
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

export function clearHealthCache(): void {
  healthCache = null;
  healthCacheLoadedAtSec = -1;
  healthCacheDb = null;
}

export function clearHealthCacheForTest(): void {
  clearHealthCache();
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
    warm_until: 0,
  };
}

function normalizeRowForToday(
  row: ProviderHealthRow,
  today: string,
): ProviderHealthRow {
  if (row.quota_day >= today) {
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
              last_error_code, updated_at, warm_until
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

export function updateHealthCacheFromRow(
  db: D1Database,
  provider: ProviderId,
  row: ProviderHealthRow | null | undefined,
): void {
  if (row && healthCache !== null && healthCacheDb === db) {
    healthCache.set(provider, { ...row });
  }
}

/**
 * Builds a single-round-trip D1 `UPSERT ... RETURNING *` statement for a
 * successful provider invocation (no pre-SELECT needed). Also bumps
 * `warm_until` to `MAX(warm_until, nowSec + 90)` for `modal-vllm`.
 */
export function buildProviderOutcomeSuccessStatement(
  db: D1Database,
  provider: ProviderId,
  ttftMs: number | null,
  nowSec: number,
  tokensDelta = 0,
): D1PreparedStatement {
  const ts = normalizeNowSec(nowSec);
  const today = utcDateYYYYMMDD(ts);
  const safeTokensDelta =
    Number.isFinite(tokensDelta) && tokensDelta > 0
      ? Math.floor(tokensDelta)
      : 0;
  const validTtft =
    ttftMs !== null && Number.isFinite(ttftMs) && ttftMs >= 0 ? ttftMs : null;
  const initialEwma =
    validTtft !== null
      ? EWMA_ALPHA * validTtft + (1 - EWMA_ALPHA) * DEFAULT_EWMA_TTFT_MS
      : DEFAULT_EWMA_TTFT_MS;
  const warmUntilTarget = provider === "modal-vllm" ? ts + MODAL_WARM_TTL_SEC : 0;

  return db
    .prepare(
      `INSERT INTO provider_health (
         provider, circuit_state, ewma_ttft_ms, consecutive_failures,
         cooldown_until, daily_requests, daily_tokens, quota_day,
         last_error_code, updated_at, warm_until
       ) VALUES (?1, 'CLOSED', ?2, 0, 0, 1, ?3, ?4, NULL, ?5, ?8)
       ON CONFLICT(provider) DO UPDATE SET
         circuit_state = 'CLOSED',
         ewma_ttft_ms = CASE
           WHEN ?6 IS NOT NULL THEN (?7 * ?6 + (1.0 - ?7) * provider_health.ewma_ttft_ms)
           ELSE provider_health.ewma_ttft_ms
         END,
         consecutive_failures = 0,
         cooldown_until = 0,
         daily_requests = CASE
           WHEN provider_health.quota_day < excluded.quota_day THEN 1
           WHEN provider_health.quota_day = excluded.quota_day THEN provider_health.daily_requests + 1
           ELSE provider_health.daily_requests
         END,
         daily_tokens = CASE
           WHEN provider_health.quota_day < excluded.quota_day THEN ?3
           WHEN provider_health.quota_day = excluded.quota_day THEN provider_health.daily_tokens + ?3
           ELSE provider_health.daily_tokens
         END,
         quota_day = CASE
           WHEN provider_health.quota_day < excluded.quota_day THEN excluded.quota_day
           ELSE provider_health.quota_day
         END,
         last_error_code = NULL,
         updated_at = MAX(provider_health.updated_at, excluded.updated_at),
         warm_until = MAX(provider_health.warm_until, excluded.warm_until)
       RETURNING *`,
    )
    .bind(
      provider,
      initialEwma,
      safeTokensDelta,
      today,
      ts,
      validTtft,
      EWMA_ALPHA,
      warmUntilTarget,
    );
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
  tokensDelta = 0,
): Promise<void> {
  const ts = normalizeNowSec(nowSec);
  const today = utcDateYYYYMMDD(ts);

  let returnedRow: ProviderHealthRow | null = null;

  if (ok) {
    returnedRow = await buildProviderOutcomeSuccessStatement(
      db,
      provider,
      ttftMs,
      ts,
      tokensDelta,
    ).first<ProviderHealthRow>();
  } else {
    const existing = await db
      .prepare(
        `SELECT provider, circuit_state, ewma_ttft_ms, consecutive_failures,
                cooldown_until, daily_requests, daily_tokens, quota_day,
                last_error_code, updated_at, warm_until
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

    const nextFailures = prev.consecutive_failures + 1;
    const shouldOpen =
      effectiveState === "HALF_OPEN" ||
      effectiveState === "OPEN" ||
      nextFailures >= FAILURE_THRESHOLD;

    const cooldownSec = shouldOpen
      ? computeNextCooldownSec(prev, effectiveState, retryAfterSec)
      : BASE_COOLDOWN_SEC;
    const nextCooldownUntil = shouldOpen
      ? effectiveState === "OPEN"
        ? Math.max(prev.cooldown_until, ts + cooldownSec)
        : ts + cooldownSec
      : 0;
    const nextUpdatedAt =
      shouldOpen &&
      effectiveState === "OPEN" &&
      nextCooldownUntil <= prev.cooldown_until
        ? prev.updated_at
        : ts;
    const targetState: CircuitState = shouldOpen ? "OPEN" : "CLOSED";

    returnedRow = await db
      .prepare(
        `INSERT INTO provider_health (
           provider, circuit_state, ewma_ttft_ms, consecutive_failures,
           cooldown_until, daily_requests, daily_tokens, quota_day,
           last_error_code, updated_at, warm_until
         ) VALUES (?1, ?2, ?3, 1, ?4, 0, 0, ?5, ?6, ?7, 0)
         ON CONFLICT(provider) DO UPDATE SET
           circuit_state = CASE
             WHEN provider_health.circuit_state = 'OPEN'
               OR provider_health.consecutive_failures + 1 >= ?8 THEN 'OPEN'
             ELSE 'CLOSED'
           END,
           ewma_ttft_ms = provider_health.ewma_ttft_ms,
           consecutive_failures = provider_health.consecutive_failures + 1,
           cooldown_until = CASE
             WHEN provider_health.circuit_state = 'OPEN'
               AND ?9 < provider_health.cooldown_until
               THEN MAX(provider_health.cooldown_until, excluded.cooldown_until)
             WHEN excluded.circuit_state = 'OPEN' THEN excluded.cooldown_until
             WHEN provider_health.consecutive_failures + 1 >= ?8 THEN ?9 + ?10
             ELSE 0
           END,
           daily_requests = CASE
             WHEN provider_health.quota_day < excluded.quota_day THEN 0
             ELSE provider_health.daily_requests
           END,
           daily_tokens = CASE
             WHEN provider_health.quota_day < excluded.quota_day THEN 0
             ELSE provider_health.daily_tokens
           END,
           quota_day = CASE
             WHEN provider_health.quota_day < excluded.quota_day THEN excluded.quota_day
             ELSE provider_health.quota_day
           END,
           last_error_code = excluded.last_error_code,
           updated_at = CASE
             WHEN provider_health.circuit_state = 'OPEN'
               AND ?9 < provider_health.cooldown_until
               AND excluded.cooldown_until <= provider_health.cooldown_until
               THEN provider_health.updated_at
             ELSE excluded.updated_at
           END
         RETURNING *`,
      )
      .bind(
        provider,
        targetState,
        prev.ewma_ttft_ms,
        nextCooldownUntil,
        today,
        errorCode,
        nextUpdatedAt,
        FAILURE_THRESHOLD,
        ts,
        BASE_COOLDOWN_SEC,
      )
      .first<ProviderHealthRow>();
  }

  // Synchronously update isolate cache if active so same-isolate calls observe
  // transitions immediately without waiting for TTL expiry or extra D1 reads.
  updateHealthCacheFromRow(db, provider, returnedRow);
}
