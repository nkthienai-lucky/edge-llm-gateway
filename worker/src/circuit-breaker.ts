import { getUtcDayIso } from "./utils";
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
  "paid-overflow",
];

let healthCache: Map<ProviderId, ProviderHealthRow> | null = null;
let healthCacheLoadedAtSec = -1;
let healthCacheToday = "";
let healthCacheDb: D1Database | null = null;
let healthLoadInFlightByDb = new WeakMap<
  D1Database,
  Promise<Map<ProviderId, ProviderHealthRow>>
>();
let halfOpenProbeInFlightByDb = new WeakMap<D1Database, Map<ProviderId, number>>();

export interface IsolateProviderSignal {
  errorEma: number;
  jitterEmaMs: number;
  lastTtftMs: number | null;
  updatedAtMs: number;
}

const SIGNAL_DECAY_HALF_LIFE_SEC = 60;
let isolateSignalsByDb = new WeakMap<D1Database, Map<ProviderId, IsolateProviderSignal>>();

export function recordIsolateProviderSignal(
  db: D1Database | undefined,
  provider: ProviderId,
  opts: { ok: boolean; ttftMs?: number | null; nowMs?: number },
): void {
  if (!db) {
    return;
  }
  const nowMs = opts.nowMs ?? Date.now();
  let map = isolateSignalsByDb.get(db);
  if (!map) {
    map = new Map<ProviderId, IsolateProviderSignal>();
    isolateSignalsByDb.set(db, map);
  }
  const prev = map.get(provider);
  const ageSec = prev ? Math.max(0, (nowMs - prev.updatedAtMs) / 1000) : 0;
  const decay = prev ? Math.pow(0.5, ageSec / SIGNAL_DECAY_HALF_LIFE_SEC) : 1;
  const decayedErrorEma = prev ? prev.errorEma * decay : 0;
  const errorEma = 0.3 * (opts.ok ? 0 : 1) + 0.7 * decayedErrorEma;

  let jitterEmaMs = prev ? prev.jitterEmaMs * decay : 0;
  let lastTtftMs = prev?.lastTtftMs ?? null;
  if (
    opts.ok &&
    typeof opts.ttftMs === "number" &&
    Number.isFinite(opts.ttftMs) &&
    opts.ttftMs >= 0
  ) {
    if (lastTtftMs !== null) {
      const diff = Math.abs(opts.ttftMs - lastTtftMs);
      jitterEmaMs = 0.25 * diff + 0.75 * jitterEmaMs;
    }
    lastTtftMs = opts.ttftMs;
  }

  map.set(provider, {
    errorEma,
    jitterEmaMs,
    lastTtftMs,
    updatedAtMs: nowMs,
  });
}

export function getIsolateProviderSignal(
  db: D1Database | undefined,
  provider: ProviderId,
  nowMs = Date.now(),
): IsolateProviderSignal | null {
  if (!db) {
    return null;
  }
  const entry = isolateSignalsByDb.get(db)?.get(provider);
  if (!entry) {
    return null;
  }
  const ageSec = Math.max(0, (nowMs - entry.updatedAtMs) / 1000);
  const decay = Math.pow(0.5, ageSec / SIGNAL_DECAY_HALF_LIFE_SEC);
  return {
    errorEma: entry.errorEma * decay,
    jitterEmaMs: entry.jitterEmaMs * decay,
    lastTtftMs: entry.lastTtftMs,
    updatedAtMs: entry.updatedAtMs,
  };
}

export function clearHalfOpenProbesForTest(): void {
  halfOpenProbeInFlightByDb = new WeakMap();
}

export function isHalfOpenProbeActive(
  db: D1Database | undefined,
  provider: ProviderId,
  nowMs = Date.now(),
): boolean {
  if (!db) {
    return false;
  }
  const map = halfOpenProbeInFlightByDb.get(db);
  if (!map) {
    return false;
  }
  const expiresAtMs = map.get(provider);
  if (expiresAtMs === undefined) {
    return false;
  }
  if (nowMs >= expiresAtMs) {
    map.delete(provider);
    return false;
  }
  return true;
}

export function tryAcquireHalfOpenProbe(
  db: D1Database | undefined,
  provider: ProviderId,
  ttlMs: number,
  nowMs = Date.now(),
): boolean {
  if (!db) {
    return true;
  }
  if (isHalfOpenProbeActive(db, provider, nowMs)) {
    return false;
  }
  let map = halfOpenProbeInFlightByDb.get(db);
  if (!map) {
    map = new Map<ProviderId, number>();
    halfOpenProbeInFlightByDb.set(db, map);
  }
  map.set(provider, nowMs + Math.max(1000, ttlMs));
  return true;
}

export function releaseHalfOpenProbe(
  db: D1Database | undefined,
  provider: ProviderId,
): void {
  if (!db) {
    return;
  }
  halfOpenProbeInFlightByDb.get(db)?.delete(provider);
}

export function normalizeNowSec(nowSec: number): number {
  return Number.isFinite(nowSec)
    ? Math.floor(nowSec)
    : Math.floor(Date.now() / 1000);
}

export function utcDateYYYYMMDD(nowSec: number): string {
  return getUtcDayIso(normalizeNowSec(nowSec));
}

export function clearHealthCache(): void {
  healthCache = null;
  healthCacheLoadedAtSec = -1;
  healthCacheToday = "";
  healthCacheDb = null;
  healthLoadInFlightByDb = new WeakMap();
  halfOpenProbeInFlightByDb = new WeakMap();
  isolateSignalsByDb = new WeakMap();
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

function needsProjection(
  source: Map<ProviderId, ProviderHealthRow>,
  sourceToday: string,
  today: string,
  nowSec: number,
): boolean {
  if (sourceToday !== today) {
    return true;
  }
  for (const row of source.values()) {
    if (
      row.quota_day < today ||
      (row.circuit_state === "OPEN" && nowSec >= row.cooldown_until)
    ) {
      return true;
    }
  }
  return false;
}

function projectHealthMapOnDemand(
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
 * Loads raw cached provider health rows without per-request projection cloning.
 * Callers (`router.ts`) evaluate `quota_day` rollover and `OPEN -> HALF_OPEN`
 * cooldown transitions on demand without mutating cached rows.
 */
export async function loadProviderHealthRaw(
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
    return healthCache;
  }

  const existingInFlight = healthLoadInFlightByDb.get(db);
  if (existingInFlight) {
    return existingInFlight;
  }

  const loadPromise = (async (): Promise<Map<ProviderId, ProviderHealthRow>> => {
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
    healthCacheToday = today;
    healthCacheDb = db;

    return fresh;
  })();

  healthLoadInFlightByDb.set(db, loadPromise);
  try {
    return await loadPromise;
  } finally {
    if (healthLoadInFlightByDb.get(db) === loadPromise) {
      healthLoadInFlightByDb.delete(db);
    }
  }
}

/**
 * Loads provider circuit-breaker and EWMA health state with a strict <=15s
 * in-isolate cache and automatic UTC day counter rollover, skipping map/row
 * cloning when no row requires `quota_day` or `HALF_OPEN` projection.
 */
export async function loadProviderHealth(
  db: D1Database,
  nowSec: number,
): Promise<Map<ProviderId, ProviderHealthRow>> {
  const ts = normalizeNowSec(nowSec);
  const today = utcDateYYYYMMDD(ts);
  const raw = await loadProviderHealthRaw(db, ts);
  if (!needsProjection(raw, healthCacheToday, today, ts)) {
    return raw;
  }
  return projectHealthMapOnDemand(raw, today, ts);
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
  refreshModalWarm = true,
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
  const warmUntilTarget =
    provider === "modal-vllm" && refreshModalWarm ? ts + MODAL_WARM_TTL_SEC : 0;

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
 * Builds a single-round-trip SQLite `INSERT ... ON CONFLICT DO UPDATE ... CASE ... RETURNING *`
 * statement for a failed provider invocation (zero pre-SELECT required).
 */
export function buildProviderOutcomeFailureStatement(
  db: D1Database,
  provider: ProviderId,
  errorCode: string | null,
  retryAfterSec: number | null,
  nowSec: number,
): D1PreparedStatement {
  const ts = normalizeNowSec(nowSec);
  const today = utcDateYYYYMMDD(ts);
  const retryFloor =
    retryAfterSec !== null && Number.isFinite(retryAfterSec) && retryAfterSec > 0
      ? Math.floor(retryAfterSec)
      : 0;
  const isPersistentBillingOrAuthError =
    errorCode === "http_402" || errorCode === "http_401";
  const baseCooldown = Math.max(
    isPersistentBillingOrAuthError ? MAX_COOLDOWN_SEC : BASE_COOLDOWN_SEC,
    retryFloor,
  );
  const initialState: CircuitState = FAILURE_THRESHOLD <= 1 ? "OPEN" : "CLOSED";
  const initialCooldownUntil = FAILURE_THRESHOLD <= 1 ? ts + baseCooldown : 0;

  return db
    .prepare(
      `INSERT INTO provider_health (
         provider, circuit_state, ewma_ttft_ms, consecutive_failures,
         cooldown_until, daily_requests, daily_tokens, quota_day,
         last_error_code, updated_at, warm_until
       ) VALUES (?1, ?11, ?2, 1, ?12, 0, 0, ?3, ?4, ?5, 0)
       ON CONFLICT(provider) DO UPDATE SET
         circuit_state = CASE
           WHEN provider_health.circuit_state IN ('OPEN', 'HALF_OPEN')
             OR provider_health.consecutive_failures + 1 >= ?6 THEN 'OPEN'
           ELSE 'CLOSED'
         END,
         ewma_ttft_ms = provider_health.ewma_ttft_ms,
         consecutive_failures = provider_health.consecutive_failures + 1,
         cooldown_until = CASE
           WHEN provider_health.circuit_state = 'HALF_OPEN'
             OR (provider_health.circuit_state = 'OPEN' AND ?5 >= provider_health.cooldown_until)
             THEN ?5 + MIN(
               ?7,
               MAX(
                 ?8,
                 (CASE
                   WHEN provider_health.cooldown_until > provider_health.updated_at
                     AND (provider_health.cooldown_until - provider_health.updated_at) <= ?7
                     THEN (provider_health.cooldown_until - provider_health.updated_at)
                   ELSE ?8
                 END) * 2,
                 ?9
               )
             )
           WHEN provider_health.circuit_state = 'OPEN'
             THEN MAX(provider_health.cooldown_until, ?5 + ?10)
           WHEN provider_health.consecutive_failures + 1 >= ?6
             THEN ?5 + ?10
           ELSE 0
         END,
         daily_requests = CASE
           WHEN provider_health.quota_day < ?3 THEN 0
           ELSE provider_health.daily_requests
         END,
         daily_tokens = CASE
           WHEN provider_health.quota_day < ?3 THEN 0
           ELSE provider_health.daily_tokens
         END,
         quota_day = CASE
           WHEN provider_health.quota_day < ?3 THEN ?3
           ELSE provider_health.quota_day
         END,
         last_error_code = excluded.last_error_code,
         updated_at = CASE
           WHEN provider_health.circuit_state = 'OPEN'
             AND ?5 < provider_health.cooldown_until
             AND (?5 + ?10) <= provider_health.cooldown_until
             THEN provider_health.updated_at
           ELSE ?5
         END
       RETURNING *`,
    )
    .bind(
      provider,
      DEFAULT_EWMA_TTFT_MS,
      today,
      errorCode,
      ts,
      FAILURE_THRESHOLD,
      MAX_COOLDOWN_SEC,
      BASE_COOLDOWN_SEC,
      retryFloor,
      baseCooldown,
      initialState,
      initialCooldownUntil,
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

  const returnedRow = ok
    ? await buildProviderOutcomeSuccessStatement(
        db,
        provider,
        ttftMs,
        ts,
        tokensDelta,
      ).first<ProviderHealthRow>()
    : await buildProviderOutcomeFailureStatement(
        db,
        provider,
        errorCode,
        retryAfterSec,
        ts,
      ).first<ProviderHealthRow>();

  // Synchronously update isolate cache if active so same-isolate calls observe
  // transitions immediately without waiting for TTL expiry or extra D1 reads.
  updateHealthCacheFromRow(db, provider, returnedRow);
}
