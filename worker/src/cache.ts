import { validateOutboundUrl } from "./providers";
import {
  extractJsonSchemaFromResponseFormat,
  validateJsonAgainstSchema,
} from "./schema-check";
import { TEXT_ENCODER, setBoundedMapEntry, utf8ByteLength } from "./utils";
import type {
  AuthContext,
  CacheDecision,
  CachedCompletionPayload,
  ChatCompletionRequest,
  Env,
  StoreExactCacheInput,
} from "./types";

export const DEFAULT_EXACT_CACHE_TTL_SEC = 3600;
export const MAX_CACHE_RESPONSE_BYTES = 32768;

const L0_MAX_ENTRIES = 256;
const L0_MAX_BYTES = 4_194_304; // 4 MiB (< 3.2% of 128 MiB Worker isolate RAM)
const L0_TTL_MS = 60_000;

const SINGLEFLIGHT_MAX_ENTRIES = 128;
const SINGLEFLIGHT_WAIT_TIMEOUT_MS = 16_000;

interface SingleflightSlot {
  promise: Promise<CachedCompletionPayload | null>;
  resolve: (payload: CachedCompletionPayload | null) => void;
  settled: boolean;
  startedAtMs: number;
}

export interface SingleflightLease {
  role: "leader" | "follower";
  promise: Promise<CachedCompletionPayload | null>;
  settle: (payload: CachedCompletionPayload | null) => void;
  release: () => void;
}

const singleflightByDb = new WeakMap<
  D1Database,
  Map<string, SingleflightSlot>
>();

let purgeEpochByDb = new WeakMap<D1Database, number>();

export function getCachePurgeEpoch(db: D1Database | undefined): number {
  if (!db) {
    return 0;
  }
  return purgeEpochByDb.get(db) ?? 0;
}

function bumpPurgeEpoch(db: D1Database | undefined): void {
  if (!db) {
    return;
  }
  purgeEpochByDb.set(db, (purgeEpochByDb.get(db) ?? 0) + 1);
}

export interface L0CacheEntry {
  payload: CachedCompletionPayload;
  jsonBytes: Uint8Array;
  sseBytes?: Uint8Array;
  outputPreview?: string | null;
  cachedAtMs: number;
}

interface L0CacheStore {
  entries: Map<string, L0CacheEntry>;
  totalBytes: number;
}

const l0CacheByDb = new WeakMap<D1Database, L0CacheStore>();
let l0HitsCount = 0;
let l0MissesCount = 0;
let singleflightCoalescedCount = 0;

export interface L0CacheStats {
  entries: number;
  totalBytes: number;
  maxEntries: number;
  maxBytes: number;
  ttlMs: number;
  hits: number;
  misses: number;
  singleflightActive: number;
  singleflightCoalesced: number;
}

export function getL0CacheStats(db: D1Database | undefined): L0CacheStats {
  const store = db ? l0CacheByDb.get(db) : undefined;
  const sf = db ? singleflightByDb.get(db) : undefined;
  return {
    entries: store?.entries.size ?? 0,
    totalBytes: store?.totalBytes ?? 0,
    maxEntries: L0_MAX_ENTRIES,
    maxBytes: L0_MAX_BYTES,
    ttlMs: L0_TTL_MS,
    hits: l0HitsCount,
    misses: l0MissesCount,
    singleflightActive: sf?.size ?? 0,
    singleflightCoalesced: singleflightCoalescedCount,
  };
}

function l0EntryKey(tenantId: string, cacheKey: string): string {
  return `${tenantId}\0${cacheKey}`;
}

function l0EntryWeight(entry: L0CacheEntry): number {
  return entry.jsonBytes.byteLength + (entry.sseBytes?.byteLength ?? 0);
}

function evictL0Overflow(store: L0CacheStore): void {
  while (store.entries.size > L0_MAX_ENTRIES || store.totalBytes > L0_MAX_BYTES) {
    const oldest = store.entries.entries().next();
    if (oldest.done) {
      break;
    }
    const [oldestKey, oldestEntry] = oldest.value;
    store.entries.delete(oldestKey);
    store.totalBytes = Math.max(0, store.totalBytes - l0EntryWeight(oldestEntry));
  }
}

export function clearL0CacheForDb(db: D1Database | undefined): void {
  if (!db) {
    return;
  }
  bumpPurgeEpoch(db);
  l0CacheByDb.delete(db);
  const sfStore = singleflightByDb.get(db);
  if (sfStore) {
    for (const slot of sfStore.values()) {
      if (!slot.settled) {
        slot.settled = true;
        slot.resolve(null);
      }
    }
    sfStore.clear();
    singleflightByDb.delete(db);
  }
}

export function invalidateL0Cache(
  db: D1Database | undefined,
  filter?: {
    tenantId?: string | null;
    cacheKey?: string | null;
    cacheKeys?: string[];
  },
): void {
  if (!db) {
    return;
  }
  const tenantId = filter?.tenantId ?? null;
  const cacheKey = filter?.cacheKey ?? null;
  const cacheKeys = filter?.cacheKeys;
  if (tenantId === null && cacheKey === null && !cacheKeys) {
    clearL0CacheForDb(db);
    return;
  }
  bumpPurgeEpoch(db);
  const sfStore = singleflightByDb.get(db);
  if (sfStore && sfStore.size > 0) {
    const keySet = cacheKeys && cacheKeys.length > 0 ? new Set(cacheKeys) : null;
    for (const [mapKey, slot] of sfStore.entries()) {
      const sep = mapKey.indexOf("\0");
      const entryTenant = sep >= 0 ? mapKey.slice(0, sep) : "";
      const entryKey = sep >= 0 ? mapKey.slice(sep + 1) : mapKey;
      const matchesKeySet = keySet !== null && keySet.has(entryKey);
      const matchesFilter =
        (tenantId === null || entryTenant === tenantId) &&
        (cacheKey === null || entryKey === cacheKey);
      if (matchesKeySet || (keySet === null && matchesFilter)) {
        if (!slot.settled) {
          slot.settled = true;
          slot.resolve(null);
        }
        sfStore.delete(mapKey);
      }
    }
  }
  const store = l0CacheByDb.get(db);
  if (!store || store.entries.size === 0) {
    return;
  }
  if (cacheKeys && cacheKeys.length > 0) {
    const keySet = new Set(cacheKeys);
    for (const [mapKey, entry] of store.entries) {
      if (keySet.has(entry.payload.cacheKey)) {
        store.totalBytes = Math.max(0, store.totalBytes - l0EntryWeight(entry));
        store.entries.delete(mapKey);
      }
    }
    if (tenantId === null && cacheKey === null) {
      return;
    }
  }
  if (tenantId !== null && cacheKey !== null) {
    const mapKey = l0EntryKey(tenantId, cacheKey);
    const existing = store.entries.get(mapKey);
    if (existing) {
      store.totalBytes = Math.max(0, store.totalBytes - l0EntryWeight(existing));
      store.entries.delete(mapKey);
    }
    return;
  }
  for (const [mapKey, entry] of store.entries) {
    if (
      (tenantId === null || entry.payload.tenantId === tenantId) &&
      (cacheKey === null || entry.payload.cacheKey === cacheKey)
    ) {
      store.totalBytes = Math.max(0, store.totalBytes - l0EntryWeight(entry));
      store.entries.delete(mapKey);
    }
  }
}

export function lookupL0Cache(
  db: D1Database | undefined,
  cacheKey: string,
  tenantId: string,
  nowSec: number,
  nowMs = Date.now(),
): L0CacheEntry | null {
  if (!db) {
    l0MissesCount += 1;
    return null;
  }
  const store = l0CacheByDb.get(db);
  if (!store) {
    l0MissesCount += 1;
    return null;
  }
  const key = l0EntryKey(tenantId, cacheKey);
  const entry = store.entries.get(key);
  if (!entry) {
    l0MissesCount += 1;
    return null;
  }
  if (nowMs - entry.cachedAtMs >= L0_TTL_MS || entry.payload.expiresAt <= nowSec) {
    store.entries.delete(key);
    store.totalBytes = Math.max(0, store.totalBytes - l0EntryWeight(entry));
    l0MissesCount += 1;
    return null;
  }
  // Refresh LRU recency
  store.entries.delete(key);
  store.entries.set(key, entry);
  l0HitsCount += 1;
  return entry;
}

export function setL0Cache(
  db: D1Database | undefined,
  payload: CachedCompletionPayload,
  nowMs = Date.now(),
  prebuiltJsonBytes?: Uint8Array,
): L0CacheEntry | null {
  if (!db) {
    return null;
  }
  const jsonBytes = prebuiltJsonBytes ?? TEXT_ENCODER.encode(payload.responseJson);
  if (jsonBytes.byteLength > L0_MAX_BYTES) {
    return null;
  }
  let store = l0CacheByDb.get(db);
  if (!store) {
    store = { entries: new Map(), totalBytes: 0 };
    l0CacheByDb.set(db, store);
  }
  const key = l0EntryKey(payload.tenantId, payload.cacheKey);
  const existing = store.entries.get(key);
  if (existing) {
    store.totalBytes = Math.max(0, store.totalBytes - l0EntryWeight(existing));
    store.entries.delete(key);
  }
  const entry: L0CacheEntry = {
    payload,
    jsonBytes,
    cachedAtMs: nowMs,
  };
  store.entries.set(key, entry);
  store.totalBytes += jsonBytes.byteLength;
  evictL0Overflow(store);
  return entry;
}

const NOOP_SINGLEFLIGHT_LEASE: SingleflightLease = {
  role: "leader",
  promise: Promise.resolve(null),
  settle: () => {},
  release: () => {},
};

/**
 * Acquires a bounded, tenant-scoped in-isolate singleflight slot so concurrent
 * identical cold cacheable requests coalesce onto a single upstream call.
 */
export function acquireSingleflightSlot(
  db: D1Database | undefined,
  tenantId: string,
  cacheKey: string,
  nowMs = Date.now(),
): SingleflightLease {
  if (!db || !cacheKey) {
    return NOOP_SINGLEFLIGHT_LEASE;
  }
  let store = singleflightByDb.get(db);
  if (!store) {
    store = new Map<string, SingleflightSlot>();
    singleflightByDb.set(db, store);
  }
  const mapKey = l0EntryKey(tenantId, cacheKey);
  const existing = store.get(mapKey);
  const remainingWaitMs = existing
    ? SINGLEFLIGHT_WAIT_TIMEOUT_MS - (nowMs - existing.startedAtMs)
    : 0;
  if (existing && remainingWaitMs > 0) {
    singleflightCoalescedCount += 1;
    let waitTimer: ReturnType<typeof setTimeout> | undefined;
    const boundedPromise = Promise.race<CachedCompletionPayload | null>([
      existing.promise,
      new Promise<null>((resolve) => {
        waitTimer = setTimeout(() => resolve(null), remainingWaitMs);
      }),
    ]).finally(() => {
      if (waitTimer !== undefined) {
        clearTimeout(waitTimer);
      }
    });
    return {
      role: "follower",
      promise: boundedPromise,
      settle: () => {},
      release: () => {},
    };
  }
  if (existing) {
    if (!existing.settled) {
      existing.settled = true;
      existing.resolve(null);
    }
    store.delete(mapKey);
  }

  if (store.size >= SINGLEFLIGHT_MAX_ENTRIES) {
    for (const [k, s] of store.entries()) {
      if (nowMs - s.startedAtMs >= SINGLEFLIGHT_WAIT_TIMEOUT_MS || s.settled) {
        if (!s.settled) {
          s.settled = true;
          s.resolve(null);
        }
        store.delete(k);
      }
    }
    if (store.size >= SINGLEFLIGHT_MAX_ENTRIES) {
      return NOOP_SINGLEFLIGHT_LEASE;
    }
  }

  let resolveFn!: (payload: CachedCompletionPayload | null) => void;
  const promise = new Promise<CachedCompletionPayload | null>((resolve) => {
    resolveFn = resolve;
  });
  const slot: SingleflightSlot = {
    promise,
    resolve: resolveFn,
    settled: false,
    startedAtMs: nowMs,
  };
  store.set(mapKey, slot);

  const settle = (payload: CachedCompletionPayload | null): void => {
    if (slot.settled) {
      return;
    }
    slot.settled = true;
    const currentStore = singleflightByDb.get(db);
    if (currentStore && currentStore.get(mapKey) === slot) {
      currentStore.delete(mapKey);
    }
    slot.resolve(payload);
  };

  return {
    role: "leader",
    promise,
    settle,
    release: () => settle(null),
  };
}

export async function purgeExactCache(
  db: D1Database,
  filter?: { tenantId?: string | null; cacheKey?: string | null },
): Promise<number> {
  const tenantId = filter?.tenantId ?? null;
  const cacheKey = filter?.cacheKey ?? null;
  invalidateL0Cache(db, { tenantId, cacheKey });

  const conditions: string[] = [];
  const binds: string[] = [];
  if (tenantId !== null) {
    binds.push(tenantId);
    conditions.push(`tenant_id = ?${binds.length}`);
  }
  if (cacheKey !== null) {
    binds.push(cacheKey);
    conditions.push(`cache_key = ?${binds.length}`);
  }
  const whereClause =
    conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";

  const deleteResult = await db
    .prepare(`DELETE FROM exact_cache ${whereClause}`)
    .bind(...binds)
    .run();
  return Number(deleteResult.meta?.changes ?? 0);
}

const UPSTASH_TIMEOUT_MS = 800;
const UPSTASH_DELETE_CHUNK_SIZE = 500;
const validatedUpstashUrlCache = new Map<string, string>();
const NON_CANONICAL_MODIFIERS = [
  "top_p",
  "stop",
  "presence_penalty",
  "frequency_penalty",
  "logit_bias",
  "logprobs",
  "top_logprobs",
  "seed",
  "parallel_tool_calls",
  "reasoning_effort",
] as const;

interface ExactCacheRow {
  cache_key: string;
  tenant_id: string;
  vector_id: string | null;
  model_used: string;
  provider: string;
  response_json: string;
  prompt_tokens: number;
  completion_tokens: number;
  expires_at: number;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function getUpstashConfig(env: Env): { baseUrl: string; token: string } | null {
  const rawUrl = env.UPSTASH_REDIS_REST_URL?.trim();
  const token = env.UPSTASH_REDIS_REST_TOKEN?.trim();
  if (!rawUrl || !token) {
    return null;
  }
  let baseUrl = validatedUpstashUrlCache.get(rawUrl);
  if (baseUrl === undefined) {
    const validated = validateOutboundUrl(rawUrl);
    baseUrl = validated.toString().replace(/\/+$/, "");
    setBoundedMapEntry(validatedUpstashUrlCache, rawUrl, baseUrl, 16);
  }
  return {
    baseUrl,
    token,
  };
}

async function fetchUpstashWithTimeout(
  url: string,
  init: RequestInit,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    controller.abort();
  }, UPSTASH_TIMEOUT_MS);

  try {
    return await fetch(url, {
      ...init,
      redirect: "error",
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

function isValidCachedPayload(
  value: unknown,
  cacheKey: string,
  tenantId: string,
  nowSec: number,
): value is CachedCompletionPayload {
  if (!isPlainObject(value)) {
    return false;
  }
  return (
    value.cacheKey === cacheKey &&
    value.tenantId === tenantId &&
    typeof value.modelUsed === "string" &&
    typeof value.provider === "string" &&
    typeof value.responseJson === "string" &&
    typeof value.expiresAt === "number" &&
    Number.isFinite(value.expiresAt) &&
    value.expiresAt > nowSec
  );
}

async function lookupUpstashCache(
  env: Env,
  cacheKey: string,
  tenantId: string,
  nowSec: number,
): Promise<CachedCompletionPayload | null> {
  try {
    const config = getUpstashConfig(env);
    if (!config) {
      return null;
    }

    const targetUrl = `${config.baseUrl}/get/${encodeURIComponent(`gw:l1:${cacheKey}`)}`;
    const res = await fetchUpstashWithTimeout(targetUrl, {
      method: "GET",
      headers: {
        Authorization: `Bearer ${config.token}`,
      },
    });
    if (!res.ok) {
      await res.body?.cancel().catch(() => {});
      return null;
    }

    const body = (await res.json()) as { result?: unknown };
    if (typeof body?.result !== "string" || body.result.length === 0) {
      return null;
    }

    const parsed = JSON.parse(body.result) as unknown;
    if (!isValidCachedPayload(parsed, cacheKey, tenantId, nowSec)) {
      return null;
    }

    return {
      cacheKey: parsed.cacheKey,
      tenantId: parsed.tenantId,
      vectorId: typeof parsed.vectorId === "string" ? parsed.vectorId : null,
      modelUsed: parsed.modelUsed,
      provider: parsed.provider,
      responseJson: parsed.responseJson,
      promptTokens: Number(parsed.promptTokens ?? 0),
      completionTokens: Number(parsed.completionTokens ?? 0),
      expiresAt: parsed.expiresAt,
    };
  } catch {
    // Upstash is an optional accelerator; degrade safely to D1 on any error/timeout.
    return null;
  }
}

async function storeUpstashCache(
  env: Env,
  payload: CachedCompletionPayload,
  ttlSec: number,
): Promise<void> {
  try {
    const config = getUpstashConfig(env);
    if (!config) {
      return;
    }

    const redisKey = `gw:l1:${payload.cacheKey}`;
    const serialized = JSON.stringify(payload);
    const res = await fetchUpstashWithTimeout(config.baseUrl, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${config.token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(["SETEX", redisKey, ttlSec, serialized]),
    });
    await res.body?.cancel().catch(() => {});
  } catch {
    // Best-effort accelerator write; D1 remains the authoritative L1 store.
  }
}

/**
 * Deletes L1 exact-cache keys (`gw:l1:<key>`) from optional Upstash Redis in
 * bounded `DEL` command chunks using SSRF validation, `redirect: "error"`, and
 * an `800ms` timeout. Best-effort no-op when Upstash is unconfigured or errors.
 */
export async function deleteUpstashCacheKeys(
  env: Env,
  cacheKeys: string[],
): Promise<void> {
  const seen = new Set<string>();
  const uniqueKeys: string[] = [];
  for (const key of cacheKeys) {
    if (typeof key === "string" && key.length > 0 && !seen.has(key)) {
      seen.add(key);
      uniqueKeys.push(key);
    }
  }
  if (uniqueKeys.length === 0) {
    return;
  }

  try {
    const config = getUpstashConfig(env);
    if (!config) {
      return;
    }

    for (let i = 0; i < uniqueKeys.length; i += UPSTASH_DELETE_CHUNK_SIZE) {
      const chunk = uniqueKeys.slice(i, i + UPSTASH_DELETE_CHUNK_SIZE);
      const redisKeys = chunk.map((key) => `gw:l1:${key}`);
      const res = await fetchUpstashWithTimeout(config.baseUrl, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${config.token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(["DEL", ...redisKeys]),
      });
      await res.body?.cancel().catch(() => {});
    }
  } catch {
    // Best-effort Upstash purge; D1 purge remains authoritative.
  }
}

function extractAssistantContent(parsedCompletion: Record<string, unknown>): string | null {
  if (!Array.isArray(parsedCompletion.choices)) {
    return null;
  }
  const firstChoice = parsedCompletion.choices[0];
  if (!isPlainObject(firstChoice) || !isPlainObject(firstChoice.message)) {
    return null;
  }
  return typeof firstChoice.message.content === "string"
    ? firstChoice.message.content
    : null;
}

/**
 * Evaluates whether a chat completion request may read/write L1 Exact Cache
 * and L2 Semantic Cache based on temperature, `n`, cache headers, and privacy.
 */
export function evaluateCacheability(
  req: Request,
  body: ChatCompletionRequest,
  auth: AuthContext,
): CacheDecision {
  const cacheHeader = req.headers.get("x-gw-cache")?.trim().toLowerCase() ?? "";
  const cacheControlHeader = req.headers.get("cache-control") ?? "";
  const hasNoStoreDirective = cacheControlHeader
    .split(",")
    .some((directive) => directive.trim().toLowerCase() === "no-store");
  const bodyCache =
    typeof body.cache === "string" ? body.cache.trim().toLowerCase() : "";
  const privacyHeader =
    req.headers.get("x-data-privacy")?.trim().toLowerCase() ?? "";

  const isTempUncacheable =
    body.temperature !== undefined &&
    (!Number.isFinite(body.temperature) ||
      body.temperature < 0 ||
      body.temperature > 0.05);
  const isMultiN = body.n !== undefined && body.n !== 1;
  const isBypass =
    cacheHeader === "bypass" ||
    hasNoStoreDirective ||
    bodyCache === "bypass";
  const isStrictPrivacy =
    privacyHeader === "strict" || auth.privacyMode === "strict";
  const hasNonCanonicalModifier = NON_CANONICAL_MODIFIERS.some(
    (field) => body[field] !== undefined && body[field] !== null,
  );
  const hasConflictingMaxTokens =
    body.max_completion_tokens !== undefined &&
    body.max_completion_tokens !== null &&
    body.max_tokens !== undefined &&
    body.max_tokens !== null &&
    body.max_completion_tokens !== body.max_tokens;

  if (
    isTempUncacheable ||
    isMultiN ||
    isBypass ||
    isStrictPrivacy ||
    hasNonCanonicalModifier ||
    hasConflictingMaxTokens
  ) {
    return {
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    };
  }

  if (cacheHeader === "exact-only" || bodyCache === "exact-only") {
    return {
      allowRead: true,
      allowWrite: true,
      allowSemantic: false,
      cacheControl: "exact-only",
    };
  }

  return {
    allowRead: true,
    allowWrite: true,
    allowSemantic: true,
    cacheControl: "default",
  };
}

export function buildRecordCacheHitStatement(
  db: D1Database,
  cacheKey: string,
  tenantId: string,
): D1PreparedStatement {
  return db
    .prepare(
      "UPDATE exact_cache SET hit_count = hit_count + 1 WHERE cache_key = ?1 AND tenant_id = ?2",
    )
    .bind(cacheKey, tenantId);
}

function recordCacheHit(
  env: Env,
  cacheKey: string,
  tenantId: string,
  ctx?: ExecutionContext,
): Promise<void> {
  const update = buildRecordCacheHitStatement(env.DB, cacheKey, tenantId)
    .run()
    .then(() => undefined)
    .catch(() => undefined);

  if (ctx) {
    ctx.waitUntil(update);
    return Promise.resolve();
  }
  return update;
}

function hasConfiguredUpstash(env: Env): boolean {
  try {
    return getUpstashConfig(env) !== null;
  } catch {
    return false;
  }
}

export interface LookupExactCacheOptions {
  deferHitRecord?: boolean;
  useL0?: boolean;
}

function rowToCachedPayload(row: ExactCacheRow): CachedCompletionPayload {
  return {
    cacheKey: row.cache_key,
    tenantId: row.tenant_id,
    vectorId: row.vector_id ?? null,
    modelUsed: row.model_used,
    provider: row.provider,
    responseJson: row.response_json,
    promptTokens: Number(row.prompt_tokens ?? 0),
    completionTokens: Number(row.completion_tokens ?? 0),
    expiresAt: Number(row.expires_at),
  };
}

/**
 * Looks up an exact L1 cache entry, checking optional Isolate L0 RAM, optional
 * Upstash Redis (`<= 800ms` timeout), and falling back cleanly to D1.
 */
export async function lookupExactCache(
  env: Env,
  cacheKey: string,
  tenantId: string,
  nowSec: number,
  ctx?: ExecutionContext,
  opts?: LookupExactCacheOptions,
): Promise<CachedCompletionPayload | null> {
  const shouldCheckL0 =
    opts?.useL0 === true ||
    (opts?.useL0 !== false && !hasConfiguredUpstash(env));

  if (shouldCheckL0) {
    const l0Hit = lookupL0Cache(env.DB, cacheKey, tenantId, nowSec);
    if (l0Hit) {
      if (!opts?.deferHitRecord) {
        await recordCacheHit(env, cacheKey, tenantId, ctx);
      }
      return l0Hit.payload;
    }
  }

  const upstashHit = await lookupUpstashCache(env, cacheKey, tenantId, nowSec);
  if (upstashHit) {
    if (opts?.useL0 !== false) {
      setL0Cache(env.DB, upstashHit);
    }
    if (!opts?.deferHitRecord) {
      await recordCacheHit(env, cacheKey, tenantId, ctx);
    }
    return upstashHit;
  }

  const row = await env.DB.prepare(
    `SELECT cache_key, tenant_id, vector_id, model_used, provider,
            response_json, prompt_tokens, completion_tokens, expires_at
     FROM exact_cache
     WHERE cache_key = ?1 AND tenant_id = ?2 AND expires_at > ?3
     LIMIT 1`,
  )
    .bind(cacheKey, tenantId, nowSec)
    .first<ExactCacheRow>();

  if (!row) {
    return null;
  }

  const payload = rowToCachedPayload(row);
  if (opts?.useL0 !== false) {
    setL0Cache(env.DB, payload);
  }
  if (!opts?.deferHitRecord) {
    await recordCacheHit(env, cacheKey, tenantId, ctx);
  }

  return payload;
}

/**
 * Batch-resolves ordered candidate `cache_key`s from Upstash (when configured)
 * and a single D1 `WHERE cache_key IN (...)` query, returning the first
 * non-expired match in candidate priority order.
 */
export async function lookupExactCacheBatch(
  env: Env,
  orderedKeys: string[],
  tenantId: string,
  nowSec: number,
  ctx?: ExecutionContext,
): Promise<CachedCompletionPayload | null> {
  if (orderedKeys.length === 0) {
    return null;
  }
  for (const key of orderedKeys) {
    const l0Hit = lookupL0Cache(env.DB, key, tenantId, nowSec);
    if (l0Hit) {
      await recordCacheHit(env, l0Hit.payload.cacheKey, tenantId, ctx);
      return l0Hit.payload;
    }
  }
  if (orderedKeys.length === 1) {
    return lookupExactCache(env, orderedKeys[0], tenantId, nowSec, ctx);
  }

  let hasUpstash = false;
  try {
    hasUpstash = getUpstashConfig(env) !== null;
  } catch {
    hasUpstash = false;
  }

  if (hasUpstash) {
    const upstashHits = await Promise.all(
      orderedKeys.map((key) => lookupUpstashCache(env, key, tenantId, nowSec)),
    );
    for (const hit of upstashHits) {
      if (hit) {
        await recordCacheHit(env, hit.cacheKey, tenantId, ctx);
        return hit;
      }
    }
  }

  const uniqueKeys: string[] = [];
  const seen = new Set<string>();
  for (const key of orderedKeys) {
    if (!seen.has(key)) {
      seen.add(key);
      uniqueKeys.push(key);
    }
  }

  const placeholders = uniqueKeys.map((_, idx) => `?${idx + 3}`).join(", ");
  const queryResult = await env.DB.prepare(
    `SELECT cache_key, tenant_id, vector_id, model_used, provider,
            response_json, prompt_tokens, completion_tokens, expires_at
     FROM exact_cache
     WHERE tenant_id = ?1 AND expires_at > ?2 AND cache_key IN (${placeholders})`,
  )
    .bind(tenantId, nowSec, ...uniqueKeys)
    .all<ExactCacheRow>();

  const rows = queryResult.results ?? [];
  if (rows.length === 0) {
    return null;
  }

  const byKey = new Map<string, ExactCacheRow>();
  for (const row of rows) {
    byKey.set(row.cache_key, row);
  }

  for (const key of orderedKeys) {
    const matched = byKey.get(key);
    if (matched) {
      await recordCacheHit(env, matched.cache_key, tenantId, ctx);
      return rowToCachedPayload(matched);
    }
  }

  return null;
}

export interface PreparedExactCacheWrite {
  payload: CachedCompletionPayload;
  jsonBytes: Uint8Array;
  nowSec: number;
  effectiveTtlSec: number;
  startedPurgeEpoch?: number;
}

/**
 * Synchronously validates payload size (`<= 32 KB`), JSON well-formedness,
 * decision feedback flags, and optional `json_schema` conformance, producing a
 * ready-to-cache L0/Singleflight payload without waiting on D1/Upstash network I/O.
 */
export function prepareExactCacheWrite(
  entry: StoreExactCacheInput,
): PreparedExactCacheWrite | null {
  if (typeof entry.responseJson !== "string" || entry.responseJson.length === 0) {
    return null;
  }
  const byteLength =
    typeof entry.byteLength === "number" && Number.isFinite(entry.byteLength)
      ? entry.byteLength
      : utf8ByteLength(entry.responseJson);
  if (byteLength > MAX_CACHE_RESPONSE_BYTES) {
    return null;
  }

  let parsedResponse: unknown = entry.parsedResponse;
  if (parsedResponse === undefined) {
    try {
      parsedResponse = JSON.parse(entry.responseJson);
    } catch {
      return null;
    }
  }
  if (
    !isPlainObject(parsedResponse) ||
    parsedResponse.error !== undefined ||
    (!Array.isArray(parsedResponse.choices) &&
      !isPlainObject(parsedResponse.answers))
  ) {
    return null;
  }

  if (
    !Array.isArray(parsedResponse.choices) &&
    isPlainObject(parsedResponse.answers)
  ) {
    const promptFeedback = parsedResponse.prompt_feedback;
    if (isPlainObject(promptFeedback)) {
      const reason =
        typeof promptFeedback.block_reason === "string"
          ? promptFeedback.block_reason
          : typeof promptFeedback.blockReason === "string"
            ? promptFeedback.blockReason
            : "";
      if (reason.trim().length > 0) {
        return null;
      }
    }
    if (Object.keys(parsedResponse.answers).length === 0) {
      return null;
    }
  }

  const schema = extractJsonSchemaFromResponseFormat(entry.responseFormat);
  if (schema !== null) {
    let targetForValidation: unknown = parsedResponse;
    if (Array.isArray(parsedResponse.choices)) {
      const content = extractAssistantContent(parsedResponse);
      if (content === null) {
        return null;
      }
      try {
        targetForValidation = JSON.parse(content);
      } catch {
        return null;
      }
    }
    const validation = validateJsonAgainstSchema(targetForValidation, schema);
    if (!validation.valid) {
      return null;
    }
  }

  const nowSec =
    typeof entry.nowSec === "number" && Number.isFinite(entry.nowSec)
      ? Math.floor(entry.nowSec)
      : Math.floor(Date.now() / 1000);
  const ttlSec =
    typeof entry.ttlSec === "number" &&
    Number.isFinite(entry.ttlSec) &&
    entry.ttlSec > 0
      ? Math.floor(entry.ttlSec)
      : DEFAULT_EXACT_CACHE_TTL_SEC;
  const expiresAt =
    typeof entry.expiresAt === "number" && Number.isFinite(entry.expiresAt)
      ? Math.floor(entry.expiresAt)
      : nowSec + ttlSec;

  const vectorId = entry.vectorId ?? null;
  const promptTokens = Math.max(0, Math.floor(entry.promptTokens || 0));
  const completionTokens = Math.max(0, Math.floor(entry.completionTokens || 0));
  const effectiveTtlSec = Math.max(1, expiresAt - nowSec);
  const payload: CachedCompletionPayload = {
    cacheKey: entry.cacheKey,
    tenantId: entry.tenantId,
    vectorId,
    modelUsed: entry.modelUsed,
    provider: entry.provider,
    responseJson: entry.responseJson,
    promptTokens,
    completionTokens,
    expiresAt,
  };
  const jsonBytes = entry.prebuiltJsonBytes ?? TEXT_ENCODER.encode(entry.responseJson);
  return {
    payload,
    jsonBytes,
    nowSec,
    effectiveTtlSec,
    startedPurgeEpoch: entry.startedPurgeEpoch,
  };
}

/**
 * Persists a pre-validated cache write to D1 (`exact_cache`) and Upstash (if configured),
 * aborting safely if a cache purge occurred after the upstream call started.
 */
export async function persistPreparedExactCache(
  env: Env,
  prepared: PreparedExactCacheWrite,
): Promise<boolean> {
  if (
    prepared.startedPurgeEpoch !== undefined &&
    getCachePurgeEpoch(env.DB) !== prepared.startedPurgeEpoch
  ) {
    return false;
  }
  const { payload, nowSec, effectiveTtlSec } = prepared;
  const d1Write = env.DB.prepare(
    `INSERT INTO exact_cache (
       cache_key, tenant_id, vector_id, model_used, provider,
       response_json, prompt_tokens, completion_tokens,
       hit_count, created_at, expires_at
     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 0, ?9, ?10)
     ON CONFLICT(cache_key) DO UPDATE SET
       tenant_id = excluded.tenant_id,
       vector_id = COALESCE(excluded.vector_id, exact_cache.vector_id),
       model_used = excluded.model_used,
       provider = excluded.provider,
       response_json = excluded.response_json,
       prompt_tokens = excluded.prompt_tokens,
       completion_tokens = excluded.completion_tokens,
       expires_at = excluded.expires_at`,
  )
    .bind(
      payload.cacheKey,
      payload.tenantId,
      payload.vectorId,
      payload.modelUsed,
      payload.provider,
      payload.responseJson,
      payload.promptTokens,
      payload.completionTokens,
      nowSec,
      payload.expiresAt,
    )
    .run();

  await Promise.all([
    d1Write,
    storeUpstashCache(env, payload, effectiveTtlSec),
  ]);

  if (
    prepared.startedPurgeEpoch === undefined ||
    getCachePurgeEpoch(env.DB) === prepared.startedPurgeEpoch
  ) {
    setL0Cache(env.DB, payload, Date.now(), prepared.jsonBytes);
  }
  return true;
}

/**
 * Validates payload size (`<= 32 KB`), JSON well-formedness, and optional
 * `json_schema` conformance before writing an L1 cache entry to D1 and Upstash.
 */
export async function storeExactCache(
  env: Env,
  entry: StoreExactCacheInput,
): Promise<boolean> {
  const prepared = prepareExactCacheWrite(entry);
  if (!prepared) {
    return false;
  }
  return persistPreparedExactCache(env, prepared);
}

function synthesizeCacheHitSse(
  cached: CachedCompletionPayload,
  requestId: string,
  fallbackCreatedSec = Math.floor(Date.now() / 1000),
): string {
  let parsed: Record<string, unknown> = {};
  try {
    const maybe = JSON.parse(cached.responseJson) as unknown;
    if (isPlainObject(maybe)) {
      parsed = maybe;
    }
  } catch {
    parsed = {};
  }

  const completionId =
    typeof parsed.id === "string" ? parsed.id : `chatcmpl-${requestId}`;
  const createdSec =
    typeof parsed.created === "number" && Number.isFinite(parsed.created)
      ? Math.floor(parsed.created)
      : fallbackCreatedSec;

  const firstChoice =
    Array.isArray(parsed.choices) && isPlainObject(parsed.choices[0])
      ? parsed.choices[0]
      : undefined;
  const message =
    firstChoice && isPlainObject(firstChoice.message) ? firstChoice.message : {};
  const finishReason =
    firstChoice && typeof firstChoice.finish_reason === "string"
      ? firstChoice.finish_reason
      : Array.isArray(message.tool_calls) && message.tool_calls.length > 0
        ? "tool_calls"
        : "stop";

  const delta: Record<string, unknown> = {
    role: typeof message.role === "string" ? message.role : "assistant",
  };
  if (message.content !== undefined && message.content !== null) {
    delta.content = message.content;
  }
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    delta.tool_calls = message.tool_calls.map((tc, i) =>
      isPlainObject(tc) && tc.index === undefined
        ? { index: i, ...tc }
        : tc,
    );
  }

  const frames: string[] = [
    `data: ${JSON.stringify({
      id: completionId,
      object: "chat.completion.chunk",
      created: createdSec,
      model: cached.modelUsed,
      choices: [{ index: 0, delta, finish_reason: null }],
    })}\n\n`,
    `data: ${JSON.stringify({
      id: completionId,
      object: "chat.completion.chunk",
      created: createdSec,
      model: cached.modelUsed,
      choices: [{ index: 0, delta: {}, finish_reason: finishReason }],
    })}\n\n`,
  ];

  const usage = isPlainObject(parsed.usage)
    ? parsed.usage
    : cached.promptTokens > 0 || cached.completionTokens > 0
      ? {
          prompt_tokens: cached.promptTokens,
          completion_tokens: cached.completionTokens,
          total_tokens: cached.promptTokens + cached.completionTokens,
        }
      : null;

  if (usage) {
    frames.push(
      `data: ${JSON.stringify({
        id: completionId,
        object: "chat.completion.chunk",
        created: createdSec,
        model: cached.modelUsed,
        choices: [],
        usage,
      })}\n\n`,
    );
  }

  frames.push("data: [DONE]\n\n");
  return frames.join("");
}

function buildCacheHitHeaders(
  cached: CachedCompletionPayload,
  isStream: boolean,
  cacheStatus: "HIT-L1" | "HIT-L2",
  requestId: string,
  promptRef: string | null,
  experimentRef: string | null,
  ttftMs: number,
): Headers {
  const headers = new Headers({
    "Content-Type": isStream
      ? "text/event-stream; charset=utf-8"
      : "application/json; charset=utf-8",
    "X-GW-Request-Id": requestId,
    "X-GW-Provider": "cache",
    "X-GW-Model-Used": cached.modelUsed,
    "X-GW-Cache-Status": cacheStatus,
    "X-GW-TTFT-Ms": String(Math.max(0, Math.round(ttftMs))),
  });
  if (promptRef) {
    headers.set("X-GW-Prompt-Version", promptRef);
  }
  if (experimentRef) {
    headers.set("X-GW-Experiment", experimentRef);
  }
  if (isStream) {
    headers.set("Cache-Control", "no-cache");
  }
  return headers;
}

/**
 * Builds an OpenAI-compatible JSON or synthesized SSE response from an L0
 * cache entry using pre-encoded `Uint8Array` buffers (lazily encoding `sseBytes`).
 */
export function buildCacheHitResponseFromL0(
  db: D1Database | undefined,
  entry: L0CacheEntry,
  isStream: boolean,
  cacheStatus: "HIT-L1" | "HIT-L2",
  requestId: string,
  _routeMode: string,
  promptRef: string | null,
  experimentRef: string | null,
  ttftMs = 0,
): Response {
  const headers = buildCacheHitHeaders(
    entry.payload,
    isStream,
    cacheStatus,
    requestId,
    promptRef,
    experimentRef,
    ttftMs,
  );
  if (!isStream) {
    return new Response(entry.jsonBytes, { status: 200, headers });
  }
  if (!entry.sseBytes) {
    const sseText = synthesizeCacheHitSse(
      entry.payload,
      requestId,
      Math.floor(entry.cachedAtMs / 1000),
    );
    const sseBytes = TEXT_ENCODER.encode(sseText);
    if (db && entry.jsonBytes.byteLength + sseBytes.byteLength <= L0_MAX_BYTES) {
      const store = l0CacheByDb.get(db);
      const mapKey = l0EntryKey(entry.payload.tenantId, entry.payload.cacheKey);
      if (store && store.entries.get(mapKey) === entry) {
        entry.sseBytes = sseBytes;
        store.totalBytes += sseBytes.byteLength;
        evictL0Overflow(store);
      }
    }
    return new Response(entry.sseBytes ?? sseBytes, { status: 200, headers });
  }
  return new Response(entry.sseBytes, { status: 200, headers });
}

/**
 * Builds an OpenAI-compatible JSON or synthesized SSE response for a cached
 * completion (`HIT-L1` or `HIT-L2`) with diagnostic gateway headers.
 */
export function buildCacheHitResponse(
  cached: CachedCompletionPayload,
  isStream: boolean,
  cacheStatus: "HIT-L1" | "HIT-L2",
  requestId: string,
  _routeMode: string,
  promptRef: string | null,
  experimentRef: string | null,
  ttftMs = 0,
): Response {
  const headers = buildCacheHitHeaders(
    cached,
    isStream,
    cacheStatus,
    requestId,
    promptRef,
    experimentRef,
    ttftMs,
  );

  if (!isStream) {
    return new Response(cached.responseJson, { status: 200, headers });
  }

  return new Response(synthesizeCacheHitSse(cached, requestId), {
    status: 200,
    headers,
  });
}
