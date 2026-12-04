import { recordProviderOutcome } from "./circuit-breaker";
import { exportLlmopsTelemetryWaitUntil } from "./llmops";
import { recordActualTokens, recordShadowCost } from "./ratelimit";
import type {
  AuthContext,
  CacheStatus,
  Env,
  ProviderId,
  RouteMode,
} from "./types";

export interface FailedAttempt {
  provider: ProviderId;
  errorCode: string;
  retryAfterSec: number | null;
}

export interface TelemetryRecord {
  requestId: string;
  routeMode: RouteMode | string;
  provider: ProviderId | "cache" | "none";
  modelUsed: string;
  promptRef: string | null;
  experimentRef: string | null;
  sessionId?: string | null;
  cacheStatus: CacheStatus;
  statusCode: number;
  errorCode: string | null;
  ttftMs: number | null;
  totalMs: number;
  promptTokens: number;
  completionTokens: number;
  estimatedCostUsd: number;
  ok: boolean;
  createdAtSec: number;
  failedAttempts: FailedAttempt[];
  privacyStrict?: boolean;
  inputPreview?: string | null;
  outputPreview?: string | null;
}

function parseSampleRate(raw: string | undefined, fallback: number): number {
  if (typeof raw !== "string") {
    return fallback;
  }
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < 0) {
    return fallback;
  }
  return Math.min(parsed, 1);
}

function utcBucketHour(createdAtSec: number): string {
  const safeTs = Number.isFinite(createdAtSec)
    ? Math.floor(createdAtSec)
    : Math.floor(Date.now() / 1000);
  return new Date(safeTs * 1000).toISOString().slice(0, 13);
}

/**
 * Persists request telemetry (`request_logs`, `hourly_rollups`, circuit-breaker
 * outcomes, and actual TPM counters) without ever throwing to callers.
 */
export async function writeTelemetryNow(
  env: Env,
  auth: AuthContext,
  record: TelemetryRecord,
): Promise<void> {
  const tasks: Promise<unknown>[] = [];

  const detailRate = parseSampleRate(env.DETAIL_LOG_SAMPLE_RATE, 1.0);
  if (detailRate >= 1 || Math.random() < detailRate) {
    tasks.push(
      env.DB.prepare(
        `INSERT OR IGNORE INTO request_logs (
           id, tenant_id, api_key_id, route_mode, provider, model_used,
           prompt_ref, experiment_ref, cache_status, status_code, error_code,
           ttft_ms, total_ms, prompt_tokens, completion_tokens,
           estimated_cost_usd, created_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)`,
      )
        .bind(
          record.requestId,
          auth.tenantId,
          auth.apiKeyId,
          record.routeMode,
          record.provider,
          record.modelUsed,
          record.promptRef,
          record.experimentRef,
          record.cacheStatus,
          record.statusCode,
          record.errorCode,
          record.ttftMs,
          record.totalMs,
          record.promptTokens,
          record.completionTokens,
          record.estimatedCostUsd,
          record.createdAtSec,
        )
        .run(),
    );
  }

  const telemetryRate = parseSampleRate(env.TELEMETRY_SAMPLE_RATE, 1.0);
  if (telemetryRate >= 1 || Math.random() < telemetryRate) {
    const errorCount =
      !record.ok || record.statusCode >= 400 || record.errorCode !== null
        ? 1
        : 0;
    const totalTokens = Math.max(
      0,
      record.promptTokens + record.completionTokens,
    );

    tasks.push(
      env.DB.prepare(
        `INSERT INTO hourly_rollups (
           bucket_hour, provider, cache_status,
           req_count, error_count, sum_ttft_ms, sum_total_ms, sum_tokens
         ) VALUES (?1, ?2, ?3, 1, ?4, ?5, ?6, ?7)
         ON CONFLICT(bucket_hour, provider, cache_status) DO UPDATE SET
           req_count = req_count + 1,
           error_count = error_count + excluded.error_count,
           sum_ttft_ms = sum_ttft_ms + excluded.sum_ttft_ms,
           sum_total_ms = sum_total_ms + excluded.sum_total_ms,
           sum_tokens = sum_tokens + excluded.sum_tokens`,
      )
        .bind(
          utcBucketHour(record.createdAtSec),
          record.provider,
          record.cacheStatus,
          errorCount,
          record.ttftMs ?? 0,
          record.totalMs,
          totalTokens,
        )
        .run(),
    );
  }

  for (const failed of record.failedAttempts) {
    if (failed.errorCode === "http_400" || failed.errorCode === "http_422") {
      continue;
    }
    tasks.push(
      recordProviderOutcome(
        env.DB,
        failed.provider,
        false,
        null,
        failed.errorCode,
        failed.retryAfterSec,
        record.createdAtSec,
      ),
    );
  }

  const totalTokens = Math.max(0, record.promptTokens + record.completionTokens);

  if (record.ok && record.provider !== "none" && record.provider !== "cache") {
    tasks.push(
      recordProviderOutcome(
        env.DB,
        record.provider,
        true,
        record.ttftMs,
        null,
        null,
        record.createdAtSec,
        totalTokens,
      ),
    );
  }

  if (
    record.ok &&
    totalTokens > 0 &&
    record.provider !== "cache" &&
    record.provider !== "none"
  ) {
    tasks.push(
      recordActualTokens(
        env.DB,
        auth,
        totalTokens,
        record.estimatedCostUsd,
        record.createdAtSec,
      ),
    );
  }

  if (
    record.ok &&
    record.estimatedCostUsd > 0 &&
    record.provider !== "cache" &&
    record.provider !== "none"
  ) {
    tasks.push(
      recordShadowCost(
        env.DB,
        auth.tenantId,
        record.estimatedCostUsd,
        record.createdAtSec,
      ),
    );
  }

  tasks.push(exportLlmopsTelemetryWaitUntil(env, auth, record));

  await Promise.allSettled(tasks);
}

/**
 * Schedules `writeTelemetryNow` inside `ctx.waitUntil` with `Promise.allSettled`
 * isolation so telemetry failures never reject or break responses.
 */
export function writeTelemetryWaitUntil(
  ctx: ExecutionContext,
  env: Env,
  auth: AuthContext,
  record: TelemetryRecord,
): void {
  const promise = writeTelemetryNow(env, auth, record).catch(() => {});
  ctx.waitUntil(promise);
}
