import { emitIncidentWebhook } from "./admin-ops";
import {
  buildProviderOutcomeFailureStatement,
  buildProviderOutcomeSuccessStatement,
  recordIsolateProviderSignal,
  updateHealthCacheFromRow,
} from "./circuit-breaker";
import {
  STRICT_PRIVACY_PLACEHOLDER,
  exportLlmopsTelemetryWaitUntil,
  isLlmopsConfigured,
} from "./llmops";
import {
  buildRecordActualTokensStatement,
  buildRecordShadowCostStatement,
} from "./ratelimit";
import { markModalWarmInIsolate } from "./router";
import { getUtcHourBucketIso } from "./utils";
import type {
  AuthContext,
  CacheStatus,
  Env,
  ProviderHealthRow,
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
  buildInputPreview?: () => string | null;
  buildOutputPreview?: () => string | null;
  preScrubbed?: boolean;
  inputPreviewPreScrubbed?: boolean;
  outputPreviewPreScrubbed?: boolean;
  semanticTopScore?: number | null;
  hedgedWinner?: "primary" | "secondary" | null;
  chargeTokensAndCost?: boolean;
  extraDbStatements?: D1PreparedStatement[];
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

/**
 * Persists request telemetry (`request_logs`, `hourly_rollups`, circuit-breaker
 * outcomes, and actual TPM/cost counters) in a batched D1 round-trip without
 * ever throwing to callers.
 */
export async function writeTelemetryNow(
  env: Env,
  auth: AuthContext,
  record: TelemetryRecord,
): Promise<void> {
  const dbStatements: D1PreparedStatement[] = [];
  const tasks: Promise<unknown>[] = [];

  const totalTokens = Math.max(0, record.promptTokens + record.completionTokens);
  const errorCount =
    !record.ok || record.statusCode >= 400 || record.errorCode !== null ? 1 : 0;
  const forceSampleForAnomaly = errorCount > 0 || record.totalMs >= 5000;

  const detailRate = parseSampleRate(env.DETAIL_LOG_SAMPLE_RATE, 1.0);
  if (forceSampleForAnomaly || detailRate >= 1 || Math.random() < detailRate) {
    dbStatements.push(
      env.DB.prepare(
        `INSERT OR IGNORE INTO request_logs (
           id, tenant_id, api_key_id, route_mode, provider, model_used,
           prompt_ref, experiment_ref, cache_status, status_code, error_code,
           ttft_ms, total_ms, prompt_tokens, completion_tokens,
           estimated_cost_usd, created_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)`,
      ).bind(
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
      ),
    );
  }

  const telemetryRate = parseSampleRate(env.TELEMETRY_SAMPLE_RATE, 1.0);
  if (forceSampleForAnomaly || telemetryRate >= 1 || Math.random() < telemetryRate) {
    if (env.ANALYTICS) {
      try {
        env.ANALYTICS.writeDataPoint({
          indexes: [auth.tenantId],
          blobs: [
            record.provider,
            record.modelUsed,
            record.cacheStatus,
            record.routeMode,
            record.errorCode ?? "",
            record.promptRef ?? "",
            record.experimentRef ?? "",
          ],
          doubles: [
            record.statusCode,
            record.ttftMs ?? 0,
            record.totalMs,
            record.promptTokens,
            record.completionTokens,
            record.estimatedCostUsd,
            errorCount,
          ],
        });
      } catch {
        // Best-effort Analytics Engine emission; never disrupt telemetry.
      }
    }
    if (env.ENABLE_D1_HOURLY_ROLLUPS !== "false") {
      dbStatements.push(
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
        ).bind(
          getUtcHourBucketIso(record.createdAtSec),
          record.provider,
          record.cacheStatus,
          errorCount,
          record.ttftMs ?? 0,
          record.totalMs,
          totalTokens,
        ),
      );
    }
  }

  const failureOutcomeStatements: Array<{ idx: number; provider: ProviderId }> = [];
  for (const failed of record.failedAttempts) {
    if (failed.errorCode === "http_400" || failed.errorCode === "http_422") {
      continue;
    }
    recordIsolateProviderSignal(env.DB, failed.provider, { ok: false });
    failureOutcomeStatements.push({
      idx: dbStatements.length,
      provider: failed.provider,
    });
    dbStatements.push(
      buildProviderOutcomeFailureStatement(
        env.DB,
        failed.provider,
        failed.errorCode,
        failed.retryAfterSec,
        record.createdAtSec,
      ),
    );
  }

  let successOutcomeStmtIdx = -1;
  let successProvider: ProviderId | null = null;

  if (record.ok && record.provider !== "none" && record.provider !== "cache") {
    recordIsolateProviderSignal(env.DB, record.provider, {
      ok: true,
      ttftMs: record.ttftMs,
    });
    const refreshModalWarm =
      record.routeMode === "auto:distilled" || record.routeMode === "explicit";
    successOutcomeStmtIdx = dbStatements.length;
    successProvider = record.provider;
    dbStatements.push(
      buildProviderOutcomeSuccessStatement(
        env.DB,
        record.provider,
        record.ttftMs,
        record.createdAtSec,
        totalTokens,
        refreshModalWarm,
      ),
    );
    if (record.provider === "modal-vllm" && refreshModalWarm) {
      markModalWarmInIsolate(env);
    }
  }

  const shouldChargeTokensAndCost = Boolean(record.ok || record.chargeTokensAndCost);

  if (
    shouldChargeTokensAndCost &&
    totalTokens > 0 &&
    record.provider !== "cache" &&
    record.provider !== "none"
  ) {
    const tpmStmt = buildRecordActualTokensStatement(
      env.DB,
      auth,
      totalTokens,
      record.createdAtSec,
    );
    if (tpmStmt) {
      dbStatements.push(tpmStmt);
    }
  }

  if (
    shouldChargeTokensAndCost &&
    record.estimatedCostUsd > 0 &&
    record.provider !== "cache" &&
    record.provider !== "none"
  ) {
    const costStmt = buildRecordShadowCostStatement(
      env.DB,
      auth.tenantId,
      record.estimatedCostUsd,
      record.createdAtSec,
    );
    if (costStmt) {
      dbStatements.push(costStmt);
    }
  }

  if (record.extraDbStatements && record.extraDbStatements.length > 0) {
    for (const stmt of record.extraDbStatements) {
      dbStatements.push(stmt);
    }
  }

  if (dbStatements.length > 0) {
    tasks.push(
      env.DB.batch(dbStatements).then((results) => {
        const webhookPromises: Promise<boolean>[] = [];
        for (const item of failureOutcomeStatements) {
          const row = results[item.idx]?.results?.[0] as
            | ProviderHealthRow
            | undefined;
          updateHealthCacheFromRow(env.DB, item.provider, row);
          if (row && row.circuit_state === "OPEN") {
            webhookPromises.push(
              emitIncidentWebhook(env, {
                severity: "warning",
                eventType: "circuit_open",
                provider: item.provider,
                message: `Circuit breaker opened for ${item.provider} (${row.last_error_code ?? "failure"}, failures=${row.consecutive_failures})`,
              }),
            );
          }
        }
        if (successOutcomeStmtIdx !== -1 && successProvider !== null) {
          const row = results[successOutcomeStmtIdx]?.results?.[0] as
            | ProviderHealthRow
            | undefined;
          updateHealthCacheFromRow(env.DB, successProvider, row);
        }
        if (webhookPromises.length > 0) {
          return Promise.allSettled(webhookPromises);
        }
        return undefined;
      }),
    );
  }

  const llmopsActive = isLlmopsConfigured(env);
  if (llmopsActive) {
    const isStrict =
      Boolean(record.privacyStrict) || auth.privacyMode === "strict";
    let exportRecord = record;
    if (
      (record.inputPreview === undefined && record.buildInputPreview) ||
      (record.outputPreview === undefined && record.buildOutputPreview)
    ) {
      exportRecord = { ...record };
      if (exportRecord.inputPreview === undefined && exportRecord.buildInputPreview) {
        exportRecord.inputPreview = isStrict
          ? STRICT_PRIVACY_PLACEHOLDER
          : exportRecord.buildInputPreview();
        exportRecord.inputPreviewPreScrubbed = true;
      }
      if (exportRecord.outputPreview === undefined && exportRecord.buildOutputPreview) {
        exportRecord.outputPreview = isStrict
          ? STRICT_PRIVACY_PLACEHOLDER
          : exportRecord.buildOutputPreview();
      }
    }
    tasks.push(exportLlmopsTelemetryWaitUntil(env, auth, exportRecord));
  }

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
