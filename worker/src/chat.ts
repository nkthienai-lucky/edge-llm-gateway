import { ALL_PROVIDER_IDS, loadProviderHealth } from "./circuit-breaker";
import { GatewayError, parseJsonBody } from "./errors";
import { checkAndIncrementRateLimit } from "./ratelimit";
import {
  defaultModelForProvider,
  isProviderConfigured,
  resolveRoutingContext,
  selectCandidates,
} from "./router";
import { GatewayFailoverError, executeWithFailover } from "./stream";
import { writeTelemetryNow, type TelemetryRecord } from "./telemetry";
import type {
  AuthContext,
  CacheStatus,
  ChatCompletionRequest,
  Env,
} from "./types";

const DEFAULT_MAX_REQUEST_BYTES = 65536;
const DEFAULT_TTFT_TIMEOUT_MS = 8000;
const MODAL_DEFAULT_TTFT_TIMEOUT_MS = 15000;
const DEFAULT_IDLE_CHUNK_TIMEOUT_MS = 10000;
const VIRTUAL_ROUTE_MODELS = [
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
] as const;
const VALID_ROLES = new Set(["system", "user", "assistant", "tool"]);

function parsePositiveIntEnv(
  raw: string | undefined,
  fallback: number,
): number {
  if (typeof raw !== "string") {
    return fallback;
  }
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed > 0
    ? Math.floor(parsed)
    : fallback;
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
    },
  });
}

function validateChatBody(body: unknown): ChatCompletionRequest {
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  const reqObj = body as Record<string, unknown>;
  if (!Array.isArray(reqObj.messages) || reqObj.messages.length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'messages' must be a non-empty array.",
    );
  }

  for (const msg of reqObj.messages) {
    if (
      typeof msg !== "object" ||
      msg === null ||
      typeof (msg as { role?: unknown }).role !== "string" ||
      !VALID_ROLES.has((msg as { role: string }).role)
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Each message must have a valid 'role' (system, user, assistant, or tool).",
      );
    }
  }

  if (reqObj.stream !== undefined && typeof reqObj.stream !== "boolean") {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'stream' must be a boolean.",
    );
  }

  if (
    reqObj.temperature !== undefined &&
    (typeof reqObj.temperature !== "number" ||
      !Number.isFinite(reqObj.temperature) ||
      reqObj.temperature < 0 ||
      reqObj.temperature > 2)
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'temperature' must be a finite number between 0 and 2.",
    );
  }

  if (
    reqObj.max_tokens !== undefined &&
    (typeof reqObj.max_tokens !== "number" ||
      !Number.isInteger(reqObj.max_tokens) ||
      reqObj.max_tokens <= 0)
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'max_tokens' must be a positive integer.",
    );
  }

  if (
    reqObj.n !== undefined &&
    (typeof reqObj.n !== "number" ||
      !Number.isInteger(reqObj.n) ||
      reqObj.n !== 1)
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Gateway currently supports only n = 1.",
    );
  }

  return body as ChatCompletionRequest;
}

/**
 * Handles `POST /v1/chat/completions` with scope enforcement, bounded body
 * parsing, atomic rate limiting, smart routing, failover, and waitUntil telemetry.
 */
export async function handleChatCompletions(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
): Promise<Response> {
  if (!auth.scopes.includes("chat")) {
    throw new GatewayError(
      403,
      "route_forbidden",
      "API key does not have required 'chat' scope.",
    );
  }

  const maxBytes = parsePositiveIntEnv(
    env.MAX_REQUEST_BYTES,
    DEFAULT_MAX_REQUEST_BYTES,
  );
  const rawBody = await parseJsonBody<unknown>(req, maxBytes);
  const body = validateChatBody(rawBody);

  const routingCtx = resolveRoutingContext(req, body, auth, env);
  const nowSec = Math.floor(Date.now() / 1000);
  await checkAndIncrementRateLimit(
    env.DB,
    auth,
    routingCtx.estInputTokens,
    nowSec,
  );

  const healthMap = await loadProviderHealth(env.DB, nowSec);
  const candidates = selectCandidates(routingCtx, healthMap, env, nowSec);

  const cacheHeader = req.headers.get("x-gw-cache")?.trim().toLowerCase();
  const cacheStatus: CacheStatus =
    cacheHeader === "bypass" || routingCtx.privacyMode === "strict"
      ? "BYPASS"
      : "MISS";

  const defaultTtft =
    candidates[0]?.provider === "modal-vllm"
      ? MODAL_DEFAULT_TTFT_TIMEOUT_MS
      : DEFAULT_TTFT_TIMEOUT_MS;
  const ttftTimeoutMs = parsePositiveIntEnv(env.TTFT_TIMEOUT_MS, defaultTtft);
  const idleChunkTimeoutMs = parsePositiveIntEnv(
    env.IDLE_CHUNK_TIMEOUT_MS,
    DEFAULT_IDLE_CHUNK_TIMEOUT_MS,
  );

  const requestStartMs = Date.now();
  let resolveTelemetryDone!: () => void;
  const telemetryDone = new Promise<void>((resolve) => {
    resolveTelemetryDone = resolve;
  });
  let telemetrySettled = false;

  const scheduleTelemetry = (record: TelemetryRecord) => {
    if (telemetrySettled) {
      return;
    }
    telemetrySettled = true;
    void writeTelemetryNow(env, auth, record).finally(() => {
      resolveTelemetryDone();
    });
  };

  ctx.waitUntil(telemetryDone);

  try {
    return await executeWithFailover(candidates, body, env, {
      ttftTimeoutMs,
      idleChunkTimeoutMs,
      requestId,
      routeMode: routingCtx.routeMode,
      cacheStatus,
      onComplete: scheduleTelemetry,
    });
  } catch (err) {
    const isFailoverErr = err instanceof GatewayFailoverError;
    const isGatewayErr = err instanceof GatewayError;

    scheduleTelemetry({
      requestId,
      routeMode: routingCtx.routeMode,
      provider: isFailoverErr ? err.lastProvider : "none",
      modelUsed: isFailoverErr ? err.lastModel : "none",
      promptRef: null,
      experimentRef: null,
      cacheStatus,
      statusCode: isGatewayErr ? err.status : 500,
      errorCode: isGatewayErr ? err.code : "internal_error",
      ttftMs: null,
      totalMs: Date.now() - requestStartMs,
      promptTokens: 0,
      completionTokens: 0,
      estimatedCostUsd: 0,
      ok: false,
      createdAtSec: nowSec,
      failedAttempts: isFailoverErr ? err.failedAttempts : [],
    });

    throw err;
  }
}

/**
 * Handles `GET /v1/models` with atomic rate-limit enforcement, returning
 * virtual route models and configured upstream/student models whose circuit
 * is CLOSED or HALF_OPEN.
 */
export async function handleListModels(
  _req: Request,
  env: Env,
  auth: AuthContext,
): Promise<Response> {
  const nowSec = Math.floor(Date.now() / 1000);
  await checkAndIncrementRateLimit(env.DB, auth, 0, nowSec);
  const healthMap = await loadProviderHealth(env.DB, nowSec);

  const data: Array<{
    id: string;
    object: "model";
    created: number;
    owned_by: string;
  }> = [];

  for (const route of VIRTUAL_ROUTE_MODELS) {
    if (auth.allowedRoutes.length === 0 || auth.allowedRoutes.includes(route)) {
      data.push({
        id: route,
        object: "model",
        created: 0,
        owned_by: "gateway",
      });
    }
  }

  for (const provider of ALL_PROVIDER_IDS) {
    if (!isProviderConfigured(provider, env)) {
      continue;
    }
    if (auth.privacyMode === "strict" && provider === "gemini") {
      continue;
    }
    if (auth.tenantPlan === "pro" && provider === "nvidia-nim") {
      continue;
    }

    const health = healthMap.get(provider);
    if (
      health &&
      health.circuit_state === "OPEN" &&
      nowSec < health.cooldown_until
    ) {
      continue;
    }

    const defaultModel = defaultModelForProvider(
      provider,
      "auto:smart",
      env,
    );
    if (defaultModel) {
      data.push({
        id: `${provider}:${defaultModel}`,
        object: "model",
        created: 0,
        owned_by: provider,
      });
    }

    if (provider === "groq") {
      const fastModel = defaultModelForProvider("groq", "auto:fastest", env);
      if (fastModel && fastModel !== defaultModel) {
        data.push({
          id: `groq:${fastModel}`,
          object: "model",
          created: 0,
          owned_by: "groq",
        });
      }
    }
  }

  return jsonResponse({ object: "list", data }, 200);
}

function computePercentile(sorted: number[], percentile: number): number | null {
  if (sorted.length === 0) {
    return null;
  }
  const index = Math.min(
    sorted.length - 1,
    Math.max(0, Math.ceil((percentile / 100) * sorted.length) - 1),
  );
  return sorted[index];
}

interface OverviewAggregateRow {
  total_requests: number | null;
  error_count: number | null;
  hit_l1: number | null;
  hit_l2: number | null;
  miss: number | null;
  bypass: number | null;
}

/**
 * Handles `GET /admin/overview` returning 24h traffic totals, cache hit rates,
 * p50/p95 TTFT latency, and circuit-breaker states for all providers.
 */
export async function handleAdminOverview(
  _req: Request,
  env: Env,
): Promise<Response> {
  const nowSec = Math.floor(Date.now() / 1000);
  const sinceSec = nowSec - 86400;

  const [agg, ttftRows, healthMap] = await Promise.all([
    env.DB.prepare(
      `SELECT
         COUNT(*) AS total_requests,
         SUM(CASE WHEN status_code >= 400 OR error_code IS NOT NULL THEN 1 ELSE 0 END) AS error_count,
         SUM(CASE WHEN cache_status = 'HIT-L1' THEN 1 ELSE 0 END) AS hit_l1,
         SUM(CASE WHEN cache_status = 'HIT-L2' THEN 1 ELSE 0 END) AS hit_l2,
         SUM(CASE WHEN cache_status = 'MISS' THEN 1 ELSE 0 END) AS miss,
         SUM(CASE WHEN cache_status = 'BYPASS' THEN 1 ELSE 0 END) AS bypass
       FROM request_logs
       WHERE created_at >= ?1`,
    )
      .bind(sinceSec)
      .first<OverviewAggregateRow>(),
    env.DB.prepare(
      `SELECT ttft_ms
       FROM request_logs
       WHERE created_at >= ?1 AND ttft_ms IS NOT NULL
       ORDER BY created_at DESC
       LIMIT 2000`,
    )
      .bind(sinceSec)
      .all<{ ttft_ms: number }>(),
    loadProviderHealth(env.DB, nowSec),
  ]);

  const totalRequests = Number(agg?.total_requests ?? 0);
  const errorCount = Number(agg?.error_count ?? 0);
  const hitL1 = Number(agg?.hit_l1 ?? 0);
  const hitL2 = Number(agg?.hit_l2 ?? 0);
  const miss = Number(agg?.miss ?? 0);
  const bypass = Number(agg?.bypass ?? 0);
  const hitRate = totalRequests > 0 ? (hitL1 + hitL2) / totalRequests : 0;

  const sortedTtfts = (ttftRows.results ?? [])
    .map((r) => Number(r.ttft_ms))
    .filter((v) => Number.isFinite(v))
    .sort((a, b) => a - b);

  return jsonResponse(
    {
      window_hours: 24,
      total_requests: totalRequests,
      error_count: errorCount,
      cache: {
        hit_l1: hitL1,
        hit_l2: hitL2,
        miss,
        bypass,
        hit_rate: hitRate,
      },
      latency_ms: {
        p50_ttft_ms: computePercentile(sortedTtfts, 50),
        p95_ttft_ms: computePercentile(sortedTtfts, 95),
      },
      providers: Array.from(healthMap.values()),
    },
    200,
  );
}

interface RequestLogRow {
  id: string;
  tenant_id: string;
  api_key_id: string;
  route_mode: string;
  provider: string;
  model_used: string;
  prompt_ref: string | null;
  experiment_ref: string | null;
  cache_status: string;
  status_code: number;
  error_code: string | null;
  ttft_ms: number | null;
  total_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  estimated_cost_usd: number;
  created_at: number;
}

/**
 * Handles `GET /admin/logs` returning recent sanitized `request_logs` filtered
 * by `tenant_id`, `provider`, `status_code`, and `limit` (capped at 100).
 */
export async function handleAdminLogs(
  _req: Request,
  env: Env,
  url: URL,
): Promise<Response> {
  const tenantId = url.searchParams.get("tenant_id")?.trim() ?? "";
  const provider = url.searchParams.get("provider")?.trim() ?? "";
  const statusParam = url.searchParams.get("status_code")?.trim() ?? "";
  const limitParam = url.searchParams.get("limit")?.trim() ?? "";

  let statusCode: number | null = null;
  if (statusParam.length > 0) {
    const parsed = Number(statusParam);
    if (!Number.isInteger(parsed) || parsed < 100 || parsed > 599) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Query parameter 'status_code' must be an HTTP status integer (100-599).",
      );
    }
    statusCode = parsed;
  }

  let limit = 50;
  if (limitParam.length > 0) {
    const parsed = Number(limitParam);
    if (!Number.isInteger(parsed) || parsed <= 0) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Query parameter 'limit' must be a positive integer.",
      );
    }
    limit = Math.min(parsed, 100);
  }

  const conditions: string[] = [];
  const binds: Array<string | number> = [];

  if (tenantId.length > 0) {
    binds.push(tenantId);
    conditions.push(`tenant_id = ?${binds.length}`);
  }
  if (provider.length > 0) {
    binds.push(provider);
    conditions.push(`provider = ?${binds.length}`);
  }
  if (statusCode !== null) {
    binds.push(statusCode);
    conditions.push(`status_code = ?${binds.length}`);
  }

  binds.push(limit);
  const whereClause =
    conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";

  const sql = `SELECT
      id, tenant_id, api_key_id, route_mode, provider, model_used,
      prompt_ref, experiment_ref, cache_status, status_code, error_code,
      ttft_ms, total_ms, prompt_tokens, completion_tokens,
      estimated_cost_usd, created_at
    FROM request_logs
    ${whereClause}
    ORDER BY created_at DESC, id ASC
    LIMIT ?${binds.length}`;

  const result = await env.DB.prepare(sql)
    .bind(...binds)
    .all<RequestLogRow>();

  return jsonResponse({ logs: result.results ?? [], limit }, 200);
}
