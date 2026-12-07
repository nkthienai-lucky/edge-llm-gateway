import {
  deleteVectorizeIdsInChunks,
  handleAdminCachePurge,
} from "./admin-cache";
import { handleAdminFlywheel } from "./admin-flywheel";
import { handleAdminKeys } from "./admin-keys";
import { handleAdminDeepHealth } from "./admin-ops";
import {
  handleAdminExperiments,
  handleAdminPrompts,
  handlePatchAdminPrompt,
} from "./admin-prompts";
import {
  handleAnthropicMessages,
  translateAnthropicRequestToChat,
} from "./anthropic";
import {
  verifyAdminAuth,
  verifyVirtualKey,
  verifyVirtualKeyAndConsumeRateLimit,
  verifyVirtualKeyWithRateLimit,
  type OneRttAuthRateLimitOptions,
} from "./auth";
import { invalidateL0Cache } from "./cache";
import {
  handleChatCompletions,
  handleAdminLogs,
  handleAdminOverview,
  handleListModels,
  parseSessionHeader,
  validateChatBody,
} from "./chat";
import {
  handleDecisions,
  judgeFlywheelSampleWithDecision,
  validateDecisionRequest,
} from "./decisions";
import {
  assertSupportedEmbeddingModel,
  handleEmbeddings,
  validateEmbeddingsBody,
} from "./embeddings";
import { GatewayError, errorResponse, parseJsonBodyWithLength } from "./errors";
import { handleLiveToken, validateLiveTokenRequest } from "./live";
import {
  STRICT_PRIVACY_PLACEHOLDER,
  emitRateLimit429TelemetryWaitUntil,
  isLlmopsConfigured,
} from "./llmops";
import { handleMcpRequest } from "./mcp";
import { estimateInputTokens, type RateLimitSnapshot } from "./ratelimit";
import {
  handleOpenAiResponses,
  translateResponsesRequestToChat,
} from "./responses";
import { tryPreResolveRouteMode } from "./router";
import { getUtcDayIso } from "./utils";
import type { AuthContext, Env } from "./types";

const DEFAULT_MAX_REQUEST_BYTES = 65536;

function parseMaxRequestBytes(raw: string | undefined): number {
  if (typeof raw !== "string") {
    return DEFAULT_MAX_REQUEST_BYTES;
  }
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed > 0
    ? Math.floor(parsed)
    : DEFAULT_MAX_REQUEST_BYTES;
}

function hasRequiredSecrets(env: Env): boolean {
  const hasAdminToken =
    typeof env.ADMIN_TOKEN === "string" && env.ADMIN_TOKEN.trim().length > 0;
  const hasKeyPepper =
    typeof env.KEY_PEPPER === "string" && env.KEY_PEPPER.trim().length > 0;
  return hasAdminToken && hasKeyPepper;
}

function isAdminPath(pathname: string): boolean {
  return pathname === "/admin" || pathname.startsWith("/admin/");
}

function isDataOrMcpPath(pathname: string): boolean {
  return (
    pathname === "/v1" ||
    pathname.startsWith("/v1/") ||
    pathname === "/mcp" ||
    pathname.startsWith("/mcp/") ||
    pathname === "/sse" ||
    pathname.startsWith("/sse/")
  );
}

function hasPlausibleAuthHeader(req: Request, allowApiKeyHeader = false): boolean {
  if (req.headers.has("x-internal-token")) {
    return (req.headers.get("x-internal-token")?.trim().length ?? 0) > 0;
  }
  const authHeader = req.headers.get("authorization");
  if (authHeader) {
    const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
    if (!match) {
      return false;
    }
    const token = match[1].trim();
    return token.length > 0 && token.length <= 256;
  }
  if (allowApiKeyHeader) {
    const apiKey = req.headers.get("x-api-key")?.trim() ?? "";
    return apiKey.length > 0 && apiKey.length <= 256;
  }
  return false;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const VALIDATION_DUMMY_AUTH: AuthContext = {
  tenantId: "",
  tenantPlan: "free",
  privacyMode: "standard",
  dailyBudgetUsd: 0,
  apiKeyId: "",
  scopes: [],
  allowedRoutes: [],
  rpmLimit: 0,
  rpdLimit: 0,
  tpmLimit: 0,
  isInternal: false,
};

function buildOneRttPrecheck(
  req: Request,
  pathname: string,
  parsed: { data: unknown; rawChars: number },
  env: Env,
  ctx: ExecutionContext,
  requestId: string,
): OneRttAuthRateLimitOptions | null {
  if (req.headers.has("x-gw-prompt")) {
    return null;
  }
  let sessionId: string | null = null;
  try {
    sessionId = parseSessionHeader(req);
  } catch {
    return null;
  }
  const d = parsed.data;
  if (!isPlainRecord(d)) {
    return null;
  }
  let estFromTree: number;
  try {
    estFromTree = estimateInputTokens(d);
  } catch {
    return null;
  }

  const nowMs = Date.now();
  const nowSec = Math.floor(nowMs / 1000);
  const requestStrictHeader =
    req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict";
  const geminiCommercialSafe =
    env.GEMINI_DECISION_COMMERCIAL_SAFE?.trim().toLowerCase() === "true";

  const makeOnRateLimited =
    (routeLabel: string) => (auth: AuthContext, err: GatewayError) => {
      const privacyStrict = requestStrictHeader || auth.privacyMode === "strict";
      emitRateLimit429TelemetryWaitUntil(ctx, env, auth, {
        requestId,
        routeMode: routeLabel,
        errorCode: err.code,
        totalMs: Date.now() - nowMs,
        createdAtSec: nowSec,
        sessionId,
        privacyStrict,
        inputPreview: privacyStrict
          ? STRICT_PRIVACY_PLACEHOLDER
          : isLlmopsConfigured(env)
            ? "[rate_limited]"
            : null,
        inputPreviewPreScrubbed: true,
      });
    };

  if (pathname === "/v1/chat/completions") {
    try {
      const chatBody = validateChatBody(d);
      const routeModeForGuard = tryPreResolveRouteMode(req, chatBody.model, env);
      if (!routeModeForGuard) {
        return null;
      }
      return {
        requiredScopes: ["chat"],
        routeModeForGuard,
        estTokens:
          parsed.rawChars > 0
            ? Math.max(1, Math.ceil(parsed.rawChars / 3.2))
            : estFromTree,
        nowSec,
        onRateLimited: makeOnRateLimited(routeModeForGuard),
      };
    } catch {
      return null;
    }
  }

  if (pathname === "/v1/messages") {
    try {
      const chatReq = translateAnthropicRequestToChat(d);
      const routeModeForGuard = tryPreResolveRouteMode(req, chatReq.model, env);
      if (!routeModeForGuard) {
        return null;
      }
      return {
        requiredScopes: ["chat"],
        routeModeForGuard,
        allowApiKeyHeader: true,
        estTokens:
          parsed.rawChars > 0
            ? Math.max(1, Math.ceil(parsed.rawChars / 3.2))
            : estFromTree,
        nowSec,
        onRateLimited: makeOnRateLimited(routeModeForGuard),
      };
    } catch {
      return null;
    }
  }

  if (pathname === "/v1/responses") {
    try {
      const chatReq = translateResponsesRequestToChat(d);
      const routeModeForGuard = tryPreResolveRouteMode(req, chatReq.model, env);
      if (!routeModeForGuard) {
        return null;
      }
      return {
        requiredScopes: ["chat"],
        routeModeForGuard,
        estTokens:
          parsed.rawChars > 0
            ? Math.max(1, Math.ceil(parsed.rawChars / 3.2))
            : estFromTree,
        nowSec,
        onRateLimited: makeOnRateLimited(routeModeForGuard),
      };
    } catch {
      return null;
    }
  }

  if (pathname === "/v1/decisions") {
    if (!env.GEMINI_API_KEY?.trim() || (requestStrictHeader && !geminiCommercialSafe)) {
      return null;
    }
    try {
      validateDecisionRequest(d, env);
      return {
        requiredScopes: ["decisions", "chat"],
        estTokens: Math.max(16, estFromTree),
        nowSec,
        blockStrictPrivacyTenant: !geminiCommercialSafe,
        onRateLimited: makeOnRateLimited("decisions"),
      };
    } catch {
      return null;
    }
  }

  if (pathname === "/v1/live/token") {
    if (!env.GEMINI_API_KEY?.trim() || (requestStrictHeader && !geminiCommercialSafe)) {
      return null;
    }
    try {
      validateLiveTokenRequest(d, VALIDATION_DUMMY_AUTH, env);
      return {
        requiredScopes: ["live", "chat"],
        estTokens: 1,
        nowSec,
        blockStrictPrivacyTenant: !geminiCommercialSafe,
        onRateLimited: makeOnRateLimited("live_token"),
      };
    } catch {
      return null;
    }
  }

  if (pathname === "/v1/embeddings") {
    try {
      const emb = validateEmbeddingsBody(d);
      assertSupportedEmbeddingModel(emb.requestedModel, env);
      return {
        requiredScopes: ["embed"],
        estTokens:
          parsed.rawChars > 0
            ? Math.max(1, Math.ceil(parsed.rawChars / 3.2))
            : estFromTree,
        nowSec,
        onRateLimited: makeOnRateLimited("explicit"),
      };
    } catch {
      return null;
    }
  }

  return null;
}

function withRequestId(res: Response, requestId: string): Response {
  const needsHeaders =
    res.headers.get("X-GW-Request-Id") !== requestId ||
    !res.headers.has("X-Content-Type-Options") ||
    !res.headers.has("Referrer-Policy") ||
    !res.headers.has("Cache-Control");
  if (!needsHeaders) {
    return res;
  }
  const headers = new Headers(res.headers);
  headers.set("X-GW-Request-Id", requestId);
  if (!headers.has("X-Content-Type-Options")) {
    headers.set("X-Content-Type-Options", "nosniff");
  }
  if (!headers.has("Referrer-Policy")) {
    headers.set("Referrer-Policy", "no-referrer");
  }
  if (!headers.has("Cache-Control")) {
    headers.set("Cache-Control", "no-store");
  }
  return new Response(res.body, {
    status: res.status,
    statusText: res.statusText,
    headers,
  });
}

export default {
  async fetch(
    req: Request,
    env: Env,
    ctx: ExecutionContext,
  ): Promise<Response> {
    const requestId = crypto.randomUUID();

    try {
      const url = new URL(req.url);
      const { pathname } = url;

      if (req.method === "GET" && pathname === "/health") {
        return new Response(
          JSON.stringify({
            status: "ok",
            region: "asia-southeast1",
          }),
          {
            status: 200,
            headers: {
              "Content-Type": "application/json; charset=utf-8",
              "X-GW-Request-Id": requestId,
            },
          },
        );
      }

      if (isAdminPath(pathname)) {
        if (!hasRequiredSecrets(env)) {
          throw new GatewayError(
            503,
            "service_misconfigured",
            "Gateway is missing required security configuration.",
          );
        }

        // Enforce 401 before 404 on all /admin/* routes.
        await verifyAdminAuth(req, env);

        if (pathname === "/admin/keys" || pathname.startsWith("/admin/keys/")) {
          const res = await handleAdminKeys(req, env, url);
          return withRequestId(res, requestId);
        }

        if (pathname === "/admin/overview") {
          if (req.method !== "GET") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /admin/overview.`,
            );
          }
          const res = await handleAdminOverview(req, env);
          return withRequestId(res, requestId);
        }

        if (pathname === "/admin/health/deep") {
          if (req.method !== "GET") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /admin/health/deep.`,
            );
          }
          const res = await handleAdminDeepHealth(req, env);
          return withRequestId(res, requestId);
        }

        if (pathname === "/admin/logs") {
          if (req.method !== "GET") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /admin/logs.`,
            );
          }
          const res = await handleAdminLogs(req, env, url);
          return withRequestId(res, requestId);
        }

        if (pathname === "/admin/cache/purge") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /admin/cache/purge.`,
            );
          }
          const res = await handleAdminCachePurge(req, env);
          return withRequestId(res, requestId);
        }

        if (pathname === "/admin/prompts") {
          const res = await handleAdminPrompts(req, env, url);
          return withRequestId(res, requestId);
        }

        if (pathname.startsWith("/admin/prompts/")) {
          const promptId = pathname.slice("/admin/prompts/".length);
          if (!promptId || promptId.includes("/")) {
            throw new GatewayError(404, "not_found", "Route not found.");
          }
          if (req.method !== "PATCH") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /admin/prompts/:id.`,
            );
          }
          const res = await handlePatchAdminPrompt(req, env, promptId);
          return withRequestId(res, requestId);
        }

        if (
          pathname === "/admin/experiments" ||
          pathname.startsWith("/admin/experiments/")
        ) {
          const res = await handleAdminExperiments(req, env, url, pathname);
          return withRequestId(res, requestId);
        }

        if (
          pathname === "/admin/flywheel/samples" ||
          pathname.startsWith("/admin/flywheel/samples/") ||
          pathname === "/admin/flywheel/export" ||
          pathname === "/admin/flywheel/auto-judge" ||
          pathname === "/admin/feedback" ||
          pathname === "/admin/models" ||
          pathname.startsWith("/admin/models/")
        ) {
          const res = await handleAdminFlywheel(req, env, ctx, url, pathname);
          return withRequestId(res, requestId);
        }

        throw new GatewayError(404, "not_found", "Route not found.");
      }

      if (isDataOrMcpPath(pathname)) {
        if (!hasRequiredSecrets(env)) {
          throw new GatewayError(
            503,
            "service_misconfigured",
            "Gateway is missing required security configuration.",
          );
        }

        // Enforce 401 before 404/400/413 on all /v1/* and /mcp routes.
        const allowApiKeyHeader = pathname === "/v1/messages";
        const isPrefetchRoute =
          pathname === "/v1/chat/completions" ||
          pathname === "/v1/messages" ||
          pathname === "/v1/responses" ||
          pathname === "/v1/decisions" ||
          pathname === "/v1/live/token" ||
          pathname === "/v1/embeddings" ||
          pathname === "/v1/models" ||
          pathname === "/mcp";
        const isJsonPostPrefetchPath =
          pathname === "/v1/chat/completions" ||
          pathname === "/v1/messages" ||
          pathname === "/v1/responses" ||
          pathname === "/v1/decisions" ||
          pathname === "/v1/live/token" ||
          pathname === "/v1/embeddings" ||
          pathname === "/mcp";
        const preReadBodyPromise =
          isJsonPostPrefetchPath &&
          req.method === "POST" &&
          hasPlausibleAuthHeader(req, allowApiKeyHeader)
            ? parseJsonBodyWithLength<unknown>(
                req,
                parseMaxRequestBytes(env.MAX_REQUEST_BYTES),
              )
            : undefined;
        preReadBodyPromise?.catch(() => {});

        let auth!: AuthContext;
        let rateLimitSnapshot: RateLimitSnapshot | undefined;
        let rateLimitConsumed = false;

        if (pathname === "/v1/models" && req.method === "GET") {
          const modelsRl = await verifyVirtualKeyAndConsumeRateLimit(req, env, {
            requiredScopes: [],
            estTokens: 0,
            onRateLimited: (limitedAuth, err) => {
              const strict =
                req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict" ||
                limitedAuth.privacyMode === "strict";
              emitRateLimit429TelemetryWaitUntil(ctx, env, limitedAuth, {
                requestId,
                routeMode: "explicit",
                errorCode: err.code,
                totalMs: 0,
                createdAtSec: Math.floor(Date.now() / 1000),
                privacyStrict: strict,
                inputPreview: strict ? STRICT_PRIVACY_PLACEHOLDER : null,
              });
            },
          });
          auth = modelsRl.auth;
          rateLimitSnapshot = modelsRl.rateLimitSnapshot;
          rateLimitConsumed = modelsRl.rateLimitConsumed;
        } else if (preReadBodyPromise && pathname !== "/mcp") {
          const settled = await preReadBodyPromise.then(
            (value) => ({ ok: true as const, value }),
            () => ({ ok: false as const }),
          );
          const oneRttOpts = settled.ok
            ? buildOneRttPrecheck(
                req,
                pathname,
                settled.value,
                env,
                ctx,
                requestId,
              )
            : null;
          if (oneRttOpts) {
            const resOne = await verifyVirtualKeyAndConsumeRateLimit(
              req,
              env,
              oneRttOpts,
            );
            auth = resOne.auth;
            rateLimitSnapshot = resOne.rateLimitSnapshot;
            rateLimitConsumed = resOne.rateLimitConsumed;
          } else {
            const resStd = await verifyVirtualKeyWithRateLimit(
              req,
              env,
              undefined,
              allowApiKeyHeader,
            );
            auth = resStd.auth;
            rateLimitSnapshot = resStd.rateLimitSnapshot;
          }
        } else if (isPrefetchRoute) {
          const resStd = await verifyVirtualKeyWithRateLimit(
            req,
            env,
            undefined,
            allowApiKeyHeader,
          );
          auth = resStd.auth;
          rateLimitSnapshot = resStd.rateLimitSnapshot;
        } else {
          auth = await verifyVirtualKey(req, env);
        }

        if (pathname === "/v1/chat/completions") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /v1/chat/completions.`,
            );
          }
          const res = await handleChatCompletions(
            req,
            env,
            ctx,
            auth,
            requestId,
            rateLimitSnapshot,
            preReadBodyPromise,
            rateLimitConsumed,
          );
          return withRequestId(res, requestId);
        }

        if (pathname === "/v1/messages") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /v1/messages.`,
            );
          }
          const res = await handleAnthropicMessages(
            req,
            env,
            ctx,
            auth,
            requestId,
            rateLimitSnapshot,
            preReadBodyPromise,
            rateLimitConsumed,
          );
          return withRequestId(res, requestId);
        }

        if (pathname === "/v1/responses") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /v1/responses.`,
            );
          }
          const res = await handleOpenAiResponses(
            req,
            env,
            ctx,
            auth,
            requestId,
            rateLimitSnapshot,
            preReadBodyPromise,
            rateLimitConsumed,
          );
          return withRequestId(res, requestId);
        }

        if (pathname === "/v1/decisions") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /v1/decisions.`,
            );
          }
          const res = await handleDecisions(
            req,
            env,
            ctx,
            auth,
            requestId,
            rateLimitSnapshot,
            preReadBodyPromise,
            rateLimitConsumed,
          );
          return withRequestId(res, requestId);
        }

        if (pathname === "/v1/live/token") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /v1/live/token.`,
            );
          }
          const res = await handleLiveToken(
            req,
            env,
            ctx,
            auth,
            requestId,
            rateLimitSnapshot,
            preReadBodyPromise,
            rateLimitConsumed,
          );
          return withRequestId(res, requestId);
        }

        if (pathname === "/v1/embeddings") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /v1/embeddings.`,
            );
          }
          const res = await handleEmbeddings(
            req,
            env,
            ctx,
            auth,
            requestId,
            rateLimitSnapshot,
            preReadBodyPromise,
            rateLimitConsumed,
          );
          return withRequestId(res, requestId);
        }

        if (pathname === "/v1/models") {
          if (req.method !== "GET") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /v1/models.`,
            );
          }
          const res = await handleListModels(
            req,
            env,
            auth,
            ctx,
            requestId,
            rateLimitSnapshot,
            rateLimitConsumed,
          );
          return withRequestId(res, requestId);
        }

        if (pathname === "/mcp") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              "Method not allowed; use POST /mcp for Stateless Streamable HTTP.",
            );
          }
          const res = await handleMcpRequest(
            req,
            env,
            ctx,
            auth,
            requestId,
            rateLimitSnapshot,
            preReadBodyPromise,
          );
          return withRequestId(res, requestId);
        }

        if (pathname === "/sse") {
          throw new GatewayError(
            410,
            "gone",
            "Legacy GET /sse endpoint is removed; use POST /mcp for Stateless Streamable HTTP.",
          );
        }

        throw new GatewayError(404, "not_found", "Route not found.");
      }

      throw new GatewayError(404, "not_found", "Route not found.");
    } catch (err) {
      return errorResponse(err, requestId);
    }
  },

  async scheduled(
    _controller: ScheduledController,
    env: Env,
    _ctx: ExecutionContext,
  ): Promise<void> {
    const nowSec = Math.floor(Date.now() / 1000);
    const retentionCutoffSec = nowSec - 7 * 86400;
    const flywheelRetentionCutoffSec = nowSec - 14 * 86400;
    const todayUtc = getUtcDayIso(nowSec);

    // Purge expired L2 Vectorize entries + over-50k LRU rows before deleting
    // those exact rows from D1 so Vectorize never retains orphaned IDs.
    const [expiredCache, lruCache] = await Promise.all([
      env.DB.prepare(
        `SELECT cache_key, vector_id
         FROM exact_cache
         WHERE expires_at < ?1
         LIMIT 5000`,
      )
        .bind(nowSec)
        .all<{ cache_key: string; vector_id: string | null }>(),
      env.DB.prepare(
        `SELECT cache_key, vector_id
         FROM exact_cache
         WHERE expires_at >= ?1
         ORDER BY hit_count ASC, created_at ASC
         LIMIT MIN(5000, MAX(0, (SELECT COUNT(*) FROM exact_cache WHERE expires_at >= ?1) - 50000))`,
      )
        .bind(nowSec)
        .all<{ cache_key: string; vector_id: string | null }>(),
    ]);

    const cacheRowsToPurge = [
      ...(expiredCache.results ?? []),
      ...(lruCache.results ?? []),
    ];
    const vectorIds = cacheRowsToPurge.map((row) => row.vector_id);
    await deleteVectorizeIdsInChunks(env.VEC, vectorIds);

    const cacheKeysToDelete: string[] = [];
    const seenKeys = new Set<string>();
    for (const row of cacheRowsToPurge) {
      if (typeof row.cache_key === "string" && !seenKeys.has(row.cache_key)) {
        seenKeys.add(row.cache_key);
        cacheKeysToDelete.push(row.cache_key);
      }
    }

    const batchStatements: D1PreparedStatement[] = [
      env.DB.prepare(
        `DELETE FROM rate_limit_windows
         WHERE rowid IN (
           SELECT rowid FROM rate_limit_windows WHERE expires_at < ?1 LIMIT 5000
         )`,
      ).bind(nowSec),
      env.DB.prepare(
        `DELETE FROM request_logs
         WHERE rowid IN (
           SELECT rowid FROM request_logs WHERE created_at < ?1 LIMIT 5000
         )`,
      ).bind(retentionCutoffSec),
      env.DB.prepare(
        "UPDATE provider_health SET daily_requests = 0, daily_tokens = 0, quota_day = ?1, updated_at = ?2 WHERE quota_day < ?1",
      ).bind(todayUtc, nowSec),
      env.DB.prepare(
        `DELETE FROM flywheel_samples
         WHERE rowid IN (
           SELECT rowid FROM flywheel_samples
           WHERE split = 'unassigned'
             AND (schema_valid = 0 OR (judge_score IS NOT NULL AND judge_score < 0.85))
             AND created_at < ?1
           LIMIT 5000
         )`,
      ).bind(flywheelRetentionCutoffSec),
      env.DB.prepare(
        `DELETE FROM flywheel_samples
         WHERE rowid IN (
           SELECT rowid FROM flywheel_samples
           WHERE split = 'unassigned'
           ORDER BY created_at ASC, id ASC
           LIMIT MIN(5000, MAX(0, (SELECT COUNT(*) FROM flywheel_samples WHERE split = 'unassigned') - 20000))
         )`,
      ),
    ];

    // Chunk IN (...) binds to stay under D1's per-statement parameter limit.
    const D1_DELETE_CHUNK_SIZE = 90;
    for (let i = 0; i < cacheKeysToDelete.length; i += D1_DELETE_CHUNK_SIZE) {
      const chunk = cacheKeysToDelete.slice(i, i + D1_DELETE_CHUNK_SIZE);
      const placeholders = chunk.map((_, idx) => `?${idx + 1}`).join(", ");
      batchStatements.push(
        env.DB.prepare(
          `DELETE FROM exact_cache WHERE cache_key IN (${placeholders})`,
        ).bind(...chunk),
      );
    }

    if (cacheKeysToDelete.length > 0) {
      invalidateL0Cache(env.DB, { cacheKeys: cacheKeysToDelete });
    }
    await env.DB.batch(batchStatements);

    if (
      env.ENABLE_CRON_AUTO_JUDGE?.trim().toLowerCase() === "true" &&
      Boolean(env.GEMINI_API_KEY?.trim())
    ) {
      try {
        const unjudged = await env.DB.prepare(
          `SELECT id, task_type, input_redacted_json, output_json, schema_valid
           FROM flywheel_samples
           WHERE judge_score IS NULL AND split = 'unassigned'
           ORDER BY created_at DESC
           LIMIT 5`,
        ).all<{
          id: string;
          task_type: string;
          input_redacted_json: string;
          output_json: string;
          schema_valid: number | null;
        }>();
        for (const sample of unjudged.results ?? []) {
          try {
            const evaluated = await judgeFlywheelSampleWithDecision(sample, env);
            await env.DB.prepare(
              `UPDATE flywheel_samples
               SET judge_score = ?1, split = ?2
               WHERE id = ?3 AND judge_score IS NULL`,
            )
              .bind(evaluated.judgeScore, evaluated.split, sample.id)
              .run();
          } catch {
            // Best-effort per-sample scoring; never fail scheduled cleanup.
          }
        }
      } catch {
        // Best-effort bounded cron auto-judge.
      }
    }
  },
};
