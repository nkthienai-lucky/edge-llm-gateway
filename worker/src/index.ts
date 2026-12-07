import {
  deleteVectorizeIdsInChunks,
  handleAdminCachePurge,
} from "./admin-cache";
import { handleAdminFlywheel } from "./admin-flywheel";
import { handleAdminKeys } from "./admin-keys";
import {
  handleAdminExperiments,
  handleAdminPrompts,
  handlePatchAdminPrompt,
} from "./admin-prompts";
import {
  verifyAdminAuth,
  verifyVirtualKey,
  verifyVirtualKeyWithRateLimit,
} from "./auth";
import { invalidateL0Cache } from "./cache";
import {
  handleChatCompletions,
  handleAdminLogs,
  handleAdminOverview,
  handleListModels,
} from "./chat";
import { handleDecisions } from "./decisions";
import { handleEmbeddings } from "./embeddings";
import { GatewayError, errorResponse, parseJsonBodyWithLength } from "./errors";
import { handleLiveToken } from "./live";
import { handleMcpRequest } from "./mcp";
import { getUtcDayIso } from "./utils";
import type { Env } from "./types";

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

function hasPlausibleAuthHeader(req: Request): boolean {
  if (req.headers.has("x-internal-token")) {
    return (req.headers.get("x-internal-token")?.trim().length ?? 0) > 0;
  }
  const authHeader = req.headers.get("authorization");
  if (!authHeader) {
    return false;
  }
  const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
  if (!match) {
    return false;
  }
  const token = match[1].trim();
  return token.length > 0 && token.length <= 256;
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
        const isPrefetchRoute =
          pathname === "/v1/chat/completions" ||
          pathname === "/v1/decisions" ||
          pathname === "/v1/live/token" ||
          pathname === "/v1/embeddings" ||
          pathname === "/v1/models" ||
          pathname === "/mcp";
        const isJsonPostPrefetchPath =
          pathname === "/v1/chat/completions" ||
          pathname === "/v1/decisions" ||
          pathname === "/v1/live/token" ||
          pathname === "/v1/embeddings" ||
          pathname === "/mcp";
        const preReadBodyPromise =
          isJsonPostPrefetchPath &&
          req.method === "POST" &&
          hasPlausibleAuthHeader(req)
            ? parseJsonBodyWithLength<unknown>(
                req,
                parseMaxRequestBytes(env.MAX_REQUEST_BYTES),
              )
            : undefined;
        preReadBodyPromise?.catch(() => {});

        const { auth, rateLimitSnapshot } = isPrefetchRoute
          ? await verifyVirtualKeyWithRateLimit(req, env)
          : { auth: await verifyVirtualKey(req, env), rateLimitSnapshot: undefined };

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
  },
};
