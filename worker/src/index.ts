import { handleAdminKeys } from "./admin-keys";
import { verifyAdminAuth, verifyVirtualKey } from "./auth";
import {
  handleAdminLogs,
  handleAdminOverview,
  handleChatCompletions,
  handleListModels,
} from "./chat";
import { handleEmbeddings } from "./embeddings";
import { GatewayError, errorResponse } from "./errors";
import type { Env } from "./types";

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
  return pathname === "/v1" || pathname.startsWith("/v1/") || pathname === "/mcp";
}

function withRequestId(res: Response, requestId: string): Response {
  const headers = new Headers(res.headers);
  headers.set("X-GW-Request-Id", requestId);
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

        // Enforce 401 before 404 on all /v1/* and /mcp routes.
        const auth = await verifyVirtualKey(req, env);

        if (pathname === "/v1/chat/completions") {
          if (req.method !== "POST") {
            throw new GatewayError(
              405,
              "method_not_allowed",
              `Method ${req.method} is not allowed on /v1/chat/completions.`,
            );
          }
          const res = await handleChatCompletions(req, env, ctx, auth, requestId);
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
          const res = await handleEmbeddings(req, env, ctx, auth, requestId);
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
          const res = await handleListModels(req, env, auth);
          return withRequestId(res, requestId);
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
    const todayUtc = new Date(nowSec * 1000).toISOString().slice(0, 10);

    // Purge expired L2 Vectorize entries before deleting expired exact_cache rows.
    const expiredCache = await env.DB.prepare(
      `SELECT cache_key, vector_id
       FROM exact_cache
       WHERE expires_at < ?1
       LIMIT 500`,
    )
      .bind(nowSec)
      .all<{ cache_key: string; vector_id: string | null }>();

    const expiredRows = expiredCache.results ?? [];
    const vectorIds = expiredRows
      .map((row) => row.vector_id)
      .filter((id): id is string => typeof id === "string" && id.length > 0);
    if (env.VEC && vectorIds.length > 0) {
      try {
        await env.VEC.deleteByIds(vectorIds);
      } catch {
        // Best-effort Vectorize cleanup; D1 row expiry still proceeds cleanly.
      }
    }

    await env.DB.batch([
      env.DB.prepare(
        `DELETE FROM rate_limit_windows
         WHERE rowid IN (
           SELECT rowid FROM rate_limit_windows WHERE expires_at < ?1 LIMIT 5000
         )`,
      ).bind(nowSec),
      env.DB.prepare(
        `DELETE FROM exact_cache
         WHERE rowid IN (
           SELECT rowid FROM exact_cache WHERE expires_at < ?1 LIMIT 5000
         )`,
      ).bind(nowSec),
      env.DB.prepare(
        `DELETE FROM exact_cache
         WHERE cache_key IN (
           SELECT cache_key
           FROM exact_cache
           ORDER BY hit_count ASC, created_at ASC
           LIMIT MIN(5000, MAX(0, (SELECT COUNT(*) FROM exact_cache) - 50000))
         )`,
      ),
      env.DB.prepare(
        `DELETE FROM request_logs
         WHERE rowid IN (
           SELECT rowid FROM request_logs WHERE created_at < ?1 LIMIT 5000
         )`,
      ).bind(retentionCutoffSec),
      env.DB.prepare(
        "UPDATE provider_health SET daily_requests = 0, daily_tokens = 0, quota_day = ?1, updated_at = ?2 WHERE quota_day < ?1",
      ).bind(todayUtc, nowSec),
    ]);
  },
};
