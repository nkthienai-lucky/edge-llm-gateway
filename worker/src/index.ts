import { GatewayError, errorResponse } from "./errors";
import type { Env } from "./types";

function hasRequiredSecrets(env: Env): boolean {
  const hasAdminToken =
    typeof env.ADMIN_TOKEN === "string" && env.ADMIN_TOKEN.trim().length > 0;
  const hasKeyPepper =
    typeof env.KEY_PEPPER === "string" && env.KEY_PEPPER.trim().length > 0;
  return hasAdminToken && hasKeyPepper;
}

function isProtectedPath(pathname: string): boolean {
  return (
    pathname === "/v1" ||
    pathname.startsWith("/v1/") ||
    pathname === "/admin" ||
    pathname.startsWith("/admin/") ||
    pathname === "/mcp"
  );
}

export default {
  async fetch(
    req: Request,
    env: Env,
    _ctx: ExecutionContext,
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

      if (isProtectedPath(pathname)) {
        if (!hasRequiredSecrets(env)) {
          throw new GatewayError(
            503,
            "service_misconfigured",
            "Gateway is missing required security configuration.",
          );
        }

        // Enforce 401 before 404 on all protected routes; full key/token verification is wired in Task 2.
        throw new GatewayError(
          401,
          "unauthorized",
          "Missing or invalid authorization credentials.",
        );
      }

      throw new GatewayError(404, "not_found", "Route not found.");
    } catch (err) {
      return errorResponse(err, requestId);
    }
  },
};
