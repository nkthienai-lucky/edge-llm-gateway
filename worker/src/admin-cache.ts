import { deleteUpstashCacheKeys } from "./cache";
import { clearHealthCache } from "./circuit-breaker";
import { GatewayError } from "./errors";
import type { Env } from "./types";

const DEFAULT_MAX_REQUEST_BYTES = 65536;
export const VECTORIZE_DELETE_CHUNK_SIZE = 1000;
const PURGE_SELECT_BATCH_SIZE = 5000;

interface PurgeCacheBody {
  tenant_id?: unknown;
  cache_key?: unknown;
  purge_vectorize?: unknown;
  reset_circuit_breakers?: unknown;
}

function parseMaxRequestBytes(env: Env): number {
  const parsed = Number(env.MAX_REQUEST_BYTES);
  return Number.isFinite(parsed) && parsed > 0
    ? Math.floor(parsed)
    : DEFAULT_MAX_REQUEST_BYTES;
}

async function parseOptionalJsonBody(
  req: Request,
  maxBytes: number,
): Promise<PurgeCacheBody> {
  const contentLengthHeader = req.headers.get("content-length");
  if (contentLengthHeader !== null) {
    const trimmed = contentLengthHeader.trim();
    if (!/^\d+$/.test(trimmed)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Invalid Content-Length header.",
      );
    }
    if (Number(trimmed) > maxBytes) {
      throw new GatewayError(
        413,
        "payload_too_large",
        `Request body exceeds maximum size of ${maxBytes} bytes.`,
      );
    }
  }

  if (!req.body) {
    return {};
  }

  const reader = req.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        await reader.cancel().catch(() => {});
        throw new GatewayError(
          413,
          "payload_too_large",
          `Request body exceeds maximum size of ${maxBytes} bytes.`,
        );
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  if (totalBytes === 0) {
    return {};
  }

  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: false }).decode(
      combined,
    );
  } catch {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be valid UTF-8.",
    );
  }

  if (text.trim().length === 0) {
    return {};
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new GatewayError(
      400,
      "invalid_request",
      "Malformed JSON request body.",
    );
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  return parsed as PurgeCacheBody;
}

function parseOptionalStringFilter(
  value: unknown,
  fieldName: string,
): string | null {
  if (value === undefined) {
    return null;
  }
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Field '${fieldName}' must be a non-empty string.`,
    );
  }
  return value.trim();
}

function parseOptionalBoolean(
  value: unknown,
  fieldName: string,
  fallback: boolean,
): boolean {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "boolean") {
    throw new GatewayError(
      400,
      "invalid_request",
      `Field '${fieldName}' must be a boolean.`,
    );
  }
  return value;
}

/**
 * Deduplicates non-empty Vectorize IDs and deletes them in bounded chunks
 * (`<= 1000` IDs per `VEC.deleteByIds` call), swallowing individual errors so
 * D1 cleanup still proceeds cleanly.
 */
export async function deleteVectorizeIdsInChunks(
  vec: VectorizeIndex | undefined,
  rawIds: Array<string | null | undefined>,
  chunkSize = VECTORIZE_DELETE_CHUNK_SIZE,
): Promise<number> {
  if (!vec) {
    return 0;
  }

  const seen = new Set<string>();
  const uniqueIds: string[] = [];
  for (const id of rawIds) {
    if (typeof id === "string" && id.length > 0 && !seen.has(id)) {
      seen.add(id);
      uniqueIds.push(id);
    }
  }

  if (uniqueIds.length === 0) {
    return 0;
  }

  let deletedCount = 0;
  for (let i = 0; i < uniqueIds.length; i += chunkSize) {
    const chunk = uniqueIds.slice(i, i + chunkSize);
    try {
      await vec.deleteByIds(chunk);
      deletedCount += chunk.length;
    } catch {
      // Best-effort Vectorize cleanup; D1 row removal still proceeds.
    }
  }
  return deletedCount;
}

/**
 * Handles `POST /admin/cache/purge` to purge matching L1 `exact_cache` rows,
 * optionally delete linked Vectorize embeddings, and optionally reset all
 * `provider_health` circuit breakers and isolate cache state.
 */
export async function handleAdminCachePurge(
  req: Request,
  env: Env,
): Promise<Response> {
  const body = await parseOptionalJsonBody(req, parseMaxRequestBytes(env));
  const tenantId = parseOptionalStringFilter(body.tenant_id, "tenant_id");
  const cacheKey = parseOptionalStringFilter(body.cache_key, "cache_key");
  const purgeVectorize = parseOptionalBoolean(
    body.purge_vectorize,
    "purge_vectorize",
    false,
  );
  const resetCircuitBreakers = parseOptionalBoolean(
    body.reset_circuit_breakers,
    "reset_circuit_breakers",
    false,
  );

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

  const hasUpstash = Boolean(
    env.UPSTASH_REDIS_REST_URL?.trim() && env.UPSTASH_REDIS_REST_TOKEN?.trim(),
  );
  const needsVectorPurge = Boolean(purgeVectorize && env.VEC);

  let purgedVectors = 0;
  let deletedExplicitCacheKey = false;

  if (needsVectorPurge || hasUpstash) {
    let lastCacheKey: string | null = null;
    while (true) {
      const batchConditions = [...conditions];
      const batchBinds: Array<string | number> = [...binds];
      if (lastCacheKey !== null) {
        batchBinds.push(lastCacheKey);
        batchConditions.push(`cache_key > ?${batchBinds.length}`);
      }
      const batchWhere =
        batchConditions.length > 0
          ? `WHERE ${batchConditions.join(" AND ")}`
          : "";
      batchBinds.push(PURGE_SELECT_BATCH_SIZE);

      const rowsResult = await env.DB.prepare(
        `SELECT cache_key, vector_id
         FROM exact_cache ${batchWhere}
         ORDER BY cache_key
         LIMIT ?${batchBinds.length}`,
      )
        .bind(...batchBinds)
        .all<{ cache_key: string; vector_id: string | null }>();

      const rows = rowsResult.results ?? [];
      if (rows.length === 0) {
        break;
      }

      if (needsVectorPurge) {
        const vectorIds = rows.map((row) => row.vector_id);
        purgedVectors += await deleteVectorizeIdsInChunks(env.VEC, vectorIds);
      }
      if (hasUpstash) {
        const batchKeys = rows.map((row) => row.cache_key);
        if (cacheKey !== null && batchKeys.includes(cacheKey)) {
          deletedExplicitCacheKey = true;
        }
        await deleteUpstashCacheKeys(env, batchKeys);
      }

      lastCacheKey = rows[rows.length - 1].cache_key;
      if (rows.length < PURGE_SELECT_BATCH_SIZE) {
        break;
      }
    }
  }

  if (hasUpstash && cacheKey !== null && !deletedExplicitCacheKey) {
    await deleteUpstashCacheKeys(env, [cacheKey]);
  }

  const deleteResult = await env.DB.prepare(
    `DELETE FROM exact_cache ${whereClause}`,
  )
    .bind(...binds)
    .run();
  const purgedRows = Number(deleteResult.meta?.changes ?? 0);

  if (resetCircuitBreakers) {
    const nowSec = Math.floor(Date.now() / 1000);
    await env.DB.prepare(
      `UPDATE provider_health
       SET circuit_state = 'CLOSED',
           consecutive_failures = 0,
           cooldown_until = 0,
           last_error_code = NULL,
           updated_at = ?1`,
    )
      .bind(nowSec)
      .run();
    clearHealthCache();
  }

  return new Response(
    JSON.stringify({
      purged_rows: purgedRows,
      purged_vectors: purgedVectors,
      circuit_breakers_reset: resetCircuitBreakers,
    }),
    {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
      },
    },
  );
}
