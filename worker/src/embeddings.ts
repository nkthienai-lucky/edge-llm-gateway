import { parseSessionHeader } from "./chat";
import { GatewayError, parseJsonBody } from "./errors";
import {
  MAX_PREVIEW_CHARS,
  STRICT_PRIVACY_PLACEHOLDER,
  emitRateLimit429TelemetryWaitUntil,
  truncateChars,
} from "./llmops";
import {
  checkAndIncrementRateLimit,
  estimateInputTokens,
  estimateRequestCostUsd,
  type RateLimitSnapshot,
} from "./ratelimit";
import { writeTelemetryWaitUntil } from "./telemetry";
import type { AuthContext, Env } from "./types";

const DEFAULT_MAX_REQUEST_BYTES = 65536;
const DEFAULT_EMBEDDING_MODEL = "@cf/qwen/qwen3-embedding-0.6b";
const FALLBACK_EMBEDDING_MODEL = "@cf/baai/bge-m3";
const MAX_EMBED_INPUT_ITEMS = 32;
const MAX_EMBED_TOTAL_CHARS = 65536;
const DEFAULT_EMBEDDING_TIMEOUT_MS = 8000;
const ALLOWED_EMBEDDING_MODEL_RE =
  /^@cf\/(?:qwen\/qwen3-embedding-[a-z0-9._-]+|baai\/bge-[a-z0-9._-]+)$/i;

export interface ParsedEmbeddingsRequest {
  texts: string[];
  requestedModel: string | null;
}

export function assertSupportedEmbeddingModel(
  requestedModel: string | null,
  env: Env,
): { isExplicitModel: boolean; defaultModel: string } {
  const defaultModel =
    env.CF_EMBEDDING_MODEL?.trim() || DEFAULT_EMBEDDING_MODEL;
  const isExplicitModel =
    requestedModel !== null && !requestedModel.startsWith("auto:");
  if (
    isExplicitModel &&
    requestedModel !== defaultModel &&
    requestedModel !== DEFAULT_EMBEDDING_MODEL &&
    requestedModel !== FALLBACK_EMBEDDING_MODEL &&
    !ALLOWED_EMBEDDING_MODEL_RE.test(requestedModel)
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Unsupported embedding model '${requestedModel}'.`,
    );
  }
  return { isExplicitModel, defaultModel };
}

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

export function validateEmbeddingsBody(body: unknown): ParsedEmbeddingsRequest {
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  const reqObj = body as Record<string, unknown>;

  if (reqObj.model !== undefined && typeof reqObj.model !== "string") {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'model' must be a string when provided.",
    );
  }

  let texts: string[];
  if (typeof reqObj.input === "string") {
    if (reqObj.input.trim().length === 0) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'input' must be a non-empty string.",
      );
    }
    texts = [reqObj.input];
  } else if (Array.isArray(reqObj.input)) {
    if (
      reqObj.input.length === 0 ||
      reqObj.input.length > MAX_EMBED_INPUT_ITEMS
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Field 'input' array must contain between 1 and ${MAX_EMBED_INPUT_ITEMS} strings.`,
      );
    }
    const validated: string[] = [];
    for (const item of reqObj.input) {
      if (typeof item !== "string" || item.trim().length === 0) {
        throw new GatewayError(
          400,
          "invalid_request",
          "Each element of 'input' must be a non-empty string.",
        );
      }
      validated.push(item);
    }
    texts = validated;
  } else {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'input' must be a non-empty string or array of strings.",
    );
  }

  let totalChars = 0;
  for (const text of texts) {
    totalChars += text.length;
    if (totalChars > MAX_EMBED_TOTAL_CHARS) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Total input text length exceeds ${MAX_EMBED_TOTAL_CHARS} characters.`,
      );
    }
  }

  const trimmedModel =
    typeof reqObj.model === "string" ? reqObj.model.trim() : "";
  return {
    texts,
    requestedModel: trimmedModel.length > 0 ? trimmedModel : null,
  };
}

function normalizeEmbeddingsOutput(
  raw: unknown,
  expectedCount: number,
): number[][] {
  let candidates: unknown;
  if (Array.isArray(raw)) {
    candidates = raw;
  } else if (
    typeof raw === "object" &&
    raw !== null &&
    Array.isArray((raw as { data?: unknown }).data)
  ) {
    candidates = (raw as { data: unknown[] }).data;
  } else {
    throw new Error("Unexpected Workers AI embeddings output format.");
  }

  if (!Array.isArray(candidates) || candidates.length !== expectedCount) {
    throw new Error("Workers AI embeddings count mismatch.");
  }

  const normalized: number[][] = [];
  for (const vec of candidates) {
    if (
      !Array.isArray(vec) ||
      vec.length === 0 ||
      !vec.every((n) => typeof n === "number" && Number.isFinite(n))
    ) {
      throw new Error("Workers AI embedding vector is invalid.");
    }
    normalized.push(vec);
  }
  return normalized;
}

async function runWorkersAiEmbeddings(
  ai: Ai,
  model: string,
  texts: string[],
  timeoutMs: number,
): Promise<number[][]> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const raw = await Promise.race([
      ai.run(
        model as keyof AiModels,
        { text: texts } as BaseAiTextEmbeddings["inputs"],
      ),
      new Promise<never>((_, reject) => {
        timer = setTimeout(
          () => reject(new GatewayError(504, "upstream_timeout", "Workers AI embeddings timed out.")),
          timeoutMs,
        );
      }),
    ]);
    return normalizeEmbeddingsOutput(raw, texts.length);
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  }
}

/**
 * Handles `POST /v1/embeddings` using Workers AI (`@cf/qwen/qwen3-embedding-0.6b`
 * by default, with single fallback to `@cf/baai/bge-m3` unless an explicit model
 * was requested) and normalizes the response to OpenAI list format.
 */
export async function handleEmbeddings(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  rateLimitSnapshot?: RateLimitSnapshot,
  preReadBodyPromise?: Promise<{ data: unknown; rawChars: number }>,
  rateLimitAlreadyConsumed = false,
): Promise<Response> {
  if (!auth.scopes.includes("embed")) {
    throw new GatewayError(
      403,
      "route_forbidden",
      "API key does not have required 'embed' scope.",
    );
  }

  const maxBytes = parsePositiveIntEnv(
    env.MAX_REQUEST_BYTES,
    DEFAULT_MAX_REQUEST_BYTES,
  );
  const parsedBody = preReadBodyPromise
    ? await preReadBodyPromise
    : null;
  const rawBody = parsedBody
    ? parsedBody.data
    : await parseJsonBody<unknown>(req, maxBytes);
  const { texts, requestedModel } = validateEmbeddingsBody(rawBody);

  const defaultModel =
    env.CF_EMBEDDING_MODEL?.trim() || DEFAULT_EMBEDDING_MODEL;
  const isExplicitModel =
    requestedModel !== null && !requestedModel.startsWith("auto:");
  if (
    isExplicitModel &&
    requestedModel !== defaultModel &&
    requestedModel !== DEFAULT_EMBEDDING_MODEL &&
    requestedModel !== FALLBACK_EMBEDDING_MODEL &&
    !ALLOWED_EMBEDDING_MODEL_RE.test(requestedModel)
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Unsupported embedding model '${requestedModel}'.`,
    );
  }

  const sessionId = parseSessionHeader(req);
  const estTokens = parsedBody
    ? Math.max(1, Math.ceil(parsedBody.rawChars / 3.2))
    : estimateInputTokens(texts);
  const startMs = Date.now();
  const nowSec = Math.floor(startMs / 1000);
  const privacyStrict =
    req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict" ||
    auth.privacyMode === "strict";
  if (!rateLimitAlreadyConsumed) {
    try {
      await checkAndIncrementRateLimit(
        env.DB,
        auth,
        estTokens,
        nowSec,
        rateLimitSnapshot,
      );
    } catch (err) {
      if (err instanceof GatewayError && err.status === 429) {
        emitRateLimit429TelemetryWaitUntil(ctx, env, auth, {
          requestId,
          routeMode: "explicit",
          errorCode: err.code,
          totalMs: Date.now() - startMs,
          createdAtSec: nowSec,
          sessionId,
          privacyStrict,
          inputPreview: privacyStrict
            ? STRICT_PRIVACY_PLACEHOLDER
            : truncateChars(texts.join("\n"), MAX_PREVIEW_CHARS),
        });
      }
      throw err;
    }
  }

  if (!env.AI) {
    throw new GatewayError(
      502,
      "provider_unconfigured",
      "Workers AI binding is not configured.",
    );
  }

  const primaryModel = isExplicitModel ? requestedModel : defaultModel;
  const canFallback =
    !isExplicitModel && primaryModel !== FALLBACK_EMBEDDING_MODEL;
  const timeoutMs = parsePositiveIntEnv(
    env.TTFT_TIMEOUT_MS,
    DEFAULT_EMBEDDING_TIMEOUT_MS,
  );

  let modelUsed = primaryModel;
  let vectors: number[][] | null = null;

  const recordTelemetry = (ok: boolean, statusCode: number, errorCode: string | null): void => {
    const totalMs = Date.now() - startMs;
    writeTelemetryWaitUntil(ctx, env, auth, {
      requestId,
      routeMode: "explicit",
      provider: "workers-ai",
      modelUsed,
      promptRef: null,
      experimentRef: null,
      sessionId,
      cacheStatus: "BYPASS",
      statusCode,
      errorCode,
      ttftMs: ok ? totalMs : null,
      totalMs,
      promptTokens: ok ? estTokens : 0,
      completionTokens: 0,
      estimatedCostUsd: ok
        ? estimateRequestCostUsd("workers-ai", modelUsed, estTokens, 0)
        : 0,
      ok,
      createdAtSec: nowSec,
      failedAttempts: [],
      privacyStrict,
    });
  };

  try {
    vectors = await runWorkersAiEmbeddings(
      env.AI,
      primaryModel,
      texts,
      timeoutMs,
    );
  } catch {
    if (canFallback) {
      try {
        modelUsed = FALLBACK_EMBEDDING_MODEL;
        vectors = await runWorkersAiEmbeddings(
          env.AI,
          FALLBACK_EMBEDDING_MODEL,
          texts,
          timeoutMs,
        );
      } catch {
        vectors = null;
      }
    }
  }

  if (vectors === null) {
    recordTelemetry(false, 502, "all_providers_failed");
    throw new GatewayError(
      502,
      "all_providers_failed",
      "Workers AI embedding request failed.",
    );
  }

  recordTelemetry(true, 200, null);

  return new Response(
    JSON.stringify({
      object: "list",
      data: vectors.map((embedding, index) => ({
        object: "embedding",
        index,
        embedding,
      })),
      model: modelUsed,
      usage: {
        prompt_tokens: estTokens,
        total_tokens: estTokens,
      },
    }),
    {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
      },
    },
  );
}
