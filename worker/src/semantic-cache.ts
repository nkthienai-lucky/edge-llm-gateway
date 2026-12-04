import { lookupExactCache } from "./cache";
import type {
  CacheDecision,
  CachedCompletionPayload,
  ChatCompletionRequest,
  Env,
} from "./types";

export const MIN_SEMANTIC_TEXT_CHARS = 16;

const DEFAULT_EMBEDDING_MODEL = "@cf/qwen/qwen3-embedding-0.6b";
const FALLBACK_EMBEDDING_MODEL = "@cf/baai/bge-m3";
const DEFAULT_SEMANTIC_THRESHOLD = 0.96;

export interface SemanticLookupParams {
  queryText: string;
  tenantId: string;
  modelGroup: string;
  promptRef: string;
  schemaHash: string;
  experimentVariant: string;
  nowSec: number;
  ctx?: ExecutionContext;
}

export interface SemanticUpsertParams {
  vectorId: string;
  exactCacheKey: string;
  queryText: string;
  tenantId: string;
  modelGroup: string;
  promptRef: string;
  schemaHash: string;
  experimentVariant: string;
  expiresAt: number;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function extractMessageText(content: unknown): string | null {
  if (typeof content === "string") {
    return content.normalize("NFC").trim();
  }
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (
        !isPlainObject(part) ||
        part.type !== "text" ||
        typeof part.text !== "string"
      ) {
        return null;
      }
      parts.push(part.text);
    }
    return parts.join("\n").normalize("NFC").trim();
  }
  return null;
}

function parseSemanticThreshold(raw: string | undefined): number {
  if (typeof raw !== "string") {
    return DEFAULT_SEMANTIC_THRESHOLD;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return DEFAULT_SEMANTIC_THRESHOLD;
  }
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) && parsed > 0 && parsed <= 1
    ? parsed
    : DEFAULT_SEMANTIC_THRESHOLD;
}

function extractSingleVector(raw: unknown): number[] | null {
  let candidates: unknown;
  if (Array.isArray(raw)) {
    candidates = raw;
  } else if (isPlainObject(raw) && Array.isArray(raw.data)) {
    candidates = raw.data;
  } else {
    return null;
  }

  if (!Array.isArray(candidates) || candidates.length === 0) {
    return null;
  }

  const first = candidates[0];
  if (
    !Array.isArray(first) ||
    first.length === 0 ||
    !first.every((n) => typeof n === "number" && Number.isFinite(n))
  ) {
    return null;
  }
  return first;
}

async function runSingleEmbedding(
  ai: Ai,
  model: string,
  queryText: string,
): Promise<number[] | null> {
  try {
    const raw = await ai.run(
      model as keyof AiModels,
      { text: [queryText] } as BaseAiTextEmbeddings["inputs"],
    );
    return extractSingleVector(raw);
  } catch {
    return null;
  }
}

async function embedSemanticQuery(
  env: Env,
  queryText: string,
): Promise<number[] | null> {
  if (!env.AI) {
    return null;
  }

  const primaryModel =
    env.CF_EMBEDDING_MODEL?.trim() || DEFAULT_EMBEDDING_MODEL;
  const primaryVec = await runSingleEmbedding(env.AI, primaryModel, queryText);
  if (primaryVec) {
    return primaryVec;
  }

  if (primaryModel !== FALLBACK_EMBEDDING_MODEL) {
    return await runSingleEmbedding(
      env.AI,
      FALLBACK_EMBEDDING_MODEL,
      queryText,
    );
  }

  return null;
}

/**
 * Extracts normalized single-turn text eligible for L2 semantic caching, or
 * returns `null` for multi-turn conversations, tool calls, or short queries.
 */
export function extractSingleTurnSemanticText(
  body: ChatCompletionRequest,
): string | null {
  if (Array.isArray(body.tools) && body.tools.length > 0) {
    return null;
  }
  if (body.tool_choice !== undefined && body.tool_choice !== null) {
    return null;
  }
  if (!Array.isArray(body.messages) || body.messages.length === 0) {
    return null;
  }

  let systemCount = 0;
  let userCount = 0;
  let systemText: string | null = null;
  let userText: string | null = null;

  for (const msg of body.messages) {
    if (msg.role === "assistant" || msg.role === "tool") {
      return null;
    }
    if (msg.role === "system") {
      systemCount += 1;
      if (systemCount > 1) {
        return null;
      }
      const extracted = extractMessageText(msg.content);
      if (extracted === null) {
        return null;
      }
      systemText = extracted;
      continue;
    }
    if (msg.role === "user") {
      userCount += 1;
      if (userCount > 1) {
        return null;
      }
      const extracted = extractMessageText(msg.content);
      if (extracted === null) {
        return null;
      }
      userText = extracted;
      continue;
    }
    return null;
  }

  if (
    userCount !== 1 ||
    userText === null ||
    userText.length < MIN_SEMANTIC_TEXT_CHARS
  ) {
    return null;
  }

  if (systemCount === 1) {
    return `[system]\n${systemText ?? ""}\n[user]\n${userText}`.normalize("NFC");
  }
  return userText;
}

/**
 * Checks whether L2 semantic cache lookup/upsert is enabled and eligible for
 * the given request, cache decision, and worker bindings.
 */
export function isSemanticCacheEligible(
  body: ChatCompletionRequest,
  cacheDecision: CacheDecision,
  env: Env,
): boolean {
  if (!cacheDecision.allowSemantic) {
    return false;
  }
  if (
    String(env.ENABLE_SEMANTIC_CACHE ?? "true")
      .trim()
      .toLowerCase() !== "true"
  ) {
    return false;
  }
  if (!env.AI || !env.VEC) {
    return false;
  }
  return extractSingleTurnSemanticText(body) !== null;
}

/**
 * Derives the bounded Vectorize vector ID (`<= 64` chars) linked to an L1
 * exact cache entry.
 */
export function buildSemanticVectorId(
  _tenantId: string,
  exactCacheKey: string,
): string {
  return `sc_${exactCacheKey.slice(0, 48)}`;
}

/**
 * Performs an L2 Vectorize semantic cache lookup strictly isolated by
 * `tenant_id`, `model_group`, `prompt_ref`, `schema_hash`, and
 * `experiment_variant`, degrading safely to `null` on miss, dangling D1 row,
 * or any AI/Vectorize error.
 */
export async function lookupSemanticCache(
  env: Env,
  params: SemanticLookupParams,
): Promise<{ payload: CachedCompletionPayload; score: number } | null> {
  if (!env.AI || !env.VEC) {
    return null;
  }

  try {
    const vector = await embedSemanticQuery(env, params.queryText);
    if (!vector) {
      return null;
    }

    const queryResult = await env.VEC.query(vector, {
      topK: 5,
      filter: {
        tenant_id: params.tenantId,
        model_group: params.modelGroup,
        prompt_ref: params.promptRef,
        schema_hash: params.schemaHash,
        experiment_variant: params.experimentVariant,
      },
      returnMetadata: "all",
    });

    const matches = queryResult?.matches ?? [];
    const threshold = parseSemanticThreshold(env.SEMANTIC_CACHE_THRESHOLD);
    for (const match of matches) {
      if (
        !match ||
        typeof match.score !== "number" ||
        !Number.isFinite(match.score) ||
        match.score < threshold
      ) {
        continue;
      }

      const metadata = isPlainObject(match.metadata) ? match.metadata : null;
      const exactCacheKey = metadata?.exact_cache_key;
      if (typeof exactCacheKey !== "string" || exactCacheKey.length === 0) {
        continue;
      }

      const metaExpiresAt = metadata?.expires_at;
      if (
        typeof metaExpiresAt === "number" &&
        Number.isFinite(metaExpiresAt) &&
        metaExpiresAt <= params.nowSec
      ) {
        continue;
      }

      const payload = await lookupExactCache(
        env,
        exactCacheKey,
        params.tenantId,
        params.nowSec,
        params.ctx,
      );
      if (payload) {
        return { payload, score: match.score };
      }
    }

    return null;
  } catch {
    // Semantic cache failures must degrade safely to MISS without 500s.
    return null;
  }
}

/**
 * Best-effort upsert of a semantic embedding and metadata pointer into
 * Vectorize (`exact_cache_key` only; never stores raw response JSON). Never throws.
 */
export async function upsertSemanticCacheVector(
  env: Env,
  params: SemanticUpsertParams,
): Promise<void> {
  if (!env.AI || !env.VEC) {
    return;
  }

  try {
    const vector = await embedSemanticQuery(env, params.queryText);
    if (!vector) {
      return;
    }

    await env.VEC.upsert([
      {
        id: params.vectorId,
        values: vector,
        metadata: {
          tenant_id: params.tenantId,
          model_group: params.modelGroup,
          prompt_ref: params.promptRef,
          schema_hash: params.schemaHash,
          experiment_variant: params.experimentVariant,
          exact_cache_key: params.exactCacheKey,
          expires_at: params.expiresAt,
        },
      },
    ]);
  } catch {
    // Best-effort semantic index write; L1 exact_cache already stores the entry.
  }
}
