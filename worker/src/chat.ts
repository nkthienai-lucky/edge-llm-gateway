import {
  DEFAULT_EXACT_CACHE_TTL_SEC,
  buildCacheHitResponse,
  evaluateCacheability,
  lookupExactCache,
  storeExactCache,
} from "./cache";
import { canonicalCacheKey } from "./canonical";
import { ALL_PROVIDER_IDS, loadProviderHealth } from "./circuit-breaker";
import { GatewayError, parseJsonBody } from "./errors";
import {
  resolvePromptAndExperiment,
  runShadowExperimentWaitUntil,
} from "./experiments";
import {
  STRICT_PRIVACY_PLACEHOLDER,
  buildMessagesPreview,
  emitRateLimit429TelemetryWaitUntil,
  extractResponsePreviewFromJson,
  isLlmopsConfigured,
} from "./llmops";
import {
  checkAndIncrementRateLimit,
  estimateInputTokens,
  type RateLimitSnapshot,
} from "./ratelimit";
import {
  defaultModelForProvider,
  isModalPrewarmEnabled,
  isModalWarm,
  isPinnedProviderModelAllowed,
  isProviderConfigured,
  isProviderEligible,
  prewarmModalHealthWaitUntil,
  resolveRoutingContext,
  selectCandidates,
} from "./router";
import {
  computeResponseFormatHash,
  extractJsonSchemaFromResponseFormat,
  validateJsonAgainstSchema,
} from "./schema-check";
import {
  buildSemanticVectorId,
  extractSingleTurnSemanticText,
  isSemanticCacheEligible,
  lookupSemanticCacheWithVector,
  upsertSemanticCacheVector,
} from "./semantic-cache";
import {
  GatewayFailoverError,
  executeWithFailover,
  type CacheableCompletionInfo,
} from "./stream";
import {
  writeTelemetryNow,
  writeTelemetryWaitUntil,
  type TelemetryRecord,
} from "./telemetry";
import type {
  AuthContext,
  CacheStatus,
  ChatCompletionRequest,
  Env,
  ProviderCandidate,
  ProviderHealthRow,
  ProviderId,
  ResolvedPrompt,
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
const SESSION_ID_RE = /^[\x21-\x7E]{1,128}$/;

/**
 * Extracts and validates optional `X-GW-Session` header (1-128 printable ASCII
 * characters without whitespace or control characters).
 */
export function parseSessionHeader(req: Request): string | null {
  const raw = req.headers.get("x-gw-session");
  if (raw === null) {
    return null;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return null;
  }
  if (!SESSION_ID_RE.test(trimmed)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Header 'X-GW-Session' must be 1-128 printable ASCII characters without whitespace or control characters.",
    );
  }
  return trimmed;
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

export interface ChatPipelineOptions {
  promptRef?: string | null;
  experimentRef?: string | null;
  experimentVariant?: string | null;
  promptDefaultRoute?: string;
  canaryOverrideCandidate?: ProviderCandidate;
  onPromptResolved?: (prompt: ResolvedPrompt | null) => void;
  estTokens?: number;
  rateLimitSnapshot?: RateLimitSnapshot;
}

function attachExperimentAndPromptHeaders(
  res: Response,
  promptRef: string | null,
  experimentRef: string | null,
): Response {
  if (!promptRef && !experimentRef) {
    return res;
  }
  const headers = new Headers(res.headers);
  if (promptRef) {
    headers.set("X-GW-Prompt-Version", promptRef);
  }
  if (experimentRef) {
    headers.set("X-GW-Experiment", experimentRef);
  }
  return new Response(res.body, {
    status: res.status,
    statusText: res.statusText,
    headers,
  });
}

const CANONICAL_429_ROUTE_MODES = new Set<string>([
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
  "explicit",
]);

/**
 * Executes the shared chat completion pipeline: rate limiting, routing,
 * L1/L2 cache lookup, circuit-breaker-aware failover, and async cache/telemetry
 * persistence. Reusable by both `/v1/chat/completions` and `/mcp`.
 */
export async function executeChatPipeline(
  req: Request,
  rawBody: ChatCompletionRequest,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  pipelineOpts?: ChatPipelineOptions,
): Promise<Response> {
  const sessionId = parseSessionHeader(req);
  const requestStartMs = Date.now();
  const nowSec = Math.floor(requestStartMs / 1000);
  const estTokens =
    typeof pipelineOpts?.estTokens === "number" &&
    Number.isFinite(pipelineOpts.estTokens)
      ? pipelineOpts.estTokens
      : estimateInputTokens(rawBody);
  const requestPrivacyStrict =
    req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict" ||
    auth.privacyMode === "strict";

  try {
    await checkAndIncrementRateLimit(
      env.DB,
      auth,
      estTokens,
      nowSec,
      pipelineOpts?.rateLimitSnapshot,
    );
  } catch (err) {
    if (err instanceof GatewayError && err.status === 429) {
      const routeHeader = req.headers.get("x-gw-route")?.trim() ?? "";
      const defaultRoute = env.DEFAULT_ROUTE_MODE?.trim() ?? "";
      const routeLabel = CANONICAL_429_ROUTE_MODES.has(routeHeader)
        ? routeHeader
        : CANONICAL_429_ROUTE_MODES.has(defaultRoute)
          ? defaultRoute
          : "auto:fastest";
      const rawInputPreview = requestPrivacyStrict
        ? STRICT_PRIVACY_PLACEHOLDER
        : isLlmopsConfigured(env)
          ? buildMessagesPreview(rawBody.messages)
          : null;
      emitRateLimit429TelemetryWaitUntil(ctx, env, auth, {
        requestId,
        routeMode: routeLabel,
        errorCode: err.code,
        totalMs: Date.now() - requestStartMs,
        createdAtSec: nowSec,
        sessionId,
        privacyStrict: requestPrivacyStrict,
        inputPreview: rawInputPreview,
        inputPreviewPreScrubbed: !requestPrivacyStrict,
      });
    }
    throw err;
  }

  const [resolvedSettled, healthSettled] = await Promise.allSettled([
    resolvePromptAndExperiment(req, rawBody, env, requestId),
    loadProviderHealth(env.DB, nowSec),
  ]);
  if (resolvedSettled.status === "rejected") {
    throw resolvedSettled.reason;
  }
  if (healthSettled.status === "rejected") {
    throw healthSettled.reason;
  }
  const resolved = resolvedSettled.value;
  const healthMap = healthSettled.value;
  pipelineOpts?.onPromptResolved?.(resolved.prompt);
  const effectiveBody = resolved.effectiveBody;
  const promptDefaultRoute =
    pipelineOpts?.promptDefaultRoute ?? resolved.prompt?.defaultRoute;
  const routingCtx = resolveRoutingContext(
    req,
    effectiveBody,
    auth,
    env,
    promptDefaultRoute,
    resolved.prompt ? undefined : estTokens,
  );
  const privacyStrict = routingCtx.privacyMode === "strict";
  const buildInputPreview = () => buildMessagesPreview(effectiveBody.messages);
  const routeMode = routingCtx.routeMode;
  const modelGroup =
    routeMode === "explicit"
      ? `explicit:${routingCtx.explicitProvider}:${routingCtx.explicitModel}`
      : routeMode;
  const promptRef =
    pipelineOpts?.promptRef !== undefined
      ? pipelineOpts.promptRef
      : (resolved.prompt?.promptRef ?? null);

  let canaryCandidateSpec = resolved.canaryCandidateSpec;
  let canaryExperiment = resolved.canaryExperiment;
  if (canaryCandidateSpec) {
    if (
      !isPinnedProviderModelAllowed(
        canaryCandidateSpec.provider,
        canaryCandidateSpec.model,
        env,
      )
    ) {
      canaryCandidateSpec = null;
      canaryExperiment = null;
    } else if (
      !isProviderEligible(
        canaryCandidateSpec.provider,
        routingCtx,
        healthMap,
        env,
        nowSec,
        true,
        true,
      )
    ) {
      canaryCandidateSpec = null;
      canaryExperiment = null;
    }
  }

  let shadowCandidateSpec = resolved.shadowCandidateSpec;
  let shadowExperiment = resolved.shadowExperiment;
  if (
    shadowCandidateSpec &&
    (!isPinnedProviderModelAllowed(
      shadowCandidateSpec.provider,
      shadowCandidateSpec.model,
      env,
    ) ||
      routingCtx.privacyMode === "strict" ||
      (routingCtx.commercialSafe &&
        shadowCandidateSpec.provider === "nvidia-nim") ||
      !isProviderConfigured(shadowCandidateSpec.provider, env, true))
  ) {
    shadowCandidateSpec = null;
    shadowExperiment = null;
  }

  const activeCacheVariants: string[] = [];
  if (resolved.promptExperiment) {
    activeCacheVariants.push(resolved.promptExperiment.experimentVariant);
  }
  if (canaryExperiment) {
    activeCacheVariants.push(canaryExperiment.experimentVariant);
  }

  const activeHeaderRefs: string[] = [...activeCacheVariants];
  if (shadowExperiment) {
    activeHeaderRefs.push(shadowExperiment.experimentVariant);
  }

  const experimentVariant =
    pipelineOpts?.experimentVariant ??
    (activeCacheVariants.length > 0 ? activeCacheVariants.join(",") : "none");
  const experimentRef =
    pipelineOpts?.experimentRef !== undefined
      ? pipelineOpts.experimentRef
      : activeHeaderRefs.length > 0
        ? activeHeaderRefs.join(",")
        : null;

  const cacheDecision = evaluateCacheability(req, effectiveBody, auth);
  const isStream = Boolean(effectiveBody.stream);
  const needExactCacheKey = cacheDecision.allowRead || cacheDecision.allowWrite;
  const omitSystemForSemantic = promptRef !== null;
  const semanticEligible = isSemanticCacheEligible(
    effectiveBody,
    cacheDecision,
    env,
    omitSystemForSemantic,
  );
  const semanticQueryText = semanticEligible
    ? extractSingleTurnSemanticText(effectiveBody, omitSystemForSemantic)
    : null;

  const cacheModelGroup = routingCtx.commercialSafe
    ? `${modelGroup}:commercial`
    : modelGroup;
  let exactCacheKey = "";
  let cachedSchemaHash: string | null = null;
  const getSchemaHash = async (): Promise<string> => {
    if (cachedSchemaHash === null) {
      cachedSchemaHash = await computeResponseFormatHash(
        effectiveBody.response_format,
      );
    }
    return cachedSchemaHash;
  };

  if (needExactCacheKey) {
    const maxTokensForCache =
      effectiveBody.max_tokens ??
      (typeof effectiveBody.max_completion_tokens === "number"
        ? effectiveBody.max_completion_tokens
        : null);
    exactCacheKey = await canonicalCacheKey({
      tenant_scope: auth.tenantId,
      route_mode: routeMode,
      model_group: cacheModelGroup,
      prompt_ref: promptRef,
      experiment_variant: experimentVariant,
      temperature: effectiveBody.temperature ?? null,
      max_tokens: maxTokensForCache,
      response_format: effectiveBody.response_format ?? null,
      tools: effectiveBody.tools ?? null,
      tool_choice: effectiveBody.tool_choice ?? null,
      messages: effectiveBody.messages,
    });
  }

  let l2QueryVector: number[] | null = null;
  let semanticTopScore: number | null = null;

  if (cacheDecision.allowRead) {
    const l1Hit = await lookupExactCache(
      env,
      exactCacheKey,
      auth.tenantId,
      nowSec,
      ctx,
    );
    if (l1Hit) {
      const totalMs = Math.max(0, Date.now() - requestStartMs);
      writeTelemetryWaitUntil(ctx, env, auth, {
        requestId,
        routeMode,
        provider: "cache",
        modelUsed: l1Hit.modelUsed,
        promptRef,
        experimentRef,
        sessionId,
        cacheStatus: "HIT-L1",
        statusCode: 200,
        errorCode: null,
        ttftMs: totalMs,
        totalMs,
        promptTokens: 0,
        completionTokens: 0,
        estimatedCostUsd: 0,
        ok: true,
        createdAtSec: nowSec,
        failedAttempts: [],
        privacyStrict,
        buildInputPreview,
        buildOutputPreview: () => extractResponsePreviewFromJson(l1Hit.responseJson),
      });
      return buildCacheHitResponse(
        l1Hit,
        isStream,
        "HIT-L1",
        requestId,
        routeMode,
        promptRef,
        experimentRef,
        totalMs,
      );
    }

    if (semanticEligible && semanticQueryText !== null) {
      const schemaHash = await getSchemaHash();
      const l2Result = await lookupSemanticCacheWithVector(env, {
        queryText: semanticQueryText,
        tenantId: auth.tenantId,
        modelGroup: cacheModelGroup,
        promptRef: promptRef ?? "none",
        schemaHash,
        experimentVariant,
        nowSec,
        ctx,
      });
      l2QueryVector = l2Result.queryVector;
      semanticTopScore = l2Result.topScore;
      const l2Hit = l2Result.hit;
      if (l2Hit) {
        const totalMs = Math.max(0, Date.now() - requestStartMs);
        writeTelemetryWaitUntil(ctx, env, auth, {
          requestId,
          routeMode,
          provider: "cache",
          modelUsed: l2Hit.payload.modelUsed,
          promptRef,
          experimentRef,
          sessionId,
          cacheStatus: "HIT-L2",
          statusCode: 200,
          errorCode: null,
          ttftMs: totalMs,
          totalMs,
          promptTokens: 0,
          completionTokens: 0,
          estimatedCostUsd: 0,
          ok: true,
          createdAtSec: nowSec,
          failedAttempts: [],
          privacyStrict,
          buildInputPreview,
          buildOutputPreview: () =>
            extractResponsePreviewFromJson(l2Hit.payload.responseJson),
          semanticTopScore,
        });
        return buildCacheHitResponse(
          l2Hit.payload,
          isStream,
          "HIT-L2",
          requestId,
          routeMode,
          promptRef,
          experimentRef,
          totalMs,
        );
      }
    }
  }

  const cacheStatus: CacheStatus = cacheDecision.allowRead ? "MISS" : "BYPASS";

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
    const effectiveHealthMap = healthMap;
    if (
      (routingCtx.routeMode === "auto:distilled" ||
        routingCtx.routeMode === "auto:quota") &&
      effectiveHealthMap.get("modal-vllm")?.circuit_state !== "OPEN" &&
      isModalPrewarmEnabled(env) &&
      !isModalWarm(env, requestStartMs, effectiveHealthMap, nowSec)
    ) {
      ctx.waitUntil(prewarmModalHealthWaitUntil(env).catch(() => false));
    }
    let candidates = selectCandidates(
      routingCtx,
      effectiveHealthMap,
      env,
      nowSec,
    );
    const rawCanaryCandidate: ProviderCandidate | undefined =
      pipelineOpts?.canaryOverrideCandidate ??
      (canaryCandidateSpec
        ? {
            provider: canaryCandidateSpec.provider,
            model: canaryCandidateSpec.model,
            score: 0,
          }
        : undefined);
    const canaryCandidate =
      rawCanaryCandidate &&
      isPinnedProviderModelAllowed(
        rawCanaryCandidate.provider,
        rawCanaryCandidate.model,
        env,
      )
        ? rawCanaryCandidate
        : undefined;
    let hasCanaryCandidate = false;
    if (
      canaryCandidate &&
      ((canaryCandidateSpec !== null && !pipelineOpts?.canaryOverrideCandidate) ||
        isProviderEligible(
          canaryCandidate.provider,
          routingCtx,
          effectiveHealthMap,
          env,
          nowSec,
          true,
          true,
        ))
    ) {
      hasCanaryCandidate = true;
      candidates = [
        canaryCandidate,
        ...candidates.filter((c) => c.provider !== canaryCandidate.provider),
      ];
    }

    const canaryJsonSchema =
      hasCanaryCandidate && !isStream
        ? extractJsonSchemaFromResponseFormat(effectiveBody.response_format)
        : null;

    const configuredTtft = parsePositiveIntEnv(
      env.TTFT_TIMEOUT_MS,
      DEFAULT_TTFT_TIMEOUT_MS,
    );
    const ttftTimeoutMs =
      candidates[0]?.provider === "modal-vllm"
        ? Math.max(configuredTtft, MODAL_DEFAULT_TTFT_TIMEOUT_MS)
        : configuredTtft;
    const idleChunkTimeoutMs = parsePositiveIntEnv(
      env.IDLE_CHUNK_TIMEOUT_MS,
      DEFAULT_IDLE_CHUNK_TIMEOUT_MS,
    );

    const onCacheableCompletion = cacheDecision.allowWrite
      ? (info: CacheableCompletionInfo) => {
          const shouldWriteSemantic =
            semanticEligible && semanticQueryText !== null;
          const vectorId = shouldWriteSemantic
            ? buildSemanticVectorId(auth.tenantId, exactCacheKey)
            : null;
          const expiresAt = nowSec + DEFAULT_EXACT_CACHE_TTL_SEC;

          ctx.waitUntil(
            (async () => {
              try {
                const stored = await storeExactCache(env, {
                  cacheKey: exactCacheKey,
                  tenantId: auth.tenantId,
                  vectorId,
                  modelUsed: info.modelUsed,
                  provider: info.provider,
                  responseJson: info.responseJson,
                  parsedResponse: info.responsePayload,
                  byteLength: info.byteLength,
                  promptTokens: info.promptTokens,
                  completionTokens: info.completionTokens,
                  nowSec,
                  expiresAt,
                  responseFormat: effectiveBody.response_format,
                });
                if (
                  stored &&
                  shouldWriteSemantic &&
                  vectorId !== null &&
                  semanticQueryText !== null
                ) {
                  const schemaHash = await getSchemaHash();
                  await upsertSemanticCacheVector(env, {
                    vectorId,
                    exactCacheKey,
                    queryText: semanticQueryText,
                    queryVector: l2QueryVector,
                    tenantId: auth.tenantId,
                    modelGroup: cacheModelGroup,
                    promptRef: promptRef ?? "none",
                    schemaHash,
                    experimentVariant,
                    expiresAt,
                  });
                }
              } catch {
                // Cache persistence is best-effort and must never fail responses.
              }
            })(),
          );
        }
      : undefined;

    const res = await executeWithFailover(candidates, effectiveBody, env, {
      ttftTimeoutMs,
      idleChunkTimeoutMs,
      requestId,
      routeMode,
      cacheStatus,
      promptRef,
      experimentRef,
      sessionId,
      privacyStrict,
      buildInputPreview,
      estPromptTokens: routingCtx.estInputTokens,
      semanticTopScore,
      onComplete: scheduleTelemetry,
      onCacheableCompletion,
      validateResponse: canaryJsonSchema
        ? (parsed, candidateIndex) => {
            if (candidateIndex !== 0) {
              return true;
            }
            const choices = Array.isArray(parsed.choices) ? parsed.choices : [];
            const firstChoice = choices[0];
            const msg =
              typeof firstChoice === "object" && firstChoice !== null
                ? (firstChoice as { message?: unknown }).message
                : null;
            const content =
              typeof msg === "object" && msg !== null
                ? (msg as { content?: unknown }).content
                : null;
            if (typeof content !== "string") {
              return false;
            }
            try {
              const parsedContent = JSON.parse(content) as unknown;
              return validateJsonAgainstSchema(parsedContent, canaryJsonSchema)
                .valid;
            } catch {
              return false;
            }
          }
        : undefined,
    });
    if (shadowCandidateSpec && routingCtx.privacyMode !== "strict") {
      runShadowExperimentWaitUntil(
        ctx,
        env,
        auth,
        requestId,
        effectiveBody,
        resolved.prompt,
        shadowCandidateSpec,
        routingCtx.commercialSafe,
      );
    }
    return attachExperimentAndPromptHeaders(res, promptRef, experimentRef);
  } catch (err) {
    const isFailoverErr = err instanceof GatewayFailoverError;
    const isGatewayErr = err instanceof GatewayError;

    scheduleTelemetry({
      requestId,
      routeMode,
      provider: isFailoverErr ? err.lastProvider : "none",
      modelUsed: isFailoverErr ? err.lastModel : "none",
      promptRef,
      experimentRef,
      sessionId,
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
      privacyStrict,
      buildInputPreview,
      semanticTopScore,
      outputPreview: privacyStrict ? STRICT_PRIVACY_PLACEHOLDER : null,
    });

    throw err;
  }
}

/**
 * Handles `POST /v1/chat/completions` with scope enforcement, bounded body
 * parsing, and execution of the shared chat pipeline.
 */
export async function handleChatCompletions(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  rateLimitSnapshot?: RateLimitSnapshot,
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

  return await executeChatPipeline(
    req,
    body,
    env,
    ctx,
    auth,
    requestId,
    rateLimitSnapshot ? { rateLimitSnapshot } : undefined,
  );
}

/**
 * Handles `GET /v1/models` with atomic rate-limit enforcement, returning
 * virtual route models and configured upstream/student models whose circuit
 * is CLOSED or HALF_OPEN.
 */
export async function handleListModels(
  req: Request,
  env: Env,
  auth: AuthContext,
  ctx?: ExecutionContext,
  requestId = crypto.randomUUID(),
  rateLimitSnapshot?: RateLimitSnapshot,
): Promise<Response> {
  const requestStartMs = Date.now();
  const nowSec = Math.floor(requestStartMs / 1000);
  const requestPrivacyStrict =
    req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict" ||
    auth.privacyMode === "strict";
  try {
    await checkAndIncrementRateLimit(
      env.DB,
      auth,
      0,
      nowSec,
      rateLimitSnapshot,
    );
  } catch (err) {
    if (err instanceof GatewayError && err.status === 429) {
      let sessionId: string | null = null;
      try {
        sessionId = parseSessionHeader(req);
      } catch {
        sessionId = null;
      }
      emitRateLimit429TelemetryWaitUntil(ctx, env, auth, {
        requestId,
        routeMode: "explicit",
        errorCode: err.code,
        totalMs: Date.now() - requestStartMs,
        createdAtSec: nowSec,
        sessionId,
        privacyStrict: requestPrivacyStrict,
        inputPreview: requestPrivacyStrict ? STRICT_PRIVACY_PLACEHOLDER : null,
      });
    }
    throw err;
  }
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
