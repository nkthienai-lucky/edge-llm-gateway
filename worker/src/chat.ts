import {
  DEFAULT_EXACT_CACHE_TTL_SEC,
  acquireSingleflightSlot,
  buildCacheHitResponse,
  buildCacheHitResponseFromL0,
  buildRecordCacheHitStatement,
  evaluateCacheability,
  getCachePurgeEpoch,
  lookupExactCache,
  lookupL0Cache,
  persistPreparedExactCache,
  prepareExactCacheWrite,
  setL0Cache,
  storeExactCache,
  type SingleflightLease,
} from "./cache";
import { canonicalCacheKey } from "./canonical";
import {
  ALL_PROVIDER_IDS,
  loadProviderHealth,
  loadProviderHealthRaw,
} from "./circuit-breaker";
import {
  classifyChatForDecisionRouting,
  estimateDecisionCostUsd,
  isGeminiDecisionPrivacyAllowed,
  resolveEffectiveDecisionGuardrailMode,
  type ChatDecisionClassification,
} from "./decisions";
import { GatewayError, parseJsonBodyWithLength } from "./errors";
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
  NONE_SCHEMA_HASH,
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
  "auto:decision",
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

export function validateChatBody(body: unknown): ChatCompletionRequest {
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
  rateLimitAlreadyConsumed?: boolean;
}

function attachExperimentAndPromptHeaders(
  res: Response,
  promptRef: string | null,
  experimentRef: string | null,
  decisionInfo?: ChatDecisionClassification | null,
): Response {
  if (!promptRef && !experimentRef && !decisionInfo) {
    return res;
  }
  const needsPrompt =
    Boolean(promptRef) && res.headers.get("X-GW-Prompt-Version") !== promptRef;
  const needsExperiment =
    Boolean(experimentRef) &&
    res.headers.get("X-GW-Experiment") !== experimentRef;
  if (!needsPrompt && !needsExperiment && !decisionInfo) {
    return res;
  }
  const headers = new Headers(res.headers);
  if (promptRef) {
    headers.set("X-GW-Prompt-Version", promptRef);
  }
  if (experimentRef) {
    headers.set("X-GW-Experiment", experimentRef);
  }
  if (decisionInfo) {
    headers.set("X-GW-Decision-Route", decisionInfo.targetRoute);
    headers.set("X-GW-Decision-Complexity", decisionInfo.complexity);
    headers.set(
      "X-GW-Decision-Fresh",
      decisionInfo.requiresFreshInfo ? "true" : "false",
    );
    headers.set(
      "X-GW-Decision-Escalation",
      decisionInfo.escalationNeeded ? "true" : "false",
    );
    headers.set("X-GW-Decision-Cache", decisionInfo.cacheStatus);
    if (decisionInfo.injectionFlagged) {
      headers.set("X-GW-Decision-Risk", "prompt_injection");
    }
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
  "auto:decision",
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
  const baseEstTokens =
    typeof pipelineOpts?.estTokens === "number" &&
    Number.isFinite(pipelineOpts.estTokens)
      ? pipelineOpts.estTokens
      : estimateInputTokens(rawBody);
  const requestPrivacyStrict =
    req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict" ||
    auth.privacyMode === "strict";

  const runRateLimitCheck = async (tokensForCheck: number): Promise<void> => {
    if (pipelineOpts?.rateLimitAlreadyConsumed) {
      return;
    }
    try {
      await checkAndIncrementRateLimit(
        env.DB,
        auth,
        tokensForCheck,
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
  };

  let resolved!: Awaited<ReturnType<typeof resolvePromptAndExperiment>>;
  let healthMap: Map<ProviderId, ProviderHealthRow> | null = null;
  let effectiveBody!: ChatCompletionRequest;
  let routingCtx!: ReturnType<typeof resolveRoutingContext>;
  let effectiveEstTokens = baseEstTokens;

  try {
    resolved = await resolvePromptAndExperiment(req, rawBody, env, requestId);
    effectiveBody = resolved.effectiveBody;
    if (resolved.prompt) {
      const promptExtraChars =
        resolved.prompt.systemTemplate.length +
        (rawBody.response_format === undefined
          ? (resolved.prompt.schemaCharLen ?? 0)
          : 0);
      if (promptExtraChars > 0) {
        effectiveEstTokens += Math.ceil(promptExtraChars / 3.2);
      }
    }
    const promptDefaultRoute =
      pipelineOpts?.promptDefaultRoute ?? resolved.prompt?.defaultRoute;
    routingCtx = resolveRoutingContext(
      req,
      effectiveBody,
      auth,
      env,
      promptDefaultRoute,
      effectiveEstTokens,
    );
  } catch (prepErr) {
    if (prepErr instanceof GatewayError && prepErr.status === 403) {
      throw prepErr;
    }
    // Preserve 429/402 priority over prompt/routing validation errors.
    await runRateLimitCheck(baseEstTokens);
    throw prepErr;
  }

  const privacyStrict = routingCtx.privacyMode === "strict";
  const preRedactedSystem =
    resolved.prompt &&
    resolved.prompt.systemTemplateRedacted !== undefined &&
    effectiveBody.messages[0]?.role === "system" &&
    effectiveBody.messages[0]?.content === resolved.prompt.systemTemplate
      ? resolved.prompt.systemTemplateRedacted
      : undefined;
  const buildInputPreview = () =>
    buildMessagesPreview(effectiveBody.messages, undefined, preRedactedSystem);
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
    } else {
      healthMap = await loadProviderHealthRaw(env.DB, nowSec);
      if (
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
      (shadowCandidateSpec.provider === "paid-overflow" &&
        auth.tenantPlan !== "pro" &&
        auth.tenantPlan !== "internal") ||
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
  const semanticQueryText =
    cacheDecision.cacheControl === "default" &&
    env.ENABLE_SEMANTIC_CACHE?.trim().toLowerCase() === "true" &&
    Boolean(env.AI && env.VEC)
      ? extractSingleTurnSemanticText(effectiveBody, omitSystemForSemantic)
      : null;
  const semanticEligible =
    semanticQueryText !== null &&
    isSemanticCacheEligible(
      effectiveBody,
      cacheDecision,
      env,
      omitSystemForSemantic,
    );

  const cacheModelGroup = routingCtx.commercialSafe
    ? `${modelGroup}:commercial`
    : modelGroup;
  let exactCacheKey = "";
  let cachedSchemaHash: string | null = null;
  const getSchemaHash = async (): Promise<string> => {
    if (cachedSchemaHash !== null) {
      return cachedSchemaHash;
    }
    if (
      resolved.prompt &&
      rawBody.response_format === undefined &&
      resolved.prompt.schemaHash !== undefined
    ) {
      cachedSchemaHash = resolved.prompt.schemaHash;
      return cachedSchemaHash;
    }
    if (
      effectiveBody.response_format === undefined ||
      effectiveBody.response_format === null
    ) {
      cachedSchemaHash = NONE_SCHEMA_HASH;
      return cachedSchemaHash;
    }
    cachedSchemaHash = await computeResponseFormatHash(
      effectiveBody.response_format,
    );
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
  let sfLease: SingleflightLease | null = null;
  let sfHandoffToCacheWrite = false;
  const guardrailBlockMode =
    routeMode === "auto:decision" &&
    resolveEffectiveDecisionGuardrailMode(req, env) === "block";

  if (cacheDecision.allowRead && !guardrailBlockMode) {
    const l0Hit = lookupL0Cache(env.DB, exactCacheKey, auth.tenantId, nowSec);
    if (l0Hit) {
      await runRateLimitCheck(effectiveEstTokens);
      pipelineOpts?.onPromptResolved?.(resolved.prompt);
      const totalMs = Math.max(0, Date.now() - requestStartMs);
      writeTelemetryWaitUntil(ctx, env, auth, {
        requestId,
        routeMode,
        provider: "cache",
        modelUsed: l0Hit.payload.modelUsed,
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
        buildOutputPreview: () => {
          if (l0Hit.outputPreview === undefined) {
            l0Hit.outputPreview = extractResponsePreviewFromJson(
              l0Hit.payload.responseJson,
            );
          }
          return l0Hit.outputPreview;
        },
        extraDbStatements: [
          buildRecordCacheHitStatement(env.DB, exactCacheKey, auth.tenantId),
        ],
      });
      return buildCacheHitResponseFromL0(
        env.DB,
        l0Hit,
        isStream,
        "HIT-L1",
        requestId,
        routeMode,
        promptRef,
        experimentRef,
        totalMs,
      );
    }

    const [rlSettled, l1Settled, healthSettled] = await Promise.allSettled([
      runRateLimitCheck(effectiveEstTokens),
      lookupExactCache(env, exactCacheKey, auth.tenantId, nowSec, ctx, {
        deferHitRecord: true,
        useL0: false,
      }),
      healthMap !== null
        ? Promise.resolve(healthMap)
        : loadProviderHealthRaw(env.DB, nowSec),
    ]);
    if (rlSettled.status === "rejected") {
      throw rlSettled.reason;
    }
    if (healthSettled.status === "fulfilled") {
      healthMap = healthSettled.value;
    }
    pipelineOpts?.onPromptResolved?.(resolved.prompt);

    const l1Hit = l1Settled.status === "fulfilled" ? l1Settled.value : null;
    if (l1Hit) {
      const populatedL0 = setL0Cache(env.DB, l1Hit);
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
        extraDbStatements: [
          buildRecordCacheHitStatement(env.DB, exactCacheKey, auth.tenantId),
        ],
      });
      return populatedL0
        ? buildCacheHitResponseFromL0(
            env.DB,
            populatedL0,
            isStream,
            "HIT-L1",
            requestId,
            routeMode,
            promptRef,
            experimentRef,
            totalMs,
          )
        : buildCacheHitResponse(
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

    const singleflightEligible =
      cacheDecision.allowRead &&
      cacheDecision.allowWrite &&
      !privacyStrict &&
      !guardrailBlockMode &&
      !canaryCandidateSpec &&
      !pipelineOpts?.canaryOverrideCandidate &&
      !shadowCandidateSpec &&
      exactCacheKey.length > 0;

    if (singleflightEligible) {
      sfLease = acquireSingleflightSlot(env.DB, auth.tenantId, exactCacheKey);
      if (sfLease.role === "follower") {
        const coalesced = await sfLease.promise;
        if (coalesced !== null) {
          const populatedL0 = setL0Cache(env.DB, coalesced);
          const totalMs = Math.max(0, Date.now() - requestStartMs);
          writeTelemetryWaitUntil(ctx, env, auth, {
            requestId,
            routeMode,
            provider: "cache",
            modelUsed: coalesced.modelUsed,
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
            buildOutputPreview: () =>
              extractResponsePreviewFromJson(coalesced.responseJson),
            extraDbStatements: [
              buildRecordCacheHitStatement(env.DB, exactCacheKey, auth.tenantId),
            ],
          });
          const hitRes = populatedL0
            ? buildCacheHitResponseFromL0(
                env.DB,
                populatedL0,
                isStream,
                "HIT-L1",
                requestId,
                routeMode,
                promptRef,
                experimentRef,
                totalMs,
              )
            : buildCacheHitResponse(
                coalesced,
                isStream,
                "HIT-L1",
                requestId,
                routeMode,
                promptRef,
                experimentRef,
                totalMs,
              );
          hitRes.headers.set("X-GW-Coalesced", "true");
          return hitRes;
        }
        sfLease = null;
      }
    }

    let loadedHealthMap: Map<ProviderId, ProviderHealthRow>;
    let l2Result: Awaited<ReturnType<typeof lookupSemanticCacheWithVector>> | null;
    try {
      [loadedHealthMap, l2Result] = await Promise.all([
        healthMap !== null
          ? Promise.resolve(healthMap)
          : loadProviderHealthRaw(env.DB, nowSec),
        semanticEligible && semanticQueryText !== null
          ? getSchemaHash().then((schemaHash) =>
              lookupSemanticCacheWithVector(env, {
                queryText: semanticQueryText,
                tenantId: auth.tenantId,
                modelGroup: cacheModelGroup,
                promptRef: promptRef ?? "none",
                schemaHash,
                experimentVariant,
                nowSec,
                ctx,
              }),
            )
          : Promise.resolve(null),
      ]);
    } catch (preErr) {
      sfLease?.release();
      throw preErr;
    }
    healthMap = loadedHealthMap;

    if (l2Result) {
      l2QueryVector = l2Result.queryVector;
      semanticTopScore = l2Result.topScore;
      const l2Hit = l2Result.hit;
      if (l2Hit) {
        const promotedPayload = {
          cacheKey: exactCacheKey,
          tenantId: auth.tenantId,
          vectorId: null,
          modelUsed: l2Hit.payload.modelUsed,
          provider: l2Hit.payload.provider,
          responseJson: l2Hit.payload.responseJson,
          promptTokens: l2Hit.payload.promptTokens,
          completionTokens: l2Hit.payload.completionTokens,
          expiresAt: l2Hit.payload.expiresAt,
        };
        const promotedL0 = setL0Cache(env.DB, promotedPayload);
        sfLease?.settle(promotedPayload);
        ctx.waitUntil(
          storeExactCache(env, {
            cacheKey: exactCacheKey,
            tenantId: auth.tenantId,
            vectorId: null,
            modelUsed: l2Hit.payload.modelUsed,
            provider: l2Hit.payload.provider,
            responseJson: l2Hit.payload.responseJson,
            promptTokens: l2Hit.payload.promptTokens,
            completionTokens: l2Hit.payload.completionTokens,
            nowSec,
            expiresAt: l2Hit.payload.expiresAt,
            responseFormat: effectiveBody.response_format,
          }).catch(() => false),
        );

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
        return promotedL0
          ? buildCacheHitResponseFromL0(
              env.DB,
              promotedL0,
              isStream,
              "HIT-L2",
              requestId,
              routeMode,
              promptRef,
              experimentRef,
              totalMs,
            )
          : buildCacheHitResponse(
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
  } else {
    const [rlSettled, healthSettled] = await Promise.allSettled([
      runRateLimitCheck(effectiveEstTokens),
      healthMap !== null
        ? Promise.resolve(healthMap)
        : loadProviderHealthRaw(env.DB, nowSec),
    ]);
    if (rlSettled.status === "rejected") {
      throw rlSettled.reason;
    }
    if (healthSettled.status === "rejected") {
      throw healthSettled.reason;
    }
    healthMap = healthSettled.value;
    pipelineOpts?.onPromptResolved?.(resolved.prompt);
  }

  const cacheStatus: CacheStatus = cacheDecision.allowRead ? "MISS" : "BYPASS";

  let resolveTelemetryDone!: () => void;
  const telemetryDone = new Promise<void>((resolve) => {
    resolveTelemetryDone = resolve;
  });
  let telemetrySettled = false;

  let decisionExtraTokens = 0;
  let decisionExtraCost = 0;
  const scheduleTelemetry = (record: TelemetryRecord) => {
    if (telemetrySettled) {
      return;
    }
    telemetrySettled = true;
    const enrichedRecord =
      decisionExtraTokens > 0 || decisionExtraCost > 0
        ? {
            ...record,
            promptTokens: record.promptTokens + decisionExtraTokens,
            estimatedCostUsd: record.estimatedCostUsd + decisionExtraCost,
            chargeTokensAndCost: true,
          }
        : record;
    void writeTelemetryNow(env, auth, enrichedRecord).finally(() => {
      resolveTelemetryDone();
    });
  };

  ctx.waitUntil(telemetryDone);

  try {
    let effectiveRoutingCtx = routingCtx;
    let decisionInfo: ChatDecisionClassification | null = null;
    if (routingCtx.routeMode === "auto:decision") {
      if (healthMap === null) {
        healthMap = await loadProviderHealthRaw(env.DB, nowSec);
      }
      decisionInfo = await classifyChatForDecisionRouting(
        req,
        effectiveBody,
        auth,
        env,
        ctx,
        nowSec,
        Boolean(routingCtx.requiresStructuredOrTools),
        {
          allowCacheRead: cacheDecision.allowRead,
          allowCacheWrite: cacheDecision.allowWrite,
          healthMap,
        },
      );
      decisionExtraTokens = decisionInfo.inputTokens;
      decisionExtraCost = estimateDecisionCostUsd(decisionExtraTokens);
      if (decisionInfo.injectionBlocked) {
        throw new GatewayError(
          400,
          "guardrail_blocked",
          "Request blocked by Decision guardrail (prompt injection detected).",
        );
      }
      if (
        guardrailBlockMode &&
        cacheDecision.allowRead &&
        !decisionInfo.requiresFreshInfo
      ) {
        const postL0Hit = lookupL0Cache(
          env.DB,
          exactCacheKey,
          auth.tenantId,
          nowSec,
        );
        if (postL0Hit) {
          const totalMs = Math.max(0, Date.now() - requestStartMs);
          scheduleTelemetry({
            requestId,
            routeMode,
            provider: "cache",
            modelUsed: postL0Hit.payload.modelUsed,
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
            buildOutputPreview: () =>
              extractResponsePreviewFromJson(postL0Hit.payload.responseJson),
            extraDbStatements: [
              buildRecordCacheHitStatement(env.DB, exactCacheKey, auth.tenantId),
            ],
          });
          return attachExperimentAndPromptHeaders(
            buildCacheHitResponseFromL0(
              env.DB,
              postL0Hit,
              isStream,
              "HIT-L1",
              requestId,
              routeMode,
              promptRef,
              experimentRef,
              totalMs,
            ),
            promptRef,
            experimentRef,
            decisionInfo,
          );
        }

        const postL1Hit = await lookupExactCache(
          env,
          exactCacheKey,
          auth.tenantId,
          nowSec,
          ctx,
          { deferHitRecord: true, useL0: false },
        );
        if (postL1Hit) {
          const populatedL0 = setL0Cache(env.DB, postL1Hit);
          const totalMs = Math.max(0, Date.now() - requestStartMs);
          scheduleTelemetry({
            requestId,
            routeMode,
            provider: "cache",
            modelUsed: postL1Hit.modelUsed,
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
            buildOutputPreview: () =>
              extractResponsePreviewFromJson(postL1Hit.responseJson),
            extraDbStatements: [
              buildRecordCacheHitStatement(env.DB, exactCacheKey, auth.tenantId),
            ],
          });
          const hitRes = populatedL0
            ? buildCacheHitResponseFromL0(
                env.DB,
                populatedL0,
                isStream,
                "HIT-L1",
                requestId,
                routeMode,
                promptRef,
                experimentRef,
                totalMs,
              )
            : buildCacheHitResponse(
                postL1Hit,
                isStream,
                "HIT-L1",
                requestId,
                routeMode,
                promptRef,
                experimentRef,
                totalMs,
              );
          return attachExperimentAndPromptHeaders(
            hitRes,
            promptRef,
            experimentRef,
            decisionInfo,
          );
        }
      }
      effectiveRoutingCtx = {
        ...routingCtx,
        routeMode: decisionInfo.targetRoute,
      };
    }

    const effectiveHealthMap = healthMap;
    const modalHealth = effectiveHealthMap.get("modal-vllm");
    const modalCircuitOpen =
      modalHealth?.circuit_state === "OPEN" &&
      nowSec < modalHealth.cooldown_until;
    if (
      effectiveRoutingCtx.routeMode === "auto:distilled" &&
      !modalCircuitOpen &&
      isModalPrewarmEnabled(env) &&
      !isModalWarm(env, requestStartMs, effectiveHealthMap, nowSec)
    ) {
      ctx.waitUntil(prewarmModalHealthWaitUntil(env).catch(() => false));
    }
    let candidates = selectCandidates(
      effectiveRoutingCtx,
      effectiveHealthMap,
      env,
      nowSec,
      env.DB,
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
          effectiveRoutingCtx,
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

    const allowCacheWriteAfterDecision =
      cacheDecision.allowWrite &&
      !(decisionInfo?.requiresFreshInfo ?? false) &&
      !(decisionInfo?.injectionFlagged ?? false);

    const startedPurgeEpoch = getCachePurgeEpoch(env.DB);
    const leaderLease = sfLease?.role === "leader" ? sfLease : null;
    const onCacheableCompletion = allowCacheWriteAfterDecision
      ? (info: CacheableCompletionInfo) => {
          const shouldWriteSemantic =
            semanticEligible && semanticQueryText !== null;
          const vectorId = shouldWriteSemantic
            ? buildSemanticVectorId(auth.tenantId, exactCacheKey)
            : null;
          const expiresAt = nowSec + DEFAULT_EXACT_CACHE_TTL_SEC;
          const prepared = prepareExactCacheWrite({
            cacheKey: exactCacheKey,
            tenantId: auth.tenantId,
            vectorId,
            modelUsed: info.modelUsed,
            provider: info.provider,
            responseJson: info.responseJson,
            parsedResponse: info.responsePayload,
            byteLength: info.byteLength,
            prebuiltJsonBytes: info.prebuiltJsonBytes,
            startedPurgeEpoch,
            promptTokens: info.promptTokens,
            completionTokens: info.completionTokens,
            nowSec,
            expiresAt,
            responseFormat: effectiveBody.response_format,
          });
          if (!prepared) {
            leaderLease?.release();
            return;
          }
          if (getCachePurgeEpoch(env.DB) === startedPurgeEpoch) {
            setL0Cache(env.DB, prepared.payload, Date.now(), prepared.jsonBytes);
            leaderLease?.settle(prepared.payload);
          } else {
            leaderLease?.release();
          }
          if (leaderLease) {
            sfHandoffToCacheWrite = true;
          }

          ctx.waitUntil(
            (async () => {
              try {
                const stored = await persistPreparedExactCache(env, prepared);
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
              } finally {
                leaderLease?.release();
              }
            })(),
          );
        }
      : undefined;

    if (leaderLease) {
      void telemetryDone.finally(() => {
        if (!sfHandoffToCacheWrite) {
          leaderLease.release();
        }
      });
    }

    const configuredHedgeDelay = parsePositiveIntEnv(env.HEDGE_DELAY_MS, 0);
    const hedgeHeaderDisabled =
      req.headers.get("x-gw-no-hedge")?.trim().toLowerCase() === "true";
    const hedgeDelayMs =
      configuredHedgeDelay >= 100 &&
      !hedgeHeaderDisabled &&
      !routingCtx.noFallback &&
      effectiveRoutingCtx.routeMode !== "explicit" &&
      !hasCanaryCandidate
        ? configuredHedgeDelay
        : undefined;

    const res = await executeWithFailover(candidates, effectiveBody, env, {
      ttftTimeoutMs,
      idleChunkTimeoutMs,
      hedgeDelayMs,
      db: env.DB,
      healthMap: effectiveHealthMap,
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
    return attachExperimentAndPromptHeaders(
      res,
      promptRef,
      experimentRef,
      decisionInfo,
    );
  } catch (err) {
    sfLease?.release();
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
  preReadBodyPromise?: Promise<{ data: unknown; rawChars: number }>,
  rateLimitAlreadyConsumed = false,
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
  const { data: rawBody, rawChars } = await (preReadBodyPromise ??
    parseJsonBodyWithLength<unknown>(req, maxBytes));
  const body = validateChatBody(rawBody);
  const estTokens =
    rawChars > 0
      ? Math.max(1, Math.ceil(rawChars / 3.2))
      : estimateInputTokens(body);

  return await executeChatPipeline(
    req,
    body,
    env,
    ctx,
    auth,
    requestId,
    { estTokens, rateLimitSnapshot, rateLimitAlreadyConsumed },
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
  rateLimitAlreadyConsumed = false,
): Promise<Response> {
  const requestStartMs = Date.now();
  const nowSec = Math.floor(requestStartMs / 1000);
  const requestPrivacyStrict =
    req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict" ||
    auth.privacyMode === "strict";
  if (!rateLimitAlreadyConsumed) {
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
    if (
      provider === "paid-overflow" &&
      auth.tenantPlan !== "pro" &&
      auth.tenantPlan !== "internal"
    ) {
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

  const decisionAndLiveAllowed =
    isProviderConfigured("gemini", env) &&
    isGeminiDecisionPrivacyAllowed(req, auth, env) &&
    (() => {
      const gemHealth = healthMap.get("gemini");
      return !(
        gemHealth &&
        gemHealth.circuit_state === "OPEN" &&
        nowSec < gemHealth.cooldown_until
      );
    })();
  if (decisionAndLiveAllowed) {
    const extraGeminiModels = [
      env.GEMINI_DECISION_MODEL?.trim() || "gemini-decision-1",
      env.GEMINI_LIVE_MODEL?.trim() || "gemini-3.8-live",
      env.GEMINI_LIVE_THINKING_MODEL?.trim() ||
        "gemini-3.8-live-extended-thinking",
      env.GEMINI_LIVE_TRANSLATE_MODEL?.trim() ||
        "gemini-3.5-live-translate-preview",
      env.GEMINI_LIVE_TRANSCRIBE_MODEL?.trim() || "gemini-3.5-transcribe-live",
    ];
    for (const gemId of extraGeminiModels) {
      if (!data.some((entry) => entry.id === gemId)) {
        data.push({
          id: gemId,
          object: "model",
          created: 0,
          owned_by: "gemini",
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
