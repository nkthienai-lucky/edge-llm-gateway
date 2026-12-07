import { parseSessionHeader } from "./chat";
import {
  isGeminiDecisionPrivacyAllowed,
  parseRetryAfterSeconds,
} from "./decisions";
import {
  GatewayError,
  parseJsonBodyWithLength,
  readResponseTextBounded,
} from "./errors";
import {
  STRICT_PRIVACY_PLACEHOLDER,
  emitRateLimit429TelemetryWaitUntil,
  truncateChars,
} from "./llmops";
import { loadPromptBySpec } from "./prompts";
import { checkAndIncrementRateLimit, type RateLimitSnapshot } from "./ratelimit";
import { redactSecrets } from "./redact";
import { writeTelemetryWaitUntil } from "./telemetry";
import type { AuthContext, Env } from "./types";

const GEMINI_AUTH_TOKENS_URL =
  "https://generativelanguage.googleapis.com/v1beta/auth_tokens";
const GEMINI_LIVE_WS_URL =
  "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained";
const DEFAULT_MAX_REQUEST_BYTES = 65536;
const AUTH_TOKEN_TIMEOUT_MS = 8000;
const MAX_SYSTEM_INSTRUCTION_CHARS = 4096;

const FREE_MAX_TTL_SEC = 300;
const PRO_MAX_TTL_SEC = 1800;
const MIN_TTL_SEC = 30;
const DEFAULT_NEW_SESSION_TTL_SEC = 60;
const MIN_NEW_SESSION_TTL_SEC = 15;
const MAX_NEW_SESSION_TTL_SEC = 300;

const LIVE_MODEL_RE =
  /^gemini-(4|3\.8|3\.5|3|2\.5)-[a-z0-9.-]*(?:live|transcribe|translate|native-audio)[a-z0-9.-]*$/;
const MAX_LIVE_MODEL_LEN = 80;
const BCP47_LANG_RE = /^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8}){0,2}$/;

export type LiveMode =
  | "live"
  | "live_thinking"
  | "live_translate"
  | "live_transcribe";

const VALID_LIVE_MODES = new Set<LiveMode>([
  "live",
  "live_thinking",
  "live_translate",
  "live_transcribe",
]);

const VALID_THINKING_LEVELS = new Set(["low", "medium", "high"]);

export interface LiveTokenRequest {
  mode: LiveMode;
  model: string;
  ttlSec: number;
  newSessionTtlSec: number;
  responseModalities: Array<"AUDIO" | "TEXT">;
  targetLanguageCode?: string;
  echoTargetLanguage: boolean;
  systemInstruction?: string;
  thinkingLevel?: "low" | "medium" | "high";
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parsePositiveIntEnv(
  raw: string | undefined,
  fallback: number,
): number {
  if (typeof raw !== "string") {
    return fallback;
  }
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : fallback;
}

export function resolveLiveModelForMode(mode: LiveMode, env: Env): string {
  switch (mode) {
    case "live":
      return env.GEMINI_LIVE_MODEL?.trim() || "gemini-3.8-live";
    case "live_thinking":
      return (
        env.GEMINI_LIVE_THINKING_MODEL?.trim() ||
        "gemini-3.8-live-extended-thinking"
      );
    case "live_translate":
      return (
        env.GEMINI_LIVE_TRANSLATE_MODEL?.trim() ||
        "gemini-3.5-live-translate-preview"
      );
    case "live_transcribe":
      return (
        env.GEMINI_LIVE_TRANSCRIBE_MODEL?.trim() || "gemini-3.5-transcribe-live"
      );
  }
}

export function validateLiveTokenRequest(
  rawBody: unknown,
  auth: AuthContext,
  env: Env,
): { request: LiveTokenRequest; planMaxTtlSec: number } {
  const body =
    rawBody === undefined || rawBody === null ? {} : rawBody;
  if (!isPlainObject(body)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  let mode: LiveMode = "live";
  if (body.mode !== undefined) {
    if (
      typeof body.mode !== "string" ||
      !VALID_LIVE_MODES.has(body.mode.trim() as LiveMode)
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'mode' must be one of live, live_thinking, live_translate, live_transcribe.",
      );
    }
    mode = body.mode.trim() as LiveMode;
  }

  let model = resolveLiveModelForMode(mode, env);
  if (body.model !== undefined) {
    if (typeof body.model !== "string" || body.model.trim().length === 0) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'model' must be a non-empty string when provided.",
      );
    }
    const candidate = body.model.trim().replace(/^models\//, "");
    if (
      candidate.length > MAX_LIVE_MODEL_LEN ||
      !LIVE_MODEL_RE.test(candidate)
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Unsupported or invalid Gemini Live model '${candidate}'.`,
      );
    }
    model = candidate;
  }

  const planMaxTtlSec =
    auth.tenantPlan === "pro" || auth.tenantPlan === "internal"
      ? PRO_MAX_TTL_SEC
      : FREE_MAX_TTL_SEC;
  const defaultTtlSec =
    auth.tenantPlan === "pro" || auth.tenantPlan === "internal"
      ? 900
      : FREE_MAX_TTL_SEC;

  let ttlSec = defaultTtlSec;
  if (body.ttl_sec !== undefined) {
    if (
      typeof body.ttl_sec !== "number" ||
      !Number.isFinite(body.ttl_sec) ||
      body.ttl_sec <= 0
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'ttl_sec' must be a positive number.",
      );
    }
    ttlSec = Math.min(planMaxTtlSec, Math.max(MIN_TTL_SEC, Math.floor(body.ttl_sec)));
  }

  let newSessionTtlSec = DEFAULT_NEW_SESSION_TTL_SEC;
  if (body.new_session_ttl_sec !== undefined) {
    if (
      typeof body.new_session_ttl_sec !== "number" ||
      !Number.isFinite(body.new_session_ttl_sec) ||
      body.new_session_ttl_sec <= 0
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'new_session_ttl_sec' must be a positive number.",
      );
    }
    newSessionTtlSec = Math.min(
      MAX_NEW_SESSION_TTL_SEC,
      Math.max(MIN_NEW_SESSION_TTL_SEC, Math.floor(body.new_session_ttl_sec)),
    );
  }
  newSessionTtlSec = Math.min(newSessionTtlSec, ttlSec);

  let responseModalities: Array<"AUDIO" | "TEXT"> =
    mode === "live_transcribe" ? ["TEXT"] : ["AUDIO"];
  if (body.response_modalities !== undefined) {
    if (
      !Array.isArray(body.response_modalities) ||
      body.response_modalities.length !== 1
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'response_modalities' must contain exactly one entry ('AUDIO' or 'TEXT').",
      );
    }
    const item = body.response_modalities[0];
    if (typeof item !== "string") {
      throw new GatewayError(
        400,
        "invalid_request",
        "Entry in 'response_modalities' must be 'AUDIO' or 'TEXT'.",
      );
    }
    const upper = item.trim().toUpperCase();
    if (upper !== "AUDIO" && upper !== "TEXT") {
      throw new GatewayError(
        400,
        "invalid_request",
        "Entry in 'response_modalities' must be 'AUDIO' or 'TEXT'.",
      );
    }
    if (mode === "live_translate" && upper !== "AUDIO") {
      throw new GatewayError(
        400,
        "invalid_request",
        "Mode 'live_translate' requires response_modalities=['AUDIO'].",
      );
    }
    responseModalities = [upper];
  }

  let targetLanguageCode: string | undefined;
  if (body.target_language_code !== undefined) {
    if (
      typeof body.target_language_code !== "string" ||
      !BCP47_LANG_RE.test(body.target_language_code.trim())
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'target_language_code' must be a valid BCP-47 language tag (e.g. 'vi', 'en', 'ja').",
      );
    }
    targetLanguageCode = body.target_language_code.trim();
  }
  if (mode === "live_translate" && !targetLanguageCode) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'target_language_code' is required when mode is 'live_translate'.",
    );
  }

  const echoTargetLanguage =
    typeof body.echo_target_language === "boolean"
      ? body.echo_target_language
      : mode === "live_translate";

  let systemInstruction: string | undefined;
  if (body.system_instruction !== undefined) {
    if (
      typeof body.system_instruction !== "string" ||
      body.system_instruction.trim().length === 0
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'system_instruction' must be a non-empty string when provided.",
      );
    }
    if (body.system_instruction.length > MAX_SYSTEM_INSTRUCTION_CHARS) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Field 'system_instruction' exceeds ${MAX_SYSTEM_INSTRUCTION_CHARS} characters.`,
      );
    }
    systemInstruction = body.system_instruction.trim();
  }

  let thinkingLevel: "low" | "medium" | "high" | undefined;
  if (body.thinking_level !== undefined) {
    if (mode !== "live_thinking") {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'thinking_level' is only supported when mode is 'live_thinking'.",
      );
    }
    if (
      typeof body.thinking_level !== "string" ||
      !VALID_THINKING_LEVELS.has(body.thinking_level.trim().toLowerCase())
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'thinking_level' must be one of low, medium, high.",
      );
    }
    thinkingLevel = body.thinking_level.trim().toLowerCase() as
      | "low"
      | "medium"
      | "high";
  }

  return {
    request: {
      mode,
      model,
      ttlSec,
      newSessionTtlSec,
      responseModalities,
      targetLanguageCode,
      echoTargetLanguage,
      systemInstruction,
      thinkingLevel,
    },
    planMaxTtlSec,
  };
}

/**
 * Handles `POST /v1/live/token`: issues a short-lived Ephemeral Auth Token via
 * Gemini `v1beta/auth_tokens` constrained to the resolved Live/Translate model
 * and optional Prompt Registry `system_instruction`, keeping WebSocket audio
 * completely off Cloudflare Worker CPU.
 */
export async function handleLiveToken(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  prefetchedRateLimit?: RateLimitSnapshot,
  preReadBodyPromise?: Promise<{ data: unknown; rawChars: number }>,
  rateLimitAlreadyConsumed = false,
): Promise<Response> {
  if (!auth.scopes.includes("live") && !auth.scopes.includes("chat")) {
    throw new GatewayError(
      403,
      "scope_forbidden",
      "API key does not include 'live' or 'chat' scope.",
    );
  }

  if (!isGeminiDecisionPrivacyAllowed(req, auth, env)) {
    throw new GatewayError(
      403,
      "privacy_blocked",
      "Gemini Live API token broker is blocked under strict data privacy unless GEMINI_DECISION_COMMERCIAL_SAFE is enabled.",
    );
  }

  const sessionId = parseSessionHeader(req);
  const maxBytes = parsePositiveIntEnv(
    env.MAX_REQUEST_BYTES,
    DEFAULT_MAX_REQUEST_BYTES,
  );
  const { data: rawBody } = preReadBodyPromise
    ? await preReadBodyPromise
    : await parseJsonBodyWithLength<unknown>(req, maxBytes);
  const { request: liveReq, planMaxTtlSec } = validateLiveTokenRequest(
    rawBody,
    auth,
    env,
  );

  const apiKey = env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    throw new GatewayError(
      502,
      "provider_unconfigured",
      "GEMINI_API_KEY is required for Gemini Live ephemeral tokens.",
    );
  }

  const startMs = Date.now();
  const nowSec = Math.floor(startMs / 1000);
  const privacyStrict =
    auth.privacyMode === "strict" ||
    req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict";

  let resolvedPromptRef: string | null = null;
  let effectiveSystemInstruction = liveReq.systemInstruction;
  const promptSpec = req.headers.get("x-gw-prompt")?.trim();

  const runRateLimit = async () => {
    if (rateLimitAlreadyConsumed) {
      return;
    }
    try {
      await checkAndIncrementRateLimit(
        env.DB,
        auth,
        1,
        nowSec,
        prefetchedRateLimit,
      );
    } catch (err) {
      if (err instanceof GatewayError && err.status === 429) {
        emitRateLimit429TelemetryWaitUntil(ctx, env, auth, {
          requestId,
          routeMode: "live_token",
          errorCode: err.code,
          totalMs: Date.now() - startMs,
          createdAtSec: nowSec,
          sessionId,
          privacyStrict,
          inputPreview: STRICT_PRIVACY_PLACEHOLDER,
          inputPreviewPreScrubbed: true,
        });
      }
      throw err;
    }
  };

  // Prioritize 429 rate-limit before exposing D1 X-GW-Prompt errors (404/409).
  const [rlSettled, promptSettled] = await Promise.allSettled([
    runRateLimit(),
    promptSpec ? loadPromptBySpec(env.DB, promptSpec) : Promise.resolve(null),
  ]);
  if (rlSettled.status === "rejected") {
    throw rlSettled.reason;
  }
  if (promptSettled.status === "rejected") {
    throw promptSettled.reason;
  }
  if (promptSettled.value) {
    resolvedPromptRef = promptSettled.value.promptRef;
    effectiveSystemInstruction = promptSettled.value.systemTemplate;
  }

  const expireTime = new Date(startMs + liveReq.ttlSec * 1000).toISOString();
  const newSessionExpireTime = new Date(
    startMs + liveReq.newSessionTtlSec * 1000,
  ).toISOString();

  const generationConfig: Record<string, unknown> = {
    responseModalities: liveReq.responseModalities,
  };
  if (liveReq.mode === "live_translate" && liveReq.targetLanguageCode) {
    generationConfig.translationConfig = {
      targetLanguageCode: liveReq.targetLanguageCode,
      echoTargetLanguage: liveReq.echoTargetLanguage,
    };
  }
  if (liveReq.mode === "live_thinking" && liveReq.thinkingLevel) {
    generationConfig.thinkingConfig = {
      thinkingLevel: liveReq.thinkingLevel.toUpperCase(),
    };
  }

  const bidiSetup: Record<string, unknown> = {
    model: `models/${liveReq.model}`,
    generationConfig,
    sessionResumption: {},
  };
  if (liveReq.mode === "live_transcribe") {
    bidiSetup.inputAudioTranscription = {};
  } else if (liveReq.mode === "live_translate") {
    bidiSetup.inputAudioTranscription = {};
    bidiSetup.outputAudioTranscription = {};
  }
  if (effectiveSystemInstruction) {
    bidiSetup.systemInstruction = {
      parts: [{ text: effectiveSystemInstruction }],
    };
  }

  const upstreamPayload = {
    uses: 1,
    expireTime,
    newSessionExpireTime,
    bidiGenerateContentSetup: bidiSetup,
  };

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), AUTH_TOKEN_TIMEOUT_MS);

  let upstreamRes: Response;
  try {
    upstreamRes = await fetch(GEMINI_AUTH_TOKENS_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: JSON.stringify(upstreamPayload),
      redirect: "error",
      signal: controller.signal,
    });
  } catch (err) {
    const timedOut =
      err instanceof Error &&
      (err.name === "AbortError" || err.message.toLowerCase().includes("abort"));
    const errorCode = timedOut ? "upstream_timeout" : "upstream_error";
    writeTelemetryWaitUntil(ctx, env, auth, {
      requestId,
      routeMode: "live_token",
      provider: "gemini",
      modelUsed: liveReq.model,
      promptRef: resolvedPromptRef,
      experimentRef: null,
      sessionId,
      cacheStatus: "BYPASS",
      statusCode: timedOut ? 504 : 502,
      errorCode,
      ttftMs: null,
      totalMs: Date.now() - startMs,
      promptTokens: 0,
      completionTokens: 0,
      estimatedCostUsd: 0,
      ok: false,
      createdAtSec: nowSec,
      privacyStrict,
      failedAttempts: [{ provider: "gemini", errorCode, retryAfterSec: null }],
    });
    throw new GatewayError(
      timedOut ? 504 : 502,
      errorCode,
      timedOut
        ? `Gemini auth_tokens timed out after ${AUTH_TOKEN_TIMEOUT_MS}ms.`
        : "Gemini auth_tokens request failed.",
    );
  } finally {
    clearTimeout(timer);
  }

  const rawText = await readResponseTextBounded(upstreamRes, 65536);
  if (!upstreamRes.ok) {
    const safeDetail =
      truncateChars(redactSecrets(truncateChars(rawText, 1024) ?? ""), 300) ??
      "";
    const status =
      upstreamRes.status === 400 || upstreamRes.status === 422
        ? 400
        : upstreamRes.status === 429
          ? 429
          : 502;
    const errorCode =
      status === 400
        ? "invalid_request"
        : status === 429
          ? "rate_limit_exceeded"
          : "upstream_error";
    const retryAfterSec =
      status === 429 ? parseRetryAfterSeconds(upstreamRes) : null;
    writeTelemetryWaitUntil(ctx, env, auth, {
      requestId,
      routeMode: "live_token",
      provider: "gemini",
      modelUsed: liveReq.model,
      promptRef: resolvedPromptRef,
      experimentRef: null,
      sessionId,
      cacheStatus: "BYPASS",
      statusCode: status,
      errorCode,
      ttftMs: null,
      totalMs: Date.now() - startMs,
      promptTokens: 0,
      completionTokens: 0,
      estimatedCostUsd: 0,
      ok: false,
      createdAtSec: nowSec,
      privacyStrict,
      failedAttempts:
        status === 400
          ? []
          : [{ provider: "gemini", errorCode, retryAfterSec }],
    });
    throw new GatewayError(
      status,
      errorCode,
      `Gemini Live auth_tokens error (${upstreamRes.status}): ${safeDetail}`,
      retryAfterSec ?? undefined,
    );
  }

  let parsedTokenUnknown: unknown;
  try {
    parsedTokenUnknown = JSON.parse(rawText);
  } catch {
    writeTelemetryWaitUntil(ctx, env, auth, {
      requestId,
      routeMode: "live_token",
      provider: "gemini",
      modelUsed: liveReq.model,
      promptRef: resolvedPromptRef,
      experimentRef: null,
      sessionId,
      cacheStatus: "BYPASS",
      statusCode: 502,
      errorCode: "upstream_error",
      ttftMs: null,
      totalMs: Date.now() - startMs,
      promptTokens: 0,
      completionTokens: 0,
      estimatedCostUsd: 0,
      ok: false,
      createdAtSec: nowSec,
      privacyStrict,
      failedAttempts: [
        { provider: "gemini", errorCode: "upstream_error", retryAfterSec: null },
      ],
    });
    throw new GatewayError(
      502,
      "upstream_error",
      "Gemini auth_tokens returned invalid JSON.",
    );
  }

  const parsedToken = isPlainObject(parsedTokenUnknown)
    ? (parsedTokenUnknown as { name?: unknown })
    : {};
  if (typeof parsedToken.name !== "string" || parsedToken.name.trim().length === 0) {
    writeTelemetryWaitUntil(ctx, env, auth, {
      requestId,
      routeMode: "live_token",
      provider: "gemini",
      modelUsed: liveReq.model,
      promptRef: resolvedPromptRef,
      experimentRef: null,
      sessionId,
      cacheStatus: "BYPASS",
      statusCode: 502,
      errorCode: "upstream_error",
      ttftMs: null,
      totalMs: Date.now() - startMs,
      promptTokens: 0,
      completionTokens: 0,
      estimatedCostUsd: 0,
      ok: false,
      createdAtSec: nowSec,
      privacyStrict,
      failedAttempts: [
        { provider: "gemini", errorCode: "upstream_error", retryAfterSec: null },
      ],
    });
    throw new GatewayError(
      502,
      "upstream_error",
      "Gemini auth_tokens response missing token 'name'.",
    );
  }

  const latencyMs = Math.max(0, Date.now() - startMs);
  writeTelemetryWaitUntil(ctx, env, auth, {
    requestId,
    routeMode: "live_token",
    provider: "gemini",
    modelUsed: liveReq.model,
    promptRef: resolvedPromptRef,
    experimentRef: null,
    sessionId,
    cacheStatus: "BYPASS",
    statusCode: 200,
    errorCode: null,
    ttftMs: latencyMs,
    totalMs: latencyMs,
    promptTokens: 0,
    completionTokens: 0,
    estimatedCostUsd: 0,
    ok: true,
    createdAtSec: nowSec,
    privacyStrict,
    failedAttempts: [],
  });

  return new Response(
    JSON.stringify({
      token: parsedToken.name,
      ws_url: GEMINI_LIVE_WS_URL,
      model: liveReq.model,
      mode: liveReq.mode,
      expire_time: expireTime,
      new_session_expire_time: newSessionExpireTime,
      uses: 1,
      prompt_ref: resolvedPromptRef,
      plan_max_ttl_sec: planMaxTtlSec,
    }),
    {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-GW-Provider": "gemini",
        "X-GW-Model-Used": liveReq.model,
        "X-GW-TTFT-Ms": String(Math.round(latencyMs)),
        "X-GW-Request-Id": requestId,
      },
    },
  );
}
