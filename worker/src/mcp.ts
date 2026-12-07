import { executeChatPipeline } from "./chat";
import { loadProviderHealth } from "./circuit-breaker";
import {
  callGeminiDecision,
  estimateDecisionCostUsd,
  isGeminiDecisionPrivacyAllowed,
  validateDecisionRequest,
} from "./decisions";
import { GatewayError, parseJsonBody } from "./errors";
import {
  STRICT_PRIVACY_PLACEHOLDER,
  emitRateLimit429TelemetryWaitUntil,
  truncateChars,
} from "./llmops";
import { listActivePrompts, loadPromptBySpec } from "./prompts";
import {
  checkAndIncrementRateLimit,
  estimateInputTokens,
  type RateLimitSnapshot,
} from "./ratelimit";
import { redactPiiText, redactSecrets } from "./redact";
import { validateJsonAgainstSchema } from "./schema-check";
import { writeTelemetryWaitUntil } from "./telemetry";
import type {
  AuthContext,
  ChatCompletionRequest,
  ChatMessage,
  Env,
  ResolvedPrompt,
} from "./types";

const DEFAULT_MAX_REQUEST_BYTES = 65536;
const JSON_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
};

type JsonRpcId = string | number | null;

const MCP_TOOLS = [
  {
    name: "gateway_complete",
    description:
      "Execute a chat completion through the gateway smart router and 2-tier cache.",
    inputSchema: {
      type: "object",
      properties: {
        prompt: {
          type: "string",
          description: "User prompt text to complete.",
        },
        route: {
          type: "string",
          description:
            "Optional route mode (auto:fastest, auto:smart, auto:quota, auto:distilled, auto:decision) or <provider>:<model>.",
        },
        system: {
          type: "string",
          description: "Optional system prompt.",
        },
        max_tokens: {
          type: "integer",
          minimum: 1,
          description: "Optional max completion tokens.",
        },
      },
      required: ["prompt"],
      additionalProperties: false,
    },
  },
  {
    name: "gateway_extract_json",
    description:
      "Extract structured JSON from text at temperature=0 and validate against the given JSON Schema.",
    inputSchema: {
      type: "object",
      properties: {
        text: {
          type: "string",
          description: "Input text to extract structured data from.",
        },
        json_schema: {
          type: "object",
          description: "JSON Schema object the extracted JSON must satisfy.",
        },
        route: {
          type: "string",
          description:
            "Optional route mode (e.g. auto:distilled) or <provider>:<model>.",
        },
      },
      required: ["text", "json_schema"],
      additionalProperties: false,
    },
  },
  {
    name: "gateway_provider_status",
    description:
      "Read provider circuit-breaker state, EWMA TTFT latency, and daily request counts from D1.",
    inputSchema: {
      type: "object",
      properties: {},
      required: [],
      additionalProperties: false,
    },
  },
  {
    name: "gateway_eval_prompt",
    description:
      "Evaluate an active prompt from the Prompt Registry on sample input with optional JSON Schema verification.",
    inputSchema: {
      type: "object",
      properties: {
        prompt_slug: {
          type: "string",
          description: "Prompt slug or <slug>@v<N> specification.",
        },
        sample_input: {
          type: "string",
          description: "Sample user input to evaluate the prompt against.",
        },
        expected_schema: {
          type: "object",
          description: "Optional JSON Schema override for response validation.",
        },
      },
      required: ["prompt_slug", "sample_input"],
      additionalProperties: false,
    },
  },
  {
    name: "gateway_decide",
    description:
      "Evaluate calibrated zero-output-token binary (noul), choice, or rubric score questions over text or multimodal input via gemini-decision-1.",
    inputSchema: {
      type: "object",
      properties: {
        input: {
          description: "Input text or multimodal content to evaluate.",
        },
        questions: {
          type: "object",
          description: "Map of question IDs to noul, choice, or score specifications.",
        },
        model: {
          type: "string",
          description: "Optional decision model override (default gemini-decision-1).",
        },
      },
      required: ["input", "questions"],
      additionalProperties: false,
    },
  },
] as const;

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
  return Number.isFinite(parsed) && parsed > 0
    ? Math.floor(parsed)
    : fallback;
}

function isValidJsonRpcId(value: unknown): value is JsonRpcId {
  return (
    value === null ||
    typeof value === "string" ||
    (typeof value === "number" && Number.isFinite(value))
  );
}

function jsonRpcResult(id: JsonRpcId, result: unknown): Response {
  return new Response(
    JSON.stringify({
      jsonrpc: "2.0",
      id,
      result,
    }),
    { status: 200, headers: JSON_HEADERS },
  );
}

function jsonRpcError(id: JsonRpcId, code: number, message: string): Response {
  return new Response(
    JSON.stringify({
      jsonrpc: "2.0",
      id,
      error: {
        code,
        message,
      },
    }),
    { status: 200, headers: JSON_HEADERS },
  );
}

const SAFE_HEADER_TOKEN_RE = /^[\x21-\x7E]+$/;

function redactErrorText(text: string): string {
  return redactSecrets(text);
}

function parseHeaderInt(raw: string | null): number {
  if (!raw) {
    return 0;
  }
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed >= 0 ? Math.round(parsed) : 0;
}

function extractAssistantText(payload: Record<string, unknown>): string {
  if (!Array.isArray(payload.choices) || payload.choices.length === 0) {
    return "";
  }
  const first = payload.choices[0];
  if (!isPlainObject(first) || !isPlainObject(first.message)) {
    return "";
  }
  const content = first.message.content;
  if (typeof content === "string") {
    return content;
  }
  if (Array.isArray(content)) {
    return content
      .map((part) =>
        isPlainObject(part) && typeof part.text === "string" ? part.text : "",
      )
      .join("");
  }
  return "";
}

function buildSyntheticRequest(
  sourceReq: Request,
  opts: {
    route?: string;
    promptSpec?: string;
  } = {},
): { req: Request; explicitModel?: string } {
  const headers = new Headers();
  const dataPrivacy = sourceReq.headers.get("x-data-privacy");
  if (dataPrivacy) {
    headers.set("X-Data-Privacy", dataPrivacy);
  }
  const commercialSafe = sourceReq.headers.get("x-commercial-safe");
  if (commercialSafe) {
    headers.set("X-Commercial-Safe", commercialSafe);
  }
  if (opts.promptSpec) {
    headers.set("X-GW-Prompt", opts.promptSpec);
  }

  let explicitModel: string | undefined;
  const trimmedRoute = opts.route?.trim();
  if (trimmedRoute && trimmedRoute.length > 0) {
    if (!SAFE_HEADER_TOKEN_RE.test(trimmedRoute)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Route contains invalid characters.",
      );
    }
    if (trimmedRoute.includes(":") && !trimmedRoute.startsWith("auto:")) {
      headers.set("X-GW-Route", "explicit");
      explicitModel = trimmedRoute;
    } else {
      headers.set("X-GW-Route", trimmedRoute);
    }
  }

  return {
    req: new Request("http://gateway.local/v1/chat/completions", {
      method: "POST",
      headers,
    }),
    explicitModel,
  };
}

function validateJsonOutput(
  raw: string,
  schema: Record<string, unknown> | null,
): { valid: boolean; data: unknown; schemaError: string | null } {
  let parsed: unknown = null;
  let parsedOk = false;
  try {
    parsed = JSON.parse(raw);
    parsedOk = true;
  } catch {
    parsed = null;
  }

  if (schema === null) {
    return {
      valid: true,
      data: parsedOk ? parsed : null,
      schemaError: null,
    };
  }

  if (!parsedOk) {
    return {
      valid: false,
      data: null,
      schemaError: "Response content is not valid JSON.",
    };
  }

  const check = validateJsonAgainstSchema(parsed, schema);
  return {
    valid: check.valid,
    data: parsed,
    schemaError: check.valid ? null : (check.reason ?? "Schema validation failed."),
  };
}

function requireChatScope(auth: AuthContext): void {
  if (!auth.scopes.includes("chat")) {
    throw new GatewayError(
      403,
      "route_forbidden",
      "API key does not have required 'chat' scope.",
    );
  }
}

async function runChatTool(
  syntheticReq: Request,
  chatBody: ChatCompletionRequest,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  onPromptResolved?: (prompt: ResolvedPrompt | null) => void,
  prefetchedRateLimit?: RateLimitSnapshot,
): Promise<{
  text: string;
  provider: string;
  model: string;
  cacheStatus: string;
  ttftMs: number;
  promptVersion: string | null;
}> {
  requireChatScope(auth);
  const pipelineOpts =
    onPromptResolved || prefetchedRateLimit
      ? {
          ...(onPromptResolved ? { onPromptResolved } : {}),
          ...(prefetchedRateLimit ? { rateLimitSnapshot: prefetchedRateLimit } : {}),
        }
      : undefined;
  const res = await executeChatPipeline(
    syntheticReq,
    chatBody,
    env,
    ctx,
    auth,
    requestId,
    pipelineOpts,
  );
  const parsed = (await res.json()) as Record<string, unknown>;

  return {
    text: extractAssistantText(parsed),
    provider: res.headers.get("x-gw-provider") ?? "unknown",
    model: res.headers.get("x-gw-model-used") ?? "unknown",
    cacheStatus: res.headers.get("x-gw-cache-status") ?? "MISS",
    ttftMs: parseHeaderInt(res.headers.get("x-gw-ttft-ms")),
    promptVersion: res.headers.get("x-gw-prompt-version"),
  };
}

async function handleToolComplete(
  rpcId: JsonRpcId,
  args: Record<string, unknown>,
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  prefetchedRateLimit?: RateLimitSnapshot,
): Promise<Response> {
  if (typeof args.prompt !== "string" || args.prompt.trim().length === 0) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'prompt' must be a non-empty string.",
    );
  }
  if (args.route !== undefined) {
    if (typeof args.route !== "string") {
      return jsonRpcError(
        rpcId,
        -32602,
        "Invalid params: 'route' must be a string when provided.",
      );
    }
    const trimmedRoute = args.route.trim();
    if (trimmedRoute.length > 0 && !SAFE_HEADER_TOKEN_RE.test(trimmedRoute)) {
      return jsonRpcError(
        rpcId,
        -32602,
        "Invalid params: 'route' must contain printable ASCII characters without whitespace.",
      );
    }
  }
  if (args.system !== undefined && typeof args.system !== "string") {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'system' must be a string when provided.",
    );
  }
  if (
    args.max_tokens !== undefined &&
    (typeof args.max_tokens !== "number" ||
      !Number.isInteger(args.max_tokens) ||
      args.max_tokens <= 0)
  ) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'max_tokens' must be a positive integer when provided.",
    );
  }

  const { req: syntheticReq, explicitModel } = buildSyntheticRequest(req, {
    route: typeof args.route === "string" ? args.route : undefined,
  });

  const messages: ChatMessage[] = [];
  if (typeof args.system === "string" && args.system.trim().length > 0) {
    messages.push({ role: "system", content: args.system });
  }
  messages.push({ role: "user", content: args.prompt });

  const chatBody: ChatCompletionRequest = {
    messages,
    stream: false,
    ...(args.max_tokens !== undefined
      ? { max_tokens: args.max_tokens as number }
      : {}),
    ...(explicitModel ? { model: explicitModel } : {}),
  };

  const out = await runChatTool(
    syntheticReq,
    chatBody,
    env,
    ctx,
    auth,
    requestId,
    undefined,
    prefetchedRateLimit,
  );
  const payload = {
    text: out.text,
    provider: out.provider,
    model: out.model,
    cache_status: out.cacheStatus,
    ttft_ms: out.ttftMs,
  };
  return jsonRpcResult(rpcId, {
    content: [{ type: "text", text: JSON.stringify(payload) }],
    structuredContent: payload,
  });
}

async function handleToolExtractJson(
  rpcId: JsonRpcId,
  args: Record<string, unknown>,
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  prefetchedRateLimit?: RateLimitSnapshot,
): Promise<Response> {
  if (typeof args.text !== "string" || args.text.trim().length === 0) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'text' must be a non-empty string.",
    );
  }
  if (!isPlainObject(args.json_schema)) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'json_schema' must be a JSON object.",
    );
  }
  if (args.route !== undefined) {
    if (typeof args.route !== "string") {
      return jsonRpcError(
        rpcId,
        -32602,
        "Invalid params: 'route' must be a string when provided.",
      );
    }
    const trimmedRoute = args.route.trim();
    if (trimmedRoute.length > 0 && !SAFE_HEADER_TOKEN_RE.test(trimmedRoute)) {
      return jsonRpcError(
        rpcId,
        -32602,
        "Invalid params: 'route' must contain printable ASCII characters without whitespace.",
      );
    }
  }

  const jsonSchemaObj = args.json_schema;
  const { req: syntheticReq, explicitModel } = buildSyntheticRequest(req, {
    route: typeof args.route === "string" ? args.route : undefined,
  });

  const chatBody: ChatCompletionRequest = {
    messages: [
      {
        role: "system",
        content:
          "Extract structured data strictly matching the provided JSON schema. Respond with valid JSON only.",
      },
      { role: "user", content: args.text },
    ],
    temperature: 0,
    stream: false,
    response_format: {
      type: "json_schema",
      json_schema: {
        name: "mcp_extract",
        strict: true,
        schema: jsonSchemaObj,
      },
    },
    ...(explicitModel ? { model: explicitModel } : {}),
  };

  const out = await runChatTool(
    syntheticReq,
    chatBody,
    env,
    ctx,
    auth,
    requestId,
    undefined,
    prefetchedRateLimit,
  );
  const checked = validateJsonOutput(out.text, jsonSchemaObj);
  const payload = {
    valid: checked.valid,
    data: checked.data,
    raw: out.text,
    schema_error: checked.schemaError,
    provider: out.provider,
    model: out.model,
    ttft_ms: out.ttftMs,
  };
  return jsonRpcResult(rpcId, {
    isError: !checked.valid,
    content: [{ type: "text", text: JSON.stringify(payload) }],
    structuredContent: payload,
  });
}

async function handleToolProviderStatus(
  rpcId: JsonRpcId,
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  prefetchedRateLimit?: RateLimitSnapshot,
): Promise<Response> {
  const startedMs = Date.now();
  const nowSec = Math.floor(startedMs / 1000);
  try {
    await checkAndIncrementRateLimit(
      env.DB,
      auth,
      0,
      nowSec,
      prefetchedRateLimit,
    );
  } catch (err) {
    if (err instanceof GatewayError && err.status === 429) {
      const strict =
        auth.privacyMode === "strict" ||
        req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict";
      emitRateLimit429TelemetryWaitUntil(ctx, env, auth, {
        requestId,
        routeMode: "explicit",
        errorCode: err.code,
        totalMs: Math.max(0, Date.now() - startedMs),
        createdAtSec: nowSec,
        privacyStrict: strict,
        inputPreview: null,
      });
    }
    throw err;
  }
  const healthMap = await loadProviderHealth(env.DB, nowSec);

  const providers = Array.from(healthMap.values()).map((row) => ({
    provider: row.provider,
    circuit_state: row.circuit_state,
    ewma_ttft_ms: row.ewma_ttft_ms,
    consecutive_failures: row.consecutive_failures,
    cooldown_until: row.cooldown_until,
    daily_requests: row.daily_requests,
    daily_tokens: row.daily_tokens,
    quota_day: row.quota_day,
    last_error_code: row.last_error_code,
  }));

  const payload = { providers };
  return jsonRpcResult(rpcId, {
    content: [{ type: "text", text: JSON.stringify(payload) }],
    structuredContent: payload,
  });
}

async function handleToolEvalPrompt(
  rpcId: JsonRpcId,
  args: Record<string, unknown>,
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  prefetchedRateLimit?: RateLimitSnapshot,
): Promise<Response> {
  if (
    typeof args.prompt_slug !== "string" ||
    args.prompt_slug.trim().length === 0
  ) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'prompt_slug' must be a non-empty string.",
    );
  }
  if (
    typeof args.sample_input !== "string" ||
    args.sample_input.trim().length === 0
  ) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'sample_input' must be a non-empty string.",
    );
  }
  if (
    args.expected_schema !== undefined &&
    !isPlainObject(args.expected_schema)
  ) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'expected_schema' must be a JSON object when provided.",
    );
  }

  requireChatScope(auth);

  const promptSpec = args.prompt_slug.trim();
  let loaded: ResolvedPrompt;
  try {
    loaded = await loadPromptBySpec(env.DB, promptSpec);
  } catch (err) {
    if (
      err instanceof GatewayError &&
      (err.status === 400 || err.status === 404)
    ) {
      return jsonRpcError(rpcId, -32602, redactErrorText(err.message));
    }
    throw err;
  }

  const expectedSchema = isPlainObject(args.expected_schema)
    ? args.expected_schema
    : null;

  const { req: syntheticReq } = buildSyntheticRequest(req, {
    promptSpec,
  });

  const chatBody: ChatCompletionRequest = {
    messages: [{ role: "user", content: args.sample_input }],
    temperature: 0,
    stream: false,
    ...(expectedSchema !== null
      ? {
          response_format: {
            type: "json_schema",
            json_schema: {
              name: "mcp_eval",
              strict: true,
              schema: expectedSchema,
            },
          },
        }
      : {}),
  };

  const promptHolder: { resolved: ResolvedPrompt | null } = { resolved: null };
  const out = await runChatTool(
    syntheticReq,
    chatBody,
    env,
    ctx,
    auth,
    requestId,
    (prompt) => {
      promptHolder.resolved = prompt;
    },
    prefetchedRateLimit,
  );
  const effectiveSchema =
    expectedSchema ??
    (promptHolder.resolved !== null
      ? promptHolder.resolved.jsonSchema
      : loaded.jsonSchema);
  const checked = validateJsonOutput(out.text, effectiveSchema);
  const payload = {
    prompt_ref: out.promptVersion ?? loaded.promptRef,
    schema_valid: checked.valid,
    data: checked.data,
    raw: out.text,
    schema_error: checked.schemaError,
    provider: out.provider,
    model: out.model,
    ttft_ms: out.ttftMs,
  };

  return jsonRpcResult(rpcId, {
    isError: !checked.valid,
    content: [{ type: "text", text: JSON.stringify(payload) }],
    structuredContent: payload,
  });
}

async function handleToolDecide(
  rpcId: JsonRpcId,
  args: Record<string, unknown>,
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  prefetchedRateLimit?: RateLimitSnapshot,
): Promise<Response> {
  if (!auth.scopes.includes("decisions") && !auth.scopes.includes("chat")) {
    throw new GatewayError(
      403,
      "scope_forbidden",
      "API key does not include 'decisions' or 'chat' scope.",
    );
  }
  if (!isGeminiDecisionPrivacyAllowed(req, auth, env)) {
    throw new GatewayError(
      403,
      "privacy_blocked",
      "Gemini Decisions API is blocked under strict data privacy unless GEMINI_DECISION_COMMERCIAL_SAFE is enabled.",
    );
  }
  const privacyStrict =
    auth.privacyMode === "strict" ||
    req.headers.get("x-data-privacy")?.trim().toLowerCase() === "strict";
  const validated = validateDecisionRequest(
    {
      model: args.model,
      input: args.input,
      questions: args.questions,
    },
    env,
  );
  const startedMs = Date.now();
  const nowSec = Math.floor(startedMs / 1000);
  const estTokens = Math.max(16, estimateInputTokens(validated));

  try {
    await checkAndIncrementRateLimit(
      env.DB,
      auth,
      estTokens,
      nowSec,
      prefetchedRateLimit,
    );
  } catch (err) {
    if (err instanceof GatewayError && err.status === 429) {
      emitRateLimit429TelemetryWaitUntil(ctx, env, auth, {
        requestId,
        routeMode: "decisions",
        errorCode: err.code,
        totalMs: Math.max(0, Date.now() - startedMs),
        createdAtSec: nowSec,
        privacyStrict,
        inputPreview: STRICT_PRIVACY_PLACEHOLDER,
        inputPreviewPreScrubbed: true,
      });
    }
    throw err;
  }

  try {
    const res = await callGeminiDecision(validated, env);
    const totalMs = Math.max(0, Date.now() - startedMs);
    const estimatedCostUsd = estimateDecisionCostUsd(res.inputTokens);
    writeTelemetryWaitUntil(ctx, env, auth, {
      requestId,
      routeMode: "decisions",
      provider: "gemini",
      modelUsed: validated.model,
      promptRef: null,
      experimentRef: null,
      sessionId: null,
      cacheStatus: "BYPASS",
      statusCode: 200,
      errorCode: null,
      ttftMs: res.latencyMs,
      totalMs,
      promptTokens: res.inputTokens,
      completionTokens: 0,
      estimatedCostUsd,
      ok: true,
      createdAtSec: nowSec,
      privacyStrict,
      failedAttempts: [],
      inputPreview: privacyStrict
        ? STRICT_PRIVACY_PLACEHOLDER
        : typeof validated.input === "string"
          ? redactPiiText(truncateChars(validated.input, 512) ?? "")
          : null,
      inputPreviewPreScrubbed: true,
    });
    const payload = {
      model: validated.model,
      answers: res.data.answers ?? {},
      usage: res.data.usage ?? null,
      latency_ms: res.latencyMs,
    };
    return jsonRpcResult(rpcId, {
      isError: false,
      content: [{ type: "text", text: JSON.stringify(payload) }],
      structuredContent: payload,
    });
  } catch (err) {
    const status = err instanceof GatewayError ? err.status : 502;
    const errorCode = err instanceof GatewayError ? err.code : "upstream_error";
    const retryAfterSec =
      err instanceof GatewayError ? (err.retryAfterSec ?? null) : null;
    const shouldRecordFailure =
      status !== 400 && errorCode !== "provider_unconfigured";
    writeTelemetryWaitUntil(ctx, env, auth, {
      requestId,
      routeMode: "decisions",
      provider: "gemini",
      modelUsed: validated.model,
      promptRef: null,
      experimentRef: null,
      sessionId: null,
      cacheStatus: "BYPASS",
      statusCode: status,
      errorCode,
      ttftMs: null,
      totalMs: Math.max(0, Date.now() - startedMs),
      promptTokens: 0,
      completionTokens: 0,
      estimatedCostUsd: 0,
      ok: false,
      createdAtSec: nowSec,
      privacyStrict,
      failedAttempts: shouldRecordFailure
        ? [{ provider: "gemini", errorCode, retryAfterSec }]
        : [],
    });
    throw err;
  }
}

async function handleToolsCall(
  rpcId: JsonRpcId,
  params: unknown,
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  prefetchedRateLimit?: RateLimitSnapshot,
): Promise<Response> {
  if (!isPlainObject(params)) {
    return jsonRpcError(rpcId, -32602, "Invalid params: expected an object.");
  }
  if (typeof params.name !== "string" || params.name.trim().length === 0) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'name' must be a non-empty string.",
    );
  }
  if (params.arguments !== undefined && !isPlainObject(params.arguments)) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'arguments' must be an object when provided.",
    );
  }

  const toolName = params.name.trim();
  const args = (params.arguments ?? {}) as Record<string, unknown>;

  try {
    switch (toolName) {
      case "gateway_complete":
        return await handleToolComplete(
          rpcId,
          args,
          req,
          env,
          ctx,
          auth,
          requestId,
          prefetchedRateLimit,
        );
      case "gateway_extract_json":
        return await handleToolExtractJson(
          rpcId,
          args,
          req,
          env,
          ctx,
          auth,
          requestId,
          prefetchedRateLimit,
        );
      case "gateway_provider_status":
        return await handleToolProviderStatus(
          rpcId,
          req,
          env,
          ctx,
          auth,
          requestId,
          prefetchedRateLimit,
        );
      case "gateway_eval_prompt":
        return await handleToolEvalPrompt(
          rpcId,
          args,
          req,
          env,
          ctx,
          auth,
          requestId,
          prefetchedRateLimit,
        );
      case "gateway_decide":
        return await handleToolDecide(
          rpcId,
          args,
          req,
          env,
          ctx,
          auth,
          requestId,
          prefetchedRateLimit,
        );
      default:
        return jsonRpcError(rpcId, -32602, `Unknown tool '${toolName}'.`);
    }
  } catch (err) {
    const safeMessage =
      err instanceof GatewayError
        ? redactErrorText(err.message)
        : "Tool execution failed.";
    return jsonRpcResult(rpcId, {
      isError: true,
      content: [{ type: "text", text: safeMessage }],
    });
  }
}

async function handlePromptsGet(
  rpcId: JsonRpcId,
  params: unknown,
  env: Env,
): Promise<Response> {
  if (
    !isPlainObject(params) ||
    typeof params.name !== "string" ||
    params.name.trim().length === 0
  ) {
    return jsonRpcError(
      rpcId,
      -32602,
      "Invalid params: 'name' must be a non-empty string.",
    );
  }

  try {
    const prompt = await loadPromptBySpec(env.DB, params.name);
    return jsonRpcResult(rpcId, {
      description: prompt.promptRef,
      messages: [
        {
          role: "user",
          content: {
            type: "text",
            text: prompt.systemTemplate,
          },
        },
      ],
      _meta: {
        version: prompt.version,
        default_route: prompt.defaultRoute,
        json_schema: prompt.jsonSchema,
      },
    });
  } catch (err) {
    if (err instanceof GatewayError) {
      if (err.status === 400) {
        return jsonRpcError(rpcId, -32602, redactErrorText(err.message));
      }
      if (err.status === 404) {
        return jsonRpcError(rpcId, -32004, redactErrorText(err.message));
      }
    }
    throw err;
  }
}

/**
 * Handles Stateless MCP Streamable HTTP (`POST /mcp`) JSON-RPC 2.0 requests
 * without Durable Objects or sticky sessions, sharing D1 prompts, rate limits,
 * and the internal chat completion pipeline.
 */
export async function handleMcpRequest(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  prefetchedRateLimit?: RateLimitSnapshot,
  preReadBodyPromise?: Promise<{ data: unknown; rawChars: number }>,
): Promise<Response> {
  if (!auth.scopes.includes("mcp")) {
    throw new GatewayError(
      403,
      "route_forbidden",
      "API key does not have required 'mcp' scope.",
    );
  }

  const maxBytes = parsePositiveIntEnv(
    env.MAX_REQUEST_BYTES,
    DEFAULT_MAX_REQUEST_BYTES,
  );

  let rawBody: unknown;
  try {
    rawBody = preReadBodyPromise
      ? (await preReadBodyPromise).data
      : await parseJsonBody<unknown>(req, maxBytes);
  } catch (err) {
    if (err instanceof GatewayError && err.code === "invalid_request") {
      return jsonRpcError(null, -32700, "Parse error");
    }
    throw err;
  }

  if (!isPlainObject(rawBody)) {
    return jsonRpcError(null, -32600, "Invalid Request");
  }

  const hasId = Object.prototype.hasOwnProperty.call(rawBody, "id");
  if (hasId && !isValidJsonRpcId(rawBody.id)) {
    return jsonRpcError(null, -32600, "Invalid Request");
  }
  const safeId: JsonRpcId = hasId ? (rawBody.id as JsonRpcId) : null;

  if (
    rawBody.jsonrpc !== "2.0" ||
    typeof rawBody.method !== "string" ||
    rawBody.method.trim().length === 0
  ) {
    return jsonRpcError(safeId, -32600, "Invalid Request");
  }

  const method = rawBody.method.trim();

  if (
    method === "notifications/initialized" ||
    (!hasId && method.startsWith("notifications/"))
  ) {
    return new Response(null, { status: 202 });
  }

  switch (method) {
    case "initialize":
      return jsonRpcResult(safeId, {
        protocolVersion: "2025-03-26",
        capabilities: { tools: {}, prompts: {} },
        serverInfo: {
          name: "edge-llm-gateway",
          version: "0.2.0",
        },
      });

    case "tools/list":
      return jsonRpcResult(safeId, { tools: MCP_TOOLS });

    case "prompts/list": {
      const rlNowSec = Math.floor(Date.now() / 1000);
      await checkAndIncrementRateLimit(
        env.DB,
        auth,
        0,
        rlNowSec,
        prefetchedRateLimit,
      );
      const items = await listActivePrompts(env.DB);
      return jsonRpcResult(safeId, {
        prompts: items.map((p) => ({
          name: p.slug,
          title: p.promptRef,
          description: `Default route: ${p.defaultRoute}`,
          _meta: {
            version: p.version,
            default_route: p.defaultRoute,
            has_schema: p.jsonSchema !== null,
          },
        })),
      });
    }

    case "prompts/get": {
      const rlNowSec = Math.floor(Date.now() / 1000);
      await checkAndIncrementRateLimit(
        env.DB,
        auth,
        0,
        rlNowSec,
        prefetchedRateLimit,
      );
      return await handlePromptsGet(safeId, rawBody.params, env);
    }

    case "tools/call":
      return await handleToolsCall(
        safeId,
        rawBody.params,
        req,
        env,
        ctx,
        auth,
        requestId,
        prefetchedRateLimit,
      );

    default:
      return jsonRpcError(safeId, -32601, `Method '${method}' not found.`);
  }
}
