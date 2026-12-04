import { validateOutboundUrl } from "./providers";
import { redactPiiText, redactSecrets } from "./redact";
import type { TelemetryRecord } from "./telemetry";
import type { AuthContext, ChatMessage, Env } from "./types";

export const MAX_PREVIEW_CHARS = 4096;
export const MAX_SCORE_COMMENT_CHARS = 1000;
export const STRICT_PRIVACY_PLACEHOLDER = "[REDACTED_STRICT_PRIVACY]";

const DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com";
const EXPORT_TIMEOUT_MS = 5000;
const MAX_LANGFUSE_BATCH_BYTES = 3_500_000;
const MAX_MULTI_STATUS_READ_BYTES = 64 * 1024;
const TEXT_ENCODER = new TextEncoder();
const JWT_LIKE_RE = /\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]{8,}/;

function nonEmptyEnv(val: string | undefined): string | null {
  if (typeof val !== "string") {
    return null;
  }
  const trimmed = val.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function toBasicAuth(user: string, secret: string): string {
  const bytes = TEXT_ENCODER.encode(`${user}:${secret}`);
  let binary = "";
  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }
  return `Basic ${btoa(binary)}`;
}

export function truncateChars(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text;
  }
  return text.slice(0, maxChars);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Extracts a bounded text preview of chat `messages` without retaining
 * arbitrarily large request bodies in memory.
 */
export function buildMessagesPreview(
  messages: ChatMessage[],
  maxChars = MAX_PREVIEW_CHARS + 512,
): string {
  const parts: string[] = [];
  let total = 0;

  for (const msg of messages) {
    if (total >= maxChars) {
      break;
    }
    let boundedMsg: unknown = msg;
    if (typeof msg.content === "string" && msg.content.length > maxChars) {
      boundedMsg = { ...msg, content: msg.content.slice(0, maxChars) };
    }
    let piece: string;
    try {
      piece = JSON.stringify(boundedMsg);
    } catch {
      continue;
    }
    parts.push(piece);
    total += piece.length + 1;
  }

  const joined = `[${parts.join(",")}]`;
  return joined.length > maxChars ? joined.slice(0, maxChars) : joined;
}

/**
 * Extracts a bounded text preview from a normalized OpenAI chat completion
 * response object without throwing on unexpected shapes.
 */
export function extractResponsePreview(
  payload: Record<string, unknown>,
  maxChars = MAX_PREVIEW_CHARS + 512,
): string | null {
  if (!Array.isArray(payload.choices) || payload.choices.length === 0) {
    return null;
  }
  const first = payload.choices[0];
  if (!isPlainObject(first) || !isPlainObject(first.message)) {
    return null;
  }
  const message = first.message;
  if (typeof message.content === "string") {
    return truncateChars(message.content, maxChars);
  }
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    try {
      return truncateChars(JSON.stringify(message.tool_calls), maxChars);
    } catch {
      return null;
    }
  }
  return null;
}

/**
 * Extracts a bounded assistant output preview from a cached JSON string.
 */
export function extractResponsePreviewFromJson(
  responseJson: string,
  maxChars = MAX_PREVIEW_CHARS + 512,
): string | null {
  try {
    const parsed = JSON.parse(responseJson) as unknown;
    if (!isPlainObject(parsed)) {
      return null;
    }
    return extractResponsePreview(parsed, maxChars);
  } catch {
    return null;
  }
}

function sanitizePreview(
  raw: string | null | undefined,
  isStrict: boolean,
): string | null {
  if (isStrict) {
    return STRICT_PRIVACY_PLACEHOLDER;
  }
  if (typeof raw !== "string" || raw.length === 0) {
    return null;
  }
  return truncateChars(redactPiiText(raw), MAX_PREVIEW_CHARS);
}

const CANONICAL_ROUTE_MODES = new Set<string>([
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
  "explicit",
]);

function sanitizeRouteAttr(rawRoute: string, isStrict: boolean): string {
  const trimmed = typeof rawRoute === "string" ? rawRoute.trim() : "";
  if (CANONICAL_ROUTE_MODES.has(trimmed)) {
    return trimmed;
  }
  return isStrict ? "redacted" : "custom";
}

function sanitizeTelemetryIdentifier(
  raw: string | null | undefined,
  isStrict: boolean,
): string | null {
  if (typeof raw !== "string") {
    return null;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return null;
  }
  if (isStrict) {
    return STRICT_PRIVACY_PLACEHOLDER;
  }
  const scrubbed = redactPiiText(trimmed);
  if (scrubbed !== trimmed || JWT_LIKE_RE.test(trimmed)) {
    return "redacted";
  }
  return truncateChars(scrubbed, 256);
}

function resolveValidatedUrl(rawUrl: string): string | null {
  try {
    return validateOutboundUrl(rawUrl).toString();
  } catch {
    return null;
  }
}

async function consumeMultiStatusSafely(res: Response): Promise<void> {
  if (!res.body) {
    return;
  }
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (!value || value.byteLength === 0) {
        continue;
      }
      const remaining = MAX_MULTI_STATUS_READ_BYTES - totalBytes;
      if (remaining <= 0) {
        await reader.cancel().catch(() => {});
        break;
      }
      if (value.byteLength > remaining) {
        chunks.push(value.slice(0, remaining));
        totalBytes += remaining;
        await reader.cancel().catch(() => {});
        break;
      }
      chunks.push(value);
      totalBytes += value.byteLength;
    }
  } catch {
    await reader.cancel().catch(() => {});
    return;
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore if already released
    }
  }

  if (totalBytes === 0) {
    return;
  }

  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  try {
    const parsed = JSON.parse(new TextDecoder().decode(combined)) as unknown;
    if (isPlainObject(parsed) && Array.isArray(parsed.errors) && parsed.errors.length > 0) {
      console.warn(
        `[llmops] Langfuse ingestion 207 partial errors: count=${parsed.errors.length}`,
      );
    }
  } catch {
    // Ignore malformed partial JSON in 207 body.
  }
}

async function postJsonExport(
  validatedUrl: string,
  authHeader: string,
  bodyJson: string,
  handle207: boolean,
): Promise<void> {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    controller.abort();
  }, EXPORT_TIMEOUT_MS);

  try {
    const res = await fetch(validatedUrl, {
      method: "POST",
      headers: {
        Authorization: authHeader,
        "Content-Type": "application/json",
      },
      body: bodyJson,
      redirect: "error",
      signal: controller.signal,
    });

    if (handle207 && res.status === 207) {
      await consumeMultiStatusSafely(res);
      return;
    }

    if (!res.ok) {
      console.warn(
        `[llmops] telemetry export failed: HTTP ${res.status} on ${new URL(validatedUrl).pathname}`,
      );
    }

    await res.body?.cancel().catch(() => {});
  } catch {
    // Telemetry export failures must never throw or disrupt client responses.
  } finally {
    clearTimeout(timer);
  }
}

function getLangfuseConfig(env: Env): {
  ingestionUrl: string;
  authHeader: string;
} | null {
  const pub = nonEmptyEnv(env.LANGFUSE_PUBLIC_KEY);
  const sec = nonEmptyEnv(env.LANGFUSE_SECRET_KEY);
  if (!pub || !sec) {
    return null;
  }

  const baseUrl = (
    nonEmptyEnv(env.LANGFUSE_BASE_URL) ?? DEFAULT_LANGFUSE_BASE_URL
  ).replace(/\/+$/, "");
  const ingestionUrl = resolveValidatedUrl(`${baseUrl}/api/public/ingestion`);
  if (!ingestionUrl) {
    return null;
  }

  return {
    ingestionUrl,
    authHeader: toBasicAuth(pub, sec),
  };
}

/**
 * Returns `true` when Langfuse Cloud credentials and SSRF-validated base URL
 * are configured.
 */
export function isLangfuseConfigured(env: Env): boolean {
  return getLangfuseConfig(env) !== null;
}

function serializeLangfuseBatchWithinLimit(
  batch: Array<Record<string, unknown>>,
): string {
  let serialized = JSON.stringify({ batch });
  if (TEXT_ENCODER.encode(serialized).byteLength < MAX_LANGFUSE_BATCH_BYTES) {
    return serialized;
  }

  // Fallback shrink if unexpected oversized fields pushed batch over 3.5 MB.
  const trimmedBatch = batch.map((evt) => {
    const body = isPlainObject(evt.body) ? { ...evt.body } : {};
    if (typeof body.input === "string") {
      body.input = truncateChars(body.input, 512);
    }
    if (typeof body.output === "string") {
      body.output = truncateChars(body.output, 512);
    }
    return { ...evt, body };
  });
  serialized = JSON.stringify({ batch: trimmedBatch });
  return serialized;
}

async function exportLangfuseTelemetry(
  env: Env,
  auth: AuthContext,
  record: TelemetryRecord,
): Promise<void> {
  const cfg = getLangfuseConfig(env);
  if (!cfg) {
    return;
  }

  const isCacheHit =
    record.cacheStatus === "HIT-L1" || record.cacheStatus === "HIT-L2";
  const logCacheHits =
    env.LANGFUSE_LOG_CACHE_HITS?.trim().toLowerCase() === "true";
  if (isCacheHit && !logCacheHits) {
    return;
  }

  const isStrict =
    Boolean(record.privacyStrict) || auth.privacyMode === "strict";
  const safeRoute = sanitizeRouteAttr(record.routeMode, isStrict);
  const safeModel =
    sanitizeTelemetryIdentifier(record.modelUsed, isStrict) ?? "none";
  const safeSessionId = sanitizeTelemetryIdentifier(record.sessionId, isStrict);
  const sanitizedInput = sanitizePreview(record.inputPreview, isStrict);
  const sanitizedOutput = sanitizePreview(record.outputPreview, isStrict);

  const createdMs = Number.isFinite(record.createdAtSec)
    ? Math.floor(record.createdAtSec) * 1000
    : Date.now();
  const timestampIso = new Date(createdMs).toISOString();
  const totalTokens = Math.max(
    0,
    record.promptTokens + record.completionTokens,
  );

  const traceBody: Record<string, unknown> = {
    id: record.requestId,
    name: "gateway.chat.completions",
    userId: auth.tenantId,
    input: sanitizedInput,
    output: sanitizedOutput,
    metadata: {
      route: safeRoute,
      cache: record.cacheStatus,
      experiment: record.experimentRef,
      provider: record.provider,
    },
  };
  if (safeSessionId) {
    traceBody.sessionId = safeSessionId;
  }

  const generationBody: Record<string, unknown> = {
    id: crypto.randomUUID(),
    traceId: record.requestId,
    name: `${record.provider}:${safeModel}`,
    model: safeModel,
    input: sanitizedInput,
    output: sanitizedOutput,
    usage: {
      promptTokens: record.promptTokens,
      completionTokens: record.completionTokens,
      totalTokens,
    },
  };

  const batch = [
    {
      id: crypto.randomUUID(),
      type: "TRACE_CREATE",
      timestamp: timestampIso,
      body: traceBody,
    },
    {
      id: crypto.randomUUID(),
      type: "GENERATION_CREATE",
      timestamp: timestampIso,
      body: generationBody,
    },
  ];

  const payloadJson = serializeLangfuseBatchWithinLimit(batch);
  await postJsonExport(cfg.ingestionUrl, cfg.authHeader, payloadJson, true);
}

/**
 * Asynchronously exports a Langfuse `SCORE_CREATE` event (`admin_feedback`)
 * for `/admin/feedback` inside `ctx.waitUntil`. Complete no-op when Langfuse
 * credentials are unset or SSRF-invalid.
 */
export async function exportLangfuseScoreWaitUntil(
  env: Env,
  input: {
    requestId: string;
    score: number;
    comment?: string | null;
  },
): Promise<void> {
  const cfg = getLangfuseConfig(env);
  if (!cfg) {
    return;
  }

  let sanitizedComment: string | null = null;
  if (typeof input.comment === "string") {
    const trimmed = input.comment.trim();
    if (trimmed.length > 0) {
      sanitizedComment = truncateChars(
        redactPiiText(trimmed),
        MAX_SCORE_COMMENT_CHARS,
      );
    }
  }

  const scoreBody: Record<string, unknown> = {
    id: crypto.randomUUID(),
    traceId: input.requestId,
    name: "admin_feedback",
    value: input.score,
  };
  if (sanitizedComment !== null) {
    scoreBody.comment = sanitizedComment;
  }

  const payloadJson = JSON.stringify({
    batch: [
      {
        id: crypto.randomUUID(),
        type: "SCORE_CREATE",
        timestamp: new Date().toISOString(),
        body: scoreBody,
      },
    ],
  });

  await postJsonExport(cfg.ingestionUrl, cfg.authHeader, payloadJson, true);
}

function fnv1aHex(input: string, seed: number, length: number): string {
  let hash = seed >>> 0;
  const out: string[] = [];
  for (let round = 0; out.join("").length < length; round++) {
    for (let i = 0; i < input.length; i++) {
      hash ^= input.charCodeAt(i) ^ round;
      hash = Math.imul(hash, 0x01000193) >>> 0;
    }
    hash ^= round + 0x9e3779b9;
    hash = Math.imul(hash, 0x85ebca6b) >>> 0;
    out.push(hash.toString(16).padStart(8, "0"));
  }
  const hex = out.join("").slice(0, length);
  return /^0+$/.test(hex) ? `1${hex.slice(1)}` : hex;
}

function toOtlpTraceId(requestId: string): string {
  const hexOnly = requestId.toLowerCase().replace(/[^0-9a-f]/g, "");
  if (hexOnly.length >= 32 && !/^0+$/.test(hexOnly.slice(0, 32))) {
    return hexOnly.slice(0, 32);
  }
  return fnv1aHex(requestId, 0x811c9dc5, 32);
}

function toOtlpSpanId(requestId: string): string {
  const hexOnly = requestId.toLowerCase().replace(/[^0-9a-f]/g, "");
  if (hexOnly.length >= 16 && !/^0+$/.test(hexOnly.slice(0, 16))) {
    return hexOnly.slice(0, 16);
  }
  return fnv1aHex(requestId, 0x2f6e2b1, 16);
}

function getGrafanaConfig(env: Env): {
  tracesUrl: string;
  metricsUrl: string;
  logsUrl: string;
  authHeader: string;
} | null {
  const rawEndpoint = nonEmptyEnv(env.GRAFANA_OTLP_ENDPOINT);
  const instanceId = nonEmptyEnv(env.GRAFANA_INSTANCE_ID);
  const apiToken = nonEmptyEnv(env.GRAFANA_API_TOKEN);
  if (!rawEndpoint || !instanceId || !apiToken) {
    return null;
  }

  const baseEndpoint = rawEndpoint.replace(/\/+$/, "");
  if (!resolveValidatedUrl(baseEndpoint)) {
    return null;
  }

  const tracesUrl = resolveValidatedUrl(`${baseEndpoint}/v1/traces`);
  const metricsUrl = resolveValidatedUrl(`${baseEndpoint}/v1/metrics`);
  const logsUrl = resolveValidatedUrl(`${baseEndpoint}/v1/logs`);
  if (!tracesUrl || !metricsUrl || !logsUrl) {
    return null;
  }

  return {
    tracesUrl,
    metricsUrl,
    logsUrl,
    authHeader: toBasicAuth(instanceId, apiToken),
  };
}

const CANARY_PROVIDERS = new Set(["cf-byo-lora", "modal-vllm"]);

function otlpResource(): Record<string, unknown> {
  return {
    attributes: [
      {
        key: "service.name",
        value: { stringValue: "edge-llm-gateway" },
      },
    ],
  };
}

async function exportGrafanaOtlpTelemetry(
  env: Env,
  auth: AuthContext,
  record: TelemetryRecord,
): Promise<void> {
  const cfg = getGrafanaConfig(env);
  if (!cfg) {
    return;
  }

  const isStrict =
    Boolean(record.privacyStrict) || auth.privacyMode === "strict";
  const safeRoute = sanitizeRouteAttr(record.routeMode, isStrict);
  const safeModel =
    sanitizeTelemetryIdentifier(record.modelUsed, isStrict) ?? "none";
  const safeSessionId = sanitizeTelemetryIdentifier(record.sessionId, isStrict);
  const sanitizedInput = sanitizePreview(record.inputPreview, isStrict);
  const sanitizedOutput = sanitizePreview(record.outputPreview, isStrict);

  const traceId = toOtlpTraceId(record.requestId);
  const spanId = toOtlpSpanId(record.requestId);
  const safeTotalMs = Number.isFinite(record.totalMs)
    ? Math.max(0, Math.round(record.totalMs))
    : 0;
  const rawEndMs =
    Number.isFinite(record.createdAtSec) && record.createdAtSec > 0
      ? Math.floor(record.createdAtSec) * 1000 + safeTotalMs
      : Date.now();
  const endMs = Number.isSafeInteger(rawEndMs) ? rawEndMs : Date.now();
  const startMs = Math.max(0, endMs - safeTotalMs);
  const jitterUs = parseInt(traceId.slice(0, 4), 16) % 1000;
  const microJitterNs = BigInt(Number.isFinite(jitterUs) ? jitterUs : 0) * 1_000n;
  const startNanoBig =
    BigInt(startMs) * 1_000_000n + (safeTotalMs > 0 ? microJitterNs : 0n);
  const endNanoBig = BigInt(endMs) * 1_000_000n + microJitterNs;
  const startNano = startNanoBig.toString();
  const endNano = endNanoBig.toString();
  const ttftValue =
    record.ttftMs !== null && Number.isFinite(record.ttftMs)
      ? Math.max(0, Math.round(record.ttftMs))
      : 0;

  const commonAttributes = [
    { key: "gw.route", value: { stringValue: safeRoute } },
    { key: "gw.provider", value: { stringValue: record.provider } },
    { key: "gw.cache_status", value: { stringValue: record.cacheStatus } },
    { key: "http.status_code", value: { intValue: String(record.statusCode) } },
  ];

  const tracePayload = JSON.stringify({
    resourceSpans: [
      {
        resource: otlpResource(),
        scopeSpans: [
          {
            scope: { name: "edge-llm-gateway" },
            spans: [
              {
                traceId,
                spanId,
                name: "gateway.chat.completions",
                kind: 2,
                startTimeUnixNano: startNano,
                endTimeUnixNano: endNano,
                attributes: [
                  { key: "gw.request_id", value: { stringValue: record.requestId } },
                  { key: "gw.model", value: { stringValue: safeModel } },
                  ...commonAttributes,
                  { key: "gw.ttft_ms", value: { intValue: String(ttftValue) } },
                ],
                status: {
                  code: record.ok ? 1 : 2,
                },
              },
            ],
          },
        ],
      },
    ],
  });

  // Stateless Workers cannot hold cumulative counter state across invocations, so they emit
  // OTLP DELTA (aggregationTemporality: 1) monotonic sums. Route OTLP through Grafana Alloy
  // / OTel Collector with the `deltatocumulative` processor in front of Grafana Cloud Mimir.
  const metrics: Array<Record<string, unknown>> = [
    {
      name: "gw_requests_total",
      unit: "1",
      sum: {
        aggregationTemporality: 1,
        isMonotonic: true,
        dataPoints: [
          {
            attributes: commonAttributes,
            startTimeUnixNano: startNano,
            timeUnixNano: endNano,
            asInt: "1",
          },
        ],
      },
    },
  ];

  if (record.ttftMs !== null && Number.isFinite(record.ttftMs)) {
    metrics.push({
      name: "gw_ttft_ms",
      unit: "ms",
      gauge: {
        dataPoints: [
          {
            attributes: commonAttributes,
            timeUnixNano: endNano,
            asDouble: Math.max(0, record.ttftMs),
          },
        ],
      },
    });
  }

  if (record.cacheStatus === "HIT-L1" || record.cacheStatus === "HIT-L2") {
    metrics.push({
      name: "gw_cache_hits_total",
      unit: "1",
      sum: {
        aggregationTemporality: 1,
        isMonotonic: true,
        dataPoints: [
          {
            attributes: commonAttributes,
            startTimeUnixNano: startNano,
            timeUnixNano: endNano,
            asInt: "1",
          },
        ],
      },
    });
  }

  if (record.failedAttempts.length > 0) {
    const failoverCountsByProvider = new Map<string, number>();
    for (const attempt of record.failedAttempts) {
      failoverCountsByProvider.set(
        attempt.provider,
        (failoverCountsByProvider.get(attempt.provider) ?? 0) + 1,
      );
    }
    const dataPoints = Array.from(failoverCountsByProvider.entries()).map(
      ([failedProvider, count]) => ({
        attributes: [
          { key: "gw.route", value: { stringValue: safeRoute } },
          { key: "gw.provider", value: { stringValue: failedProvider } },
          { key: "gw.cache_status", value: { stringValue: record.cacheStatus } },
          {
            key: "http.status_code",
            value: { intValue: String(record.statusCode) },
          },
        ],
        startTimeUnixNano: startNano,
        timeUnixNano: endNano,
        asInt: String(count),
      }),
    );
    metrics.push({
      name: "gw_provider_failovers_total",
      unit: "1",
      sum: {
        aggregationTemporality: 1,
        isMonotonic: true,
        dataPoints,
      },
    });
  }

  if (record.statusCode === 429) {
    metrics.push({
      name: "gw_rate_limit_429_total",
      unit: "1",
      sum: {
        aggregationTemporality: 1,
        isMonotonic: true,
        dataPoints: [
          {
            attributes: commonAttributes,
            startTimeUnixNano: startNano,
            timeUnixNano: endNano,
            asInt: "1",
          },
        ],
      },
    });
  }

  const canaryDataPoints: Array<Record<string, unknown>> = [];
  const isCanaryExperiment = Boolean(
    record.experimentRef && record.experimentRef.includes("canary"),
  );

  for (const attempt of record.failedAttempts) {
    if (
      CANARY_PROVIDERS.has(attempt.provider) ||
      safeRoute === "auto:distilled" ||
      isCanaryExperiment
    ) {
      const outcome =
        attempt.errorCode === "canary_schema_invalid" ? "schema_invalid" : "error";
      canaryDataPoints.push({
        attributes: [
          { key: "gw.route", value: { stringValue: safeRoute } },
          { key: "gw.provider", value: { stringValue: attempt.provider } },
          { key: "gw.outcome", value: { stringValue: outcome } },
        ],
        startTimeUnixNano: startNano,
        timeUnixNano: endNano,
        asInt: "1",
      });
    }
  }

  if (
    record.provider !== "none" &&
    record.statusCode !== 429 &&
    (CANARY_PROVIDERS.has(record.provider) || safeRoute === "auto:distilled")
  ) {
    const finalOutcome = record.ok && record.statusCode === 200 ? "ok" : "error";
    canaryDataPoints.push({
      attributes: [
        { key: "gw.route", value: { stringValue: safeRoute } },
        { key: "gw.provider", value: { stringValue: record.provider } },
        { key: "gw.outcome", value: { stringValue: finalOutcome } },
      ],
      startTimeUnixNano: startNano,
      timeUnixNano: endNano,
      asInt: "1",
    });
  }

  if (canaryDataPoints.length > 0) {
    metrics.push({
      name: "gw_canary_attempts_total",
      unit: "1",
      sum: {
        aggregationTemporality: 1,
        isMonotonic: true,
        dataPoints: canaryDataPoints,
      },
    });
  }

  const metricsPayload = JSON.stringify({
    resourceMetrics: [
      {
        resource: otlpResource(),
        scopeMetrics: [
          {
            scope: { name: "edge-llm-gateway" },
            metrics,
          },
        ],
      },
    ],
  });

  const failedProviders = record.failedAttempts.map((attempt) => attempt.provider);
  const structuredLog = {
    request_id: redactSecrets(record.requestId),
    tenant_id: redactSecrets(auth.tenantId),
    route: safeRoute,
    provider: record.provider,
    model: safeModel,
    cache_status: record.cacheStatus,
    status_code: record.statusCode,
    error_code: record.errorCode ? redactPiiText(record.errorCode) : null,
    ttft_ms: record.ttftMs,
    total_ms: safeTotalMs,
    prompt_tokens: record.promptTokens,
    completion_tokens: record.completionTokens,
    failover_count: record.failedAttempts.length,
    failed_providers: failedProviders,
    session_id: safeSessionId,
    input_preview: sanitizedInput,
    output_preview: sanitizedOutput,
  };

  const logsPayload = JSON.stringify({
    resourceLogs: [
      {
        resource: otlpResource(),
        scopeLogs: [
          {
            scope: { name: "edge-llm-gateway" },
            logRecords: [
              {
                timeUnixNano: endNano,
                severityNumber: record.ok ? 9 : 17,
                severityText: record.ok ? "INFO" : "ERROR",
                traceId,
                spanId,
                body: {
                  stringValue: redactSecrets(JSON.stringify(structuredLog)),
                },
              },
            ],
          },
        ],
      },
    ],
  });

  await Promise.allSettled([
    postJsonExport(cfg.tracesUrl, cfg.authHeader, tracePayload, false),
    postJsonExport(cfg.metricsUrl, cfg.authHeader, metricsPayload, false),
    postJsonExport(cfg.logsUrl, cfg.authHeader, logsPayload, false),
  ]);
}

/**
 * Dispatches Langfuse Cloud ingestion and Grafana Cloud OTLP traces/metrics/logs
 * concurrently under `Promise.allSettled`. Complete no-op when credentials are unset.
 */
export async function exportLlmopsTelemetryWaitUntil(
  env: Env,
  auth: AuthContext,
  record: TelemetryRecord,
): Promise<void> {
  await Promise.allSettled([
    exportLangfuseTelemetry(env, auth, record),
    exportGrafanaOtlpTelemetry(env, auth, record),
  ]);
}

/**
 * Schedules LLMOps telemetry (`gw_rate_limit_429_total` + structured error log)
 * inside `ctx.waitUntil` when a request is rejected with HTTP 429.
 */
export function emitRateLimit429TelemetryWaitUntil(
  ctx: ExecutionContext | undefined,
  env: Env,
  auth: AuthContext,
  opts: {
    requestId: string;
    routeMode: string;
    errorCode: string;
    totalMs: number;
    createdAtSec: number;
    sessionId?: string | null;
    privacyStrict: boolean;
    inputPreview: string | null;
  },
): void {
  if (!ctx) {
    return;
  }
  ctx.waitUntil(
    exportLlmopsTelemetryWaitUntil(env, auth, {
      requestId: opts.requestId,
      routeMode: opts.routeMode,
      provider: "none",
      modelUsed: "none",
      promptRef: null,
      experimentRef: null,
      sessionId: opts.sessionId ?? null,
      cacheStatus: "BYPASS",
      statusCode: 429,
      errorCode: opts.errorCode,
      ttftMs: null,
      totalMs: Math.max(0, opts.totalMs),
      promptTokens: 0,
      completionTokens: 0,
      estimatedCostUsd: 0,
      ok: false,
      createdAtSec: opts.createdAtSec,
      failedAttempts: [],
      privacyStrict: opts.privacyStrict,
      inputPreview: opts.inputPreview,
      outputPreview: null,
    }).catch(() => {}),
  );
}
