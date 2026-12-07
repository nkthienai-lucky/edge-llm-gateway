import { validateOutboundUrl } from "./providers";
import { redactPiiJsonValue, redactPiiText, redactSecrets } from "./redact";
import type { TelemetryRecord } from "./telemetry";
import { TEXT_ENCODER, setBoundedMapEntry, utf8ByteLength } from "./utils";
import type { AuthContext, ChatMessage, Env } from "./types";

export const MAX_PREVIEW_CHARS = 4096;
export const MAX_SCORE_COMMENT_CHARS = 1000;
export const STRICT_PRIVACY_PLACEHOLDER = "[REDACTED_STRICT_PRIVACY]";

const DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com";
const EXPORT_TIMEOUT_MS = 5000;
const MAX_LANGFUSE_BATCH_BYTES = 3_500_000;
const JWT_LIKE_RE = /\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]{8,}/;

const validatedUrlCache = new Map<string, string | null>();
const basicAuthCache = new Map<string, string>();

interface LangfuseConfig {
  otelTracesUrl: string;
  scoresUrl: string;
  authHeader: string;
  environment: string;
}

interface GrafanaConfig {
  tracesUrl: string;
  metricsUrl: string;
  logsUrl: string;
  authHeader: string;
}

const langfuseConfigCache = new Map<string, LangfuseConfig | null>();
const grafanaConfigCache = new Map<string, GrafanaConfig | null>();

function nonEmptyEnv(val: string | undefined): string | null {
  if (typeof val !== "string") {
    return null;
  }
  const trimmed = val.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function toBasicAuth(user: string, secret: string): string {
  const cacheKey = `${user}\0${secret}`;
  const cached = basicAuthCache.get(cacheKey);
  if (cached !== undefined) {
    return cached;
  }
  const bytes = TEXT_ENCODER.encode(`${user}:${secret}`);
  let binary = "";
  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }
  const header = `Basic ${btoa(binary)}`;
  setBoundedMapEntry(basicAuthCache, cacheKey, header, 32);
  return header;
}

function toNonNegativeIntString(value: number, fallback = 0): string {
  return Number.isFinite(value)
    ? String(Math.max(0, Math.round(value)))
    : String(fallback);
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
  preRedactedSystemContent?: string,
): string {
  const parts: string[] = [];
  let total = 0;

  for (let i = 0; i < messages.length; i += 1) {
    if (total >= maxChars) {
      break;
    }
    const msg = messages[i];
    if (
      i === 0 &&
      preRedactedSystemContent !== undefined &&
      msg.role === "system" &&
      msg.name === undefined
    ) {
      const contentSlice =
        preRedactedSystemContent.length > maxChars
          ? preRedactedSystemContent.slice(0, maxChars)
          : preRedactedSystemContent;
      const piece = JSON.stringify({ role: "system", content: contentSlice });
      parts.push(piece);
      total += piece.length + 1;
      continue;
    }
    let boundedMsg: unknown = msg;
    if (typeof msg.content === "string" && msg.content.length > maxChars) {
      boundedMsg = { ...msg, content: msg.content.slice(0, maxChars) };
    } else if (Array.isArray(msg.content)) {
      let rem = maxChars;
      const boundedParts: unknown[] = [];
      for (const part of msg.content) {
        if (rem <= 0) {
          break;
        }
        if (
          typeof part === "object" &&
          part !== null &&
          typeof (part as { text?: unknown }).text === "string"
        ) {
          const t = (part as { text: string }).text;
          const sliced = t.length > rem ? t.slice(0, rem) : t;
          rem -= sliced.length;
          boundedParts.push(
            sliced.length === t.length ? part : { ...part, text: sliced },
          );
        } else {
          boundedParts.push(part);
        }
      }
      boundedMsg = { ...msg, content: boundedParts };
    }
    let piece: string;
    try {
      piece = JSON.stringify(redactPiiJsonValue(boundedMsg));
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
      return truncateChars(
        JSON.stringify(redactPiiJsonValue(message.tool_calls)),
        maxChars,
      );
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
  preScrubbed = false,
): string | null {
  if (isStrict) {
    return STRICT_PRIVACY_PLACEHOLDER;
  }
  if (typeof raw !== "string" || raw.length === 0) {
    return null;
  }
  return preScrubbed
    ? truncateChars(raw, MAX_PREVIEW_CHARS)
    : truncateChars(redactPiiText(raw), MAX_PREVIEW_CHARS);
}

const CANONICAL_ROUTE_MODES = new Set<string>([
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
  "auto:decision",
  "decisions",
  "live_token",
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
  if (validatedUrlCache.has(rawUrl)) {
    return validatedUrlCache.get(rawUrl) ?? null;
  }
  let resolved: string | null = null;
  try {
    const url = validateOutboundUrl(rawUrl);
    if (url.search === "" && url.hash === "") {
      resolved = url.toString();
    }
  } catch {
    resolved = null;
  }
  setBoundedMapEntry(validatedUrlCache, rawUrl, resolved, 32);
  return resolved;
}

export async function postJsonExport(
  validatedUrl: string,
  authHeader: string,
  bodyJson: string,
  extraHeaders?: Record<string, string>,
): Promise<void> {
  const controller = new AbortController();
  const timer = setTimeout(() => {
    controller.abort();
  }, EXPORT_TIMEOUT_MS);

  try {
    const headers = new Headers(extraHeaders);
    headers.set("Authorization", authHeader);
    headers.set("Content-Type", "application/json");
    const res = await fetch(validatedUrl, {
      method: "POST",
      headers,
      body: bodyJson,
      redirect: "error",
      signal: controller.signal,
    });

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

interface OtlpTiming {
  traceId: string;
  spanId: string;
  safeTotalMs: number;
  startNano: string;
  endNano: string;
  ttftValue: number;
}

function computeOtlpTiming(record: TelemetryRecord): OtlpTiming {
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
  const startNano = (
    BigInt(startMs) * 1_000_000n +
    (safeTotalMs > 0 ? microJitterNs : 0n)
  ).toString();
  const endNano = (BigInt(endMs) * 1_000_000n + microJitterNs).toString();
  const ttftValue =
    record.ttftMs !== null && Number.isFinite(record.ttftMs)
      ? Math.max(0, Math.round(record.ttftMs))
      : 0;
  return { traceId, spanId, safeTotalMs, startNano, endNano, ttftValue };
}

function getLangfuseConfig(env: Env): LangfuseConfig | null {
  const pub = nonEmptyEnv(env.LANGFUSE_PUBLIC_KEY);
  const sec = nonEmptyEnv(env.LANGFUSE_SECRET_KEY);
  if (!pub || !sec) {
    return null;
  }

  const rawBase = nonEmptyEnv(env.LANGFUSE_BASE_URL) ?? DEFAULT_LANGFUSE_BASE_URL;
  const rawEnv = nonEmptyEnv(env.ENVIRONMENT) ?? "production";
  const cacheKey = `${pub}\0${sec}\0${rawBase}\0${rawEnv}`;
  if (langfuseConfigCache.has(cacheKey)) {
    return langfuseConfigCache.get(cacheKey) ?? null;
  }

  const baseUrl = rawBase.replace(/\/+$/, "");
  if (!resolveValidatedUrl(baseUrl)) {
    setBoundedMapEntry(langfuseConfigCache, cacheKey, null, 16);
    return null;
  }
  const otelTracesUrl = resolveValidatedUrl(`${baseUrl}/api/public/otel/v1/traces`);
  const scoresUrl = resolveValidatedUrl(`${baseUrl}/api/public/scores`);
  if (!otelTracesUrl || !scoresUrl) {
    setBoundedMapEntry(langfuseConfigCache, cacheKey, null, 16);
    return null;
  }

  const cfg: LangfuseConfig = {
    otelTracesUrl,
    scoresUrl,
    authHeader: toBasicAuth(pub, sec),
    environment: truncateChars(redactSecrets(rawEnv), 256),
  };
  setBoundedMapEntry(langfuseConfigCache, cacheKey, cfg, 16);
  return cfg;
}

/**
 * Returns `true` when Langfuse Cloud credentials and SSRF-validated base URL
 * are configured.
 */
export function isLangfuseConfigured(env: Env): boolean {
  return getLangfuseConfig(env) !== null;
}

export function isLlmopsConfigured(env: Env): boolean {
  return getLangfuseConfig(env) !== null || getGrafanaConfig(env) !== null;
}

type OtlpAttribute = {
  key: string;
  value: { stringValue: string } | { intValue: string } | { doubleValue: number };
};

function fitsMaxLangfuseBytes(str: string): boolean {
  if (str.length * 3 <= MAX_LANGFUSE_BATCH_BYTES) {
    return true;
  }
  return utf8ByteLength(str) <= MAX_LANGFUSE_BATCH_BYTES;
}

export function serializeLangfuseOtelWithinLimit(
  span: Record<string, unknown>,
  attributes: OtlpAttribute[],
): string {
  const buildJson = (attrs: OtlpAttribute[]) =>
    JSON.stringify({
      resourceSpans: [
        {
          resource: otlpResource(),
          scopeSpans: [
            {
              scope: { name: "edge-llm-gateway" },
              spans: [{ ...span, attributes: attrs }],
            },
          ],
        },
      ],
    });

  const serialized = buildJson(attributes);
  if (fitsMaxLangfuseBytes(serialized)) {
    return serialized;
  }

  const trimmedAttrs = attributes.map((attr) => {
    if (
      (attr.key === "langfuse.observation.input" ||
        attr.key === "langfuse.observation.output") &&
      "stringValue" in attr.value
    ) {
      return {
        key: attr.key,
        value: { stringValue: truncateChars(attr.value.stringValue, 512) },
      };
    }
    return attr;
  });
  const trimmedSerialized = buildJson(trimmedAttrs);
  if (fitsMaxLangfuseBytes(trimmedSerialized)) {
    return trimmedSerialized;
  }

  const withoutPreviewAttrs = trimmedAttrs.filter(
    (attr) =>
      attr.key !== "langfuse.observation.input" &&
      attr.key !== "langfuse.observation.output",
  );
  return buildJson(withoutPreviewAttrs);
}

interface SanitizedLlmopsFields {
  safeRoute: string;
  safeModel: string;
  safeSessionId: string | null;
  safeTenantId: string;
  safeRequestId: string;
  safeExperimentRef: string | null;
  safeErrorCode: string | null;
  sanitizedInput: string | null;
  sanitizedOutput: string | null;
  timing: OtlpTiming;
}

function buildSanitizedLlmopsFields(
  auth: AuthContext,
  record: TelemetryRecord,
): SanitizedLlmopsFields {
  const isStrict =
    Boolean(record.privacyStrict) || auth.privacyMode === "strict";
  return {
    safeRoute: sanitizeRouteAttr(record.routeMode, isStrict),
    safeModel: sanitizeTelemetryIdentifier(record.modelUsed, isStrict) ?? "none",
    safeSessionId: sanitizeTelemetryIdentifier(record.sessionId, isStrict),
    safeTenantId: truncateChars(redactSecrets(auth.tenantId), 256),
    safeRequestId: truncateChars(redactSecrets(record.requestId), 256),
    safeExperimentRef: record.experimentRef
      ? isStrict
        ? STRICT_PRIVACY_PLACEHOLDER
        : truncateChars(redactSecrets(record.experimentRef), 256)
      : null,
    safeErrorCode: record.errorCode ? redactPiiText(record.errorCode) : null,
    sanitizedInput: sanitizePreview(
      record.inputPreview,
      isStrict,
      Boolean(record.preScrubbed || record.inputPreviewPreScrubbed),
    ),
    sanitizedOutput: sanitizePreview(
      record.outputPreview,
      isStrict,
      Boolean(record.preScrubbed || record.outputPreviewPreScrubbed),
    ),
    timing: computeOtlpTiming(record),
  };
}

async function exportLangfuseTelemetry(
  env: Env,
  record: TelemetryRecord,
  sanitized: SanitizedLlmopsFields,
  cfg: LangfuseConfig,
): Promise<void> {
  const isCacheHit =
    record.cacheStatus === "HIT-L1" || record.cacheStatus === "HIT-L2";
  const logCacheHits =
    env.LANGFUSE_LOG_CACHE_HITS?.trim().toLowerCase() === "true";
  if (isCacheHit && !logCacheHits) {
    return;
  }

  const {
    safeRoute,
    safeModel,
    safeSessionId,
    safeTenantId,
    safeRequestId,
    safeExperimentRef,
    sanitizedInput,
    sanitizedOutput,
    timing: { traceId, spanId, startNano, endNano, ttftValue },
  } = sanitized;
  const safeEnvironment = cfg.environment;

  const attributes: OtlpAttribute[] = [
    { key: "langfuse.observation.type", value: { stringValue: "generation" } },
    {
      key: "langfuse.trace.name",
      value: { stringValue: "gateway.chat.completions" },
    },
    { key: "langfuse.user.id", value: { stringValue: safeTenantId } },
    { key: "langfuse.environment", value: { stringValue: safeEnvironment } },
    { key: "langfuse.observation.model.name", value: { stringValue: safeModel } },
    { key: "gen_ai.request.model", value: { stringValue: safeModel } },
    {
      key: "gen_ai.usage.input_tokens",
      value: { intValue: toNonNegativeIntString(record.promptTokens) },
    },
    {
      key: "gen_ai.usage.output_tokens",
      value: { intValue: toNonNegativeIntString(record.completionTokens) },
    },
    { key: "langfuse.trace.metadata.route", value: { stringValue: safeRoute } },
    {
      key: "langfuse.trace.metadata.provider",
      value: { stringValue: record.provider },
    },
    {
      key: "langfuse.trace.metadata.cache",
      value: { stringValue: record.cacheStatus },
    },
    {
      key: "langfuse.trace.metadata.request_id",
      value: { stringValue: safeRequestId },
    },
    {
      key: "langfuse.observation.metadata.route",
      value: { stringValue: safeRoute },
    },
    {
      key: "langfuse.observation.metadata.provider",
      value: { stringValue: record.provider },
    },
    {
      key: "langfuse.observation.metadata.cache",
      value: { stringValue: record.cacheStatus },
    },
    {
      key: "langfuse.observation.metadata.ttft_ms",
      value: { intValue: String(ttftValue) },
    },
  ];
  if (safeSessionId) {
    attributes.push({
      key: "langfuse.session.id",
      value: { stringValue: safeSessionId },
    });
  }
  if (safeExperimentRef !== null) {
    attributes.push({
      key: "langfuse.trace.metadata.experiment",
      value: { stringValue: safeExperimentRef },
    });
  }
  if (sanitizedInput !== null) {
    attributes.push({
      key: "langfuse.observation.input",
      value: { stringValue: sanitizedInput },
    });
  }
  if (sanitizedOutput !== null) {
    attributes.push({
      key: "langfuse.observation.output",
      value: { stringValue: sanitizedOutput },
    });
  }
  if (
    typeof record.semanticTopScore === "number" &&
    Number.isFinite(record.semanticTopScore)
  ) {
    attributes.push({
      key: "gw.semantic_top_score",
      value: { doubleValue: record.semanticTopScore },
    });
  }

  const payloadJson = serializeLangfuseOtelWithinLimit(
    {
      traceId,
      spanId,
      name: `${record.provider}:${safeModel}`,
      kind: 2,
      startTimeUnixNano: startNano,
      endTimeUnixNano: endNano,
      status: {
        code: record.ok ? 1 : 2,
      },
    },
    attributes,
  );

  await postJsonExport(cfg.otelTracesUrl, cfg.authHeader, payloadJson, {
    "x-langfuse-ingestion-version": "4",
  });
}

/**
 * Asynchronously exports a Langfuse score (`admin_feedback`) to `/api/public/scores`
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
  if (!Number.isFinite(input.score)) {
    return;
  }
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
    traceId: toOtlpTraceId(input.requestId),
    name: "admin_feedback",
    value: input.score,
    environment: cfg.environment,
  };
  if (sanitizedComment !== null) {
    scoreBody.comment = sanitizedComment;
  }

  await postJsonExport(
    cfg.scoresUrl,
    cfg.authHeader,
    JSON.stringify(scoreBody),
  );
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

const STRICT_UUID_OR_HEX32_RE =
  /^(?:[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$/i;

function toOtlpTraceId(requestId: string): string {
  if (STRICT_UUID_OR_HEX32_RE.test(requestId)) {
    const hexOnly = requestId.toLowerCase().replace(/-/g, "");
    if (!/^0+$/.test(hexOnly)) {
      return hexOnly;
    }
  }
  return fnv1aHex(requestId, 0x811c9dc5, 32);
}

function toOtlpSpanId(requestId: string): string {
  if (STRICT_UUID_OR_HEX32_RE.test(requestId)) {
    const hexOnly = requestId.toLowerCase().replace(/-/g, "").slice(0, 16);
    if (!/^0+$/.test(hexOnly)) {
      return hexOnly;
    }
  }
  return fnv1aHex(requestId, 0x2f6e2b1, 16);
}

function getGrafanaConfig(env: Env): GrafanaConfig | null {
  const rawEndpoint = nonEmptyEnv(env.GRAFANA_OTLP_ENDPOINT);
  const instanceId = nonEmptyEnv(env.GRAFANA_INSTANCE_ID);
  const apiToken = nonEmptyEnv(env.GRAFANA_API_TOKEN);
  if (!rawEndpoint || !instanceId || !apiToken) {
    return null;
  }

  const cacheKey = `${rawEndpoint}\0${instanceId}\0${apiToken}`;
  if (grafanaConfigCache.has(cacheKey)) {
    return grafanaConfigCache.get(cacheKey) ?? null;
  }

  const baseEndpoint = rawEndpoint.replace(/\/+$/, "");
  if (!resolveValidatedUrl(baseEndpoint)) {
    setBoundedMapEntry(grafanaConfigCache, cacheKey, null, 16);
    return null;
  }

  const tracesUrl = resolveValidatedUrl(`${baseEndpoint}/v1/traces`);
  const metricsUrl = resolveValidatedUrl(`${baseEndpoint}/v1/metrics`);
  const logsUrl = resolveValidatedUrl(`${baseEndpoint}/v1/logs`);
  if (!tracesUrl || !metricsUrl || !logsUrl) {
    setBoundedMapEntry(grafanaConfigCache, cacheKey, null, 16);
    return null;
  }

  const cfg: GrafanaConfig = {
    tracesUrl,
    metricsUrl,
    logsUrl,
    authHeader: toBasicAuth(instanceId, apiToken),
  };
  setBoundedMapEntry(grafanaConfigCache, cacheKey, cfg, 16);
  return cfg;
}

const CANARY_PROVIDERS = new Set(["cf-byo-lora", "modal-vllm"]);
const MAX_CUMULATIVE_SERIES = 512;

let isolateInstanceId: string | null = null;
let isolateStartMs: number | null = null;
let isolateStartNano: string | null = null;
const isolateCumulativeCounters = new Map<string, number>();

export function clearCumulativeCountersForTest(): void {
  isolateCumulativeCounters.clear();
  isolateStartMs = null;
  isolateStartNano = null;
}

function getIsolateInstanceId(): string {
  if (!isolateInstanceId) {
    isolateInstanceId = crypto.randomUUID().replace(/-/g, "").slice(0, 12);
  }
  return isolateInstanceId;
}

function ensureIsolateStartNano(fallbackNano: string): string {
  if (!isolateStartNano) {
    const raw = BigInt(fallbackNano);
    isolateStartNano = String(raw > 1n ? raw - 1n : 1n);
  }
  if (isolateStartMs === null) {
    isolateStartMs = Date.now();
  }
  return isolateStartNano;
}

export function getIsolateTelemetryDiagnostics(nowMs = Date.now()): {
  isolateId: string;
  uptimeSec: number;
} {
  if (isolateStartMs === null) {
    isolateStartMs = nowMs;
  }
  return {
    isolateId: getIsolateInstanceId(),
    uptimeSec: Math.max(0, Math.floor((nowMs - isolateStartMs) / 1000)),
  };
}

function bumpCumulativeCounter(
  metricName: string,
  attrsKey: string,
  delta = 1,
): number {
  const safeDelta = Number.isFinite(delta) && delta > 0 ? Math.floor(delta) : 1;
  const key = `${metricName}\0${attrsKey}`;
  const next = (isolateCumulativeCounters.get(key) ?? 0) + safeDelta;
  setBoundedMapEntry(
    isolateCumulativeCounters,
    key,
    next,
    MAX_CUMULATIVE_SERIES,
  );
  return next;
}

function otlpResource(): Record<string, unknown> {
  return {
    attributes: [
      {
        key: "service.name",
        value: { stringValue: "edge-llm-gateway" },
      },
      {
        key: "service.instance.id",
        value: { stringValue: getIsolateInstanceId() },
      },
    ],
  };
}

async function exportGrafanaOtlpTelemetry(
  record: TelemetryRecord,
  sanitized: SanitizedLlmopsFields,
  cfg: GrafanaConfig,
): Promise<void> {
  const {
    safeRoute,
    safeModel,
    safeSessionId,
    safeTenantId,
    safeRequestId,
    safeExperimentRef,
    safeErrorCode,
    sanitizedInput,
    sanitizedOutput,
    timing: { traceId, spanId, safeTotalMs, startNano, endNano, ttftValue },
  } = sanitized;
  const safeStatusCode = toNonNegativeIntString(record.statusCode);

  const commonAttributes: OtlpAttribute[] = [
    { key: "gw.route", value: { stringValue: safeRoute } },
    { key: "gw.provider", value: { stringValue: record.provider } },
    { key: "gw.cache_status", value: { stringValue: record.cacheStatus } },
    { key: "http.status_code", value: { intValue: safeStatusCode } },
  ];

  const traceSpanAttributes: OtlpAttribute[] = [
    { key: "gw.request_id", value: { stringValue: safeRequestId } },
    { key: "gw.model", value: { stringValue: safeModel } },
    ...commonAttributes,
    { key: "gw.ttft_ms", value: { intValue: String(ttftValue) } },
  ];
  if (safeExperimentRef !== null) {
    traceSpanAttributes.push({
      key: "gw.experiment",
      value: { stringValue: safeExperimentRef },
    });
  }
  if (
    typeof record.semanticTopScore === "number" &&
    Number.isFinite(record.semanticTopScore)
  ) {
    traceSpanAttributes.push({
      key: "gw.semantic_top_score",
      value: { doubleValue: record.semanticTopScore },
    });
  }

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
                attributes: traceSpanAttributes,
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

  const cumulativeStartNano = ensureIsolateStartNano(startNano);
  const commonAttrsKey = `${safeRoute}\0${record.provider}\0${record.cacheStatus}\0${safeStatusCode}`;

  // Emit per-isolate CUMULATIVE monotonic sums (`aggregationTemporality: 2` +
  // `service.instance.id`) so Grafana Cloud Mimir ingests counters directly
  // without requiring an intermediate Alloy `deltatocumulative` pipeline.
  const metrics: Array<Record<string, unknown>> = [
    {
      name: "gw_requests_total",
      unit: "1",
      sum: {
        aggregationTemporality: 2,
        isMonotonic: true,
        dataPoints: [
          {
            attributes: commonAttributes,
            startTimeUnixNano: cumulativeStartNano,
            timeUnixNano: endNano,
            asInt: String(bumpCumulativeCounter("gw_requests_total", commonAttrsKey, 1)),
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
        aggregationTemporality: 2,
        isMonotonic: true,
        dataPoints: [
          {
            attributes: commonAttributes,
            startTimeUnixNano: cumulativeStartNano,
            timeUnixNano: endNano,
            asInt: String(
              bumpCumulativeCounter("gw_cache_hits_total", commonAttrsKey, 1),
            ),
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
      ([failedProvider, count]) => {
        const failAttrsKey = `${safeRoute}\0${failedProvider}\0${record.cacheStatus}\0${safeStatusCode}`;
        return {
          attributes: [
            { key: "gw.route", value: { stringValue: safeRoute } },
            { key: "gw.provider", value: { stringValue: failedProvider } },
            { key: "gw.cache_status", value: { stringValue: record.cacheStatus } },
            {
              key: "http.status_code",
              value: { intValue: safeStatusCode },
            },
          ],
          startTimeUnixNano: cumulativeStartNano,
          timeUnixNano: endNano,
          asInt: String(
            bumpCumulativeCounter(
              "gw_provider_failovers_total",
              failAttrsKey,
              count,
            ),
          ),
        };
      },
    );
    metrics.push({
      name: "gw_provider_failovers_total",
      unit: "1",
      sum: {
        aggregationTemporality: 2,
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
        aggregationTemporality: 2,
        isMonotonic: true,
        dataPoints: [
          {
            attributes: commonAttributes,
            startTimeUnixNano: cumulativeStartNano,
            timeUnixNano: endNano,
            asInt: String(
              bumpCumulativeCounter("gw_rate_limit_429_total", commonAttrsKey, 1),
            ),
          },
        ],
      },
    });
  }

  if (record.hedgedWinner === "secondary") {
    metrics.push({
      name: "gw_hedged_wins_total",
      unit: "1",
      sum: {
        aggregationTemporality: 2,
        isMonotonic: true,
        dataPoints: [
          {
            attributes: commonAttributes,
            startTimeUnixNano: cumulativeStartNano,
            timeUnixNano: endNano,
            asInt: String(
              bumpCumulativeCounter("gw_hedged_wins_total", commonAttrsKey, 1),
            ),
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
      const canaryAttrsKey = `${safeRoute}\0${attempt.provider}\0${outcome}`;
      canaryDataPoints.push({
        attributes: [
          { key: "gw.route", value: { stringValue: safeRoute } },
          { key: "gw.provider", value: { stringValue: attempt.provider } },
          { key: "gw.outcome", value: { stringValue: outcome } },
        ],
        startTimeUnixNano: cumulativeStartNano,
        timeUnixNano: endNano,
        asInt: String(
          bumpCumulativeCounter("gw_canary_attempts_total", canaryAttrsKey, 1),
        ),
      });
    }
  }

  if (
    record.provider !== "none" &&
    record.statusCode !== 429 &&
    (CANARY_PROVIDERS.has(record.provider) || safeRoute === "auto:distilled")
  ) {
    const finalOutcome = record.ok && record.statusCode === 200 ? "ok" : "error";
    const canaryAttrsKey = `${safeRoute}\0${record.provider}\0${finalOutcome}`;
    canaryDataPoints.push({
      attributes: [
        { key: "gw.route", value: { stringValue: safeRoute } },
        { key: "gw.provider", value: { stringValue: record.provider } },
        { key: "gw.outcome", value: { stringValue: finalOutcome } },
      ],
      startTimeUnixNano: cumulativeStartNano,
      timeUnixNano: endNano,
      asInt: String(
        bumpCumulativeCounter("gw_canary_attempts_total", canaryAttrsKey, 1),
      ),
    });
  }

  if (canaryDataPoints.length > 0) {
    metrics.push({
      name: "gw_canary_attempts_total",
      unit: "1",
      sum: {
        aggregationTemporality: 2,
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
    request_id: safeRequestId,
    tenant_id: safeTenantId,
    route: safeRoute,
    provider: record.provider,
    model: safeModel,
    cache_status: record.cacheStatus,
    status_code: Number(safeStatusCode),
    error_code: safeErrorCode,
    ttft_ms:
      record.ttftMs !== null && Number.isFinite(record.ttftMs)
        ? Math.max(0, Math.round(record.ttftMs))
        : null,
    total_ms: safeTotalMs,
    prompt_tokens: Number(toNonNegativeIntString(record.promptTokens)),
    completion_tokens: Number(toNonNegativeIntString(record.completionTokens)),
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
                  stringValue: JSON.stringify(structuredLog),
                },
              },
            ],
          },
        ],
      },
    ],
  });

  await Promise.allSettled([
    postJsonExport(cfg.tracesUrl, cfg.authHeader, tracePayload),
    postJsonExport(cfg.metricsUrl, cfg.authHeader, metricsPayload),
    postJsonExport(cfg.logsUrl, cfg.authHeader, logsPayload),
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
  const lfCfg = getLangfuseConfig(env);
  const gfCfg = getGrafanaConfig(env);
  if (!lfCfg && !gfCfg) {
    return;
  }
  const sanitized = buildSanitizedLlmopsFields(auth, record);
  const exports: Promise<void>[] = [];
  if (lfCfg) {
    exports.push(exportLangfuseTelemetry(env, record, sanitized, lfCfg));
  }
  if (gfCfg) {
    exports.push(exportGrafanaOtlpTelemetry(record, sanitized, gfCfg));
  }
  await Promise.allSettled(exports);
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
    inputPreviewPreScrubbed?: boolean;
  },
): void {
  if (!ctx || !isLlmopsConfigured(env)) {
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
      inputPreviewPreScrubbed: opts.inputPreviewPreScrubbed,
      outputPreview: null,
    }).catch(() => {}),
  );
}
