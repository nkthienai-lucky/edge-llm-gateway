import { MAX_CACHE_RESPONSE_BYTES } from "./cache";
import { releaseHalfOpenProbe, tryAcquireHalfOpenProbe } from "./circuit-breaker";
import { GatewayError } from "./errors";
import {
  MAX_PREVIEW_CHARS,
  STRICT_PRIVACY_PLACEHOLDER,
  extractResponsePreview,
  isLlmopsConfigured,
} from "./llmops";
import {
  buildUpstreamRequest,
  invokeWorkersAi,
  isWorkersAiProvider,
} from "./providers";
import { estimateRequestCostUsd } from "./ratelimit";
import type { FailedAttempt, TelemetryRecord } from "./telemetry";
import {
  TEXT_ENCODER,
  UTF8_DECODER,
  UTF8_DECODER_FATAL,
  combineChunks,
  utf8ByteLength,
} from "./utils";
import type {
  CacheStatus,
  ChatCompletionRequest,
  Env,
  ProviderCandidate,
  ProviderHealthRow,
  ProviderId,
  RouteMode,
} from "./types";

const MAX_ATTEMPTS = 4; // Initial attempt + up to 3 failovers
const SLOW_PROVIDER_MIN_TTFT_MS = 15_000;
export const MAX_UPSTREAM_RESPONSE_BYTES = 4 * 1024 * 1024; // 4 MiB cap per upstream non-streaming payload
export const MAX_SSE_BUFFER_BYTES = 1024 * 1024; // 1 MiB cap on unframed SSE buffer
const MAX_RAW_SSE_CAPTURE_BYTES = 96 * 1024;
const MAX_RAW_PREVIEW_BYTES = 32 * 1024;
const MAX_USAGE_TAIL_BYTES = 4096;

const NEEDLE_RESPONSE = TEXT_ENCODER.encode('"response"');
const NEEDLE_CHOICES = TEXT_ENCODER.encode('"choices"');
const NEEDLE_USAGE = TEXT_ENCODER.encode('"prompt_tokens"');
const DONE_ONLY_BYTES = TEXT_ENCODER.encode("data: [DONE]\n\n");
const NL_DONE_BYTES = TEXT_ENCODER.encode("\ndata: [DONE]\n\n");
const NL2_DONE_BYTES = TEXT_ENCODER.encode("\n\ndata: [DONE]\n\n");
const MAX_FIRST_FRAME_PROBE_BYTES = 16 * 1024;
const USAGE_ROLLING_PREFIX_BYTES = 2048;

export interface CacheableCompletionInfo {
  responsePayload: Record<string, unknown>;
  responseJson: string;
  byteLength?: number;
  prebuiltJsonBytes?: Uint8Array;
  promptTokens: number;
  completionTokens: number;
  modelUsed: string;
  provider: ProviderId;
}

export interface FailoverOptions {
  ttftTimeoutMs: number;
  idleChunkTimeoutMs: number;
  hedgeDelayMs?: number;
  onComplete: (meta: TelemetryRecord) => void;
  onCacheableCompletion?: (info: CacheableCompletionInfo) => void;
  validateResponse?: (
    parsed: Record<string, unknown>,
    candidateIndex: number,
  ) => boolean;
  requestId?: string;
  routeMode?: RouteMode | string;
  cacheStatus?: CacheStatus;
  promptRef?: string | null;
  experimentRef?: string | null;
  sessionId?: string | null;
  privacyStrict?: boolean;
  inputPreview?: string | null;
  buildInputPreview?: () => string | null;
  estPromptTokens?: number;
  semanticTopScore?: number | null;
  db?: D1Database;
  healthMap?: Map<ProviderId, ProviderHealthRow>;
}

export class GatewayFailoverError extends GatewayError {
  readonly failedAttempts: FailedAttempt[];
  readonly lastProvider: ProviderId | "none";
  readonly lastModel: string;

  constructor(
    status: number,
    code: string,
    message: string,
    failedAttempts: FailedAttempt[],
    lastProvider: ProviderId | "none",
    lastModel: string,
  ) {
    super(status, code, message);
    this.failedAttempts = failedAttempts;
    this.lastProvider = lastProvider;
    this.lastModel = lastModel;
  }
}

interface ParsedUsage {
  promptTokens: number;
  completionTokens: number;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const RETRYABLE_UPSTREAM_4XX_STATUSES: ReadonlySet<number> = new Set([
  401,
  402,
  403,
  408,
  429,
]);

function isRetryableUpstreamStatus(status: number): boolean {
  return RETRYABLE_UPSTREAM_4XX_STATUSES.has(status) || status >= 500;
}

function computeEstimatedPromptTokens(messages: unknown): number {
  try {
    const serialized = JSON.stringify(messages ?? []);
    return Math.max(1, Math.ceil((serialized?.length ?? 0) / 4));
  } catch {
    return 1;
  }
}

function countChunkOutputChars(chunk: Record<string, unknown> | null): number {
  if (!chunk || !Array.isArray(chunk.choices)) {
    return 0;
  }
  let count = 0;
  for (const choice of chunk.choices) {
    if (!isPlainObject(choice) || !isPlainObject(choice.delta)) {
      continue;
    }
    const delta = choice.delta;
    if (typeof delta.content === "string") {
      count += delta.content.length;
    }
    if (typeof delta.reasoning_content === "string") {
      count += delta.reasoning_content.length;
    }
    if (Array.isArray(delta.tool_calls)) {
      for (const rawTc of delta.tool_calls) {
        if (!isPlainObject(rawTc) || !isPlainObject(rawTc.function)) {
          continue;
        }
        if (typeof rawTc.function.name === "string") {
          count += rawTc.function.name.length;
        }
        if (typeof rawTc.function.arguments === "string") {
          count += rawTc.function.arguments.length;
        }
      }
    }
  }
  return count;
}

function parseRetryAfterHeader(raw: string | null): number | null {
  if (!raw) {
    return null;
  }
  const trimmed = raw.trim();
  if (/^\d+$/.test(trimmed)) {
    return Number(trimmed);
  }
  return null;
}

function extractUsage(obj: unknown): ParsedUsage | null {
  if (typeof obj !== "object" || obj === null) {
    return null;
  }
  const usage = (obj as { usage?: unknown }).usage;
  if (typeof usage !== "object" || usage === null) {
    return null;
  }
  const u = usage as {
    prompt_tokens?: unknown;
    completion_tokens?: unknown;
  };
  const promptTokens =
    typeof u.prompt_tokens === "number" && Number.isFinite(u.prompt_tokens)
      ? Math.max(0, Math.floor(u.prompt_tokens))
      : 0;
  const completionTokens =
    typeof u.completion_tokens === "number" &&
    Number.isFinite(u.completion_tokens)
      ? Math.max(0, Math.floor(u.completion_tokens))
      : 0;
  return { promptTokens, completionTokens };
}

function normalizeTimeoutMs(value: number, fallback: number): number {
  return Number.isFinite(value) && value > 0 ? Math.floor(value) : fallback;
}

async function performFetch(
  url: string,
  init: RequestInit,
  signal: AbortSignal,
): Promise<Response> {
  return await fetch(url, { ...init, signal });
}

async function readWithSignal(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  signal: AbortSignal,
): Promise<ReadableStreamReadResult<Uint8Array>> {
  if (signal.aborted) {
    await reader.cancel().catch(() => {});
    throw new Error("ttft_timeout");
  }

  return new Promise<ReadableStreamReadResult<Uint8Array>>(
    (resolve, reject) => {
      const onAbort = () => {
        void reader.cancel().catch(() => {});
        reject(new Error("ttft_timeout"));
      };

      signal.addEventListener("abort", onAbort, { once: true });
      reader.read().then(
        (result) => {
          signal.removeEventListener("abort", onAbort);
          resolve(result);
        },
        (err) => {
          signal.removeEventListener("abort", onAbort);
          reject(err);
        },
      );
    },
  );
}

async function readFirstNonEmptyWithSignal(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  signal: AbortSignal,
): Promise<Uint8Array | null> {
  while (true) {
    const { done, value } = await readWithSignal(reader, signal);
    if (done) {
      return null;
    }
    if (value && value.byteLength > 0) {
      return value;
    }
  }
}

interface IdleStreamReader {
  read(): Promise<ReadableStreamReadResult<Uint8Array>>;
  dispose(): void;
}

function createIdleStreamReader(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  idleChunkTimeoutMs: number,
): IdleStreamReader {
  let lastChunkAt = Date.now();
  let timedOut = false;
  let closed = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const scheduleTimer = (delayMs: number) => {
    if (closed || timedOut) {
      return;
    }
    timer = setTimeout(() => {
      timer = undefined;
      if (closed || timedOut) {
        return;
      }
      const elapsed = Date.now() - lastChunkAt;
      if (elapsed >= idleChunkTimeoutMs) {
        timedOut = true;
        void reader.cancel().catch(() => {});
      } else {
        scheduleTimer(Math.max(1, idleChunkTimeoutMs - elapsed));
      }
    }, delayMs);
  };

  scheduleTimer(idleChunkTimeoutMs);

  return {
    async read(): Promise<ReadableStreamReadResult<Uint8Array>> {
      if (timedOut) {
        throw new Error("idle_chunk_timeout");
      }
      const result = await reader.read();
      if (timedOut) {
        throw new Error("idle_chunk_timeout");
      }
      if (!result.done && result.value && result.value.byteLength > 0) {
        lastChunkAt = Date.now();
      }
      return result;
    },
    dispose(): void {
      closed = true;
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    },
  };
}

async function readAllRestWithIdleTimeout(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  firstChunk: Uint8Array,
  idleChunkTimeoutMs: number,
  maxBytes = MAX_UPSTREAM_RESPONSE_BYTES,
): Promise<Uint8Array> {
  if (firstChunk.byteLength > maxBytes) {
    await reader.cancel().catch(() => {});
    throw new GatewayError(
      502,
      "upstream_response_too_large",
      "Upstream response exceeded maximum allowed size.",
    );
  }

  const chunks: Uint8Array[] = [firstChunk];
  let totalBytes = firstChunk.byteLength;
  const idleReader = createIdleStreamReader(reader, idleChunkTimeoutMs);

  try {
    while (true) {
      const { done, value } = await idleReader.read();
      if (done) {
        break;
      }
      if (value && value.byteLength > 0) {
        totalBytes += value.byteLength;
        if (totalBytes > maxBytes) {
          throw new GatewayError(
            502,
            "upstream_response_too_large",
            "Upstream response exceeded maximum allowed size.",
          );
        }
        chunks.push(value);
      }
    }
  } catch (err) {
    await reader.cancel().catch(() => {});
    throw err;
  } finally {
    idleReader.dispose();
  }

  return combineChunks(chunks, totalBytes);
}

/**
 * Reads an entire `Response` body as UTF-8 JSON while enforcing a strict byte
 * cap (`MAX_UPSTREAM_RESPONSE_BYTES` by default) and cancelling the stream if
 * the cap is exceeded or aborted.
 */
export async function readResponseJsonWithCap(
  res: Response,
  maxBytes = MAX_UPSTREAM_RESPONSE_BYTES,
  signal?: AbortSignal,
): Promise<unknown> {
  const contentLengthHeader = res.headers.get("content-length");
  if (contentLengthHeader !== null) {
    const contentLength = Number(contentLengthHeader);
    if (Number.isFinite(contentLength) && contentLength > maxBytes) {
      await res.body?.cancel().catch(() => {});
      throw new GatewayError(
        502,
        "upstream_response_too_large",
        "Upstream response exceeded maximum allowed size.",
      );
    }
  }

  if (!res.body) {
    throw new GatewayError(
      502,
      "empty_body",
      "Upstream response body is empty.",
    );
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = signal
        ? await readWithSignal(reader, signal)
        : await reader.read();
      if (done) {
        break;
      }
      if (value && value.byteLength > 0) {
        totalBytes += value.byteLength;
        if (totalBytes > maxBytes) {
          throw new GatewayError(
            502,
            "upstream_response_too_large",
            "Upstream response exceeded maximum allowed size.",
          );
        }
        chunks.push(value);
      }
    }
  } catch (err) {
    await reader.cancel().catch(() => {});
    throw err;
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore if already released
    }
  }

  if (totalBytes === 0) {
    throw new GatewayError(
      502,
      "empty_body",
      "Upstream response body is empty.",
    );
  }

  const combined = combineChunks(chunks, totalBytes);
  const text = UTF8_DECODER_FATAL.decode(combined);
  return JSON.parse(text) as unknown;
}

/**
 * Splits SSE frames across chunk boundaries without corrupting split `\r\n\r\n`
 * delimiters (holds a trailing `\r` when not flushing).
 */
function extractSseFrames(
  buffer: string,
  flush: boolean,
): { frames: string[]; rest: string } {
  let normalized = buffer;
  if (buffer.indexOf("\r") !== -1) {
    const hasTrailingCr = !flush && buffer.endsWith("\r");
    const head = hasTrailingCr ? buffer.slice(0, -1) : buffer;
    const normalizedHead = head.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    normalized = hasTrailingCr ? `${normalizedHead}\r` : normalizedHead;
  }

  if (!flush && normalized.indexOf("\n\n") === -1) {
    return { frames: [], rest: normalized };
  }

  const parts = normalized.split("\n\n");
  if (flush) {
    return {
      frames: parts.filter((frame) => frame.length > 0),
      rest: "",
    };
  }

  const rest = parts.pop() ?? "";
  return {
    frames: parts.filter((frame) => frame.length > 0),
    rest,
  };
}

function processSseFrame(
  frame: string,
  model: string,
  createdSec: number,
  completionId: string,
  isWorkersAi: boolean,
): {
  outFrame: string;
  isDone: boolean;
  usage: ParsedUsage | null;
  parsedChunk: Record<string, unknown> | null;
  shouldAbortCapture: boolean;
} {
  let hasErrorEvent = false;
  let joined: string;

  if (frame.startsWith("data: ") && frame.indexOf("\n") === -1) {
    joined = frame.slice(6).trim();
  } else {
    const dataLines: string[] = [];
    for (const line of frame.split("\n")) {
      const trimmed = line.trim();
      if (
        trimmed.length > 0 &&
        /^event:\s*error$/i.test(trimmed)
      ) {
        hasErrorEvent = true;
      }
      if (line.startsWith("data:")) {
        const content = line.slice(5);
        dataLines.push(content.startsWith(" ") ? content.slice(1) : content);
      }
    }

    if (dataLines.length === 0) {
      return {
        outFrame: `${frame}\n\n`,
        isDone: false,
        usage: null,
        parsedChunk: null,
        shouldAbortCapture: hasErrorEvent,
      };
    }

    joined = dataLines.join("\n").trim();
  }
  if (joined === "[DONE]") {
    return {
      outFrame: "data: [DONE]\n\n",
      isDone: true,
      usage: null,
      parsedChunk: null,
      shouldAbortCapture: hasErrorEvent,
    };
  }

  try {
    const rawParsed = JSON.parse(joined) as unknown;
    if (
      typeof rawParsed !== "object" ||
      rawParsed === null ||
      Array.isArray(rawParsed)
    ) {
      return {
        outFrame: `${frame}\n\n`,
        isDone: false,
        usage: null,
        parsedChunk: null,
        shouldAbortCapture: true,
      };
    }

    const parsed = rawParsed as Record<string, unknown>;
    if (hasErrorEvent || parsed.error !== undefined) {
      return {
        outFrame: `${frame}\n\n`,
        isDone: false,
        usage: null,
        parsedChunk: null,
        shouldAbortCapture: true,
      };
    }

    const usage = extractUsage(parsed);

    if (isWorkersAi || (typeof parsed.response === "string" && !Array.isArray(parsed.choices))) {
      // Unify live Workers AI hybrid frames (which include OpenAI `choices` alongside CF keys
      // like `response`/`p`, plus a trailing usage-only frame) into strict OpenAI chunks.
      if (Array.isArray(parsed.choices)) {
        const normalized: Record<string, unknown> = {
          id: completionId,
          object: "chat.completion.chunk",
          created: createdSec,
          model,
          choices: parsed.choices,
        };
        if (parsed.usage !== undefined) {
          normalized.usage = parsed.usage;
        }
        return {
          outFrame: `data: ${JSON.stringify(normalized)}\n\n`,
          isDone: false,
          usage,
          parsedChunk: normalized,
          shouldAbortCapture: false,
        };
      }

      if (typeof parsed.response === "string") {
        // Trailing Workers AI usage summary carries empty `response` without `choices`.
        const isTrailingUsageOnly =
          parsed.response.length === 0 && parsed.usage !== undefined;
        const normalized: Record<string, unknown> = {
          id: completionId,
          object: "chat.completion.chunk",
          created: createdSec,
          model,
          choices: isTrailingUsageOnly
            ? []
            : [
                {
                  index: 0,
                  delta: { content: parsed.response },
                  finish_reason: null,
                },
              ],
        };
        if (parsed.usage !== undefined) {
          normalized.usage = parsed.usage;
        }
        return {
          outFrame: `data: ${JSON.stringify(normalized)}\n\n`,
          isDone: false,
          usage,
          parsedChunk: normalized,
          shouldAbortCapture: false,
        };
      }
    }

    return {
      outFrame: `${frame}\n\n`,
      isDone: false,
      usage,
      parsedChunk: parsed,
      shouldAbortCapture: false,
    };
  } catch {
    return {
      outFrame: `${frame}\n\n`,
      isDone: false,
      usage: null,
      parsedChunk: null,
      shouldAbortCapture: true,
    };
  }
}

function notifyCacheableCompletion(
  callback: ((info: CacheableCompletionInfo) => void) | undefined,
  responsePayload: Record<string, unknown>,
  responseJson: string,
  usage: ParsedUsage,
  candidate: ProviderCandidate,
  byteLength?: number,
  prebuiltJsonBytes?: Uint8Array,
): void {
  if (!callback) {
    return;
  }
  const actualByteLength = byteLength ?? utf8ByteLength(responseJson);
  if (actualByteLength > MAX_CACHE_RESPONSE_BYTES) {
    return;
  }
  try {
    callback({
      responsePayload,
      responseJson,
      byteLength: actualByteLength,
      prebuiltJsonBytes,
      promptTokens: usage.promptTokens,
      completionTokens: usage.completionTokens,
      modelUsed: candidate.model,
      provider: candidate.provider,
    });
  } catch {
    // Cache capture errors must never disrupt client responses.
  }
}

function buildDiagnosticHeaders(
  requestId: string,
  candidate: ProviderCandidate,
  cacheStatus: CacheStatus,
  ttftMs: number,
  contentType: string,
  promptRef: string | null = null,
  experimentRef: string | null = null,
): Headers {
  const headers = new Headers({
    "Content-Type": contentType,
    "X-GW-Request-Id": requestId,
    "X-GW-Provider": candidate.provider,
    "X-GW-Model-Used": candidate.model,
    "X-GW-Cache-Status": cacheStatus,
    "X-GW-TTFT-Ms": String(Math.max(0, Math.round(ttftMs))),
  });
  if (promptRef) {
    headers.set("X-GW-Prompt-Version", promptRef);
  }
  if (experimentRef) {
    headers.set("X-GW-Experiment", experimentRef);
  }
  return headers;
}

function normalizeWorkersAiJson(
  raw: unknown,
  model: string,
  createdSec: number,
  requestId: string,
): Record<string, unknown> {
  if (
    typeof raw === "object" &&
    raw !== null &&
    Array.isArray((raw as { choices?: unknown }).choices)
  ) {
    const rawObj = raw as Record<string, unknown>;
    return {
      id: typeof rawObj.id === "string" ? rawObj.id : `chatcmpl-${requestId}`,
      object: "chat.completion",
      created: typeof rawObj.created === "number" ? rawObj.created : createdSec,
      model,
      choices: rawObj.choices,
      usage: rawObj.usage ?? {
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
      },
    };
  }

  const obj =
    typeof raw === "object" && raw !== null
      ? (raw as Record<string, unknown>)
      : {};
  const content = typeof obj.response === "string" ? obj.response : "";
  const usage = obj.usage ?? {
    prompt_tokens: 0,
    completion_tokens: 0,
    total_tokens: 0,
  };

  return {
    id: `chatcmpl-${requestId}`,
    object: "chat.completion",
    created: createdSec,
    model,
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage,
  };
}

function classifyFailureError(
  err: unknown,
  controllerAborted: boolean,
): { errorCode: string; isTimeout: boolean } {
  if (
    controllerAborted ||
    (err instanceof Error &&
      (err.message === "ttft_timeout" ||
        err.message === "idle_chunk_timeout" ||
        err.name === "AbortError"))
  ) {
    return { errorCode: "upstream_timeout", isTimeout: true };
  }
  return { errorCode: "network_error", isTimeout: false };
}

const NO_HEDGE_PROVIDERS: ReadonlySet<ProviderId> = new Set<ProviderId>([
  "modal-vllm",
  "paid-overflow",
]);

let hedgedWinsTotal = 0;

export function getHedgedWinsTotal(): number {
  return hedgedWinsTotal;
}

export function resetHedgedWinsForTest(): void {
  hedgedWinsTotal = 0;
}

type AttemptOutcome =
  | { kind: "response"; response: Response }
  | { kind: "retryable_failure"; failure: FailedAttempt; isTimeout: boolean }
  | { kind: "hedge_cancelled" };

function canHedgePrimaryPair(
  candidates: ProviderCandidate[],
  opts: FailoverOptions,
  ttftTimeoutMs: number,
  createdAtSec: number,
): boolean {
  const hedgeDelayMs = opts.hedgeDelayMs;
  if (
    typeof hedgeDelayMs !== "number" ||
    !Number.isFinite(hedgeDelayMs) ||
    hedgeDelayMs < 100 ||
    hedgeDelayMs >= ttftTimeoutMs - 150
  ) {
    return false;
  }
  if (candidates.length < 2 || opts.validateResponse) {
    return false;
  }
  const c0 = candidates[0];
  const c1 = candidates[1];
  if (NO_HEDGE_PROVIDERS.has(c0.provider) || NO_HEDGE_PROVIDERS.has(c1.provider)) {
    return false;
  }
  if (opts.healthMap) {
    for (const c of [c0, c1]) {
      const h = opts.healthMap.get(c.provider);
      if (
        h &&
        (h.circuit_state === "HALF_OPEN" ||
          (h.circuit_state === "OPEN" && createdAtSec >= h.cooldown_until))
      ) {
        return false;
      }
    }
  }
  return true;
}

async function executeSingleAttempt(params: {
  candidate: ProviderCandidate;
  candidateIndex: number;
  body: ChatCompletionRequest;
  env: Env;
  opts: FailoverOptions;
  requestId: string;
  routeMode: RouteMode | string;
  cacheStatus: CacheStatus;
  promptRef: string | null;
  experimentRef: string | null;
  sessionId: string | null;
  privacyStrict: boolean;
  collectPreviews: boolean;
  inputPreview: string | null | undefined;
  ttftTimeoutMs: number;
  idleChunkTimeoutMs: number;
  isStream: boolean;
  estPromptTokens: number;
  requestStartMs: number;
  createdAtSec: number;
  failedAttempts: FailedAttempt[];
  isHedgeCancelled?: () => boolean;
  externalController?: AbortController;
}): Promise<AttemptOutcome> {
  const {
    candidate,
    candidateIndex,
    body,
    env,
    opts,
    requestId,
    routeMode,
    cacheStatus,
    promptRef,
    experimentRef,
    sessionId,
    privacyStrict,
    collectPreviews,
    inputPreview,
    ttftTimeoutMs,
    idleChunkTimeoutMs,
    isStream,
    estPromptTokens,
    requestStartMs,
    createdAtSec,
    failedAttempts,
    isHedgeCancelled,
  } = params;

  const attemptStartMs = Date.now();
  const controller = params.externalController ?? new AbortController();
  let ttftTimer: ReturnType<typeof setTimeout> | undefined;
  let ttftTimerCleared = false;

  const clearTtftTimer = () => {
    if (!ttftTimerCleared) {
      ttftTimerCleared = true;
      if (ttftTimer !== undefined) {
        clearTimeout(ttftTimer);
        ttftTimer = undefined;
      }
    }
  };

  const attemptTtftTimeoutMs =
    ttftTimeoutMs >= 1000 &&
    (candidate.provider === "proxyllm" || candidate.provider === "modal-vllm")
      ? Math.max(ttftTimeoutMs, SLOW_PROVIDER_MIN_TTFT_MS)
      : ttftTimeoutMs;

  const candidateHealth = opts.healthMap?.get(candidate.provider);
  const isHalfOpenCandidate =
    opts.db !== undefined &&
    candidateHealth !== undefined &&
    (candidateHealth.circuit_state === "HALF_OPEN" ||
      (candidateHealth.circuit_state === "OPEN" &&
        createdAtSec >= candidateHealth.cooldown_until));
  const heldHalfOpenProbe = isHalfOpenCandidate
    ? tryAcquireHalfOpenProbe(
        opts.db,
        candidate.provider,
        attemptTtftTimeoutMs + 1000,
        attemptStartMs,
      )
    : false;
  let handedOffHalfOpenToStream = false;

  ttftTimer = setTimeout(() => {
    controller.abort(new Error("ttft_timeout"));
  }, attemptTtftTimeoutMs);

  const checkCancelled = () => Boolean(isHedgeCancelled?.());

  try {
    // Workers AI binding path
    if (isWorkersAiProvider(candidate.provider)) {
      const abortPromise = new Promise<never>((_, reject) => {
        if (controller.signal.aborted) {
          reject(new Error("ttft_timeout"));
          return;
        }
        controller.signal.addEventListener(
          "abort",
          () => reject(new Error("ttft_timeout")),
          { once: true },
        );
      });
      const aiResult = await Promise.race([
        invokeWorkersAi(candidate, body, env),
        abortPromise,
      ]);

      if (checkCancelled()) {
        clearTtftTimer();
        if (aiResult instanceof ReadableStream) {
          await (aiResult as ReadableStream<Uint8Array>).cancel().catch(() => {});
        }
        return { kind: "hedge_cancelled" };
      }

      if (!isStream && !(aiResult instanceof ReadableStream)) {
        clearTtftTimer();
        if (
          !isPlainObject(aiResult) ||
          aiResult.error !== undefined ||
          (!Array.isArray(aiResult.choices) &&
            typeof aiResult.response !== "string")
        ) {
          return {
            kind: "retryable_failure",
            failure: {
              provider: candidate.provider,
              errorCode:
                isPlainObject(aiResult) && aiResult.error !== undefined
                  ? "upstream_error"
                  : "invalid_upstream_response",
              retryAfterSec: null,
            },
            isTimeout: false,
          };
        }
        const ttftMs = Date.now() - attemptStartMs;
        const totalMs = Date.now() - requestStartMs;
        const normalized = normalizeWorkersAiJson(
          aiResult,
          candidate.model,
          createdAtSec,
          requestId,
        );
        if (opts.validateResponse && !opts.validateResponse(normalized, candidateIndex)) {
          return {
            kind: "retryable_failure",
            failure: {
              provider: candidate.provider,
              errorCode: "canary_schema_invalid",
              retryAfterSec: null,
            },
            isTimeout: false,
          };
        }
        const usage = extractUsage(normalized) ?? {
          promptTokens: 0,
          completionTokens: 0,
        };
        const responseJson = JSON.stringify(normalized);
        const diagnosticHeaders = buildDiagnosticHeaders(
          requestId,
          candidate,
          cacheStatus,
          ttftMs,
          "application/json; charset=utf-8",
          promptRef,
          experimentRef,
        );

        opts.onComplete({
          requestId,
          routeMode,
          provider: candidate.provider,
          modelUsed: candidate.model,
          promptRef,
          experimentRef,
          sessionId,
          cacheStatus,
          statusCode: 200,
          errorCode: null,
          ttftMs,
          totalMs,
          promptTokens: usage.promptTokens,
          completionTokens: usage.completionTokens,
          estimatedCostUsd: estimateRequestCostUsd(
            candidate.provider,
            candidate.model,
            usage.promptTokens,
            usage.completionTokens,
          ),
          ok: true,
          createdAtSec,
          failedAttempts: [...failedAttempts],
          privacyStrict,
          inputPreview,
          buildInputPreview: opts.buildInputPreview,
          semanticTopScore: opts.semanticTopScore ?? null,
          outputPreview: privacyStrict
            ? STRICT_PRIVACY_PLACEHOLDER
            : collectPreviews
              ? extractResponsePreview(normalized)
              : null,
        });
        notifyCacheableCompletion(
          opts.onCacheableCompletion,
          normalized,
          responseJson,
          usage,
          candidate,
          utf8ByteLength(responseJson),
        );

        return {
          kind: "response",
          response: new Response(responseJson, {
            status: 200,
            headers: diagnosticHeaders,
          }),
        };
      }

      if (aiResult instanceof ReadableStream) {
        const reader = (
          aiResult as ReadableStream<Uint8Array>
        ).getReader();
        let firstChunk: Uint8Array | null;
        try {
          firstChunk = await readFirstNonEmptyWithSignal(
            reader,
            controller.signal,
          );
        } catch (err) {
          await reader.cancel().catch(() => {});
          try {
            reader.releaseLock();
          } catch {
            // ignore if already released
          }
          throw err;
        } finally {
          clearTtftTimer();
        }

        if (checkCancelled()) {
          await reader.cancel().catch(() => {});
          try {
            reader.releaseLock();
          } catch {
            // ignore
          }
          return { kind: "hedge_cancelled" };
        }

        if (!firstChunk) {
          reader.releaseLock();
          return {
            kind: "retryable_failure",
            failure: {
              provider: candidate.provider,
              errorCode: "empty_stream",
              retryAfterSec: null,
            },
            isTimeout: false,
          };
        }

        const ttftMs = Date.now() - attemptStartMs;
        let diagnosticHeaders: Headers;
        try {
          diagnosticHeaders = buildDiagnosticHeaders(
            requestId,
            candidate,
            cacheStatus,
            ttftMs,
            "text/event-stream; charset=utf-8",
            promptRef,
            experimentRef,
          );
        } catch (err) {
          await reader.cancel().catch(() => {});
          try {
            reader.releaseLock();
          } catch {
            // ignore if already released
          }
          throw err;
        }

        const responseStream = createSseResponseStream({
          reader,
          firstChunk,
          candidate,
          idleChunkTimeoutMs,
          estPromptTokens,
          requestId,
          routeMode,
          cacheStatus,
          promptRef,
          experimentRef,
          sessionId,
          privacyStrict,
          collectPreviews,
          inputPreview,
          buildInputPreview: opts.buildInputPreview,
          semanticTopScore: opts.semanticTopScore ?? null,
          ttftMs,
          requestStartMs,
          createdAtSec,
          failedAttempts: [...failedAttempts],
          onComplete: opts.onComplete,
          onCacheableCompletion: opts.onCacheableCompletion,
        });

        return {
          kind: "response",
          response: new Response(responseStream, {
            status: 200,
            headers: diagnosticHeaders,
          }),
        };
      }

      clearTtftTimer();
      return {
        kind: "retryable_failure",
        failure: {
          provider: candidate.provider,
          errorCode: "invalid_upstream_response",
          retryAfterSec: null,
        },
        isTimeout: false,
      };
    }

    // HTTP OpenAI-compatible provider path
    const { url, init } = buildUpstreamRequest(candidate, body, env);
    const upstreamRes = await performFetch(url, init, controller.signal);

    if (checkCancelled()) {
      clearTtftTimer();
      await upstreamRes.body?.cancel().catch(() => {});
      return { kind: "hedge_cancelled" };
    }

    if (!upstreamRes.ok) {
      clearTtftTimer();
      const retryAfterSec = parseRetryAfterHeader(
        upstreamRes.headers.get("retry-after"),
      );
      await upstreamRes.body?.cancel().catch(() => {});

      if (!isRetryableUpstreamStatus(upstreamRes.status)) {
        const isClientPayloadError =
          upstreamRes.status === 400 || upstreamRes.status === 422;
        const clientStatus = isClientPayloadError ? 400 : 502;
        const clientCode =
          clientStatus === 400 ? "invalid_request" : "upstream_error";
        const recordedFailures = [...failedAttempts];
        if (!isClientPayloadError) {
          recordedFailures.push({
            provider: candidate.provider,
            errorCode: `http_${upstreamRes.status}`,
            retryAfterSec,
          });
        }
        throw new GatewayFailoverError(
          clientStatus,
          clientCode,
          `Upstream provider rejected request with status ${upstreamRes.status}.`,
          recordedFailures,
          candidate.provider,
          candidate.model,
        );
      }

      return {
        kind: "retryable_failure",
        failure: {
          provider: candidate.provider,
          errorCode:
            upstreamRes.status === 429
              ? "rate_limited"
              : `http_${upstreamRes.status}`,
          retryAfterSec,
        },
        isTimeout: upstreamRes.status === 408,
      };
    }

    if (!upstreamRes.body) {
      clearTtftTimer();
      return {
        kind: "retryable_failure",
        failure: {
          provider: candidate.provider,
          errorCode: "empty_body",
          retryAfterSec: null,
        },
        isTimeout: false,
      };
    }

    const reader = upstreamRes.body.getReader();
    let firstChunk: Uint8Array | null;
    try {
      firstChunk = await readFirstNonEmptyWithSignal(reader, controller.signal);
    } catch (err) {
      await reader.cancel().catch(() => {});
      try {
        reader.releaseLock();
      } catch {
        // ignore if already released
      }
      throw err;
    } finally {
      clearTtftTimer();
    }

    if (checkCancelled()) {
      await reader.cancel().catch(() => {});
      try {
        reader.releaseLock();
      } catch {
        // ignore
      }
      return { kind: "hedge_cancelled" };
    }

    if (!firstChunk) {
      reader.releaseLock();
      return {
        kind: "retryable_failure",
        failure: {
          provider: candidate.provider,
          errorCode: "empty_body",
          retryAfterSec: null,
        },
        isTimeout: false,
      };
    }

    const ttftMs = Date.now() - attemptStartMs;

    if (!isStream) {
      let fullBytes: Uint8Array;
      try {
        fullBytes = await readAllRestWithIdleTimeout(
          reader,
          firstChunk,
          idleChunkTimeoutMs,
        );
      } finally {
        reader.releaseLock();
      }

      if (checkCancelled()) {
        return { kind: "hedge_cancelled" };
      }

      let parsed: Record<string, unknown>;
      let text: string;
      try {
        text = UTF8_DECODER_FATAL.decode(fullBytes);
        const rawParsed = JSON.parse(text) as unknown;
        if (
          !isPlainObject(rawParsed) ||
          rawParsed.error !== undefined ||
          !Array.isArray(rawParsed.choices)
        ) {
          return {
            kind: "retryable_failure",
            failure: {
              provider: candidate.provider,
              errorCode:
                isPlainObject(rawParsed) && rawParsed.error !== undefined
                  ? "upstream_error"
                  : "invalid_upstream_json",
              retryAfterSec: null,
            },
            isTimeout: false,
          };
        }
        parsed = rawParsed;
      } catch {
        return {
          kind: "retryable_failure",
          failure: {
            provider: candidate.provider,
            errorCode: "invalid_upstream_json",
            retryAfterSec: null,
          },
          isTimeout: false,
        };
      }

      if (opts.validateResponse && !opts.validateResponse(parsed, candidateIndex)) {
        return {
          kind: "retryable_failure",
          failure: {
            provider: candidate.provider,
            errorCode: "canary_schema_invalid",
            retryAfterSec: null,
          },
          isTimeout: false,
        };
      }

      const totalMs = Date.now() - requestStartMs;
      const usage = extractUsage(parsed) ?? {
        promptTokens: 0,
        completionTokens: 0,
      };
      const diagnosticHeaders = buildDiagnosticHeaders(
        requestId,
        candidate,
        cacheStatus,
        ttftMs,
        "application/json; charset=utf-8",
        promptRef,
        experimentRef,
      );

      opts.onComplete({
        requestId,
        routeMode,
        provider: candidate.provider,
        modelUsed: candidate.model,
        promptRef,
        experimentRef,
        sessionId,
        cacheStatus,
        statusCode: 200,
        errorCode: null,
        ttftMs,
        totalMs,
        promptTokens: usage.promptTokens,
        completionTokens: usage.completionTokens,
        estimatedCostUsd: estimateRequestCostUsd(
          candidate.provider,
          candidate.model,
          usage.promptTokens,
          usage.completionTokens,
        ),
        ok: true,
        createdAtSec,
        failedAttempts: [...failedAttempts],
        privacyStrict,
        inputPreview,
        buildInputPreview: opts.buildInputPreview,
        semanticTopScore: opts.semanticTopScore ?? null,
        outputPreview: privacyStrict
          ? STRICT_PRIVACY_PLACEHOLDER
          : collectPreviews
            ? extractResponsePreview(parsed)
            : null,
      });
      notifyCacheableCompletion(
        opts.onCacheableCompletion,
        parsed,
        text,
        usage,
        candidate,
        fullBytes.byteLength,
        fullBytes,
      );

      return {
        kind: "response",
        response: new Response(fullBytes, {
          status: 200,
          headers: diagnosticHeaders,
        }),
      };
    }

    // Streaming SSE pass-through after first byte arrived
    let diagnosticHeaders: Headers;
    try {
      diagnosticHeaders = buildDiagnosticHeaders(
        requestId,
        candidate,
        cacheStatus,
        ttftMs,
        "text/event-stream; charset=utf-8",
        promptRef,
        experimentRef,
      );
    } catch (err) {
      await reader.cancel().catch(() => {});
      try {
        reader.releaseLock();
      } catch {
        // ignore if already released
      }
      throw err;
    }

    const responseStream = createSseResponseStream({
      reader,
      firstChunk,
      candidate,
      idleChunkTimeoutMs,
      estPromptTokens,
      requestId,
      routeMode,
      cacheStatus,
      promptRef,
      experimentRef,
      sessionId,
      privacyStrict,
      collectPreviews,
      inputPreview,
      buildInputPreview: opts.buildInputPreview,
      semanticTopScore: opts.semanticTopScore ?? null,
      ttftMs,
      requestStartMs,
      createdAtSec,
      failedAttempts: [...failedAttempts],
      onComplete: opts.onComplete,
      onCacheableCompletion: opts.onCacheableCompletion,
      onFinalize: heldHalfOpenProbe
        ? () => releaseHalfOpenProbe(opts.db, candidate.provider)
        : undefined,
    });
    if (heldHalfOpenProbe) {
      handedOffHalfOpenToStream = true;
    }

    return {
      kind: "response",
      response: new Response(responseStream, {
        status: 200,
        headers: diagnosticHeaders,
      }),
    };
  } catch (err) {
    clearTtftTimer();
    if (checkCancelled()) {
      return { kind: "hedge_cancelled" };
    }
    if (err instanceof GatewayFailoverError) {
      throw err;
    }
    if (err instanceof GatewayError) {
      return {
        kind: "retryable_failure",
        failure: {
          provider: candidate.provider,
          errorCode: err.code,
          retryAfterSec: err.retryAfterSec ?? null,
        },
        isTimeout: false,
      };
    }
    const { errorCode, isTimeout } = classifyFailureError(
      err,
      controller.signal.aborted,
    );
    return {
      kind: "retryable_failure",
      failure: {
        provider: candidate.provider,
        errorCode,
        retryAfterSec: null,
      },
      isTimeout,
    };
  } finally {
    clearTtftTimer();
    if (heldHalfOpenProbe && !handedOffHalfOpenToStream) {
      releaseHalfOpenProbe(opts.db, candidate.provider);
    }
  }
}

/**
 * Executes upstream chat completion across up to 4 ordered candidates (with
 * optional speculative hedged dual-dispatch after `hedgeDelayMs`) using shared
 * first-byte AbortController timers and per-chunk idle timers for SSE streaming.
 */
export async function executeWithFailover(
  candidates: ProviderCandidate[],
  body: ChatCompletionRequest,
  env: Env,
  opts: FailoverOptions,
): Promise<Response> {
  const requestId = opts.requestId ?? crypto.randomUUID();
  const routeMode = opts.routeMode ?? "auto:fastest";
  const cacheStatus = opts.cacheStatus ?? "MISS";
  const promptRef = opts.promptRef ?? null;
  const experimentRef = opts.experimentRef ?? null;
  const sessionId = opts.sessionId ?? null;
  const privacyStrict = Boolean(opts.privacyStrict);
  const inputPreview = privacyStrict
    ? STRICT_PRIVACY_PLACEHOLDER
    : opts.inputPreview;
  const collectPreviews = isLlmopsConfigured(env) && !privacyStrict;
  const ttftTimeoutMs = normalizeTimeoutMs(opts.ttftTimeoutMs, 8000);
  const idleChunkTimeoutMs = normalizeTimeoutMs(opts.idleChunkTimeoutMs, 10000);
  const isStream = Boolean(body.stream);
  const estPromptTokens =
    typeof opts.estPromptTokens === "number" &&
    Number.isFinite(opts.estPromptTokens) &&
    opts.estPromptTokens > 0
      ? Math.ceil(opts.estPromptTokens)
      : computeEstimatedPromptTokens(body.messages);
  const requestStartMs = Date.now();
  const createdAtSec = Math.floor(requestStartMs / 1000);

  if (candidates.length === 0) {
    throw new GatewayFailoverError(
      502,
      "all_providers_failed",
      "No eligible upstream providers available.",
      [],
      "none",
      "none",
    );
  }

  const attemptsLimit = Math.min(candidates.length, MAX_ATTEMPTS);
  const failedAttempts: FailedAttempt[] = [];
  let lastTimedOut = false;
  let lastProvider: ProviderId = candidates[0].provider;
  let lastModel: string = candidates[0].model;
  let startIndex = 0;

  if (canHedgePrimaryPair(candidates, opts, ttftTimeoutMs, createdAtSec)) {
    const c0 = candidates[0];
    const c1 = candidates[1];
    const hedgeDelayMs = opts.hedgeDelayMs!;
    const ctrl0 = new AbortController();
    const ctrl1 = new AbortController();
    let cancel0 = false;
    let cancel1 = false;
    let secondaryLaunched = false;
    let launchedByHedgeTimer = false;
    let settledWinner = false;
    let hedgeTimer: ReturnType<typeof setTimeout> | undefined;

    const clearHedgeTimer = () => {
      if (hedgeTimer !== undefined) {
        clearTimeout(hedgeTimer);
        hedgeTimer = undefined;
      }
    };

    const sharedParams = {
      body,
      env,
      requestId,
      routeMode,
      cacheStatus,
      promptRef,
      experimentRef,
      sessionId,
      privacyStrict,
      collectPreviews,
      inputPreview,
      ttftTimeoutMs,
      idleChunkTimeoutMs,
      isStream,
      estPromptTokens,
      requestStartMs,
      createdAtSec,
      failedAttempts,
    };

    const p0 = executeSingleAttempt({
      ...sharedParams,
      candidate: c0,
      candidateIndex: 0,
      opts,
      externalController: ctrl0,
      isHedgeCancelled: () => cancel0,
    });

    const secondaryOpts: FailoverOptions = {
      ...opts,
      onComplete: (meta) => {
        opts.onComplete(
          launchedByHedgeTimer ? { ...meta, hedgedWinner: "secondary" } : meta,
        );
      },
    };

    let launchSecondary!: (fromTimer: boolean) => void;
    const p1Promise = new Promise<AttemptOutcome | null>((resolve, reject) => {
      launchSecondary = (fromTimer: boolean) => {
        if (settledWinner || secondaryLaunched) {
          resolve(null);
          return;
        }
        secondaryLaunched = true;
        if (fromTimer) {
          launchedByHedgeTimer = true;
        }
        executeSingleAttempt({
          ...sharedParams,
          candidate: c1,
          candidateIndex: 1,
          opts: secondaryOpts,
          externalController: ctrl1,
          isHedgeCancelled: () => cancel1,
        }).then(resolve, reject);
      };

      hedgeTimer = setTimeout(() => {
        launchSecondary(true);
      }, hedgeDelayMs);
    });

    const raceOutcome = await new Promise<
      | { kind: "win"; role: "primary" | "secondary"; response: Response }
      | { kind: "both_failed" }
      | { kind: "fatal"; error: unknown }
    >((resolve) => {
      let c0Finished = false;
      let c1Finished = false;

      const maybeDone = () => {
        if (settledWinner) {
          return;
        }
        if (c0Finished && (!secondaryLaunched || c1Finished)) {
          settledWinner = true;
          clearHedgeTimer();
          resolve({ kind: "both_failed" });
        }
      };

      p0.then(
        (res0) => {
          c0Finished = true;
          if (settledWinner) {
            if (res0.kind === "response") {
              void res0.response.body?.cancel().catch(() => {});
            }
            return;
          }
          if (res0.kind === "response") {
            settledWinner = true;
            clearHedgeTimer();
            cancel1 = true;
            ctrl1.abort();
            if (!secondaryLaunched) {
              p1Promise.catch(() => {});
              launchSecondary(false);
            }
            resolve({ kind: "win", role: "primary", response: res0.response });
            return;
          }
          if (res0.kind === "retryable_failure") {
            failedAttempts.push(res0.failure);
            lastProvider = c0.provider;
            lastModel = c0.model;
            lastTimedOut = res0.isTimeout;
            if (!secondaryLaunched) {
              clearHedgeTimer();
              launchSecondary(false);
            }
          }
          maybeDone();
        },
        (err) => {
          c0Finished = true;
          if (settledWinner) {
            return;
          }
          settledWinner = true;
          clearHedgeTimer();
          cancel1 = true;
          ctrl1.abort();
          if (!secondaryLaunched) {
            launchSecondary(false);
          }
          resolve({ kind: "fatal", error: err });
        },
      );

      p1Promise.then(
        (res1) => {
          c1Finished = true;
          if (settledWinner || !res1) {
            if (res1 && res1.kind === "response") {
              void res1.response.body?.cancel().catch(() => {});
            }
            return;
          }
          if (res1.kind === "response") {
            settledWinner = true;
            clearHedgeTimer();
            cancel0 = true;
            ctrl0.abort();
            resolve({ kind: "win", role: "secondary", response: res1.response });
            return;
          }
          if (res1.kind === "retryable_failure") {
            failedAttempts.push(res1.failure);
            lastProvider = c1.provider;
            lastModel = c1.model;
            lastTimedOut = res1.isTimeout;
          }
          maybeDone();
        },
        (err) => {
          c1Finished = true;
          if (settledWinner) {
            return;
          }
          settledWinner = true;
          clearHedgeTimer();
          cancel0 = true;
          ctrl0.abort();
          resolve({ kind: "fatal", error: err });
        },
      );
    });

    if (raceOutcome.kind === "fatal") {
      throw raceOutcome.error;
    }
    if (raceOutcome.kind === "win") {
      if (launchedByHedgeTimer) {
        raceOutcome.response.headers.set("X-GW-Hedged", "true");
        raceOutcome.response.headers.set("X-GW-Hedge-Winner", raceOutcome.role);
        if (raceOutcome.role === "secondary") {
          hedgedWinsTotal += 1;
        }
      }
      return raceOutcome.response;
    }
    // Both c0 and c1 failed retryably; continue sequential failover from index 2.
    startIndex = 2;
  }

  for (let i = startIndex; i < attemptsLimit; i++) {
    const candidate = candidates[i];
    lastProvider = candidate.provider;
    lastModel = candidate.model;

    const outcome = await executeSingleAttempt({
      candidate,
      candidateIndex: i,
      body,
      env,
      opts,
      requestId,
      routeMode,
      cacheStatus,
      promptRef,
      experimentRef,
      sessionId,
      privacyStrict,
      collectPreviews,
      inputPreview,
      ttftTimeoutMs,
      idleChunkTimeoutMs,
      isStream,
      estPromptTokens,
      requestStartMs,
      createdAtSec,
      failedAttempts,
    });

    if (outcome.kind === "response") {
      return outcome.response;
    }
    if (outcome.kind === "retryable_failure") {
      failedAttempts.push(outcome.failure);
      lastTimedOut = outcome.isTimeout;
    }
  }

  if (attemptsLimit === 1 && lastTimedOut) {
    throw new GatewayFailoverError(
      504,
      "upstream_timeout",
      "Upstream provider timed out.",
      failedAttempts,
      lastProvider,
      lastModel,
    );
  }

  throw new GatewayFailoverError(
    502,
    "all_providers_failed",
    "All upstream provider candidates failed.",
    failedAttempts,
    lastProvider,
    lastModel,
  );
}

interface SseStreamContext {
  reader: ReadableStreamDefaultReader<Uint8Array>;
  firstChunk: Uint8Array;
  candidate: ProviderCandidate;
  idleChunkTimeoutMs: number;
  estPromptTokens: number;
  requestId: string;
  routeMode: RouteMode | string;
  cacheStatus: CacheStatus;
  promptRef: string | null;
  experimentRef: string | null;
  sessionId: string | null;
  privacyStrict: boolean;
  collectPreviews: boolean;
  inputPreview?: string | null;
  buildInputPreview?: () => string | null;
  semanticTopScore?: number | null;
  ttftMs: number;
  requestStartMs: number;
  createdAtSec: number;
  failedAttempts: FailedAttempt[];
  onComplete: (meta: TelemetryRecord) => void;
  onCacheableCompletion?: (info: CacheableCompletionInfo) => void;
  onFinalize?: () => void;
}

interface CapturedToolCall {
  id?: string;
  type?: string;
  nameParts: string[];
  argumentsParts: string[];
}

function appendBoundedChunkPreview(
  chunk: Record<string, unknown> | null,
  parts: string[],
  currentChars: number,
  maxChars: number,
): number {
  if (!chunk || currentChars >= maxChars || !Array.isArray(chunk.choices)) {
    return currentChars;
  }
  let total = currentChars;
  for (const choice of chunk.choices) {
    if (!isPlainObject(choice) || !isPlainObject(choice.delta)) {
      continue;
    }
    const delta = choice.delta;
    if (typeof delta.content === "string" && delta.content.length > 0) {
      const remaining = maxChars - total;
      if (remaining <= 0) break;
      const slice =
        delta.content.length > remaining
          ? delta.content.slice(0, remaining)
          : delta.content;
      parts.push(slice);
      total += slice.length;
    }
    if (Array.isArray(delta.tool_calls) && total < maxChars) {
      for (const rawTc of delta.tool_calls) {
        if (!isPlainObject(rawTc) || !isPlainObject(rawTc.function)) {
          continue;
        }
        const args = rawTc.function.arguments;
        if (typeof args === "string" && args.length > 0) {
          const remaining = maxChars - total;
          if (remaining <= 0) break;
          const slice = args.length > remaining ? args.slice(0, remaining) : args;
          parts.push(slice);
          total += slice.length;
        }
      }
    }
  }
  return total;
}

function containsNeedle(
  haystack: Uint8Array,
  needle: Uint8Array,
  haystackLen = haystack.byteLength,
): boolean {
  const nLen = needle.byteLength;
  if (haystackLen < nLen) {
    return false;
  }
  const firstByte = needle[0];
  let idx = haystack.indexOf(firstByte);
  const limit = haystackLen - nLen;
  while (idx !== -1 && idx <= limit) {
    let matched = true;
    for (let j = 1; j < nLen; j += 1) {
      if (haystack[idx + j] !== needle[j]) {
        matched = false;
        break;
      }
    }
    if (matched) {
      return true;
    }
    idx = haystack.indexOf(firstByte, idx + 1);
  }
  return false;
}

function containsNeedleWithTail(
  tailBuf: Uint8Array,
  tailLen: number,
  chunk: Uint8Array,
  needle: Uint8Array,
  scratchBuf: Uint8Array,
): boolean {
  if (containsNeedle(chunk, needle)) {
    return true;
  }
  const nLen = needle.byteLength;
  if (tailLen === 0 || nLen <= 1) {
    return false;
  }
  const tailSliceLen = Math.min(tailLen, nLen - 1, 48);
  const chunkSliceLen = Math.min(chunk.byteLength, nLen - 1, 32);
  if (tailSliceLen + chunkSliceLen < nLen) {
    return false;
  }
  const tailStart = tailLen - tailSliceLen;
  for (let i = 0; i < tailSliceLen; i += 1) {
    scratchBuf[i] = tailBuf[tailStart + i];
  }
  for (let i = 0; i < chunkSliceLen; i += 1) {
    scratchBuf[tailSliceLen + i] = chunk[i];
  }
  return containsNeedle(scratchBuf, needle, tailSliceLen + chunkSliceLen);
}

function updateUnframedBytes(
  tailBuf: Uint8Array,
  tailLen: number,
  prevUnframed: number,
  chunk: Uint8Array,
): number {
  const len = chunk.byteLength;
  for (let i = len - 1; i >= 1; i -= 1) {
    const cur = chunk[i];
    if (cur === 0x0a) {
      if (chunk[i - 1] === 0x0a) {
        return len - 1 - i;
      }
      if (
        i >= 3 &&
        chunk[i - 1] === 0x0d &&
        chunk[i - 2] === 0x0a &&
        chunk[i - 3] === 0x0d
      ) {
        return len - 1 - i;
      }
    } else if (cur === 0x0d && chunk[i - 1] === 0x0d) {
      return len - 1 - i;
    }
  }

  if (tailLen > 0 && len > 0) {
    const getByte = (idx: number): number =>
      idx >= 0
        ? chunk[idx]
        : tailLen + idx >= 0
          ? tailBuf[tailLen + idx]
          : -1;
    const maxBoundary = Math.min(2, len - 1);
    for (let i = maxBoundary; i >= 0; i -= 1) {
      const cur = getByte(i);
      if (cur === 0x0a) {
        if (getByte(i - 1) === 0x0a) {
          return len - 1 - i;
        }
        if (
          getByte(i - 1) === 0x0d &&
          getByte(i - 2) === 0x0a &&
          getByte(i - 3) === 0x0d
        ) {
          return len - 1 - i;
        }
      } else if (cur === 0x0d && getByte(i - 1) === 0x0d) {
        return len - 1 - i;
      }
    }
  }

  return prevUnframed + len;
}

function appendTailBytes(
  tailBuf: Uint8Array,
  tailLen: number,
  chunk: Uint8Array,
): number {
  const maxTail = tailBuf.byteLength;
  const cLen = chunk.byteLength;
  if (cLen >= maxTail) {
    tailBuf.set(chunk.subarray(cLen - maxTail), 0);
    return maxTail;
  }
  const keepFromTail = Math.min(tailLen, maxTail - cLen);
  if (keepFromTail > 0) {
    tailBuf.copyWithin(0, tailLen - keepFromTail, tailLen);
  }
  tailBuf.set(chunk, keepFromTail);
  return keepFromTail + cLen;
}

function computeDoneEofBytes(
  tailBuf: Uint8Array,
  tailLen: number,
): Uint8Array {
  if (tailLen === 0) {
    return DONE_ONLY_BYTES;
  }
  const b1 = tailBuf[tailLen - 1];
  const b2 = tailLen >= 2 ? tailBuf[tailLen - 2] : -1;
  const b3 = tailLen >= 3 ? tailBuf[tailLen - 3] : -1;
  const b4 = tailLen >= 4 ? tailBuf[tailLen - 4] : -1;

  if (
    (b1 === 0x0a && b2 === 0x0a) ||
    (b1 === 0x0d && b2 === 0x0d) ||
    (b1 === 0x0a && b2 === 0x0d && b3 === 0x0a && b4 === 0x0d)
  ) {
    return DONE_ONLY_BYTES;
  }
  if (b1 === 0x0a || b1 === 0x0d) {
    return NL_DONE_BYTES;
  }
  return NL2_DONE_BYTES;
}

function containsSseDoneFrame(
  bytes: Uint8Array,
  allowEofTermination: boolean,
  len = bytes.byteLength,
): boolean {
  let i = 0;
  while (i < len) {
    // Only match at index 0 or immediately after a raw LF/CR line terminator.
    const atLineStart =
      i === 0 || bytes[i - 1] === 0x0a || bytes[i - 1] === 0x0d;
    if (
      atLineStart &&
      i + 5 <= len &&
      bytes[i] === 0x64 && // 'd'
      bytes[i + 1] === 0x61 && // 'a'
      bytes[i + 2] === 0x74 && // 't'
      bytes[i + 3] === 0x61 && // 'a'
      bytes[i + 4] === 0x3a // ':'
    ) {
      let j = i + 5;
      while (j < len && (bytes[j] === 0x20 || bytes[j] === 0x09)) {
        j += 1;
      }
      if (
        j + 6 <= len &&
        bytes[j] === 0x5b && // '['
        bytes[j + 1] === 0x44 && // 'D'
        bytes[j + 2] === 0x4f && // 'O'
        bytes[j + 3] === 0x4e && // 'N'
        bytes[j + 4] === 0x45 && // 'E'
        bytes[j + 5] === 0x5d // ']'
      ) {
        let k = j + 6;
        while (k < len && (bytes[k] === 0x20 || bytes[k] === 0x09)) {
          k += 1;
        }
        if (k < len) {
          if (bytes[k] === 0x0a || bytes[k] === 0x0d) {
            return true;
          }
        } else if (allowEofTermination) {
          return true;
        }
      }
    }
    i += 1;
  }
  return false;
}

function containsSseDoneWithTail(
  tailBuf: Uint8Array,
  tailLen: number,
  chunk: Uint8Array,
  scratchBuf: Uint8Array,
): boolean {
  if (containsSseDoneFrame(chunk, false)) {
    return true;
  }
  if (tailLen === 0) {
    return false;
  }
  const tailSliceLen = Math.min(tailLen, 48);
  const chunkSliceLen = Math.min(chunk.byteLength, 32);
  const tailStart = tailLen - tailSliceLen;
  for (let i = 0; i < tailSliceLen; i += 1) {
    scratchBuf[i] = tailBuf[tailStart + i];
  }
  for (let i = 0; i < chunkSliceLen; i += 1) {
    scratchBuf[tailSliceLen + i] = chunk[i];
  }
  return containsSseDoneFrame(scratchBuf, false, tailSliceLen + chunkSliceLen);
}

function createSseResponseStream(
  ctx: SseStreamContext,
): ReadableStream<Uint8Array> {
  const completionId = `chatcmpl-${ctx.requestId}`;
  const previewLimit = MAX_PREVIEW_CHARS + 512;

  const isWorkersAi = isWorkersAiProvider(ctx.candidate.provider);
  let useNormalizePath = isWorkersAi;

  let decoder: TextDecoder | null = null;
  let textBuffer = "";
  let sawDone = false;
  let promptTokens = 0;
  let completionTokens = 0;
  let streamedOutputChars = 0;
  let streamedRawBytes = 0;
  let completed = false;
  let cancelled = false;
  const outputPreviewParts: string[] = [];
  let outputPreviewChars = 0;

  // Bounded streaming capture state (<= MAX_CACHE_RESPONSE_BYTES to protect 128 MB RAM).
  let captureAborted = !ctx.onCacheableCompletion;
  let capturedBytes = 0;
  let capturedId = completionId;
  let capturedRole = "assistant";
  let capturedFinishReason: string | null = null;
  const capturedContentParts: string[] = [];
  const capturedToolCalls = new Map<number, CapturedToolCall>();

  // Pass-through buffers
  const tailBuf = new Uint8Array(64);
  const boundaryScratch = new Uint8Array(96);
  let tailLen = 0;
  let unframedBytes = 0;
  let capturedRawChunks: Uint8Array[] = [];
  let capturedRawBytes = 0;
  let previewRawChunks: Uint8Array[] = [];
  let previewRawBytes = 0;
  let usageTailBuf: Uint8Array | null = null;
  let usageTailLen = 0;
  let usagePending = false;
  let usagePendingChunks = 0;
  let idleReader: IdleStreamReader | null = null;

  const abortCapture = () => {
    captureAborted = true;
    capturedContentParts.length = 0;
    capturedToolCalls.clear();
    capturedRawChunks = [];
    capturedRawBytes = 0;
  };

  const trackCapturedBytes = (text: string): boolean => {
    capturedBytes += utf8ByteLength(text);
    if (capturedBytes > MAX_CACHE_RESPONSE_BYTES) {
      abortCapture();
      return false;
    }
    return true;
  };

  const captureChunk = (chunk: Record<string, unknown> | null) => {
    if (captureAborted || !chunk) {
      return;
    }
    if (typeof chunk.id === "string" && chunk.id.length > 0) {
      capturedId = chunk.id;
    }
    if (!Array.isArray(chunk.choices) || chunk.choices.length === 0) {
      return;
    }
    const choice0 = chunk.choices[0];
    if (typeof choice0 !== "object" || choice0 === null) {
      return;
    }
    const choiceRec = choice0 as Record<string, unknown>;
    if (typeof choiceRec.finish_reason === "string") {
      capturedFinishReason = choiceRec.finish_reason;
    }
    const delta = choiceRec.delta;
    if (typeof delta !== "object" || delta === null) {
      return;
    }
    const deltaRec = delta as Record<string, unknown>;
    if (typeof deltaRec.role === "string" && deltaRec.role.length > 0) {
      capturedRole = deltaRec.role;
    }
    if (typeof deltaRec.content === "string" && deltaRec.content.length > 0) {
      if (!trackCapturedBytes(deltaRec.content)) {
        return;
      }
      capturedContentParts.push(deltaRec.content);
    }
    if (Array.isArray(deltaRec.tool_calls)) {
      for (const rawTc of deltaRec.tool_calls) {
        if (typeof rawTc !== "object" || rawTc === null) {
          continue;
        }
        const tc = rawTc as Record<string, unknown>;
        const idx =
          typeof tc.index === "number" && Number.isInteger(tc.index)
            ? tc.index
            : 0;
        let entry = capturedToolCalls.get(idx);
        if (!entry) {
          entry = { nameParts: [], argumentsParts: [] };
          capturedToolCalls.set(idx, entry);
        }
        if (typeof tc.id === "string" && tc.id.length > 0) {
          if (!trackCapturedBytes(tc.id)) return;
          entry.id = tc.id;
        }
        if (typeof tc.type === "string" && tc.type.length > 0) {
          if (!trackCapturedBytes(tc.type)) return;
          entry.type = tc.type;
        }
        if (typeof tc.function === "object" && tc.function !== null) {
          const fn = tc.function as Record<string, unknown>;
          if (typeof fn.name === "string" && fn.name.length > 0) {
            if (!trackCapturedBytes(fn.name)) return;
            entry.nameParts.push(fn.name);
          }
          if (typeof fn.arguments === "string" && fn.arguments.length > 0) {
            if (!trackCapturedBytes(fn.arguments)) return;
            entry.argumentsParts.push(fn.arguments);
          }
        }
      }
    }
  };

  const ingestDecodedSseText = (
    rawText: string,
    doCapture: boolean,
    doPreview: boolean,
  ) => {
    const { frames } = extractSseFrames(rawText, true);
    for (const frame of frames) {
      const needPreview = doPreview && outputPreviewChars < previewLimit;
      if (
        !doCapture &&
        !needPreview &&
        frame.indexOf('"prompt_tokens"') === -1 &&
        frame.indexOf('"usage"') === -1 &&
        frame.indexOf("[DONE]") === -1
      ) {
        if (frame.startsWith("data:")) {
          streamedOutputChars += Math.max(0, frame.length - 6);
        }
        continue;
      }

      const processed = processSseFrame(
        frame,
        ctx.candidate.model,
        ctx.createdAtSec,
        completionId,
        false,
      );
      if (processed.parsedChunk) {
        streamedOutputChars += countChunkOutputChars(processed.parsedChunk);
        if (doPreview && outputPreviewChars < previewLimit) {
          outputPreviewChars = appendBoundedChunkPreview(
            processed.parsedChunk,
            outputPreviewParts,
            outputPreviewChars,
            previewLimit,
          );
        }
      } else if (!processed.isDone && processed.outFrame.startsWith("data:")) {
        streamedOutputChars += Math.max(0, processed.outFrame.length - 8);
      }
      if (processed.usage) {
        promptTokens = processed.usage.promptTokens || promptTokens;
        completionTokens = processed.usage.completionTokens || completionTokens;
      }
      if (processed.isDone) {
        sawDone = true;
      } else if (doCapture) {
        if (processed.shouldAbortCapture) {
          abortCapture();
          doCapture = false;
        } else {
          captureChunk(processed.parsedChunk);
        }
      }
    }
  };

  const extractUsageFromFrameSlice = (bytes: Uint8Array): boolean => {
    const text = UTF8_DECODER.decode(bytes);
    let updated = false;
    for (const line of text.split(/\r?\n/)) {
      if (!line.startsWith("data:") || !line.includes('"usage"')) {
        continue;
      }
      const payload = line.slice(5).trim();
      if (!payload || payload === "[DONE]") {
        continue;
      }
      try {
        const parsed = JSON.parse(payload) as unknown;
        const usage = extractUsage(parsed);
        if (usage) {
          promptTokens = usage.promptTokens || promptTokens;
          completionTokens = usage.completionTokens || completionTokens;
          updated = true;
        }
      } catch {
        // Ignore partial boundary JSON; trailing chunk may complete it.
      }
    }
    return updated;
  };

  const processRawPassThroughChunk = (
    chunk: Uint8Array,
    streamController: ReadableStreamDefaultController<Uint8Array>,
  ) => {
    unframedBytes = updateUnframedBytes(tailBuf, tailLen, unframedBytes, chunk);
    if (unframedBytes > MAX_SSE_BUFFER_BYTES) {
      throw new Error("sse_buffer_exceeded");
    }

    if (!sawDone && containsSseDoneWithTail(tailBuf, tailLen, chunk, boundaryScratch)) {
      sawDone = true;
    }

    streamedRawBytes += chunk.byteLength;

    if (!captureAborted) {
      if (capturedRawBytes + chunk.byteLength <= MAX_RAW_SSE_CAPTURE_BYTES) {
        capturedRawChunks.push(chunk);
        capturedRawBytes += chunk.byteLength;
      } else {
        // Defer decoding to finalize() so overflowing >96 KiB never stalls the
        // live client stream, while seeding usageTailBuf so split usage frames match.
        if (ctx.collectPreviews && capturedRawChunks.length > 0 && previewRawBytes < MAX_RAW_PREVIEW_BYTES) {
          for (const prevChunk of capturedRawChunks) {
            if (previewRawBytes >= MAX_RAW_PREVIEW_BYTES) {
              break;
            }
            previewRawChunks.push(prevChunk);
            previewRawBytes += prevChunk.byteLength;
          }
        }
        if (capturedRawChunks.length > 0) {
          usageTailBuf = new Uint8Array(MAX_USAGE_TAIL_BYTES);
          usageTailLen = 0;
          const tailSeed = combineChunks(
            capturedRawChunks.slice(-2),
            capturedRawChunks.slice(-2).reduce((acc, c) => acc + c.byteLength, 0),
          );
          usageTailLen = appendTailBytes(usageTailBuf, usageTailLen, tailSeed);
        }
        abortCapture();
      }
    } else if (ctx.collectPreviews && previewRawBytes < MAX_RAW_PREVIEW_BYTES) {
      previewRawChunks.push(chunk);
      previewRawBytes += chunk.byteLength;
    }

    if (captureAborted) {
      if (!usageTailBuf) {
        usageTailBuf = new Uint8Array(MAX_USAGE_TAIL_BYTES);
        usageTailLen = 0;
      }
      if (
        usagePending ||
        containsNeedleWithTail(
          usageTailBuf,
          usageTailLen,
          chunk,
          NEEDLE_USAGE,
          boundaryScratch,
        )
      ) {
        if (!usagePending) {
          usagePending = true;
          usagePendingChunks = 0;
        }
        const prefixLen = Math.min(usageTailLen, USAGE_ROLLING_PREFIX_BYTES);
        const combined = new Uint8Array(prefixLen + chunk.byteLength);
        if (prefixLen > 0) {
          combined.set(
            usageTailBuf.subarray(usageTailLen - prefixLen, usageTailLen),
            0,
          );
        }
        combined.set(chunk, prefixLen);
        if (extractUsageFromFrameSlice(combined)) {
          usagePending = false;
          usagePendingChunks = 0;
        } else {
          usagePendingChunks += 1;
          if (usagePendingChunks >= 2) {
            usagePending = false;
            usagePendingChunks = 0;
          }
        }
      }
      usageTailLen = appendTailBytes(usageTailBuf, usageTailLen, chunk);
    }

    tailLen = appendTailBytes(tailBuf, tailLen, chunk);
    streamController.enqueue(chunk);
  };

  const finalize = (ok: boolean, errorCode: string | null) => {
    if (completed) {
      return;
    }
    completed = true;

    if (!useNormalizePath) {
      if (capturedRawChunks.length > 0) {
        const decoded = UTF8_DECODER.decode(
          combineChunks(capturedRawChunks, capturedRawBytes),
        );
        capturedRawChunks = [];
        capturedRawBytes = 0;
        ingestDecodedSseText(decoded, !captureAborted, ctx.collectPreviews);
      } else if (previewRawChunks.length > 0) {
        const decoded = UTF8_DECODER.decode(
          combineChunks(previewRawChunks, previewRawBytes),
        );
        previewRawChunks = [];
        previewRawBytes = 0;
        ingestDecodedSseText(decoded, false, ctx.collectPreviews);
      }
      usageTailBuf = null;
      usageTailLen = 0;
    }

    let finalPromptTokens = promptTokens;
    let finalCompletionTokens = completionTokens;
    if (ok && finalPromptTokens + finalCompletionTokens === 0) {
      finalPromptTokens = ctx.estPromptTokens;
      finalCompletionTokens =
        streamedOutputChars > 0
          ? Math.max(1, Math.ceil(streamedOutputChars / 4))
          : Math.max(1, Math.ceil(streamedRawBytes / 16));
    }
    const estimatedCostUsd = ok
      ? estimateRequestCostUsd(
          ctx.candidate.provider,
          ctx.candidate.model,
          finalPromptTokens,
          finalCompletionTokens,
        )
      : 0;

    const finalFailedAttempts = ok
      ? ctx.failedAttempts
      : [
          ...ctx.failedAttempts,
          {
            provider: ctx.candidate.provider,
            errorCode: errorCode ?? "upstream_stream_error",
            retryAfterSec: null,
          },
        ];

    ctx.onComplete({
      requestId: ctx.requestId,
      routeMode: ctx.routeMode,
      provider: ctx.candidate.provider,
      modelUsed: ctx.candidate.model,
      promptRef: ctx.promptRef,
      experimentRef: ctx.experimentRef,
      sessionId: ctx.sessionId,
      cacheStatus: ctx.cacheStatus,
      statusCode: ok ? 200 : errorCode === "upstream_timeout" ? 504 : 502,
      errorCode,
      ttftMs: ctx.ttftMs,
      totalMs: Date.now() - ctx.requestStartMs,
      promptTokens: finalPromptTokens,
      completionTokens: finalCompletionTokens,
      estimatedCostUsd,
      ok,
      createdAtSec: ctx.createdAtSec,
      failedAttempts: finalFailedAttempts,
      privacyStrict: ctx.privacyStrict,
      inputPreview: ctx.inputPreview,
      buildInputPreview: ctx.buildInputPreview,
      semanticTopScore: ctx.semanticTopScore ?? null,
      outputPreview: ctx.privacyStrict
        ? STRICT_PRIVACY_PLACEHOLDER
        : ctx.collectPreviews && outputPreviewParts.length > 0
          ? outputPreviewParts.join("")
          : null,
    });
    outputPreviewParts.length = 0;
    ctx.onFinalize?.();

    if (
      ok &&
      !cancelled &&
      sawDone &&
      !captureAborted &&
      ctx.onCacheableCompletion
    ) {
      const content =
        capturedContentParts.length > 0 ? capturedContentParts.join("") : null;
      const message: Record<string, unknown> = {
        role: capturedRole,
        content,
      };
      if (capturedToolCalls.size > 0) {
        message.tool_calls = Array.from(capturedToolCalls.entries())
          .sort((a, b) => a[0] - b[0])
          .map(([, tc]) => ({
            id: tc.id ?? `call_${crypto.randomUUID().slice(0, 8)}`,
            type: tc.type ?? "function",
            function: {
              name: tc.nameParts.join(""),
              arguments: tc.argumentsParts.join(""),
            },
          }));
      } else if (content === null) {
        message.content = "";
      }

      const responsePayload: Record<string, unknown> = {
        id: capturedId,
        object: "chat.completion",
        created: ctx.createdAtSec,
        model: ctx.candidate.model,
        choices: [
          {
            index: 0,
            message,
            finish_reason:
              capturedFinishReason ??
              (capturedToolCalls.size > 0 ? "tool_calls" : "stop"),
          },
        ],
        usage: {
          prompt_tokens: finalPromptTokens,
          completion_tokens: finalCompletionTokens,
          total_tokens: finalPromptTokens + finalCompletionTokens,
        },
      };
      const responseJson = JSON.stringify(responsePayload);
      notifyCacheableCompletion(
        ctx.onCacheableCompletion,
        responsePayload,
        responseJson,
        {
          promptTokens: finalPromptTokens,
          completionTokens: finalCompletionTokens,
        },
        ctx.candidate,
        utf8ByteLength(responseJson),
      );
    }
    abortCapture();
  };

  const emitFrames = (
    streamController: ReadableStreamDefaultController<Uint8Array>,
    flush: boolean,
  ) => {
    const { frames, rest } = extractSseFrames(textBuffer, flush);
    textBuffer = rest;
    for (const frame of frames) {
      const processed = processSseFrame(
        frame,
        ctx.candidate.model,
        ctx.createdAtSec,
        completionId,
        isWorkersAi,
      );
      if (processed.parsedChunk) {
        streamedOutputChars += countChunkOutputChars(processed.parsedChunk);
        if (ctx.collectPreviews && outputPreviewChars < previewLimit) {
          outputPreviewChars = appendBoundedChunkPreview(
            processed.parsedChunk,
            outputPreviewParts,
            outputPreviewChars,
            previewLimit,
          );
        }
      } else if (!processed.isDone && processed.outFrame.startsWith("data:")) {
        streamedOutputChars += Math.max(0, processed.outFrame.length - 8);
      }
      if (processed.shouldAbortCapture) {
        abortCapture();
      }
      if (processed.usage) {
        promptTokens = processed.usage.promptTokens || promptTokens;
        completionTokens = processed.usage.completionTokens || completionTokens;
      }
      if (processed.isDone) {
        sawDone = true;
      } else if (!processed.shouldAbortCapture) {
        captureChunk(processed.parsedChunk);
      }
      streamController.enqueue(TEXT_ENCODER.encode(processed.outFrame));
    }
  };

  return new ReadableStream<Uint8Array>({
    async start(streamController) {
      let ok = true;
      let streamErrorCode: string | null = null;

      idleReader = createIdleStreamReader(ctx.reader, ctx.idleChunkTimeoutMs);

      try {
        if (!isWorkersAi) {
          const probeChunks: Uint8Array[] = [ctx.firstChunk];
          let probeBytesTotal = ctx.firstChunk.byteLength;
          const probeTailBuf = new Uint8Array(16);
          let probeTailLen = 0;
          let currentProbeChunk: Uint8Array | null = ctx.firstChunk;
          let probeResolved = false;
          let probeEof = false;

          while (!cancelled) {
            if (currentProbeChunk !== null) {
              if (
                containsNeedleWithTail(
                  probeTailBuf,
                  probeTailLen,
                  currentProbeChunk,
                  NEEDLE_CHOICES,
                  boundaryScratch,
                )
              ) {
                useNormalizePath = false;
                probeResolved = true;
                break;
              }
              if (
                containsNeedleWithTail(
                  probeTailBuf,
                  probeTailLen,
                  currentProbeChunk,
                  NEEDLE_RESPONSE,
                  boundaryScratch,
                )
              ) {
                useNormalizePath = true;
                probeResolved = true;
                break;
              }
              probeTailLen = appendTailBytes(
                probeTailBuf,
                probeTailLen,
                currentProbeChunk,
              );
              currentProbeChunk = null;
            }
            if (probeBytesTotal >= MAX_FIRST_FRAME_PROBE_BYTES) {
              useNormalizePath = true;
              probeResolved = true;
              break;
            }
            const { done, value } = await idleReader.read();
            if (done || cancelled) {
              probeEof = true;
              const probeCombined = combineChunks(probeChunks, probeBytesTotal);
              useNormalizePath = !containsSseDoneFrame(probeCombined, true);
              probeResolved = true;
              break;
            }
            if (value && value.byteLength > 0) {
              probeChunks.push(value);
              probeBytesTotal += value.byteLength;
              currentProbeChunk = value;
            }
          }

          if (!cancelled && probeResolved && !useNormalizePath) {
            for (const c of probeChunks) {
              processRawPassThroughChunk(c, streamController);
            }
            while (!cancelled && !probeEof) {
              const { done, value } = await idleReader.read();
              if (done || cancelled) {
                break;
              }
              if (value && value.byteLength > 0) {
                processRawPassThroughChunk(value, streamController);
              }
            }

            if (!cancelled) {
              if (!sawDone && tailLen > 0) {
                sawDone = containsSseDoneFrame(tailBuf, true, tailLen);
              }
              if (!sawDone) {
                streamController.enqueue(computeDoneEofBytes(tailBuf, tailLen));
              }
              streamController.close();
            }
          } else if (!cancelled && useNormalizePath) {
            decoder = new TextDecoder("utf-8");
            for (const c of probeChunks) {
              textBuffer += decoder.decode(c, { stream: true });
              if (textBuffer.length > MAX_SSE_BUFFER_BYTES) {
                textBuffer = "";
                throw new Error("sse_buffer_exceeded");
              }
              emitFrames(streamController, false);
            }

            while (!cancelled && !probeEof) {
              const { done, value } = await idleReader.read();
              if (done || cancelled) {
                break;
              }
              if (value && value.byteLength > 0) {
                textBuffer += decoder.decode(value, { stream: true });
                if (textBuffer.length > MAX_SSE_BUFFER_BYTES) {
                  textBuffer = "";
                  throw new Error("sse_buffer_exceeded");
                }
                emitFrames(streamController, false);
              }
            }

            if (!cancelled) {
              textBuffer += decoder.decode(new Uint8Array(), { stream: false });
              emitFrames(streamController, true);
              if (!sawDone) {
                streamController.enqueue(DONE_ONLY_BYTES);
              }
              streamController.close();
            }
          }
        } else {
          decoder = new TextDecoder("utf-8");
          textBuffer += decoder.decode(ctx.firstChunk, { stream: true });
          if (textBuffer.length > MAX_SSE_BUFFER_BYTES) {
            textBuffer = "";
            throw new Error("sse_buffer_exceeded");
          }
          emitFrames(streamController, false);

          while (!cancelled) {
            const { done, value } = await idleReader.read();
            if (done || cancelled) {
              break;
            }
            if (value && value.byteLength > 0) {
              textBuffer += decoder.decode(value, { stream: true });
              if (textBuffer.length > MAX_SSE_BUFFER_BYTES) {
                textBuffer = "";
                throw new Error("sse_buffer_exceeded");
              }
              emitFrames(streamController, false);
            }
          }

          if (!cancelled) {
            textBuffer += decoder.decode(new Uint8Array(), { stream: false });
            emitFrames(streamController, true);
            if (!sawDone) {
              streamController.enqueue(DONE_ONLY_BYTES);
            }
            streamController.close();
          }
        }
      } catch (err) {
        ok = false;
        const isIdleTimeout =
          err instanceof Error && err.message === "idle_chunk_timeout";
        streamErrorCode = isIdleTimeout
          ? "upstream_timeout"
          : "upstream_stream_error";
        await ctx.reader.cancel().catch(() => {});

        if (!cancelled) {
          const errorEvent = {
            error: {
              code: streamErrorCode,
              message: isIdleTimeout
                ? "Upstream stream timed out waiting for next chunk."
                : "Upstream stream terminated unexpectedly.",
              type: "gateway_error",
              request_id: ctx.requestId,
            },
          };
          streamController.enqueue(
            TEXT_ENCODER.encode(
              `data: ${JSON.stringify(errorEvent)}\n\ndata: [DONE]\n\n`,
            ),
          );
          streamController.close();
        }
      } finally {
        idleReader?.dispose();
        idleReader = null;
        try {
          ctx.reader.releaseLock();
        } catch {
          // ignore if already released
        }
        finalize(ok, streamErrorCode);
      }
    },

    async cancel() {
      cancelled = true;
      idleReader?.dispose();
      idleReader = null;
      await ctx.reader.cancel().catch(() => {});
      finalize(true, null);
    },
  });
}
