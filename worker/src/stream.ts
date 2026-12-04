import { MAX_CACHE_RESPONSE_BYTES } from "./cache";
import { GatewayError } from "./errors";
import {
  MAX_PREVIEW_CHARS,
  STRICT_PRIVACY_PLACEHOLDER,
  extractResponsePreview,
} from "./llmops";
import {
  buildUpstreamRequest,
  invokeWorkersAi,
  isWorkersAiProvider,
} from "./providers";
import { estimateRequestCostUsd } from "./ratelimit";
import type { FailedAttempt, TelemetryRecord } from "./telemetry";
import type {
  CacheStatus,
  ChatCompletionRequest,
  Env,
  ProviderCandidate,
  ProviderId,
  RouteMode,
} from "./types";

const MAX_ATTEMPTS = 3; // Initial attempt + up to 2 failovers
export const MAX_UPSTREAM_RESPONSE_BYTES = 4 * 1024 * 1024; // 4 MiB cap per upstream non-streaming payload
export const MAX_SSE_BUFFER_BYTES = 1024 * 1024; // 1 MiB cap on unframed SSE buffer
const TEXT_ENCODER = new TextEncoder();

export interface CacheableCompletionInfo {
  responsePayload: Record<string, unknown>;
  responseJson: string;
  promptTokens: number;
  completionTokens: number;
  modelUsed: string;
  provider: ProviderId;
}

export interface FailoverOptions {
  ttftTimeoutMs: number;
  idleChunkTimeoutMs: number;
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

async function readWithIdleTimeout(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  idleChunkTimeoutMs: number,
): Promise<ReadableStreamReadResult<Uint8Array>> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const timeoutPromise = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        reject(new Error("idle_chunk_timeout"));
      }, idleChunkTimeoutMs);
    });
    return await Promise.race([reader.read(), timeoutPromise]);
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  }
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

  try {
    while (true) {
      const { done, value } = await readWithIdleTimeout(
        reader,
        idleChunkTimeoutMs,
      );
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
  }

  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return combined;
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

  const combined = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }

  const text = new TextDecoder("utf-8", {
    fatal: true,
    ignoreBOM: false,
  }).decode(combined);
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
  const hasTrailingCr = !flush && buffer.endsWith("\r");
  const head = hasTrailingCr ? buffer.slice(0, -1) : buffer;
  const normalizedHead = head.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const normalized = hasTrailingCr ? `${normalizedHead}\r` : normalizedHead;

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
  const dataLines: string[] = [];
  for (const line of frame.split("\n")) {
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
      shouldAbortCapture: false,
    };
  }

  const joined = dataLines.join("\n").trim();
  if (joined === "[DONE]") {
    return {
      outFrame: "data: [DONE]\n\n",
      isDone: true,
      usage: null,
      parsedChunk: null,
      shouldAbortCapture: false,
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
    if (parsed.error !== undefined) {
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
): void {
  if (!callback) {
    return;
  }
  if (TEXT_ENCODER.encode(responseJson).byteLength > MAX_CACHE_RESPONSE_BYTES) {
    return;
  }
  try {
    callback({
      responsePayload,
      responseJson,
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
): Headers {
  return new Headers({
    "Content-Type": contentType,
    "X-GW-Request-Id": requestId,
    "X-GW-Provider": candidate.provider,
    "X-GW-Model-Used": candidate.model,
    "X-GW-Cache-Status": cacheStatus,
    "X-GW-TTFT-Ms": String(Math.max(0, Math.round(ttftMs))),
  });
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

/**
 * Executes upstream chat completion across up to 3 ordered candidates (initial
 * + up to 2 failovers) using one shared first-byte AbortController timer and
 * per-chunk idle timers for SSE streaming.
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
    : (opts.inputPreview ?? null);
  const ttftTimeoutMs = normalizeTimeoutMs(opts.ttftTimeoutMs, 8000);
  const idleChunkTimeoutMs = normalizeTimeoutMs(opts.idleChunkTimeoutMs, 10000);
  const isStream = Boolean(body.stream);
  const estPromptTokens = computeEstimatedPromptTokens(body.messages);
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

  for (let i = 0; i < attemptsLimit; i++) {
    const candidate = candidates[i];
    lastProvider = candidate.provider;
    lastModel = candidate.model;

    const attemptStartMs = Date.now();
    const controller = new AbortController();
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

    ttftTimer = setTimeout(() => {
      controller.abort(new Error("ttft_timeout"));
    }, ttftTimeoutMs);

    try {
      // Workers AI binding path
      if (isWorkersAiProvider(candidate.provider)) {
        const abortPromise = new Promise<never>((_, reject) => {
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

        if (!isStream && !(aiResult instanceof ReadableStream)) {
          clearTtftTimer();
          if (
            !isPlainObject(aiResult) ||
            aiResult.error !== undefined ||
            (!Array.isArray(aiResult.choices) &&
              typeof aiResult.response !== "string")
          ) {
            failedAttempts.push({
              provider: candidate.provider,
              errorCode:
                isPlainObject(aiResult) && aiResult.error !== undefined
                  ? "upstream_error"
                  : "invalid_upstream_response",
              retryAfterSec: null,
            });
            lastTimedOut = false;
            continue;
          }
          const ttftMs = Date.now() - attemptStartMs;
          const totalMs = Date.now() - requestStartMs;
          const normalized = normalizeWorkersAiJson(
            aiResult,
            candidate.model,
            createdAtSec,
            requestId,
          );
          if (opts.validateResponse && !opts.validateResponse(normalized, i)) {
            failedAttempts.push({
              provider: candidate.provider,
              errorCode: "canary_schema_invalid",
              retryAfterSec: null,
            });
            lastTimedOut = false;
            continue;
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
            failedAttempts,
            privacyStrict,
            inputPreview,
            outputPreview: privacyStrict
              ? STRICT_PRIVACY_PLACEHOLDER
              : extractResponsePreview(normalized),
          });
          notifyCacheableCompletion(
            opts.onCacheableCompletion,
            normalized,
            responseJson,
            usage,
            candidate,
          );

          return new Response(responseJson, {
            status: 200,
            headers: diagnosticHeaders,
          });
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

          if (!firstChunk) {
            reader.releaseLock();
            failedAttempts.push({
              provider: candidate.provider,
              errorCode: "empty_stream",
              retryAfterSec: null,
            });
            lastTimedOut = false;
            continue;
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
            inputPreview,
            ttftMs,
            requestStartMs,
            createdAtSec,
            failedAttempts,
            onComplete: opts.onComplete,
            onCacheableCompletion: opts.onCacheableCompletion,
          });

          return new Response(responseStream, {
            status: 200,
            headers: diagnosticHeaders,
          });
        }

        clearTtftTimer();
        failedAttempts.push({
          provider: candidate.provider,
          errorCode: "invalid_upstream_response",
          retryAfterSec: null,
        });
        lastTimedOut = false;
        continue;
      }

      // HTTP OpenAI-compatible provider path
      const { url, init } = buildUpstreamRequest(candidate, body, env);
      const upstreamRes = await performFetch(url, init, controller.signal);

      if (!upstreamRes.ok) {
        clearTtftTimer();
        const retryAfterSec = parseRetryAfterHeader(
          upstreamRes.headers.get("retry-after"),
        );
        await upstreamRes.body?.cancel().catch(() => {});

        // Failover on 5xx or upstream-side 4xx (401/402/403/408/429); other 4xx stop immediately without leaking raw upstream body.
        if (!isRetryableUpstreamStatus(upstreamRes.status)) {
          const isClientPayloadError =
            upstreamRes.status === 400 || upstreamRes.status === 422;
          const clientStatus = isClientPayloadError ? 400 : 502;
          const clientCode =
            clientStatus === 400 ? "invalid_request" : "upstream_error";
          // Client payload rejections (400/422) must not trip the global provider circuit breaker.
          if (!isClientPayloadError) {
            failedAttempts.push({
              provider: candidate.provider,
              errorCode: `http_${upstreamRes.status}`,
              retryAfterSec,
            });
          }
          throw new GatewayFailoverError(
            clientStatus,
            clientCode,
            `Upstream provider rejected request with status ${upstreamRes.status}.`,
            failedAttempts,
            candidate.provider,
            candidate.model,
          );
        }

        failedAttempts.push({
          provider: candidate.provider,
          errorCode:
            upstreamRes.status === 429
              ? "rate_limited"
              : `http_${upstreamRes.status}`,
          retryAfterSec,
        });
        lastTimedOut = upstreamRes.status === 408;
        continue;
      }

      if (!upstreamRes.body) {
        clearTtftTimer();
        failedAttempts.push({
          provider: candidate.provider,
          errorCode: "empty_body",
          retryAfterSec: null,
        });
        lastTimedOut = false;
        continue;
      }

      const reader = upstreamRes.body.getReader();
      let firstChunk: Uint8Array | null;
      try {
        // Still covered by the EXACT SAME shared ttftTimer armed before fetch().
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

      if (!firstChunk) {
        reader.releaseLock();
        failedAttempts.push({
          provider: candidate.provider,
          errorCode: "empty_body",
          retryAfterSec: null,
        });
        lastTimedOut = false;
        continue;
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

        let parsed: Record<string, unknown>;
        try {
          const text = new TextDecoder("utf-8", {
            fatal: true,
            ignoreBOM: false,
          }).decode(fullBytes);
          const rawParsed = JSON.parse(text) as unknown;
          if (!isPlainObject(rawParsed)) {
            failedAttempts.push({
              provider: candidate.provider,
              errorCode: "invalid_upstream_json",
              retryAfterSec: null,
            });
            lastTimedOut = false;
            continue;
          }
          if (rawParsed.error !== undefined || !Array.isArray(rawParsed.choices)) {
            failedAttempts.push({
              provider: candidate.provider,
              errorCode:
                rawParsed.error !== undefined
                  ? "upstream_error"
                  : "invalid_upstream_json",
              retryAfterSec: null,
            });
            lastTimedOut = false;
            continue;
          }
          parsed = rawParsed;
        } catch {
          failedAttempts.push({
            provider: candidate.provider,
            errorCode: "invalid_upstream_json",
            retryAfterSec: null,
          });
          lastTimedOut = false;
          continue;
        }

        if (opts.validateResponse && !opts.validateResponse(parsed, i)) {
          failedAttempts.push({
            provider: candidate.provider,
            errorCode: "canary_schema_invalid",
            retryAfterSec: null,
          });
          lastTimedOut = false;
          continue;
        }

        const totalMs = Date.now() - requestStartMs;
        const usage = extractUsage(parsed) ?? {
          promptTokens: 0,
          completionTokens: 0,
        };
        const responseJson = JSON.stringify(parsed);
        const diagnosticHeaders = buildDiagnosticHeaders(
          requestId,
          candidate,
          cacheStatus,
          ttftMs,
          "application/json; charset=utf-8",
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
          failedAttempts,
          privacyStrict,
          inputPreview,
          outputPreview: privacyStrict
            ? STRICT_PRIVACY_PLACEHOLDER
            : extractResponsePreview(parsed),
        });
        notifyCacheableCompletion(
          opts.onCacheableCompletion,
          parsed,
          responseJson,
          usage,
          candidate,
        );

        return new Response(responseJson, {
          status: 200,
          headers: diagnosticHeaders,
        });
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
        inputPreview,
        ttftMs,
        requestStartMs,
        createdAtSec,
        failedAttempts,
        onComplete: opts.onComplete,
        onCacheableCompletion: opts.onCacheableCompletion,
      });

      return new Response(responseStream, {
        status: 200,
        headers: diagnosticHeaders,
      });
    } catch (err) {
      clearTtftTimer();
      if (err instanceof GatewayFailoverError) {
        throw err;
      }
      if (err instanceof GatewayError) {
        failedAttempts.push({
          provider: candidate.provider,
          errorCode: err.code,
          retryAfterSec: err.retryAfterSec ?? null,
        });
        lastTimedOut = false;
        continue;
      }
      const { errorCode, isTimeout } = classifyFailureError(
        err,
        controller.signal.aborted,
      );
      failedAttempts.push({
        provider: candidate.provider,
        errorCode,
        retryAfterSec: null,
      });
      lastTimedOut = isTimeout;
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
  inputPreview: string | null;
  ttftMs: number;
  requestStartMs: number;
  createdAtSec: number;
  failedAttempts: FailedAttempt[];
  onComplete: (meta: TelemetryRecord) => void;
  onCacheableCompletion?: (info: CacheableCompletionInfo) => void;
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

function createSseResponseStream(
  ctx: SseStreamContext,
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder("utf-8");
  const encoder = new TextEncoder();
  const completionId = `chatcmpl-${ctx.requestId}`;
  const previewLimit = MAX_PREVIEW_CHARS + 512;

  let textBuffer = "";
  let sawDone = false;
  let promptTokens = 0;
  let completionTokens = 0;
  let streamedOutputChars = 0;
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

  const isWorkersAi = isWorkersAiProvider(ctx.candidate.provider);

  const abortCapture = () => {
    captureAborted = true;
    capturedContentParts.length = 0;
    capturedToolCalls.clear();
  };

  const trackCapturedBytes = (text: string): boolean => {
    capturedBytes += TEXT_ENCODER.encode(text).byteLength;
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

  const finalize = (ok: boolean, errorCode: string | null) => {
    if (completed) {
      return;
    }
    completed = true;

    let finalPromptTokens = promptTokens;
    let finalCompletionTokens = completionTokens;
    if (ok && finalPromptTokens + finalCompletionTokens === 0) {
      finalPromptTokens = ctx.estPromptTokens;
      finalCompletionTokens = Math.max(1, Math.ceil(streamedOutputChars / 4));
    }
    const estimatedCostUsd = ok
      ? estimateRequestCostUsd(
          ctx.candidate.provider,
          ctx.candidate.model,
          finalPromptTokens,
          finalCompletionTokens,
        )
      : 0;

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
      failedAttempts: ctx.failedAttempts,
      privacyStrict: ctx.privacyStrict,
      inputPreview: ctx.inputPreview,
      outputPreview: ctx.privacyStrict
        ? STRICT_PRIVACY_PLACEHOLDER
        : outputPreviewParts.length > 0
          ? outputPreviewParts.join("")
          : null,
    });
    outputPreviewParts.length = 0;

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
        if (!ctx.privacyStrict && outputPreviewChars < previewLimit) {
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
      streamController.enqueue(encoder.encode(processed.outFrame));
    }
  };

  return new ReadableStream<Uint8Array>({
    async start(streamController) {
      let ok = true;
      let streamErrorCode: string | null = null;

      try {
        textBuffer += decoder.decode(ctx.firstChunk, { stream: true });
        if (textBuffer.length > MAX_SSE_BUFFER_BYTES) {
          textBuffer = "";
          throw new Error("sse_buffer_exceeded");
        }
        emitFrames(streamController, false);

        while (!cancelled) {
          const { done, value } = await readWithIdleTimeout(
            ctx.reader,
            ctx.idleChunkTimeoutMs,
          );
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
            streamController.enqueue(encoder.encode("data: [DONE]\n\n"));
          }
          streamController.close();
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
            encoder.encode(
              `data: ${JSON.stringify(errorEvent)}\n\ndata: [DONE]\n\n`,
            ),
          );
          streamController.close();
        }
      } finally {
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
      await ctx.reader.cancel().catch(() => {});
      finalize(true, null);
    },
  });
}
