import { GatewayError } from "./errors";
import {
  buildUpstreamRequest,
  invokeWorkersAi,
  isWorkersAiProvider,
} from "./providers";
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
const MAX_UPSTREAM_RESPONSE_BYTES = 4 * 1024 * 1024; // 4 MiB cap per upstream non-streaming payload

export interface FailoverOptions {
  ttftTimeoutMs: number;
  idleChunkTimeoutMs: number;
  onComplete: (meta: TelemetryRecord) => void;
  requestId?: string;
  routeMode?: RouteMode | string;
  cacheStatus?: CacheStatus;
  promptRef?: string | null;
  experimentRef?: string | null;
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
): { outFrame: string; isDone: boolean; usage: ParsedUsage | null } {
  const dataLines: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("data:")) {
      const content = line.slice(5);
      dataLines.push(content.startsWith(" ") ? content.slice(1) : content);
    }
  }

  if (dataLines.length === 0) {
    return { outFrame: `${frame}\n\n`, isDone: false, usage: null };
  }

  const joined = dataLines.join("\n").trim();
  if (joined === "[DONE]") {
    return { outFrame: "data: [DONE]\n\n", isDone: true, usage: null };
  }

  try {
    const parsed = JSON.parse(joined) as Record<string, unknown>;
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
        };
      }
    }

    return { outFrame: `${frame}\n\n`, isDone: false, usage };
  } catch {
    return { outFrame: `${frame}\n\n`, isDone: false, usage: null };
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
  const ttftTimeoutMs = normalizeTimeoutMs(opts.ttftTimeoutMs, 8000);
  const idleChunkTimeoutMs = normalizeTimeoutMs(opts.idleChunkTimeoutMs, 10000);
  const isStream = Boolean(body.stream);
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
          const ttftMs = Date.now() - attemptStartMs;
          const normalized = normalizeWorkersAiJson(
            aiResult,
            candidate.model,
            createdAtSec,
            requestId,
          );
          const usage = extractUsage(normalized) ?? {
            promptTokens: 0,
            completionTokens: 0,
          };

          opts.onComplete({
            requestId,
            routeMode,
            provider: candidate.provider,
            modelUsed: candidate.model,
            promptRef,
            experimentRef,
            cacheStatus,
            statusCode: 200,
            errorCode: null,
            ttftMs,
            totalMs: ttftMs,
            promptTokens: usage.promptTokens,
            completionTokens: usage.completionTokens,
            estimatedCostUsd: 0,
            ok: true,
            createdAtSec,
            failedAttempts,
          });

          return new Response(JSON.stringify(normalized), {
            status: 200,
            headers: buildDiagnosticHeaders(
              requestId,
              candidate,
              cacheStatus,
              ttftMs,
              "application/json; charset=utf-8",
            ),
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
          const responseStream = createSseResponseStream({
            reader,
            firstChunk,
            candidate,
            idleChunkTimeoutMs,
            requestId,
            routeMode,
            cacheStatus,
            promptRef,
            experimentRef,
            ttftMs,
            requestStartMs,
            createdAtSec,
            failedAttempts,
            onComplete: opts.onComplete,
          });

          return new Response(responseStream, {
            status: 200,
            headers: buildDiagnosticHeaders(
              requestId,
              candidate,
              cacheStatus,
              ttftMs,
              "text/event-stream; charset=utf-8",
            ),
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

        // Failover ONLY on 429 or 5xx. Non-429 4xx stops immediately without leaking raw upstream body.
        if (upstreamRes.status !== 429 && upstreamRes.status < 500) {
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
        lastTimedOut = false;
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
          parsed = JSON.parse(text) as Record<string, unknown>;
        } catch {
          failedAttempts.push({
            provider: candidate.provider,
            errorCode: "invalid_upstream_json",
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

        opts.onComplete({
          requestId,
          routeMode,
          provider: candidate.provider,
          modelUsed: candidate.model,
          promptRef,
          experimentRef,
          cacheStatus,
          statusCode: 200,
          errorCode: null,
          ttftMs,
          totalMs,
          promptTokens: usage.promptTokens,
          completionTokens: usage.completionTokens,
          estimatedCostUsd: 0,
          ok: true,
          createdAtSec,
          failedAttempts,
        });

        return new Response(JSON.stringify(parsed), {
          status: 200,
          headers: buildDiagnosticHeaders(
            requestId,
            candidate,
            cacheStatus,
            ttftMs,
            "application/json; charset=utf-8",
          ),
        });
      }

      // Streaming SSE pass-through after first byte arrived
      const responseStream = createSseResponseStream({
        reader,
        firstChunk,
        candidate,
        idleChunkTimeoutMs,
        requestId,
        routeMode,
        cacheStatus,
        promptRef,
        experimentRef,
        ttftMs,
        requestStartMs,
        createdAtSec,
        failedAttempts,
        onComplete: opts.onComplete,
      });

      return new Response(responseStream, {
        status: 200,
        headers: buildDiagnosticHeaders(
          requestId,
          candidate,
          cacheStatus,
          ttftMs,
          "text/event-stream; charset=utf-8",
        ),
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
  requestId: string;
  routeMode: RouteMode | string;
  cacheStatus: CacheStatus;
  promptRef: string | null;
  experimentRef: string | null;
  ttftMs: number;
  requestStartMs: number;
  createdAtSec: number;
  failedAttempts: FailedAttempt[];
  onComplete: (meta: TelemetryRecord) => void;
}

function createSseResponseStream(
  ctx: SseStreamContext,
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder("utf-8");
  const encoder = new TextEncoder();
  const completionId = `chatcmpl-${ctx.requestId}`;

  let textBuffer = "";
  let sawDone = false;
  let promptTokens = 0;
  let completionTokens = 0;
  let completed = false;
  let cancelled = false;

  const isWorkersAi = isWorkersAiProvider(ctx.candidate.provider);

  const finalize = (ok: boolean, errorCode: string | null) => {
    if (completed) {
      return;
    }
    completed = true;
    ctx.onComplete({
      requestId: ctx.requestId,
      routeMode: ctx.routeMode,
      provider: ctx.candidate.provider,
      modelUsed: ctx.candidate.model,
      promptRef: ctx.promptRef,
      experimentRef: ctx.experimentRef,
      cacheStatus: ctx.cacheStatus,
      statusCode: ok ? 200 : 504,
      errorCode,
      ttftMs: ctx.ttftMs,
      totalMs: Date.now() - ctx.requestStartMs,
      promptTokens,
      completionTokens,
      estimatedCostUsd: 0,
      ok,
      createdAtSec: ctx.createdAtSec,
      failedAttempts: ctx.failedAttempts,
    });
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
      if (processed.usage) {
        promptTokens = processed.usage.promptTokens || promptTokens;
        completionTokens = processed.usage.completionTokens || completionTokens;
      }
      if (processed.isDone) {
        sawDone = true;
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
