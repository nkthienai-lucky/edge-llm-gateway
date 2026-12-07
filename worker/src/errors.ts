import { UTF8_DECODER_FATAL, combineChunks } from "./utils";

/**
 * Unified gateway error that intentionally excludes raw upstream bodies,
 * headers, or causes so secrets never leak into responses or logs.
 */
export class GatewayError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryAfterSec?: number;

  constructor(
    status: number,
    code: string,
    message: string,
    retryAfterSec?: number,
  ) {
    super(message);
    this.name = "GatewayError";
    this.status = status;
    this.code = code;
    this.retryAfterSec = retryAfterSec;
  }
}

export function errorResponse(err: unknown, requestId: string): Response {
  const isGateway = err instanceof GatewayError;
  const status = isGateway ? err.status : 500;
  const code = isGateway ? err.code : "internal_error";
  const message = isGateway
    ? err.message
    : "An internal gateway error occurred.";

  const headers = new Headers({
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-GW-Request-Id": requestId,
  });

  if (isGateway && err.retryAfterSec !== undefined) {
    headers.set("Retry-After", String(err.retryAfterSec));
  }

  return new Response(
    JSON.stringify({
      error: {
        code,
        message,
        type: "gateway_error",
        request_id: requestId,
      },
    }),
    { status, headers },
  );
}

/**
 * Reads and parses a JSON request body while strictly enforcing `maxBytes`
 * via both Content-Length pre-check and bounded UTF-8 stream reading.
 */
export async function parseJsonBodyWithLength<T>(
  req: Request,
  maxBytes: number,
): Promise<{ data: T; rawChars: number }> {
  if (!Number.isFinite(maxBytes) || maxBytes <= 0) {
    throw new GatewayError(
      500,
      "internal_error",
      "Invalid maxBytes configuration for request body parsing.",
    );
  }

  const contentLengthHeader = req.headers.get("content-length");
  if (contentLengthHeader !== null) {
    const trimmed = contentLengthHeader.trim();
    if (!/^\d+$/.test(trimmed)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Invalid Content-Length header.",
      );
    }
    if (Number(trimmed) > maxBytes) {
      throw new GatewayError(
        413,
        "payload_too_large",
        `Request body exceeds maximum size of ${maxBytes} bytes.`,
      );
    }
  }

  if (!req.body) {
    throw new GatewayError(400, "invalid_request", "Request body is required.");
  }

  const reader = req.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        await reader.cancel().catch(() => {});
        throw new GatewayError(
          413,
          "payload_too_large",
          `Request body exceeds maximum size of ${maxBytes} bytes.`,
        );
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  const combined = combineChunks(chunks, totalBytes);

  let text: string;
  try {
    text = UTF8_DECODER_FATAL.decode(combined);
  } catch {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be valid UTF-8.",
    );
  }

  if (text.trim().length === 0) {
    throw new GatewayError(400, "invalid_request", "Request body is empty.");
  }

  try {
    return {
      data: JSON.parse(text) as T,
      rawChars: text.length,
    };
  } catch {
    throw new GatewayError(
      400,
      "invalid_request",
      "Malformed JSON request body.",
    );
  }
}

export async function parseJsonBody<T>(
  req: Request,
  maxBytes: number,
): Promise<T> {
  const { data } = await parseJsonBodyWithLength<T>(req, maxBytes);
  return data;
}

/**
 * Reads an optional JSON object request body with bounded UTF-8 byte enforcement,
 * returning `{}` when the request has no body or whitespace-only content.
 */
export async function parseOptionalJsonObjectBody(
  req: Request,
  maxBytes: number,
): Promise<Record<string, unknown>> {
  if (!Number.isFinite(maxBytes) || maxBytes <= 0) {
    throw new GatewayError(
      500,
      "internal_error",
      "Invalid maxBytes configuration for request body parsing.",
    );
  }

  const contentLengthHeader = req.headers.get("content-length");
  if (contentLengthHeader !== null) {
    const trimmed = contentLengthHeader.trim();
    if (!/^\d+$/.test(trimmed)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Invalid Content-Length header.",
      );
    }
    if (Number(trimmed) > maxBytes) {
      throw new GatewayError(
        413,
        "payload_too_large",
        `Request body exceeds maximum size of ${maxBytes} bytes.`,
      );
    }
  }

  if (!req.body) {
    return {};
  }

  const reader = req.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value && value.byteLength > 0) {
        totalBytes += value.byteLength;
        if (totalBytes > maxBytes) {
          await reader.cancel().catch(() => {});
          throw new GatewayError(
            413,
            "payload_too_large",
            `Request body exceeds maximum size of ${maxBytes} bytes.`,
          );
        }
        chunks.push(value);
      }
    }
  } finally {
    reader.releaseLock();
  }

  if (totalBytes === 0) {
    return {};
  }

  const combined = combineChunks(chunks, totalBytes);
  let text: string;
  try {
    text = UTF8_DECODER_FATAL.decode(combined);
  } catch {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be valid UTF-8.",
    );
  }

  if (text.trim().length === 0) {
    return {};
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be valid JSON.",
    );
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }
  return parsed as Record<string, unknown>;
}

/**
 * Reads an upstream response body as UTF-8 text while enforcing a strict byte cap
 * so oversized error or JSON payloads cannot exhaust isolate memory.
 */
export async function readResponseTextBounded(
  res: Response,
  maxBytes: number,
): Promise<string> {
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
    return "";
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
      if (value && value.byteLength > 0) {
        totalBytes += value.byteLength;
        if (totalBytes > maxBytes) {
          await reader.cancel().catch(() => {});
          throw new GatewayError(
            502,
            "upstream_response_too_large",
            "Upstream response exceeded maximum allowed size.",
          );
        }
        chunks.push(value);
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore if already released
    }
  }

  if (totalBytes === 0) {
    return "";
  }
  const combined = combineChunks(chunks, totalBytes);
  try {
    return UTF8_DECODER_FATAL.decode(combined);
  } catch {
    return new TextDecoder("utf-8").decode(combined);
  }
}
