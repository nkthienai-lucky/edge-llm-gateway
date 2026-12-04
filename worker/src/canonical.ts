import { GatewayError } from "./errors";

export const MAX_CANONICAL_DEPTH = 32;

export interface CanonicalCacheInput {
  experiment_variant?: string | null;
  max_tokens?: number | null;
  messages?: unknown[] | null;
  model_group?: string | null;
  prompt_ref?: string | null;
  response_format?: unknown | null;
  route_mode?: string | null;
  temperature?: number | null;
  tenant_scope?: string | null;
  tool_choice?: unknown | null;
  tools?: unknown | null;
}

const TEXT_ENCODER = new TextEncoder();

function compareAscii(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function serializeValue(val: unknown, depth = 0): string {
  if (depth > MAX_CANONICAL_DEPTH) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request payload exceeds maximum canonicalization depth",
    );
  }
  if (val === null || val === undefined) {
    return "null";
  }
  if (typeof val === "string") {
    return JSON.stringify(val.normalize("NFC"));
  }
  if (typeof val === "number") {
    if (!Number.isFinite(val)) {
      throw new Error("Canonical cache input contains a non-finite number");
    }
    return JSON.stringify(Object.is(val, -0) ? 0 : val);
  }
  if (typeof val === "boolean") {
    return val ? "true" : "false";
  }
  if (Array.isArray(val)) {
    const parts = val.map((item) =>
      item === undefined ? "null" : serializeValue(item, depth + 1),
    );
    return `[${parts.join(",")}]`;
  }
  if (typeof val === "object") {
    const record = val as Record<string, unknown>;
    const normalized = new Map<string, unknown>();
    for (const [rawKey, rawVal] of Object.entries(record)) {
      if (rawVal === undefined) {
        continue;
      }
      normalized.set(rawKey.normalize("NFC"), rawVal);
    }
    const keys = Array.from(normalized.keys()).sort(compareAscii);
    const entries = keys.map(
      (k) => `${JSON.stringify(k)}:${serializeValue(normalized.get(k), depth + 1)}`,
    );
    return `{${entries.join(",")}}`;
  }
  throw new Error(`Unsupported canonical cache value type: ${typeof val}`);
}

/**
 * Serializes `CanonicalCacheInput` into its deterministic NFC-normalized,
 * ASCII-key-sorted compact JSON string matching `gw_core::canonical_json`.
 */
export function canonicalJson(input: CanonicalCacheInput): string {
  const orderedEntries: Array<[string, unknown]> = [
    ["experiment_variant", input.experiment_variant ?? null],
    ["max_tokens", input.max_tokens ?? null],
    ["messages", input.messages ?? null],
    ["model_group", input.model_group ?? null],
    ["prompt_ref", input.prompt_ref ?? null],
    ["response_format", input.response_format ?? null],
    ["route_mode", input.route_mode ?? null],
    ["temperature", input.temperature ?? null],
    ["tenant_scope", input.tenant_scope ?? null],
    ["tool_choice", input.tool_choice ?? null],
    ["tools", input.tools ?? null],
  ];

  const parts = orderedEntries.map(
    ([key, value]) => `${JSON.stringify(key)}:${serializeValue(value)}`,
  );
  return `{${parts.join(",")}}`;
}

/**
 * Computes the lowercase SHA-256 hex digest of the canonical cache JSON,
 * matching `gw_core::canonical_cache_key` byte-for-byte.
 */
export async function canonicalCacheKey(
  input: CanonicalCacheInput,
): Promise<string> {
  const json = canonicalJson(input);
  const digest = await crypto.subtle.digest(
    "SHA-256",
    TEXT_ENCODER.encode(json),
  );
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i += 1) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}
