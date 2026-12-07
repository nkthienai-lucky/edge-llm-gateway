import { GatewayError } from "./errors";
import { NON_ASCII_RE, TEXT_ENCODER, bytesToHex, maybeNormalizeNfc } from "./utils";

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

function compareAscii(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function appendCanonicalValue(out: string[], val: unknown, depth = 0): void {
  if (depth > MAX_CANONICAL_DEPTH) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request payload exceeds maximum canonicalization depth",
    );
  }
  if (val === null || val === undefined) {
    out.push("null");
    return;
  }
  if (typeof val === "string") {
    out.push(JSON.stringify(maybeNormalizeNfc(val)));
    return;
  }
  if (typeof val === "number") {
    if (!Number.isFinite(val)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Request payload contains a non-finite number.",
      );
    }
    out.push(JSON.stringify(Object.is(val, -0) ? 0 : val));
    return;
  }
  if (typeof val === "boolean") {
    out.push(val ? "true" : "false");
    return;
  }
  if (Array.isArray(val)) {
    out.push("[");
    for (let i = 0; i < val.length; i += 1) {
      if (i > 0) {
        out.push(",");
      }
      const item = val[i];
      if (item === undefined) {
        out.push("null");
      } else {
        appendCanonicalValue(out, item, depth + 1);
      }
    }
    out.push("]");
    return;
  }
  if (typeof val === "object") {
    const record = val as Record<string, unknown>;
    const rawKeys = Object.keys(record);
    let allKeysAscii = true;
    for (let i = 0; i < rawKeys.length; i += 1) {
      if (NON_ASCII_RE.test(rawKeys[i])) {
        allKeysAscii = false;
        break;
      }
    }

    out.push("{");
    if (allKeysAscii) {
      rawKeys.sort(compareAscii);
      let first = true;
      for (let i = 0; i < rawKeys.length; i += 1) {
        const k = rawKeys[i];
        const rawVal = record[k];
        if (rawVal === undefined) {
          continue;
        }
        if (!first) {
          out.push(",");
        }
        first = false;
        out.push(JSON.stringify(k), ":");
        appendCanonicalValue(out, rawVal, depth + 1);
      }
    } else {
      const normalized = new Map<string, unknown>();
      for (let i = 0; i < rawKeys.length; i += 1) {
        const rawKey = rawKeys[i];
        const rawVal = record[rawKey];
        if (rawVal === undefined) {
          continue;
        }
        normalized.set(maybeNormalizeNfc(rawKey), rawVal);
      }
      const keys = Array.from(normalized.keys()).sort(compareAscii);
      for (let i = 0; i < keys.length; i += 1) {
        if (i > 0) {
          out.push(",");
        }
        const k = keys[i];
        out.push(JSON.stringify(k), ":");
        appendCanonicalValue(out, normalized.get(k), depth + 1);
      }
    }
    out.push("}");
    return;
  }
  throw new Error(`Unsupported canonical cache value type: ${typeof val}`);
}

/**
 * Serializes `CanonicalCacheInput` into its deterministic NFC-normalized,
 * ASCII-key-sorted compact JSON string matching `gw_core::canonical_json`.
 */
export function canonicalJson(input: CanonicalCacheInput): string {
  const out: string[] = ["{"];
  out.push('"experiment_variant":');
  appendCanonicalValue(out, input.experiment_variant ?? null, 0);
  out.push(',"max_tokens":');
  appendCanonicalValue(out, input.max_tokens ?? null, 0);
  out.push(',"messages":');
  appendCanonicalValue(out, input.messages ?? null, 0);
  out.push(',"model_group":');
  appendCanonicalValue(out, input.model_group ?? null, 0);
  out.push(',"prompt_ref":');
  appendCanonicalValue(out, input.prompt_ref ?? null, 0);
  out.push(',"response_format":');
  appendCanonicalValue(out, input.response_format ?? null, 0);
  out.push(',"route_mode":');
  appendCanonicalValue(out, input.route_mode ?? null, 0);
  out.push(',"temperature":');
  appendCanonicalValue(out, input.temperature ?? null, 0);
  out.push(',"tenant_scope":');
  appendCanonicalValue(out, input.tenant_scope ?? null, 0);
  out.push(',"tool_choice":');
  appendCanonicalValue(out, input.tool_choice ?? null, 0);
  out.push(',"tools":');
  appendCanonicalValue(out, input.tools ?? null, 0);
  out.push("}");
  return out.join("");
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
  return bytesToHex(new Uint8Array(digest));
}
