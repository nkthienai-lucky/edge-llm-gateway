import { describe, expect, it } from "vitest";
import vectorFile from "../../test-vectors/canonical-cache-vectors.json";
import {
  MAX_CANONICAL_DEPTH,
  canonicalCacheKey,
  canonicalJson,
  type CanonicalCacheInput,
} from "../src/canonical";
import { GatewayError } from "../src/errors";

interface TestVector {
  id: string;
  case: string;
  input: CanonicalCacheInput;
  expected_canonical_json: string;
  expected_sha256: string;
}

const vectors = vectorFile.vectors as TestVector[];

describe("canonicalCacheKey cross-language parity vectors", () => {
  it("matches every shared vector canonical JSON and SHA-256 hex digest", async () => {
    expect(vectors.length).toBeGreaterThanOrEqual(7);

    const hashesById = new Map<string, string>();
    for (const vec of vectors) {
      const json = canonicalJson(vec.input);
      expect(json, `canonical JSON mismatch for ${vec.id}`).toBe(
        vec.expected_canonical_json,
      );

      const digest = await canonicalCacheKey(vec.input);
      expect(digest, `SHA-256 mismatch for ${vec.id}`).toBe(
        vec.expected_sha256,
      );
      expect(digest).toMatch(/^[0-9a-f]{64}$/);
      hashesById.set(vec.id, digest);
    }

    // (b) NFD and NFC Vietnamese diacritics produce identical SHA-256 hex
    expect(hashesById.get("vietnamese_nfd")).toBe(
      hashesById.get("vietnamese_nfc"),
    );

    // (c) Different tenant_scope or experiment_variant produce distinct hashes
    expect(hashesById.get("basic_english")).not.toBe(
      hashesById.get("tenant_scope_other"),
    );
    expect(hashesById.get("basic_english")).not.toBe(
      hashesById.get("experiment_variant_treatment"),
    );
    expect(hashesById.get("tenant_scope_other")).not.toBe(
      hashesById.get("experiment_variant_treatment"),
    );

    // (d) Key-order independence in response_format and tools
    expect(hashesById.get("key_order_a")).toBe(hashesById.get("key_order_b"));
  });

  it("handles undefined nested object keys like JSON.stringify while preserving top-level null defaults", async () => {
    const a: CanonicalCacheInput = {
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      tenant_scope: "tenant-1",
      temperature: -0,
      messages: [{ role: "user", content: "hello", name: undefined }],
    };
    const b: CanonicalCacheInput = {
      experiment_variant: null,
      max_tokens: null,
      messages: [{ content: "hello", role: "user" }],
      model_group: "auto:fastest",
      prompt_ref: null,
      response_format: null,
      route_mode: "auto:fastest",
      temperature: 0,
      tenant_scope: "tenant-1",
      tool_choice: null,
      tools: null,
    };

    expect(canonicalJson(a)).toBe(canonicalJson(b));
    expect(await canonicalCacheKey(a)).toBe(await canonicalCacheKey(b));
  });

  it("sorts integer-like nested object keys lexicographically (matching Rust BTreeMap)", async () => {
    const a: CanonicalCacheInput = {
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      tenant_scope: "tenant-1",
      messages: [{ role: "user", content: "hi" }],
      response_format: { "10": "ten", "2": "two", a: 1 },
    };
    expect(canonicalJson(a)).toContain('"response_format":{"10":"ten","2":"two","a":1}');
  });

  it("rejects payloads exceeding MAX_CANONICAL_DEPTH (32) with GatewayError(400 invalid_request)", async () => {
    let deep: unknown = "leaf";
    for (let i = 0; i < MAX_CANONICAL_DEPTH + 2; i += 1) {
      deep = { next: deep };
    }
    const input: CanonicalCacheInput = {
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      tenant_scope: "tenant-1",
      messages: [{ role: "user", content: deep }],
    };

    expect(() => canonicalJson(input)).toThrow(GatewayError);
    await expect(canonicalCacheKey(input)).rejects.toMatchObject({
      status: 400,
      code: "invalid_request",
    });
  });
});
