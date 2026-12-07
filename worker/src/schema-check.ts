import { GatewayError } from "./errors";
import { TEXT_ENCODER, bytesToHex, maybeNormalizeNfc } from "./utils";

const MAX_SCHEMA_DEPTH = 16;
const MAX_SCHEMA_NORMALIZATION_DEPTH = 32;
export const NONE_SCHEMA_HASH =
  "140bedbf9c3f6d56a9846d2ba7088798683f4da0c248231336e6a05679e4fdfe";

export interface SchemaValidationResult {
  valid: boolean;
  reason?: string;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function compareAscii(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function matchesSingleType(value: unknown, expectedType: string): boolean {
  switch (expectedType) {
    case "null":
      return value === null;
    case "boolean":
      return typeof value === "boolean";
    case "string":
      return typeof value === "string";
    case "number":
      return typeof value === "number" && Number.isFinite(value);
    case "integer":
      return typeof value === "number" && Number.isInteger(value);
    case "array":
      return Array.isArray(value);
    case "object":
      return isPlainObject(value);
    default:
      return false;
  }
}

function deepEqual(a: unknown, b: unknown, depth = 0): boolean {
  if (depth > MAX_SCHEMA_DEPTH) {
    return false;
  }
  if (typeof a === "number" && typeof b === "number") {
    return Object.is(Object.is(a, -0) ? 0 : a, Object.is(b, -0) ? 0 : b);
  }
  if (a === b) {
    return true;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) {
      return false;
    }
    for (let i = 0; i < a.length; i += 1) {
      if (!deepEqual(a[i], b[i], depth + 1)) {
        return false;
      }
    }
    return true;
  }
  if (isPlainObject(a) && isPlainObject(b)) {
    const keysA = Object.keys(a).filter((k) => a[k] !== undefined);
    const keysB = Object.keys(b).filter((k) => b[k] !== undefined);
    if (keysA.length !== keysB.length) {
      return false;
    }
    for (const key of keysA) {
      if (
        !Object.prototype.hasOwnProperty.call(b, key) ||
        !deepEqual(a[key], b[key], depth + 1)
      ) {
        return false;
      }
    }
    return true;
  }
  return false;
}

function serializeDeterministicJson(value: unknown, depth = 0): string {
  if (depth > MAX_SCHEMA_NORMALIZATION_DEPTH) {
    throw new GatewayError(
      400,
      "invalid_request",
      "JSON schema exceeds maximum normalization depth",
    );
  }
  if (value === null || value === undefined) {
    return "null";
  }
  if (typeof value === "string") {
    return JSON.stringify(maybeNormalizeNfc(value));
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "JSON schema contains a non-finite number.",
      );
    }
    return JSON.stringify(Object.is(value, -0) ? 0 : value);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (Array.isArray(value)) {
    const parts = value.map((item) =>
      item === undefined ? "null" : serializeDeterministicJson(item, depth + 1),
    );
    return `[${parts.join(",")}]`;
  }
  if (typeof value === "object") {
    const record = value as Record<string, unknown>;
    const normalized = new Map<string, unknown>();
    for (const [rawKey, rawVal] of Object.entries(record)) {
      if (rawVal === undefined) {
        continue;
      }
      normalized.set(maybeNormalizeNfc(rawKey), rawVal);
    }
    const keys = Array.from(normalized.keys()).sort(compareAscii);
    const entries = keys.map(
      (key) =>
        `${JSON.stringify(key)}:${serializeDeterministicJson(normalized.get(key), depth + 1)}`,
    );
    return `{${entries.join(",")}}`;
  }
  throw new Error(`Unsupported schema value type: ${typeof value}`);
}

function validateObjectConstraints(
  value: Record<string, unknown>,
  schema: Record<string, unknown>,
  depth: number,
): SchemaValidationResult {
  if (schema.required !== undefined) {
    if (!Array.isArray(schema.required)) {
      return { valid: false, reason: "Invalid 'required' constraint in schema." };
    }
    for (const reqKey of schema.required) {
      if (typeof reqKey !== "string") {
        return { valid: false, reason: "Invalid non-string entry in 'required'." };
      }
      if (
        !Object.prototype.hasOwnProperty.call(value, reqKey) ||
        value[reqKey] === undefined
      ) {
        return { valid: false, reason: `Missing required property '${reqKey}'.` };
      }
    }
  }

  let props: Record<string, unknown> | null = null;
  if (schema.properties !== undefined) {
    if (!isPlainObject(schema.properties)) {
      return { valid: false, reason: "Invalid 'properties' definition in schema." };
    }
    props = schema.properties;
    for (const [propKey, propSchema] of Object.entries(props)) {
      if (
        !Object.prototype.hasOwnProperty.call(value, propKey) ||
        value[propKey] === undefined
      ) {
        continue;
      }
      if (!isPlainObject(propSchema)) {
        return { valid: false, reason: `Invalid schema for property '${propKey}'.` };
      }
      const result = validateJsonAgainstSchema(value[propKey], propSchema, depth + 1);
      if (!result.valid) {
        return { valid: false, reason: `Property '${propKey}': ${result.reason}` };
      }
    }
  }

  if (schema.additionalProperties === false) {
    for (const key of Object.keys(value)) {
      if (value[key] === undefined) {
        continue;
      }
      if (!props || !Object.prototype.hasOwnProperty.call(props, key)) {
        return { valid: false, reason: `Additional property '${key}' is not allowed.` };
      }
    }
  }

  return { valid: true };
}

/**
 * Dependency-free edge subset JSON Schema validator supporting `type` (string or
 * type union array), `required`, `properties`, `items`, `enum`, and
 * `additionalProperties: false` with bounded recursion depth (`<= 16`).
 */
export function validateJsonAgainstSchema(
  value: unknown,
  schema: Record<string, unknown>,
  depth = 0,
): SchemaValidationResult {
  if (!Number.isInteger(depth) || depth < 0 || depth > MAX_SCHEMA_DEPTH) {
    return {
      valid: false,
      reason: `Schema nesting depth exceeds maximum of ${MAX_SCHEMA_DEPTH}.`,
    };
  }

  if (!isPlainObject(schema)) {
    return { valid: false, reason: "Schema must be a JSON object." };
  }

  if (schema.type !== undefined) {
    if (typeof schema.type === "string") {
      if (!matchesSingleType(value, schema.type)) {
        return { valid: false, reason: `Expected type '${schema.type}'.` };
      }
    } else if (
      Array.isArray(schema.type) &&
      schema.type.length > 0 &&
      schema.type.every((item) => typeof item === "string")
    ) {
      if (!schema.type.some((item) => matchesSingleType(value, item))) {
        return {
          valid: false,
          reason: `Expected one of types [${schema.type.join(", ")}].`,
        };
      }
    } else {
      return { valid: false, reason: "Invalid 'type' constraint in schema." };
    }
  }

  if (schema.enum !== undefined) {
    if (!Array.isArray(schema.enum)) {
      return { valid: false, reason: "Invalid 'enum' constraint in schema." };
    }
    if (!schema.enum.some((candidate) => deepEqual(value, candidate))) {
      return { valid: false, reason: "Value is not included in allowed enum values." };
    }
  }

  if (isPlainObject(value)) {
    const objRes = validateObjectConstraints(value, schema, depth);
    if (!objRes.valid) {
      return objRes;
    }
  }

  if (Array.isArray(value) && schema.items !== undefined) {
    if (!isPlainObject(schema.items)) {
      return { valid: false, reason: "Invalid 'items' definition in schema." };
    }
    for (let i = 0; i < value.length; i += 1) {
      const result = validateJsonAgainstSchema(value[i], schema.items, depth + 1);
      if (!result.valid) {
        return { valid: false, reason: `Item [${i}]: ${result.reason}` };
      }
    }
  }

  return { valid: true };
}

/**
 * Extracts the JSON Schema object from an OpenAI `response_format` payload
 * (`{ type: "json_schema", json_schema: { schema: { ... } } }`).
 */
export function extractJsonSchemaFromResponseFormat(
  responseFormat: unknown,
): Record<string, unknown> | null {
  if (!isPlainObject(responseFormat) || responseFormat.type !== "json_schema") {
    return null;
  }
  const jsonSchema = responseFormat.json_schema;
  if (!isPlainObject(jsonSchema) || !isPlainObject(jsonSchema.schema)) {
    return null;
  }
  return jsonSchema.schema;
}

/**
 * Computes a 64-char lowercase SHA-256 hex digest of `"none"` when `schema` is
 * `null`, or of the canonicalized deterministic JSON representation of `schema`.
 */
export async function computeSchemaHash(
  schema: Record<string, unknown> | null,
): Promise<string> {
  if (schema === null) {
    return NONE_SCHEMA_HASH;
  }
  const canonical = serializeDeterministicJson(schema);
  const digest = await crypto.subtle.digest(
    "SHA-256",
    TEXT_ENCODER.encode(canonical),
  );
  return bytesToHex(new Uint8Array(digest));
}

/**
 * Computes a deterministic hash over `response_format`: hashes the extracted
 * JSON schema when `type === "json_schema"`, hashes the full normalized
 * `response_format` object when any other plain object (e.g. `json_object`),
 * or returns memoized `NONE_SCHEMA_HASH` when absent.
 */
export async function computeResponseFormatHash(
  responseFormat: unknown,
): Promise<string> {
  if (responseFormat === null || responseFormat === undefined) {
    return NONE_SCHEMA_HASH;
  }
  const schema = extractJsonSchemaFromResponseFormat(responseFormat);
  if (schema !== null) {
    return computeSchemaHash(schema);
  }
  if (isPlainObject(responseFormat)) {
    return computeSchemaHash(responseFormat);
  }
  return NONE_SCHEMA_HASH;
}
