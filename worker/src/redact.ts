const MAX_REDACT_DEPTH = 32;

/**
 * Redacts Bearer credentials and common LLM/gateway API key prefixes from
 * error strings, logs, and user text without mutating unrelated tokens.
 */
export function redactSecrets(text: string): string {
  return text
    .replace(
      /\bBearer\s+[A-Za-z0-9._~+/=:-]{6,}(?=\s|$|["'\\,;\)\}\]>])/gi,
      "Bearer [REDACTED]",
    )
    .replace(
      /\b(?:gw_live|gsk|sk|pk|gem|mis|pxy)_[A-Za-z0-9_-]{6,}/g,
      "[REDACTED_KEY]",
    )
    .replace(/\b(?:sk|pk)-lf-[A-Za-z0-9_-]{6,}/g, "[REDACTED_KEY]")
    .replace(/\bsk-[A-Za-z0-9_-]{8,}/g, "[REDACTED_KEY]")
    .replace(/\bAIza[A-Za-z0-9_-]{10,}/g, "[REDACTED_KEY]")
    .replace(/\bAQ\.[A-Za-z0-9._-]{10,}/g, "[REDACTED_KEY]")
    .replace(/\bnvapi-[A-Za-z0-9_-]{8,}/g, "[REDACTED_KEY]")
    .replace(/\bhf_[A-Za-z0-9]{8,}/g, "[REDACTED_KEY]")
    .replace(/\bcsk-[A-Za-z0-9_-]{8,}/g, "[REDACTED_KEY]")
    .replace(/\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]{8,}/g, "[REDACTED_JWT]");
}

/**
 * Redacts both secrets and common PII (emails, IPv4 addresses, Vietnamese
 * mobile/landline phone numbers, formatted 16-digit cards, and 9-16 digit
 * numeric identifiers) for flywheel storage and telemetry.
 */
export function redactPiiText(text: string): string {
  return redactSecrets(text)
    .replace(
      /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g,
      "[REDACTED_EMAIL]",
    )
    .replace(
      /(?<!\w)(?:\+?84|\(\+84\)|0)[-\s.]?[35789](?:\d{8}|\d{2}[.\s-]\d{3}[.\s-]\d{3}|\d[.\s-]\d{3}[.\s-]\d{4})\b/g,
      "[REDACTED_PHONE]",
    )
    .replace(
      /(?<!\w)(?:\+?84|\(\+84\)|0)[-\s.]?(?:24|28)[-\s.]?(?:\d{8}|\d{4}[.\s-]\d{4}|\d{3}[.\s-]\d{3}[.\s-]\d{2}|\d{2}[.\s-]\d{3}[.\s-]\d{3})\b/g,
      "[REDACTED_PHONE]",
    )
    .replace(/(?<!\w)(?:\+84|0)\d{8,10}\b/g, "[REDACTED_PHONE]")
    .replace(/\b(?:\d{1,3}\.){3}\d{1,3}\b/g, "[REDACTED_IP]")
    .replace(/\b\d{4}(?:[-\s]\d{4}){3}\b/g, "[REDACTED_CARD]")
    .replace(/\b\d{9,16}\b/g, "[REDACTED_NUM]");
}

/**
 * Recursively redacts PII inside JSON string values while preserving JSON
 * structure and non-string primitives (such as numeric fields).
 */
export function redactPiiJsonValue(value: unknown, depth = 0): unknown {
  if (depth > MAX_REDACT_DEPTH) {
    return "[REDACTED_DEPTH]";
  }
  if (typeof value === "string") {
    return redactPiiText(value);
  }
  if (Array.isArray(value)) {
    return value.map((item) => redactPiiJsonValue(item, depth + 1));
  }
  if (typeof value === "object" && value !== null) {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = redactPiiJsonValue(v, depth + 1);
    }
    return out;
  }
  return value;
}
