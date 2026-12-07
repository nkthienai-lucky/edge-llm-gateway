const MAX_REDACT_DEPTH = 32;

const BEARER_RE = /\bBearer\s+[A-Za-z0-9._~+/=:-]{6,}/gi;
const BEARER_CHECK_RE = /bearer/i;
const PREFIX_UNDERSCORE_KEY_RE = /\b(?:gw_live|gsk|sk|pk|gem|mis|pxy)_[A-Za-z0-9_-]{6,}/g;
const LF_KEY_RE = /\b(?:sk|pk)-lf-[A-Za-z0-9_-]{6,}/g;
const SK_DASH_KEY_RE = /\bsk-[A-Za-z0-9_-]{8,}/g;
const AIZA_KEY_RE = /\bAIza[A-Za-z0-9_-]{10,}/g;
const AQ_KEY_RE = /\bAQ\.[A-Za-z0-9._-]{10,}/g;
const NVAPI_KEY_RE = /\bnvapi-[A-Za-z0-9_-]{8,}/g;
const HF_KEY_RE = /\bhf_[A-Za-z0-9]{8,}/g;
const CSK_KEY_RE = /\bcsk-[A-Za-z0-9_-]{8,}/g;
const JWT_RE = /\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]{8,}/g;

const HAS_DIGIT_RE = /\d/;
const EMAIL_RE =
  /(?<![a-zA-Z0-9._%+-])[a-zA-Z0-9._%+-]+@(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}/g;
const VN_MOBILE_RE =
  /(?<!\w)(?:\+?84|\(\+84\)|0)[-\s.]?[35789](?:\d{8}|\d{2}[.\s-]\d{3}[.\s-]\d{3}|\d[.\s-]\d{3}[.\s-]\d{4})\b/g;
const VN_LANDLINE_RE =
  /(?<!\w)(?:\+?84|\(\+84\)|0)[-\s.]?(?:24|28)[-\s.]?(?:\d{8}|\d{4}[.\s-]\d{4}|\d{3}[.\s-]\d{3}[.\s-]\d{2}|\d{2}[.\s-]\d{3}[.\s-]\d{3})\b/g;
const VN_PLAIN_PHONE_RE = /(?<!\w)(?:\+84|0)\d{8,10}\b/g;
const IPV4_RE = /\b(?:\d{1,3}\.){3}\d{1,3}\b/g;
const CARD_RE = /\b\d{4}(?:[-\s]\d{4}){3}\b/g;
const NUM_9_16_RE = /\b\d{9,16}\b/g;

/**
 * Redacts Bearer credentials and common LLM/gateway API key prefixes from
 * error strings, logs, and user text without mutating unrelated tokens.
 */
export function redactSecrets(text: string): string {
  if (text.length < 9) {
    return text;
  }
  const hasBearer =
    text.indexOf("Bearer") !== -1 ||
    text.indexOf("bearer") !== -1 ||
    ((text.indexOf("B") !== -1 || text.indexOf("b") !== -1) &&
      BEARER_CHECK_RE.test(text));
  const hasUnderscoreKey =
    text.indexOf("gsk_") !== -1 ||
    text.indexOf("sk_") !== -1 ||
    text.indexOf("pk_") !== -1 ||
    text.indexOf("gw_live_") !== -1 ||
    text.indexOf("gem_") !== -1 ||
    text.indexOf("mis_") !== -1 ||
    text.indexOf("pxy_") !== -1;
  const hasHf = text.indexOf("hf_") !== -1;
  const hasSkDash = text.indexOf("sk-") !== -1;
  const hasPkLf = text.indexOf("pk-lf-") !== -1;
  const hasNvapi = text.indexOf("nvapi-") !== -1;
  const hasCsk = text.indexOf("csk-") !== -1;
  const hasAIza = text.indexOf("AIza") !== -1;
  const hasAq = text.indexOf("AQ.") !== -1;
  const hasEyj = text.indexOf("eyJ") !== -1;

  if (
    !hasBearer &&
    !hasUnderscoreKey &&
    !hasHf &&
    !hasSkDash &&
    !hasPkLf &&
    !hasNvapi &&
    !hasCsk &&
    !hasAIza &&
    !hasAq &&
    !hasEyj
  ) {
    return text;
  }

  let out = text;
  if (hasBearer) {
    out = out.replace(BEARER_RE, "Bearer [REDACTED]");
  }
  if (hasUnderscoreKey) {
    out = out.replace(PREFIX_UNDERSCORE_KEY_RE, "[REDACTED_KEY]");
  }
  if (hasSkDash || hasPkLf) {
    out = out.replace(LF_KEY_RE, "[REDACTED_KEY]");
  }
  if (hasSkDash) {
    out = out.replace(SK_DASH_KEY_RE, "[REDACTED_KEY]");
  }
  if (hasAIza) {
    out = out.replace(AIZA_KEY_RE, "[REDACTED_KEY]");
  }
  if (hasAq) {
    out = out.replace(AQ_KEY_RE, "[REDACTED_KEY]");
  }
  if (hasNvapi) {
    out = out.replace(NVAPI_KEY_RE, "[REDACTED_KEY]");
  }
  if (hasHf) {
    out = out.replace(HF_KEY_RE, "[REDACTED_KEY]");
  }
  if (hasCsk) {
    out = out.replace(CSK_KEY_RE, "[REDACTED_KEY]");
  }
  if (hasEyj) {
    out = out.replace(JWT_RE, "[REDACTED_JWT]");
  }
  return out;
}

/**
 * Redacts both secrets and common PII (emails, IPv4 addresses, Vietnamese
 * mobile/landline phone numbers, formatted 16-digit cards, and 9-16 digit
 * numeric identifiers) for flywheel storage and telemetry.
 */
export function redactPiiText(text: string): string {
  let out = redactSecrets(text);
  const hasAt = out.indexOf("@") !== -1;
  const hasDigit = HAS_DIGIT_RE.test(out);
  if (!hasAt && !hasDigit) {
    return out;
  }

  const hasDot = out.indexOf(".") !== -1;
  if (hasAt && hasDot) {
    out = out.replace(EMAIL_RE, "[REDACTED_EMAIL]");
  }
  if (hasDigit) {
    if (out.indexOf("0") !== -1 || out.indexOf("84") !== -1) {
      out = out
        .replace(VN_MOBILE_RE, "[REDACTED_PHONE]")
        .replace(VN_LANDLINE_RE, "[REDACTED_PHONE]")
        .replace(VN_PLAIN_PHONE_RE, "[REDACTED_PHONE]");
    }
    if (hasDot) {
      out = out.replace(IPV4_RE, "[REDACTED_IP]");
    }
    out = out
      .replace(CARD_RE, "[REDACTED_CARD]")
      .replace(NUM_9_16_RE, "[REDACTED_NUM]");
  }
  return out;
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
    const out: Record<string, unknown> = Object.create(null) as Record<
      string,
      unknown
    >;
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      const safeKey = redactPiiText(k);
      Object.defineProperty(out, safeKey, {
        value: redactPiiJsonValue(v, depth + 1),
        enumerable: true,
        writable: true,
        configurable: true,
      });
    }
    return out;
  }
  return value;
}
