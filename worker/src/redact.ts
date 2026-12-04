/**
 * Redacts Bearer credentials and common LLM/gateway API key prefixes from
 * error strings, logs, and user text without mutating unrelated tokens.
 */
export function redactSecrets(text: string): string {
  return text
    .replace(
      /\bBearer\s+[A-Za-z0-9._+/=:-]{6,}(?=\s|$|["',;\)\]])/gi,
      "Bearer [REDACTED]",
    )
    .replace(/\b(?:gw_live|gsk|sk|pk|gem|mis)_[A-Za-z0-9_-]{6,}/g, "[REDACTED_KEY]")
    .replace(/\bsk-[A-Za-z0-9_-]{8,}/g, "[REDACTED_KEY]")
    .replace(/\bAIza[A-Za-z0-9_-]{10,}/g, "[REDACTED_KEY]")
    .replace(/\bAQ\.[A-Za-z0-9._-]{10,}/g, "[REDACTED_KEY]")
    .replace(/\bnvapi-[A-Za-z0-9_-]{8,}/g, "[REDACTED_KEY]")
    .replace(/\bhf_[A-Za-z0-9]{8,}/g, "[REDACTED_KEY]")
    .replace(/\bcsk-[A-Za-z0-9_-]{8,}/g, "[REDACTED_KEY]");
}

/**
 * Redacts both secrets and common PII (emails, IPv4 addresses, Vietnamese
 * phone numbers, and 9-16 digit numeric identifiers) for flywheel storage.
 */
export function redactPiiText(text: string): string {
  return redactSecrets(text)
    .replace(
      /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g,
      "[REDACTED_EMAIL]",
    )
    .replace(/\b(?:\d{1,3}\.){3}\d{1,3}\b/g, "[REDACTED_IP]")
    .replace(/(?:\+84|0)\d{8,10}\b/g, "[REDACTED_PHONE]")
    .replace(/\b\d{9,16}\b/g, "[REDACTED_NUM]");
}
