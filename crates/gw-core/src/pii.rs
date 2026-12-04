use regex::Regex;
use std::borrow::Cow;
use std::sync::LazyLock;

static RE_BEARER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=:-]{6,}").expect("valid regex"));

static RE_API_KEY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\b(?:(?:gw_live|gsk|sk|pk|gem|mis)_[A-Za-z0-9_-]{6,}|sk-[A-Za-z0-9_-]{8,}|pk-lf-[A-Za-z0-9_-]{6,}|AIza[0-9A-Za-z_-]{10,}|nvapi-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|csk-[A-Za-z0-9_-]{8,}|AQ\.[A-Za-z0-9._-]{10,})\b",
    )
    .expect("valid regex")
});

static RE_EMAIL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b").expect("valid regex")
});

static RE_IPV4: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:\d{1,3}\.){3}\d{1,3}\b").expect("valid regex"));

static RE_CARD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(?:\d{16}|\d{4}-\d{4}-\d{4}-\d{4}|\d{4} \d{4} \d{4} \d{4})\b")
        .expect("valid regex")
});

static RE_CCCD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b\d{12}\b").expect("valid regex"));

static RE_VN_PHONE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?P<pre>^|[^\w])(?:\(\+84\)[\s.-]?|\+?84[\s.-]?|0)(?:[35789](?:\d{8}|\d{2}[.\s-]\d{3}[.\s-]\d{3}|\d[.\s-]\d{3}[.\s-]\d{4})|2[48](?:\d{8}|[.\s-]?\d{4}[.\s-]?\d{4}|[.\s-]?\d{3}[.\s-]?\d{3}[.\s-]?\d{2}|[.\s-]?\d{2}[.\s-]?\d{3}[.\s-]?\d{3}))\b",
    )
    .expect("valid regex")
});

static RE_NUM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b\d{9,16}\b").expect("valid regex"));

/// Redacts secrets and PII (Bearer tokens, API keys, emails, IPv4 addresses,
/// 16-digit cards, Vietnamese mobile/landline phone numbers, 12-digit CCCD IDs,
/// and 9-16 digit CMND/numeric identifiers) without corrupting normal
/// Vietnamese prose.
pub fn scrub_pii(input: &str) -> String {
    let mut s: Cow<'_, str> = Cow::Borrowed(input);

    if RE_BEARER.is_match(&s) {
        s = Cow::Owned(
            RE_BEARER
                .replace_all(&s, "Bearer [REDACTED_TOKEN]")
                .into_owned(),
        );
    }
    if RE_API_KEY.is_match(&s) {
        s = Cow::Owned(
            RE_API_KEY
                .replace_all(&s, "[REDACTED_API_KEY]")
                .into_owned(),
        );
    }
    if RE_EMAIL.is_match(&s) {
        s = Cow::Owned(RE_EMAIL.replace_all(&s, "[REDACTED_EMAIL]").into_owned());
    }
    if RE_IPV4.is_match(&s) {
        s = Cow::Owned(RE_IPV4.replace_all(&s, "[REDACTED_IP]").into_owned());
    }
    if RE_CARD.is_match(&s) {
        s = Cow::Owned(RE_CARD.replace_all(&s, "[REDACTED_CARD]").into_owned());
    }
    if RE_VN_PHONE.is_match(&s) {
        s = Cow::Owned(
            RE_VN_PHONE
                .replace_all(&s, "${pre}[REDACTED_PHONE]")
                .into_owned(),
        );
    }
    if RE_CCCD.is_match(&s) {
        s = Cow::Owned(RE_CCCD.replace_all(&s, "[REDACTED_CCCD]").into_owned());
    }
    if RE_NUM.is_match(&s) {
        s = Cow::Owned(RE_NUM.replace_all(&s, "[REDACTED_NUM]").into_owned());
    }

    s.into_owned()
}
