use regex::{NoExpand, Regex, RegexSet};
use std::borrow::Cow;
use std::sync::LazyLock;

const PAT_BEARER: &str = r"(?i)\bBearer\s+[A-Za-z0-9._~+/=:-]{6,}";
const PAT_API_KEY: &str = r"\b(?:(?:gw_live|gsk|sk|pk|gem|mis)_[A-Za-z0-9_-]{6,}|sk-[A-Za-z0-9_-]{8,}|pk-lf-[A-Za-z0-9_-]{6,}|AIza[0-9A-Za-z_-]{10,}|nvapi-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|csk-[A-Za-z0-9_-]{8,}|AQ\.[A-Za-z0-9._-]{10,})\b";
const PAT_EMAIL: &str = r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b";
const PAT_IPV4: &str = r"\b(?:\d{1,3}\.){3}\d{1,3}\b";
const PAT_CARD: &str = r"\b(?:\d{16}|\d{4}-\d{4}-\d{4}-\d{4}|\d{4} \d{4} \d{4} \d{4})\b";
const PAT_VN_PHONE: &str = r"(?P<pre>^|[^\w])(?:\(\+84\)[\s.-]?|\+?84[\s.-]?|0)(?:[35789](?:\d{8}|\d{2}[.\s-]\d{3}[.\s-]\d{3}|\d[.\s-]\d{3}[.\s-]\d{4})|2[48](?:\d{8}|[.\s-]?\d{4}[.\s-]?\d{4}|[.\s-]?\d{3}[.\s-]?\d{3}[.\s-]?\d{2}|[.\s-]?\d{2}[.\s-]?\d{3}[.\s-]?\d{3}))\b";
const PAT_CCCD: &str = r"\b\d{12}\b";
const PAT_NUM: &str = r"\b\d{9,16}\b";

static PII_SET: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new([
        PAT_BEARER,
        PAT_API_KEY,
        PAT_EMAIL,
        PAT_IPV4,
        PAT_CARD,
        PAT_VN_PHONE,
        PAT_CCCD,
        PAT_NUM,
    ])
    .expect("valid regex set")
});

static RE_BEARER: LazyLock<Regex> = LazyLock::new(|| Regex::new(PAT_BEARER).expect("valid regex"));

static RE_API_KEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(PAT_API_KEY).expect("valid regex"));

static RE_EMAIL: LazyLock<Regex> = LazyLock::new(|| Regex::new(PAT_EMAIL).expect("valid regex"));

static RE_IPV4: LazyLock<Regex> = LazyLock::new(|| Regex::new(PAT_IPV4).expect("valid regex"));

static RE_CARD: LazyLock<Regex> = LazyLock::new(|| Regex::new(PAT_CARD).expect("valid regex"));

static RE_VN_PHONE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(PAT_VN_PHONE).expect("valid regex"));

static RE_CCCD: LazyLock<Regex> = LazyLock::new(|| Regex::new(PAT_CCCD).expect("valid regex"));

static RE_NUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(PAT_NUM).expect("valid regex"));

/// Redacts secrets and PII without allocating when `input` contains no sensitive matches.
pub fn scrub_pii_cow<'a>(input: &'a str) -> Cow<'a, str> {
    let matches = PII_SET.matches(input);
    if !matches.matched_any() {
        return Cow::Borrowed(input);
    }

    let mut s: Cow<'a, str> = Cow::Borrowed(input);

    if matches.matched(0)
        && let Cow::Owned(next) = RE_BEARER.replace_all(&s, NoExpand("Bearer [REDACTED_TOKEN]"))
    {
        s = Cow::Owned(next);
    }
    if matches.matched(1)
        && let Cow::Owned(next) = RE_API_KEY.replace_all(&s, NoExpand("[REDACTED_API_KEY]"))
    {
        s = Cow::Owned(next);
    }
    if matches.matched(2)
        && let Cow::Owned(next) = RE_EMAIL.replace_all(&s, NoExpand("[REDACTED_EMAIL]"))
    {
        s = Cow::Owned(next);
    }
    if matches.matched(3)
        && let Cow::Owned(next) = RE_IPV4.replace_all(&s, NoExpand("[REDACTED_IP]"))
    {
        s = Cow::Owned(next);
    }
    if matches.matched(4)
        && let Cow::Owned(next) = RE_CARD.replace_all(&s, NoExpand("[REDACTED_CARD]"))
    {
        s = Cow::Owned(next);
    }
    if matches.matched(5)
        && let Cow::Owned(next) = RE_VN_PHONE.replace_all(&s, "${pre}[REDACTED_PHONE]")
    {
        s = Cow::Owned(next);
    }
    if matches.matched(6)
        && let Cow::Owned(next) = RE_CCCD.replace_all(&s, NoExpand("[REDACTED_CCCD]"))
    {
        s = Cow::Owned(next);
    }
    if matches.matched(7)
        && let Cow::Owned(next) = RE_NUM.replace_all(&s, NoExpand("[REDACTED_NUM]"))
    {
        s = Cow::Owned(next);
    }

    s
}

/// Redacts secrets and PII (Bearer tokens, API keys, emails, IPv4 addresses,
/// 16-digit cards, Vietnamese mobile/landline phone numbers, 12-digit CCCD IDs,
/// and 9-16 digit CMND/numeric identifiers) without corrupting normal
/// Vietnamese prose.
pub fn scrub_pii(input: &str) -> String {
    scrub_pii_cow(input).into_owned()
}
