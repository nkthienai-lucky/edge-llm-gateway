#[cfg(not(target_arch = "wasm32"))]
use ring::digest::{Context as RingSha256Context, SHA256 as RING_SHA256};
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};
#[cfg(target_arch = "wasm32")]
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Write;
use thiserror::Error;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

/// Maximum JSON nesting depth allowed in canonical cache inputs.
pub const MAX_CANONICAL_DEPTH: usize = 32;

/// Errors produced during canonical cache key computation.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("canonical cache input contains a non-finite floating-point number")]
    NonFiniteNumber,
    #[error("canonical cache input nesting depth exceeds maximum of {MAX_CANONICAL_DEPTH}")]
    MaxDepthExceeded,
    #[error("failed to serialize canonical JSON: {0}")]
    Serialization(#[from] serde_json::Error),
}

/// Canonical cache key input matching the edge TypeScript gateway contract.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CanonicalCacheInput {
    #[serde(default)]
    pub experiment_variant: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub messages: Option<Vec<Value>>,
    #[serde(default)]
    pub model_group: Option<String>,
    #[serde(default)]
    pub prompt_ref: Option<String>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub route_mode: Option<String>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub tenant_scope: Option<String>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub tools: Option<Value>,
}

impl CanonicalCacheInput {
    /// Borrows this owned input as a zero-copy [`CanonicalCacheInputView`].
    pub fn as_view(&self) -> CanonicalCacheInputView<'_> {
        CanonicalCacheInputView {
            experiment_variant: self.experiment_variant.as_deref(),
            max_tokens: self.max_tokens,
            messages: self.messages.as_deref(),
            model_group: self.model_group.as_deref(),
            prompt_ref: self.prompt_ref.as_deref(),
            response_format: self.response_format.as_ref(),
            route_mode: self.route_mode.as_deref(),
            temperature: self.temperature,
            tenant_scope: self.tenant_scope.as_deref(),
            tool_choice: self.tool_choice.as_ref(),
            tools: self.tools.as_ref(),
        }
    }
}

/// Borrowed zero-copy view of canonical cache key inputs.
#[derive(Debug, Clone, Default)]
pub struct CanonicalCacheInputView<'a> {
    pub experiment_variant: Option<&'a str>,
    pub max_tokens: Option<u64>,
    pub messages: Option<&'a [Value]>,
    pub model_group: Option<&'a str>,
    pub prompt_ref: Option<&'a str>,
    pub response_format: Option<&'a Value>,
    pub route_mode: Option<&'a str>,
    pub temperature: Option<f64>,
    pub tenant_scope: Option<&'a str>,
    pub tool_choice: Option<&'a Value>,
    pub tools: Option<&'a Value>,
}

fn normalize_nfc_cow(s: &str) -> Cow<'_, str> {
    if s.is_ascii() || matches!(is_nfc_quick(s.chars()), IsNormalized::Yes) {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(s.nfc().collect())
    }
}

const BB: u8 = b'b';
const TT: u8 = b't';
const NN: u8 = b'n';
const FF: u8 = b'f';
const RR: u8 = b'r';
const QU: u8 = b'"';
const BS: u8 = b'\\';
const UU: u8 = b'u';

#[rustfmt::skip]
static JSON_ESCAPE: [u8; 256] = [
    UU, UU, UU, UU, UU, UU, UU, UU, BB, TT, NN, UU, FF, RR, UU, UU,
    UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU, UU,
     0,  0, QU,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0, BS,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
];

#[inline]
fn write_bytes<W: Write>(w: &mut W, bytes: &[u8]) -> Result<(), CoreError> {
    w.write_all(bytes).map_err(serde_json::Error::io)?;
    Ok(())
}

#[inline]
fn write_json_str<W: Write>(w: &mut W, s: &str) -> Result<(), CoreError> {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    write_bytes(w, b"\"")?;
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        let esc = JSON_ESCAPE[b as usize];
        if esc == 0 {
            continue;
        }
        if idx > start {
            write_bytes(w, &bytes[start..idx])?;
        }
        if esc == UU {
            let seq = [
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX_DIGITS[(b >> 4) as usize],
                HEX_DIGITS[(b & 0x0f) as usize],
            ];
            write_bytes(w, &seq)?;
        } else {
            write_bytes(w, &[b'\\', esc])?;
        }
        start = idx + 1;
    }
    if start < bytes.len() {
        write_bytes(w, &bytes[start..])?;
    }
    write_bytes(w, b"\"")
}

#[inline]
fn write_normalized_f64<W: Write>(w: &mut W, f: f64) -> Result<(), CoreError> {
    if !f.is_finite() {
        return Err(CoreError::NonFiniteNumber);
    }
    if f == 0.0 {
        return write_bytes(w, b"0");
    }
    // Match JavaScript JSON.stringify: integral values within IEEE-754 safe integer
    // range serialize without a trailing `.0`.
    if f.fract() == 0.0 && (-9_007_199_254_740_992.0..=9_007_199_254_740_992.0).contains(&f) {
        let mut buf = itoa::Buffer::new();
        return write_bytes(w, buf.format(f as i64).as_bytes());
    }
    let num = Number::from_f64(f).ok_or(CoreError::NonFiniteNumber)?;
    serde_json::to_writer(&mut *w, &num)?;
    Ok(())
}

#[inline]
fn validate_f64(f: f64) -> Result<(), CoreError> {
    if !f.is_finite() {
        return Err(CoreError::NonFiniteNumber);
    }
    if f == 0.0
        || (f.fract() == 0.0 && (-9_007_199_254_740_992.0..=9_007_199_254_740_992.0).contains(&f))
    {
        return Ok(());
    }
    Number::from_f64(f)
        .ok_or(CoreError::NonFiniteNumber)
        .map(|_| ())
}

#[inline]
fn write_opt_str<W: Write>(w: &mut W, opt: Option<&str>) -> Result<(), CoreError> {
    match opt {
        Some(s) => write_json_str(w, normalize_nfc_cow(s).as_ref()),
        None => write_bytes(w, b"null"),
    }
}

fn validate_canonical_value(val: &Value, depth: usize) -> Result<(), CoreError> {
    if depth > MAX_CANONICAL_DEPTH {
        return Err(CoreError::MaxDepthExceeded);
    }
    match val {
        Value::Null | Value::Bool(_) | Value::String(_) => Ok(()),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                Ok(())
            } else if let Some(f) = n.as_f64() {
                validate_f64(f)
            } else {
                Err(CoreError::NonFiniteNumber)
            }
        }
        Value::Array(items) => {
            for item in items {
                validate_canonical_value(item, depth + 1)?;
            }
            Ok(())
        }
        Value::Object(entries) => {
            for v in entries.values() {
                validate_canonical_value(v, depth + 1)?;
            }
            Ok(())
        }
    }
}

fn write_canonical_array<W: Write>(
    w: &mut W,
    items: &[Value],
    depth: usize,
) -> Result<(), CoreError> {
    if depth > MAX_CANONICAL_DEPTH {
        return Err(CoreError::MaxDepthExceeded);
    }
    write_bytes(w, b"[")?;
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            write_bytes(w, b",")?;
        }
        write_canonical_value(w, item, depth + 1)?;
    }
    write_bytes(w, b"]")
}

fn write_canonical_value<W: Write>(w: &mut W, val: &Value, depth: usize) -> Result<(), CoreError> {
    if depth > MAX_CANONICAL_DEPTH {
        return Err(CoreError::MaxDepthExceeded);
    }
    match val {
        Value::Null => write_bytes(w, b"null"),
        Value::Bool(true) => write_bytes(w, b"true"),
        Value::Bool(false) => write_bytes(w, b"false"),
        Value::String(s) => write_json_str(w, normalize_nfc_cow(s).as_ref()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                let mut buf = itoa::Buffer::new();
                write_bytes(w, buf.format(i).as_bytes())
            } else if let Some(u) = n.as_u64() {
                let mut buf = itoa::Buffer::new();
                write_bytes(w, buf.format(u).as_bytes())
            } else if let Some(f) = n.as_f64() {
                write_normalized_f64(w, f)
            } else {
                Err(CoreError::NonFiniteNumber)
            }
        }
        Value::Array(items) => write_canonical_array(w, items, depth),
        Value::Object(entries) => {
            write_bytes(w, b"{")?;
            let mut all_ascii_sorted = true;
            let mut prev: Option<&str> = None;
            for k in entries.keys() {
                if !k.is_ascii() || prev.is_some_and(|p| p >= k.as_str()) {
                    all_ascii_sorted = false;
                    break;
                }
                prev = Some(k.as_str());
            }

            if all_ascii_sorted {
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        write_bytes(w, b",")?;
                    }
                    write_json_str(w, k.as_str())?;
                    write_bytes(w, b":")?;
                    write_canonical_value(w, v, depth + 1)?;
                }
            } else {
                let mut sorted: BTreeMap<Cow<'_, str>, &Value> = BTreeMap::new();
                for (k, v) in entries {
                    let norm_k = normalize_nfc_cow(k);
                    if let Some(overwritten) = sorted.insert(norm_k, v) {
                        validate_canonical_value(overwritten, depth + 1)?;
                    }
                }
                for (idx, (k, v)) in sorted.iter().enumerate() {
                    if idx > 0 {
                        write_bytes(w, b",")?;
                    }
                    write_json_str(w, k.as_ref())?;
                    write_bytes(w, b":")?;
                    write_canonical_value(w, v, depth + 1)?;
                }
            }
            write_bytes(w, b"}")
        }
    }
}

/// Streams the deterministic NFC-normalized, UTF-8-key-sorted compact JSON
/// representation of `CanonicalCacheInputView` directly to `w`.
pub fn write_canonical_json<W: Write>(
    mut w: W,
    input: &CanonicalCacheInputView<'_>,
) -> Result<(), CoreError> {
    write_bytes(&mut w, b"{\"experiment_variant\":")?;
    write_opt_str(&mut w, input.experiment_variant)?;
    write_bytes(&mut w, b",\"max_tokens\":")?;
    match input.max_tokens {
        Some(n) => {
            let mut buf = itoa::Buffer::new();
            write_bytes(&mut w, buf.format(n).as_bytes())?;
        }
        None => write_bytes(&mut w, b"null")?,
    }
    write_bytes(&mut w, b",\"messages\":")?;
    match input.messages {
        Some(msgs) => write_canonical_array(&mut w, msgs, 0)?,
        None => write_bytes(&mut w, b"null")?,
    }
    write_bytes(&mut w, b",\"model_group\":")?;
    write_opt_str(&mut w, input.model_group)?;
    write_bytes(&mut w, b",\"prompt_ref\":")?;
    write_opt_str(&mut w, input.prompt_ref)?;
    write_bytes(&mut w, b",\"response_format\":")?;
    match input.response_format {
        Some(v) => write_canonical_value(&mut w, v, 0)?,
        None => write_bytes(&mut w, b"null")?,
    }
    write_bytes(&mut w, b",\"route_mode\":")?;
    write_opt_str(&mut w, input.route_mode)?;
    write_bytes(&mut w, b",\"temperature\":")?;
    match input.temperature {
        Some(t) => write_normalized_f64(&mut w, t)?,
        None => write_bytes(&mut w, b"null")?,
    }
    write_bytes(&mut w, b",\"tenant_scope\":")?;
    write_opt_str(&mut w, input.tenant_scope)?;
    write_bytes(&mut w, b",\"tool_choice\":")?;
    match input.tool_choice {
        Some(v) => write_canonical_value(&mut w, v, 0)?,
        None => write_bytes(&mut w, b"null")?,
    }
    write_bytes(&mut w, b",\"tools\":")?;
    match input.tools {
        Some(v) => write_canonical_value(&mut w, v, 0)?,
        None => write_bytes(&mut w, b"null")?,
    }
    write_bytes(&mut w, b"}")?;
    w.flush().map_err(serde_json::Error::io)?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
struct Sha256Writer {
    ctx: RingSha256Context,
    buf: [u8; 512],
    len: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl Sha256Writer {
    #[inline]
    fn new() -> Self {
        Self {
            ctx: RingSha256Context::new(&RING_SHA256),
            buf: [0u8; 512],
            len: 0,
        }
    }

    #[inline]
    fn finish(mut self) -> [u8; 32] {
        if self.len > 0 {
            self.ctx.update(&self.buf[..self.len]);
            self.len = 0;
        }
        let digest = self.ctx.finish();
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_ref());
        out
    }
}

#[cfg(target_arch = "wasm32")]
struct Sha256Writer {
    ctx: Sha256,
    buf: [u8; 512],
    len: usize,
}

#[cfg(target_arch = "wasm32")]
impl Sha256Writer {
    #[inline]
    fn new() -> Self {
        Self {
            ctx: Sha256::new(),
            buf: [0u8; 512],
            len: 0,
        }
    }

    #[inline]
    fn finish(mut self) -> [u8; 32] {
        if self.len > 0 {
            self.ctx.update(&self.buf[..self.len]);
            self.len = 0;
        }
        self.ctx.finalize().into()
    }
}

impl Write for Sha256Writer {
    #[inline]
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.len + data.len() <= self.buf.len() {
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            self.len += data.len();
        } else {
            if self.len > 0 {
                self.ctx.update(&self.buf[..self.len]);
                self.len = 0;
            }
            if data.len() >= self.buf.len() {
                self.ctx.update(data);
            } else {
                self.buf[..data.len()].copy_from_slice(data);
                self.len = data.len();
            }
        }
        Ok(data.len())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        if self.len > 0 {
            self.ctx.update(&self.buf[..self.len]);
            self.len = 0;
        }
        Ok(())
    }
}

/// Serializes `CanonicalCacheInput` into its deterministic NFC-normalized,
/// ASCII-key-sorted compact JSON representation.
pub fn canonical_json(input: &CanonicalCacheInput) -> Result<String, CoreError> {
    let mut buf = Vec::with_capacity(512);
    write_canonical_json(&mut buf, &input.as_view())?;
    Ok(String::from_utf8(buf).expect("canonical JSON is valid UTF-8"))
}

/// Computes the raw 32-byte SHA-256 digest directly from a zero-copy view
/// without allocating the intermediate JSON or hex string.
pub fn canonical_cache_key_digest_ref(
    input: &CanonicalCacheInputView<'_>,
) -> Result<[u8; 32], CoreError> {
    let mut writer = Sha256Writer::new();
    write_canonical_json(&mut writer, input)?;
    Ok(writer.finish())
}

/// Computes the lowercase SHA-256 hex digest directly from a zero-copy view
/// without allocating the intermediate JSON string.
pub fn canonical_cache_key_ref(input: &CanonicalCacheInputView<'_>) -> Result<String, CoreError> {
    canonical_cache_key_digest_ref(input).map(hex::encode)
}

/// Computes the lowercase SHA-256 hex digest of the canonical cache JSON.
pub fn canonical_cache_key(input: &CanonicalCacheInput) -> Result<String, CoreError> {
    canonical_cache_key_ref(&input.as_view())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_json_str_matches_serde_json_escaping() {
        let mut samples = vec![
            String::new(),
            "hello world".to_string(),
            "quote \" backslash \\ slash /".to_string(),
            "Tiếng Việt: ệ đ ă ô ơ ư".to_string(),
        ];
        let mut all_controls = String::new();
        for b in 0u8..=0x7f {
            all_controls.push(b as char);
        }
        samples.push(all_controls);

        for s in samples {
            let mut buf = Vec::new();
            write_json_str(&mut buf, &s).unwrap();
            let got = String::from_utf8(buf).unwrap();
            let expected = serde_json::to_string(&s).unwrap();
            assert_eq!(got, expected, "mismatch for string {s:?}");
        }
    }
}
