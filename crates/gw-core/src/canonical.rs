use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};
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

fn normalize_f64(f: f64) -> Result<Number, CoreError> {
    if !f.is_finite() {
        return Err(CoreError::NonFiniteNumber);
    }
    if f == 0.0 {
        return Ok(Number::from(0));
    }
    // Match JavaScript JSON.stringify: integral values within IEEE-754 safe integer
    // range serialize without a trailing `.0`.
    if f.fract() == 0.0 && (-9_007_199_254_740_992.0..=9_007_199_254_740_992.0).contains(&f) {
        return Ok(Number::from(f as i64));
    }
    Number::from_f64(f).ok_or(CoreError::NonFiniteNumber)
}

#[inline]
fn write_bytes<W: Write>(w: &mut W, bytes: &[u8]) -> Result<(), CoreError> {
    w.write_all(bytes).map_err(serde_json::Error::io)?;
    Ok(())
}

fn write_opt_str<W: Write>(w: &mut W, opt: Option<&str>) -> Result<(), CoreError> {
    match opt {
        Some(s) => serde_json::to_writer(&mut *w, normalize_nfc_cow(s).as_ref())?,
        None => write_bytes(w, b"null")?,
    }
    Ok(())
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
                normalize_f64(f).map(|_| ())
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
        Value::String(s) => {
            serde_json::to_writer(&mut *w, normalize_nfc_cow(s).as_ref())?;
            Ok(())
        }
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                serde_json::to_writer(&mut *w, n)?;
                Ok(())
            } else if let Some(f) = n.as_f64() {
                let norm = normalize_f64(f)?;
                serde_json::to_writer(&mut *w, &norm)?;
                Ok(())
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
                    serde_json::to_writer(&mut *w, k.as_str())?;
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
                    serde_json::to_writer(&mut *w, k.as_ref())?;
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
        Some(n) => serde_json::to_writer(&mut w, &n)?,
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
        Some(t) => {
            let num = normalize_f64(t)?;
            serde_json::to_writer(&mut w, &num)?;
        }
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

struct Sha256Writer {
    hasher: Sha256,
    buf: [u8; 4096],
    len: usize,
}

impl Sha256Writer {
    fn new() -> Self {
        Self {
            hasher: Sha256::new(),
            buf: [0u8; 4096],
            len: 0,
        }
    }

    fn finish(mut self) -> [u8; 32] {
        if self.len > 0 {
            self.hasher.update(&self.buf[..self.len]);
            self.len = 0;
        }
        self.hasher.finalize().into()
    }
}

impl Write for Sha256Writer {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.len + data.len() <= self.buf.len() {
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            self.len += data.len();
        } else {
            if self.len > 0 {
                self.hasher.update(&self.buf[..self.len]);
                self.len = 0;
            }
            if data.len() >= self.buf.len() {
                self.hasher.update(data);
            } else {
                self.buf[..data.len()].copy_from_slice(data);
                self.len = data.len();
            }
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.len > 0 {
            self.hasher.update(&self.buf[..self.len]);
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

/// Computes the lowercase SHA-256 hex digest directly from a zero-copy view
/// without allocating the intermediate JSON string.
pub fn canonical_cache_key_ref(input: &CanonicalCacheInputView<'_>) -> Result<String, CoreError> {
    let mut writer = Sha256Writer::new();
    write_canonical_json(&mut writer, input)?;
    Ok(hex::encode(writer.finish()))
}

/// Computes the lowercase SHA-256 hex digest of the canonical cache JSON.
pub fn canonical_cache_key(input: &CanonicalCacheInput) -> Result<String, CoreError> {
    canonical_cache_key_ref(&input.as_view())
}
