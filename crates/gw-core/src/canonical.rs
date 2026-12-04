use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use thiserror::Error;
use unicode_normalization::UnicodeNormalization;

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

fn normalize_nfc(s: &str) -> String {
    s.nfc().collect()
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

fn canonicalize_value(val: Value, depth: usize) -> Result<Value, CoreError> {
    if depth > MAX_CANONICAL_DEPTH {
        return Err(CoreError::MaxDepthExceeded);
    }
    match val {
        Value::Null => Ok(Value::Null),
        Value::Bool(b) => Ok(Value::Bool(b)),
        Value::String(s) => Ok(Value::String(normalize_nfc(&s))),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                Ok(Value::Number(n))
            } else if let Some(f) = n.as_f64() {
                Ok(Value::Number(normalize_f64(f)?))
            } else {
                Err(CoreError::NonFiniteNumber)
            }
        }
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(canonicalize_value(item, depth + 1)?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(entries) => {
            // Sort by NFC-normalized key via BTreeMap so ordering is deterministic
            // regardless of serde_json feature flags.
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in entries {
                sorted.insert(normalize_nfc(&k), canonicalize_value(v, depth + 1)?);
            }
            let mut map = Map::new();
            for (k, v) in sorted {
                map.insert(k, v);
            }
            Ok(Value::Object(map))
        }
    }
}

fn opt_string_value(opt: &Option<String>) -> Value {
    match opt {
        Some(s) => Value::String(normalize_nfc(s)),
        None => Value::Null,
    }
}

/// Serializes `CanonicalCacheInput` into its deterministic NFC-normalized,
/// ASCII-key-sorted compact JSON representation.
pub fn canonical_json(input: &CanonicalCacheInput) -> Result<String, CoreError> {
    let messages_val = match &input.messages {
        Some(msgs) => canonicalize_value(Value::Array(msgs.clone()), 0)?,
        None => Value::Null,
    };
    let response_format_val = match &input.response_format {
        Some(v) => canonicalize_value(v.clone(), 0)?,
        None => Value::Null,
    };
    let temperature_val = match input.temperature {
        Some(t) => Value::Number(normalize_f64(t)?),
        None => Value::Null,
    };
    let tool_choice_val = match &input.tool_choice {
        Some(v) => canonicalize_value(v.clone(), 0)?,
        None => Value::Null,
    };
    let tools_val = match &input.tools {
        Some(v) => canonicalize_value(v.clone(), 0)?,
        None => Value::Null,
    };

    let mut top: Map<String, Value> = Map::new();
    top.insert(
        "experiment_variant".to_string(),
        opt_string_value(&input.experiment_variant),
    );
    top.insert(
        "max_tokens".to_string(),
        input
            .max_tokens
            .map_or(Value::Null, |n| Value::Number(Number::from(n))),
    );
    top.insert("messages".to_string(), messages_val);
    top.insert(
        "model_group".to_string(),
        opt_string_value(&input.model_group),
    );
    top.insert(
        "prompt_ref".to_string(),
        opt_string_value(&input.prompt_ref),
    );
    top.insert("response_format".to_string(), response_format_val);
    top.insert(
        "route_mode".to_string(),
        opt_string_value(&input.route_mode),
    );
    top.insert("temperature".to_string(), temperature_val);
    top.insert(
        "tenant_scope".to_string(),
        opt_string_value(&input.tenant_scope),
    );
    top.insert("tool_choice".to_string(), tool_choice_val);
    top.insert("tools".to_string(), tools_val);

    Ok(serde_json::to_string(&Value::Object(top))?)
}

/// Computes the lowercase SHA-256 hex digest of the canonical cache JSON.
pub fn canonical_cache_key(input: &CanonicalCacheInput) -> Result<String, CoreError> {
    let json = canonical_json(input)?;
    let digest = Sha256::digest(json.as_bytes());
    Ok(hex::encode(digest))
}
