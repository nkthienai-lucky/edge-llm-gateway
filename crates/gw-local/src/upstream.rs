use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use gw_core::scrub_pii;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use unicode_normalization::UnicodeNormalization;
use url::Url;

use crate::AppState;
use crate::auth::{AuthContext, GatewayError};
use crate::db::{
    CachedCompletion, DEFAULT_EXACT_CACHE_TTL_SEC, MAX_CACHE_RESPONSE_BYTES, TelemetryInput,
    store_exact_cache, unix_now_sec, write_telemetry_best_effort,
};

const MAX_SCHEMA_DEPTH: usize = 16;
const MAX_UPSTREAM_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

const OPENAI_CHAT_FIELDS: &[&str] = &[
    "messages",
    "temperature",
    "top_p",
    "n",
    "stream",
    "stream_options",
    "stop",
    "max_tokens",
    "max_completion_tokens",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "user",
    "seed",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
];

fn is_loopback_host(host: &str) -> bool {
    let clean = host
        .trim_end_matches('.')
        .trim_start_matches('[')
        .trim_end_matches(']');
    if clean.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = clean.parse::<IpAddr>() {
        return ip.is_loopback();
    }
    false
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    if a == 0 || a == 10 || a == 127 || a >= 224 {
        return true;
    }
    if a == 100 && (64..=127).contains(&b) {
        return true;
    }
    if a == 169 && b == 254 {
        return true;
    }
    if a == 172 && (16..=31).contains(&b) {
        return true;
    }
    if a == 192 && b == 168 {
        return true;
    }
    false
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_blocked_ipv4(mapped);
    }
    if let Some(compat) = ip.to_ipv4() {
        return is_blocked_ipv4(compat);
    }
    let [g0, g1, g2, g3, g4, g5, g6, g7] = ip.segments();
    if g0 == 0
        && g1 == 0
        && g2 == 0
        && g3 == 0
        && g4 == 0
        && g5 == 0
        && g6 == 0
        && (g7 == 0 || g7 == 1)
    {
        return true;
    }
    if (g0 & 0xfe00) == 0xfc00 {
        return true;
    }
    if (g0 & 0xffc0) == 0xfe80 || (g0 & 0xffc0) == 0xfec0 {
        return true;
    }
    if (g0 & 0xff00) == 0xff00 {
        return true;
    }
    if g0 == 0x2002 || (g0 == 0x2001 && g1 == 0x0000) {
        return true;
    }
    if g0 == 0x0100 && g1 == 0 && g2 == 0 && g3 == 0 {
        return true;
    }
    if g0 == 0x0064 && g1 == 0xff9b && ((g2 == 0 && g3 == 0 && g4 == 0 && g5 == 0) || g2 == 0x0001)
    {
        return true;
    }
    false
}

/// Validates local/remote LLM upstream URLs against SSRF:
/// loopback (`localhost`, `127.0.0.0/8`, `::1`) may use `http://` or `https://`;
/// any non-loopback host must use `https://` and non-private/non-internal IP ranges.
pub fn validate_local_upstream_url(raw_url: &str) -> Result<Url, GatewayError> {
    let parsed = Url::parse(raw_url.trim())
        .map_err(|_| GatewayError::bad_request("Invalid LOCAL_LLM_BASE_URL."))?;

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(GatewayError::bad_request(
            "Upstream URL must not contain embedded credentials.",
        ));
    }

    let host = parsed
        .host_str()
        .ok_or_else(|| GatewayError::bad_request("Upstream URL must include a host."))?;

    if is_loopback_host(host) {
        if parsed.scheme() != "http" && parsed.scheme() != "https" {
            return Err(GatewayError::bad_request(
                "Loopback upstream URL must use HTTP or HTTPS.",
            ));
        }
        return Ok(parsed);
    }

    if parsed.scheme() != "https" {
        return Err(GatewayError::bad_request(
            "Non-loopback upstream URL must use HTTPS.",
        ));
    }

    let clean_host = host
        .trim_end_matches('.')
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();

    if clean_host.is_empty()
        || clean_host == "localhost"
        || clean_host.ends_with(".localhost")
        || clean_host.ends_with(".local")
        || clean_host.ends_with(".internal")
        || clean_host.contains('%')
    {
        return Err(GatewayError::bad_request(
            "Upstream URL points to a blocked local or internal host.",
        ));
    }

    if let Ok(ip) = clean_host.parse::<Ipv4Addr>()
        && is_blocked_ipv4(ip)
    {
        return Err(GatewayError::bad_request(
            "Upstream URL points to a blocked IPv4 range.",
        ));
    }
    if let Ok(ip) = clean_host.parse::<Ipv6Addr>()
        && is_blocked_ipv6(ip)
    {
        return Err(GatewayError::bad_request(
            "Upstream URL points to a blocked IPv6 range.",
        ));
    }

    Ok(parsed)
}

pub fn resolve_chat_endpoint(base_url: &str) -> Result<Url, GatewayError> {
    let base = base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err(GatewayError::new(
            StatusCode::BAD_GATEWAY,
            "provider_unconfigured",
            "LOCAL_LLM_BASE_URL is not configured.",
        ));
    }
    let full = if base.ends_with("/chat/completions") {
        base.to_string()
    } else if base.ends_with("/v1") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    };
    validate_local_upstream_url(&full)
}

pub fn sanitize_openai_payload(body: &Value, model: &str) -> Value {
    let mut out = Map::new();
    out.insert("model".to_string(), Value::String(model.to_string()));
    if let Some(obj) = body.as_object() {
        for &field in OPENAI_CHAT_FIELDS {
            if let Some(val) = obj.get(field)
                && !val.is_null()
            {
                out.insert(field.to_string(), val.clone());
            }
        }
    }
    Value::Object(out)
}

pub fn extract_json_schema_from_response_format(rf: Option<&Value>) -> Option<&Map<String, Value>> {
    let obj = rf?.as_object()?;
    if obj.get("type")?.as_str()? != "json_schema" {
        return None;
    }
    obj.get("json_schema")?
        .as_object()?
        .get("schema")?
        .as_object()
}

fn matches_single_type(val: &Value, expected: &str) -> bool {
    match expected {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "string" => val.is_string(),
        "number" => val.as_f64().is_some_and(f64::is_finite),
        "integer" => {
            val.as_i64().is_some()
                || val.as_u64().is_some()
                || val
                    .as_f64()
                    .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        "array" => val.is_array(),
        "object" => val.is_object(),
        _ => false,
    }
}

fn i64_eq_f64(i: i64, f: f64) -> bool {
    f.is_finite()
        && f.fract() == 0.0
        && (i64::MIN as f64..9_223_372_036_854_775_808.0).contains(&f)
        && (f as i64) == i
}

fn u64_eq_f64(u: u64, f: f64) -> bool {
    f.is_finite()
        && f.fract() == 0.0
        && (0.0..18_446_744_073_709_551_616.0).contains(&f)
        && (f as u64) == u
}

fn json_numbers_equal(a: &serde_json::Number, b: &serde_json::Number) -> bool {
    if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
        return ia == ib;
    }
    if let (Some(ua), Some(ub)) = (a.as_u64(), b.as_u64()) {
        return ua == ub;
    }
    if let (Some(ia), Some(ub)) = (a.as_i64(), b.as_u64()) {
        return u64::try_from(ia).is_ok_and(|ua| ua == ub);
    }
    if let (Some(ua), Some(ib)) = (a.as_u64(), b.as_i64()) {
        return u64::try_from(ib).is_ok_and(|ub| ua == ub);
    }
    match (a.as_f64(), b.as_f64()) {
        (Some(fa), Some(fb)) if fa.is_finite() && fb.is_finite() => {
            if let Some(ia) = a.as_i64() {
                i64_eq_f64(ia, fb)
            } else if let Some(ib) = b.as_i64() {
                i64_eq_f64(ib, fa)
            } else if let Some(ua) = a.as_u64() {
                u64_eq_f64(ua, fb)
            } else if let Some(ub) = b.as_u64() {
                u64_eq_f64(ub, fa)
            } else {
                fa == fb
            }
        }
        _ => a == b,
    }
}

fn json_enum_values_equal(a: &Value, b: &Value, depth: usize) -> bool {
    if depth > MAX_SCHEMA_DEPTH {
        return false;
    }
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => json_numbers_equal(x, y),
        (Value::String(x), Value::String(y)) => x.nfc().eq(y.nfc()),
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(lx, ly)| json_enum_values_equal(lx, ly, depth + 1))
        }
        (Value::Object(ox), Value::Object(oy)) => {
            ox.len() == oy.len()
                && ox.iter().all(|(k, vx)| {
                    oy.get(k)
                        .is_some_and(|vy| json_enum_values_equal(vx, vy, depth + 1))
                })
        }
        _ => false,
    }
}

/// Subset JSON Schema validator matching `worker/src/schema-check.ts`.
pub fn validate_json_against_schema(
    value: &Value,
    schema: &Map<String, Value>,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(format!(
            "Schema nesting depth exceeds maximum of {MAX_SCHEMA_DEPTH}."
        ));
    }

    if let Some(type_val) = schema.get("type") {
        match type_val {
            Value::String(expected) => {
                if !matches_single_type(value, expected) {
                    return Err(format!("Expected type '{expected}'."));
                }
            }
            Value::Array(items) if !items.is_empty() && items.iter().all(|v| v.is_string()) => {
                let any_ok = items
                    .iter()
                    .filter_map(|v| v.as_str())
                    .any(|t| matches_single_type(value, t));
                if !any_ok {
                    return Err("Value did not match any expected union type.".to_string());
                }
            }
            _ => return Err("Invalid 'type' constraint in schema.".to_string()),
        }
    }

    if let Some(enum_val) = schema.get("enum") {
        let Some(allowed) = enum_val.as_array() else {
            return Err("Invalid 'enum' constraint in schema.".to_string());
        };
        if !allowed
            .iter()
            .any(|cand| json_enum_values_equal(cand, value, depth))
        {
            return Err("Value is not included in allowed enum values.".to_string());
        }
    }

    if let Some(obj) = value.as_object() {
        if let Some(req_val) = schema.get("required") {
            let Some(req_list) = req_val.as_array() else {
                return Err("Invalid 'required' constraint in schema.".to_string());
            };
            for item in req_list {
                let Some(key) = item.as_str() else {
                    return Err("Invalid non-string entry in 'required'.".to_string());
                };
                if !obj.contains_key(key) {
                    return Err(format!("Missing required property '{key}'."));
                }
            }
        }

        let props = match schema.get("properties") {
            Some(Value::Object(map)) => {
                for (prop_key, prop_schema_val) in map {
                    if let Some(prop_val) = obj.get(prop_key) {
                        let Some(prop_schema) = prop_schema_val.as_object() else {
                            return Err(format!("Invalid schema for property '{prop_key}'."));
                        };
                        if let Err(reason) =
                            validate_json_against_schema(prop_val, prop_schema, depth + 1)
                        {
                            return Err(format!("Property '{prop_key}': {reason}"));
                        }
                    }
                }
                Some(map)
            }
            Some(_) => return Err("Invalid 'properties' definition in schema.".to_string()),
            None => None,
        };

        if schema.get("additionalProperties").and_then(Value::as_bool) == Some(false) {
            for key in obj.keys() {
                if props.is_none_or(|p| !p.contains_key(key)) {
                    return Err(format!("Additional property '{key}' is not allowed."));
                }
            }
        }
    }

    if let Some(arr) = value.as_array()
        && let Some(items_val) = schema.get("items")
    {
        let Some(item_schema) = items_val.as_object() else {
            return Err("Invalid 'items' definition in schema.".to_string());
        };
        for (idx, item) in arr.iter().enumerate() {
            if let Err(reason) = validate_json_against_schema(item, item_schema, depth + 1) {
                return Err(format!("Item [{idx}]: {reason}"));
            }
        }
    }

    Ok(())
}

fn validate_completion_against_response_format(
    completion: &Value,
    response_format: Option<&Value>,
) -> bool {
    let Some(schema) = extract_json_schema_from_response_format(response_format) else {
        return true;
    };
    let Some(content) = completion
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
    else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<Value>(content) else {
        return false;
    };
    validate_json_against_schema(&parsed, schema, 0).is_ok()
}

fn extract_usage(val: &Value) -> (i64, i64) {
    let Some(usage) = val.get("usage").and_then(Value::as_object) else {
        return (0, 0);
    };
    let p = usage
        .get("prompt_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    let c = usage
        .get("completion_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    (p, c)
}

fn apply_gw_headers(
    headers: &mut HeaderMap,
    provider: &str,
    model_used: &str,
    cache_status: &str,
    ttft_ms: i64,
    prompt_ref: Option<&str>,
) {
    if let Ok(v) = HeaderValue::from_str(provider) {
        headers.insert("x-gw-provider", v);
    }
    if let Ok(v) = HeaderValue::from_str(model_used) {
        headers.insert("x-gw-model-used", v);
    }
    if let Ok(v) = HeaderValue::from_str(cache_status) {
        headers.insert("x-gw-cache-status", v);
    }
    if let Ok(v) = HeaderValue::from_str(&ttft_ms.max(0).to_string()) {
        headers.insert("x-gw-ttft-ms", v);
    }
    if let Some(pr) = prompt_ref
        && let Ok(v) = HeaderValue::from_str(pr)
    {
        headers.insert("x-gw-prompt-version", v);
    }
}

/// Builds a `200` JSON or synthesized OpenAI SSE response from an L1 `exact_cache` hit.
pub fn build_cache_hit_response(
    cached: &CachedCompletion,
    is_stream: bool,
    request_id: &str,
    ttft_ms: i64,
    prompt_ref: Option<&str>,
) -> Response {
    if !is_stream {
        let mut res = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json; charset=utf-8")
            .body(Body::from(cached.response_json.clone()))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        apply_gw_headers(
            res.headers_mut(),
            "cache",
            &cached.model_used,
            "HIT-L1",
            ttft_ms,
            prompt_ref,
        );
        return res;
    }

    let parsed: Value = serde_json::from_str(&cached.response_json).unwrap_or(json!({}));
    let completion_id = parsed
        .get("id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("chatcmpl-{request_id}"));
    let created_sec = parsed
        .get("created")
        .and_then(Value::as_i64)
        .unwrap_or_else(unix_now_sec);

    let first_choice = parsed
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_object);
    let message = first_choice
        .and_then(|c| c.get("message"))
        .and_then(Value::as_object);
    let raw_tool_calls = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty());
    let finish_reason = first_choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str)
        .unwrap_or(if raw_tool_calls.is_some() {
            "tool_calls"
        } else {
            "stop"
        });

    let mut delta = Map::new();
    let role = message
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        .unwrap_or("assistant");
    delta.insert("role".to_string(), Value::String(role.to_string()));
    if let Some(content) = message.and_then(|m| m.get("content"))
        && !content.is_null()
    {
        delta.insert("content".to_string(), content.clone());
    }
    if let Some(arr) = raw_tool_calls {
        let indexed_calls: Vec<Value> = arr
            .iter()
            .enumerate()
            .map(|(idx, item)| match item.as_object() {
                Some(obj) if !obj.contains_key("index") => {
                    let mut cloned = obj.clone();
                    cloned.insert("index".to_string(), json!(idx));
                    Value::Object(cloned)
                }
                _ => item.clone(),
            })
            .collect();
        delta.insert("tool_calls".to_string(), Value::Array(indexed_calls));
    }

    let chunk1 = json!({
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_sec,
        "model": cached.model_used,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": null }]
    });
    let chunk2 = json!({
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_sec,
        "model": cached.model_used,
        "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }]
    });

    let mut sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\n");
    if let Some(usage) = parsed.get("usage").filter(|u| u.is_object()) {
        let chunk3 = json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_sec,
            "model": cached.model_used,
            "choices": [],
            "usage": usage
        });
        sse.push_str(&format!("data: {chunk3}\n\n"));
    } else if cached.prompt_tokens > 0 || cached.completion_tokens > 0 {
        let chunk3 = json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_sec,
            "model": cached.model_used,
            "choices": [],
            "usage": {
                "prompt_tokens": cached.prompt_tokens,
                "completion_tokens": cached.completion_tokens,
                "total_tokens": cached.prompt_tokens + cached.completion_tokens
            }
        });
        sse.push_str(&format!("data: {chunk3}\n\n"));
    }
    sse.push_str("data: [DONE]\n\n");

    let mut res = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-cache")
        .body(Body::from(sse))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    apply_gw_headers(
        res.headers_mut(),
        "cache",
        &cached.model_used,
        "HIT-L1",
        ttft_ms,
        prompt_ref,
    );
    res
}

fn synthesize_value_for_schema(schema: &Map<String, Value>, depth: usize) -> Value {
    if depth > 4 {
        return Value::Null;
    }
    if let Some(Value::Array(vals)) = schema.get("enum")
        && let Some(first) = vals.first()
    {
        return first.clone();
    }
    let ty = match schema.get("type") {
        Some(Value::String(s)) => s.as_str(),
        Some(Value::Array(arr)) => arr.first().and_then(Value::as_str).unwrap_or("string"),
        _ => "object",
    };
    match ty {
        "string" => Value::String("mock".to_string()),
        "integer" => json!(1),
        "number" => json!(1.0),
        "boolean" => json!(true),
        "null" => Value::Null,
        "array" => {
            if let Some(Value::Object(item_schema)) = schema.get("items") {
                Value::Array(vec![synthesize_value_for_schema(item_schema, depth + 1)])
            } else {
                Value::Array(vec![])
            }
        }
        _ => {
            let mut obj = Map::new();
            if let Some(Value::Object(props)) = schema.get("properties") {
                for (k, v) in props {
                    if let Some(sub) = v.as_object() {
                        obj.insert(k.clone(), synthesize_value_for_schema(sub, depth + 1));
                    }
                }
            }
            Value::Object(obj)
        }
    }
}

fn build_mock_reply_content(body: &Value) -> String {
    if let Some(schema) = extract_json_schema_from_response_format(body.get("response_format")) {
        return serde_json::to_string(&synthesize_value_for_schema(schema, 0))
            .unwrap_or_else(|_| "{}".to_string());
    }
    let last_user = body
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|msgs| {
            msgs.iter()
                .rev()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        })
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("ok");
    let preview: String = last_user.chars().take(64).collect();
    format!("local-mock: {preview}")
}

#[allow(clippy::too_many_arguments)]
pub async fn call_upstream_and_respond(
    state: Arc<AppState>,
    auth: &AuthContext,
    request_id: &str,
    route_mode: &str,
    model_used: &str,
    body: &Value,
    cache_key: &str,
    cache_status: &str,
    allow_cache_write: bool,
    prompt_ref: Option<&str>,
    est_prompt_tokens: i64,
    start: Instant,
) -> Result<Response, GatewayError> {
    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let now_sec = unix_now_sec();

    if state.config.mock_upstream {
        let hit_num = state.upstream_hits.fetch_add(1, Ordering::SeqCst) + 1;
        let reply_text = build_mock_reply_content(body);
        let completion_id = format!("chatcmpl-local-mock-{hit_num}");
        let prompt_tokens = 12i64;
        let completion_tokens = (reply_text.len() as i64 / 4).max(1);
        let completion = json!({
            "id": completion_id,
            "object": "chat.completion",
            "created": now_sec,
            "model": model_used,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": reply_text
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        });
        let response_json = serde_json::to_string(&completion)
            .map_err(|_| GatewayError::internal("Failed to serialize mock completion."))?;

        let total_ms = start.elapsed().as_millis() as i64;
        let valid_schema =
            validate_completion_against_response_format(&completion, body.get("response_format"));

        let _ = state.db.with_conn_gw(|conn| {
            if allow_cache_write && valid_schema && response_json.len() <= MAX_CACHE_RESPONSE_BYTES
            {
                let _ = store_exact_cache(
                    conn,
                    cache_key,
                    &auth.tenant_id,
                    model_used,
                    "local-mock",
                    &response_json,
                    prompt_tokens,
                    completion_tokens,
                    now_sec,
                    DEFAULT_EXACT_CACHE_TTL_SEC,
                );
            }
            write_telemetry_best_effort(
                conn,
                &TelemetryInput {
                    request_id,
                    tenant_id: &auth.tenant_id,
                    api_key_id: &auth.api_key_id,
                    route_mode,
                    provider: "local-mock",
                    model_used,
                    prompt_ref,
                    experiment_ref: None,
                    cache_status,
                    status_code: 200,
                    error_code: None,
                    ttft_ms: Some(total_ms),
                    total_ms,
                    prompt_tokens,
                    completion_tokens,
                    created_at: now_sec,
                },
            );
            Ok(())
        });

        if !is_stream {
            let mut res = Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json; charset=utf-8")
                .body(Body::from(response_json))
                .map_err(|_| GatewayError::internal("Failed to build response."))?;
            apply_gw_headers(
                res.headers_mut(),
                "local-mock",
                model_used,
                cache_status,
                total_ms,
                prompt_ref,
            );
            return Ok(res);
        }

        let chunk1 = json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": now_sec,
            "model": model_used,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant", "content": completion["choices"][0]["message"]["content"] },
                "finish_reason": null
            }]
        });
        let chunk2 = json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": now_sec,
            "model": model_used,
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }]
        });
        let chunk3 = json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": now_sec,
            "model": model_used,
            "choices": [],
            "usage": completion["usage"]
        });
        let sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: {chunk3}\n\ndata: [DONE]\n\n");
        let mut res = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream; charset=utf-8")
            .header("cache-control", "no-cache")
            .body(Body::from(sse))
            .map_err(|_| GatewayError::internal("Failed to build SSE response."))?;
        apply_gw_headers(
            res.headers_mut(),
            "local-mock",
            model_used,
            cache_status,
            total_ms,
            prompt_ref,
        );
        return Ok(res);
    }

    // Live local LLM proxy (e.g. llama-server / Ollama)
    let endpoint = resolve_chat_endpoint(&state.config.llm_base_url)?;
    let sanitized_payload = sanitize_openai_payload(body, model_used);
    state.upstream_hits.fetch_add(1, Ordering::SeqCst);

    let ttft_timeout = Duration::from_millis(state.config.ttft_timeout_ms.max(1));
    let idle_chunk_timeout = Duration::from_millis(state.config.idle_chunk_timeout_ms.max(1));
    let accept_header = if is_stream {
        "text/event-stream"
    } else {
        "application/json"
    };

    if !is_stream {
        let state_ref = &state;
        let bytes = match tokio::time::timeout(ttft_timeout, async {
            let upstream_resp = state_ref
                .http_client
                .post(endpoint)
                .header("content-type", "application/json")
                .header("accept", accept_header)
                .json(&sanitized_payload)
                .send()
                .await
                .map_err(|err| {
                    let safe_msg = scrub_pii(&err.to_string());
                    let (status, status_code, code) = if err.is_timeout() {
                        (StatusCode::GATEWAY_TIMEOUT, 504, "upstream_timeout")
                    } else {
                        (StatusCode::BAD_GATEWAY, 502, "upstream_error")
                    };
                    record_upstream_error(
                        state_ref,
                        auth,
                        request_id,
                        route_mode,
                        model_used,
                        prompt_ref,
                        cache_status,
                        status_code,
                        code,
                        start,
                        now_sec,
                    );
                    GatewayError::new(
                        status,
                        code,
                        format!("Local upstream LLM request failed: {safe_msg}"),
                    )
                })?;

            let status = upstream_resp.status();
            if !status.is_success() {
                let scrubbed = read_bounded_error_preview(upstream_resp).await;
                record_upstream_error(
                    state_ref,
                    auth,
                    request_id,
                    route_mode,
                    model_used,
                    prompt_ref,
                    cache_status,
                    status.as_u16() as i64,
                    "upstream_error",
                    start,
                    now_sec,
                );
                return Err(GatewayError::new(
                    StatusCode::BAD_GATEWAY,
                    "upstream_error",
                    format!(
                        "Local upstream returned HTTP {}: {scrubbed}",
                        status.as_u16()
                    ),
                ));
            }

            read_bounded_upstream_bytes(upstream_resp)
                .await
                .inspect_err(|err| {
                    record_upstream_error(
                        state_ref,
                        auth,
                        request_id,
                        route_mode,
                        model_used,
                        prompt_ref,
                        cache_status,
                        502,
                        err.code,
                        start,
                        now_sec,
                    );
                })
        })
        .await
        {
            Ok(inner) => inner?,
            Err(_elapsed) => {
                record_upstream_error(
                    &state,
                    auth,
                    request_id,
                    route_mode,
                    model_used,
                    prompt_ref,
                    cache_status,
                    504,
                    "upstream_timeout",
                    start,
                    now_sec,
                );
                return Err(GatewayError::new(
                    StatusCode::GATEWAY_TIMEOUT,
                    "upstream_timeout",
                    "Local upstream LLM request timed out.",
                ));
            }
        };

        let text = std::str::from_utf8(&bytes).map_err(|_| {
            record_upstream_error(
                &state,
                auth,
                request_id,
                route_mode,
                model_used,
                prompt_ref,
                cache_status,
                502,
                "upstream_error",
                start,
                now_sec,
            );
            GatewayError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                "Local upstream returned invalid UTF-8.",
            )
        })?;
        let parsed: Value = serde_json::from_str(text).map_err(|_| {
            record_upstream_error(
                &state,
                auth,
                request_id,
                route_mode,
                model_used,
                prompt_ref,
                cache_status,
                502,
                "upstream_error",
                start,
                now_sec,
            );
            GatewayError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                "Local upstream returned malformed JSON.",
            )
        })?;
        let (prompt_tokens, completion_tokens) = extract_usage(&parsed);
        let total_ms = start.elapsed().as_millis() as i64;
        let valid_schema =
            validate_completion_against_response_format(&parsed, body.get("response_format"));

        let _ = state.db.with_conn_gw(|conn| {
            if allow_cache_write && valid_schema && bytes.len() <= MAX_CACHE_RESPONSE_BYTES {
                let _ = store_exact_cache(
                    conn,
                    cache_key,
                    &auth.tenant_id,
                    model_used,
                    "local-llm",
                    text,
                    prompt_tokens,
                    completion_tokens,
                    now_sec,
                    DEFAULT_EXACT_CACHE_TTL_SEC,
                );
            }
            write_telemetry_best_effort(
                conn,
                &TelemetryInput {
                    request_id,
                    tenant_id: &auth.tenant_id,
                    api_key_id: &auth.api_key_id,
                    route_mode,
                    provider: "local-llm",
                    model_used,
                    prompt_ref,
                    experiment_ref: None,
                    cache_status,
                    status_code: 200,
                    error_code: None,
                    ttft_ms: Some(total_ms),
                    total_ms,
                    prompt_tokens,
                    completion_tokens,
                    created_at: now_sec,
                },
            );
            Ok(())
        });

        let mut res = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json; charset=utf-8")
            .body(Body::from(bytes))
            .map_err(|_| GatewayError::internal("Failed to build response."))?;
        apply_gw_headers(
            res.headers_mut(),
            "local-llm",
            model_used,
            cache_status,
            total_ms,
            prompt_ref,
        );
        return Ok(res);
    }

    // Streaming SSE: share one TTFT timeout across .send() and the first non-empty chunk
    let state_ref = &state;
    let (mut stream, first_chunk) = match tokio::time::timeout(ttft_timeout, async {
        let upstream_resp = state_ref
            .http_client
            .post(endpoint)
            .header("content-type", "application/json")
            .header("accept", accept_header)
            .json(&sanitized_payload)
            .send()
            .await
            .map_err(|err| {
                let safe_msg = scrub_pii(&err.to_string());
                let (status, status_code, code) = if err.is_timeout() {
                    (StatusCode::GATEWAY_TIMEOUT, 504, "upstream_timeout")
                } else {
                    (StatusCode::BAD_GATEWAY, 502, "upstream_error")
                };
                record_upstream_error(
                    state_ref,
                    auth,
                    request_id,
                    route_mode,
                    model_used,
                    prompt_ref,
                    cache_status,
                    status_code,
                    code,
                    start,
                    now_sec,
                );
                GatewayError::new(
                    status,
                    code,
                    format!("Local upstream LLM request failed: {safe_msg}"),
                )
            })?;

        let status = upstream_resp.status();
        if !status.is_success() {
            let scrubbed = read_bounded_error_preview(upstream_resp).await;
            record_upstream_error(
                state_ref,
                auth,
                request_id,
                route_mode,
                model_used,
                prompt_ref,
                cache_status,
                status.as_u16() as i64,
                "upstream_error",
                start,
                now_sec,
            );
            return Err(GatewayError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                format!(
                    "Local upstream returned HTTP {}: {scrubbed}",
                    status.as_u16()
                ),
            ));
        }

        let mut stream = upstream_resp.bytes_stream();
        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    if !chunk.is_empty() {
                        return Ok((stream, chunk));
                    }
                }
                Err(err) => {
                    let safe_msg = scrub_pii(&err.to_string());
                    record_upstream_error(
                        state_ref,
                        auth,
                        request_id,
                        route_mode,
                        model_used,
                        prompt_ref,
                        cache_status,
                        502,
                        "upstream_error",
                        start,
                        now_sec,
                    );
                    return Err(GatewayError::new(
                        StatusCode::BAD_GATEWAY,
                        "upstream_error",
                        format!("Local upstream stream failed before first chunk: {safe_msg}"),
                    ));
                }
            }
        }

        record_upstream_error(
            state_ref,
            auth,
            request_id,
            route_mode,
            model_used,
            prompt_ref,
            cache_status,
            502,
            "upstream_error",
            start,
            now_sec,
        );
        Err(GatewayError::new(
            StatusCode::BAD_GATEWAY,
            "upstream_error",
            "Local upstream closed stream without sending any data.",
        ))
    })
    .await
    {
        Ok(inner) => inner?,
        Err(_elapsed) => {
            record_upstream_error(
                &state,
                auth,
                request_id,
                route_mode,
                model_used,
                prompt_ref,
                cache_status,
                504,
                "upstream_timeout",
                start,
                now_sec,
            );
            return Err(GatewayError::new(
                StatusCode::GATEWAY_TIMEOUT,
                "upstream_timeout",
                "Local upstream LLM timed out before first chunk.",
            ));
        }
    };

    // Streaming SSE pass-through with <= 32 KB cache capture
    let ttft_ms = start.elapsed().as_millis() as i64;
    let (tx, rx) = mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(16);

    let state_bg = Arc::clone(&state);
    let tenant_id = auth.tenant_id.clone();
    let api_key_id = auth.api_key_id.clone();
    let request_id_owned = request_id.to_string();
    let route_mode_owned = route_mode.to_string();
    let model_used_owned = model_used.to_string();
    let cache_key_owned = cache_key.to_string();
    let cache_status_owned = cache_status.to_string();
    let prompt_ref_owned = prompt_ref.map(ToOwned::to_owned);
    let response_format_owned = body.get("response_format").cloned();

    tokio::spawn(async move {
        let mut capture = SseCacheCollector::new(allow_cache_write, model_used_owned.clone());
        let mut stream_error_code: Option<&'static str> = None;

        capture.push_bytes(&first_chunk);
        let mut client_open = tx.send(Ok(first_chunk)).await.is_ok();

        while client_open {
            match tokio::time::timeout(idle_chunk_timeout, stream.next()).await {
                Ok(Some(Ok(chunk))) => {
                    capture.push_bytes(&chunk);
                    if tx.send(Ok(chunk)).await.is_err() {
                        client_open = false;
                    }
                }
                Ok(Some(Err(err))) => {
                    stream_error_code = Some("upstream_stream_error");
                    capture.disable_all();
                    let msg = scrub_pii(&err.to_string());
                    let err_event = json!({
                        "error": {
                            "code": "upstream_stream_error",
                            "message": format!("Upstream stream terminated unexpectedly: {msg}"),
                            "type": "gateway_error",
                            "request_id": request_id_owned,
                        }
                    });
                    let _ = tx
                        .send(Ok(axum::body::Bytes::from(format!(
                            "data: {err_event}\n\ndata: [DONE]\n\n"
                        ))))
                        .await;
                    break;
                }
                Ok(None) => break,
                Err(_elapsed) => {
                    stream_error_code = Some("upstream_timeout");
                    capture.disable_all();
                    let err_event = json!({
                        "error": {
                            "code": "upstream_timeout",
                            "message": "Upstream stream timed out waiting for next chunk.",
                            "type": "gateway_error",
                            "request_id": request_id_owned,
                        }
                    });
                    let _ = tx
                        .send(Ok(axum::body::Bytes::from(format!(
                            "data: {err_event}\n\ndata: [DONE]\n\n"
                        ))))
                        .await;
                    break;
                }
            }
        }

        let total_ms = start.elapsed().as_millis() as i64;
        let mut collected = capture.finish();
        if stream_error_code.is_none() && collected.saw_stream_error {
            stream_error_code = Some("upstream_stream_error");
        }
        let ok = stream_error_code.is_none();
        let status_code = if ok {
            200
        } else if stream_error_code == Some("upstream_timeout") {
            504
        } else {
            502
        };
        let (prompt_tokens, completion_tokens) = if ok {
            if collected.prompt_tokens == 0 && collected.completion_tokens == 0 {
                let est_completion = ((collected.output_chars as i64) / 4).max(1);
                (est_prompt_tokens.max(0), est_completion)
            } else {
                (collected.prompt_tokens, collected.completion_tokens)
            }
        } else {
            (0, 0)
        };

        let _ = state_bg.db.with_conn_gw(|conn| {
            if ok
                && let Some(completion_val) = collected.completion.take()
                && validate_completion_against_response_format(
                    &completion_val,
                    response_format_owned.as_ref(),
                )
                && let Ok(json_str) = serde_json::to_string(&completion_val)
                && json_str.len() <= MAX_CACHE_RESPONSE_BYTES
            {
                let _ = store_exact_cache(
                    conn,
                    &cache_key_owned,
                    &tenant_id,
                    &model_used_owned,
                    "local-llm",
                    &json_str,
                    prompt_tokens,
                    completion_tokens,
                    now_sec,
                    DEFAULT_EXACT_CACHE_TTL_SEC,
                );
            }

            write_telemetry_best_effort(
                conn,
                &TelemetryInput {
                    request_id: &request_id_owned,
                    tenant_id: &tenant_id,
                    api_key_id: &api_key_id,
                    route_mode: &route_mode_owned,
                    provider: "local-llm",
                    model_used: &model_used_owned,
                    prompt_ref: prompt_ref_owned.as_deref(),
                    experiment_ref: None,
                    cache_status: &cache_status_owned,
                    status_code,
                    error_code: stream_error_code,
                    ttft_ms: Some(ttft_ms),
                    total_ms,
                    prompt_tokens,
                    completion_tokens,
                    created_at: now_sec,
                },
            );
            Ok(())
        });
    });

    let body_stream = tokio_stream_from_mpsc(rx);
    let mut res = Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(body_stream))
        .map_err(|_| GatewayError::internal("Failed to build SSE stream response."))?;
    apply_gw_headers(
        res.headers_mut(),
        "local-llm",
        model_used,
        cache_status,
        ttft_ms,
        prompt_ref,
    );
    Ok(res)
}

async fn read_bounded_error_preview(resp: reqwest::Response) -> String {
    const MAX_ERR_BYTES: usize = 256;
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::with_capacity(MAX_ERR_BYTES);
    while let Some(chunk_res) = stream.next().await {
        let Ok(chunk) = chunk_res else {
            break;
        };
        let remaining = MAX_ERR_BYTES.saturating_sub(buf.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        buf.extend_from_slice(&chunk[..take]);
        if buf.len() >= MAX_ERR_BYTES {
            break;
        }
    }
    let preview = String::from_utf8_lossy(&buf);
    scrub_pii(&preview)
}

fn tokio_stream_from_mpsc(
    rx: mpsc::Receiver<Result<axum::body::Bytes, std::io::Error>>,
) -> impl futures_util::Stream<Item = Result<axum::body::Bytes, std::io::Error>> + Send + 'static {
    futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    })
}

async fn read_bounded_upstream_bytes(resp: reqwest::Response) -> Result<Vec<u8>, GatewayError> {
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|err| {
            GatewayError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_error",
                format!(
                    "Failed reading upstream response: {}",
                    scrub_pii(&err.to_string())
                ),
            )
        })?;
        if buf.len().saturating_add(chunk.len()) > MAX_UPSTREAM_RESPONSE_BYTES {
            return Err(GatewayError::new(
                StatusCode::BAD_GATEWAY,
                "upstream_response_too_large",
                "Upstream response exceeded maximum allowed size.",
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn record_upstream_error(
    state: &AppState,
    auth: &AuthContext,
    request_id: &str,
    route_mode: &str,
    model_used: &str,
    prompt_ref: Option<&str>,
    cache_status: &str,
    status_code: i64,
    error_code: &str,
    start: Instant,
    now_sec: i64,
) {
    let total_ms = start.elapsed().as_millis() as i64;
    let _ = state.db.with_conn_gw(|conn| {
        write_telemetry_best_effort(
            conn,
            &TelemetryInput {
                request_id,
                tenant_id: &auth.tenant_id,
                api_key_id: &auth.api_key_id,
                route_mode,
                provider: "local-llm",
                model_used,
                prompt_ref,
                experiment_ref: None,
                cache_status,
                status_code,
                error_code: Some(error_code),
                ttft_ms: None,
                total_ms,
                prompt_tokens: 0,
                completion_tokens: 0,
                created_at: now_sec,
            },
        );
        Ok(())
    });
}

#[derive(Default)]
struct CapturedToolCall {
    id: Option<String>,
    call_type: Option<String>,
    name: String,
    arguments: String,
}

struct SseCollectorResult {
    completion: Option<Value>,
    prompt_tokens: i64,
    completion_tokens: i64,
    output_chars: usize,
    saw_stream_error: bool,
}

struct SseCacheCollector {
    cache_enabled: bool,
    parse_enabled: bool,
    pending_utf8: Vec<u8>,
    buffer: String,
    model_used: String,
    completion_id: Option<String>,
    created: Option<i64>,
    role: String,
    content: String,
    tool_calls: BTreeMap<usize, CapturedToolCall>,
    finish_reason: Option<String>,
    captured_bytes: usize,
    output_chars: usize,
    saw_done: bool,
    saw_stream_error: bool,
    prompt_tokens: i64,
    completion_tokens: i64,
}

impl SseCacheCollector {
    fn new(allow_cache_write: bool, model_used: String) -> Self {
        Self {
            cache_enabled: allow_cache_write,
            parse_enabled: true,
            pending_utf8: Vec::new(),
            buffer: String::new(),
            model_used,
            completion_id: None,
            created: None,
            role: "assistant".to_string(),
            content: String::new(),
            tool_calls: BTreeMap::new(),
            finish_reason: None,
            captured_bytes: 0,
            output_chars: 0,
            saw_done: false,
            saw_stream_error: false,
            prompt_tokens: 0,
            completion_tokens: 0,
        }
    }

    fn disable_cache(&mut self) {
        self.cache_enabled = false;
        self.content.clear();
        self.tool_calls.clear();
        self.captured_bytes = 0;
    }

    fn disable_all(&mut self) {
        self.disable_cache();
        self.parse_enabled = false;
        self.pending_utf8.clear();
        self.buffer.clear();
    }

    fn track_captured_bytes(&mut self, len: usize) -> bool {
        if !self.cache_enabled {
            return false;
        }
        self.captured_bytes = self.captured_bytes.saturating_add(len);
        if self.captured_bytes > MAX_CACHE_RESPONSE_BYTES {
            self.disable_cache();
            return false;
        }
        true
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        if !self.parse_enabled || bytes.is_empty() {
            return;
        }
        if self.pending_utf8.len().saturating_add(bytes.len()) > MAX_CACHE_RESPONSE_BYTES * 4 {
            self.disable_all();
            return;
        }

        let owned_buf;
        let slice: &[u8] = if self.pending_utf8.is_empty() {
            bytes
        } else {
            let mut combined = std::mem::take(&mut self.pending_utf8);
            combined.extend_from_slice(bytes);
            owned_buf = combined;
            &owned_buf
        };

        match std::str::from_utf8(slice) {
            Ok(text) => self.push_text(text),
            Err(err) => {
                if err.error_len().is_some() {
                    self.disable_all();
                    return;
                }
                let valid_up_to = err.valid_up_to();
                let trailing = &slice[valid_up_to..];
                if trailing.len() > MAX_CACHE_RESPONSE_BYTES * 4 {
                    self.disable_all();
                    return;
                }
                self.pending_utf8.extend_from_slice(trailing);
                if valid_up_to > 0 {
                    let Ok(valid_str) = std::str::from_utf8(&slice[..valid_up_to]) else {
                        self.disable_all();
                        return;
                    };
                    self.push_text(valid_str);
                }
            }
        }
    }

    fn push_text(&mut self, text: &str) {
        if !self.parse_enabled || text.is_empty() {
            return;
        }
        if self.buffer.len().saturating_add(text.len()) > MAX_CACHE_RESPONSE_BYTES * 4 {
            self.disable_all();
            return;
        }
        self.buffer.push_str(text);
        let frames = self.take_sse_frames(false);
        for frame in frames {
            self.process_frame(&frame);
            if !self.parse_enabled {
                return;
            }
        }
    }

    /// Normalizes `\r\n` and `\r` to `\n` while holding a trailing `\r` across chunks
    /// when not flushing, matching `extractSseFrames` in `worker/src/stream.ts`.
    fn take_sse_frames(&mut self, flush: bool) -> Vec<String> {
        let has_trailing_cr = !flush && self.buffer.ends_with('\r');
        let head = if has_trailing_cr {
            &self.buffer[..self.buffer.len() - 1]
        } else {
            self.buffer.as_str()
        };
        let mut normalized = head.replace("\r\n", "\n").replace('\r', "\n");
        if has_trailing_cr {
            normalized.push('\r');
        }

        if flush {
            self.buffer.clear();
            return normalized
                .split("\n\n")
                .filter(|f| !f.is_empty())
                .map(ToOwned::to_owned)
                .collect();
        }

        let mut frames = Vec::new();
        let mut start = 0;
        while let Some(rel_idx) = normalized[start..].find("\n\n") {
            let end = start + rel_idx;
            if end > start {
                frames.push(normalized[start..end].to_string());
            }
            start = end + 2;
        }
        self.buffer = normalized[start..].to_string();
        frames
    }

    fn process_frame(&mut self, frame: &str) {
        let mut data_lines = Vec::new();
        for line in frame.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
            }
        }
        if data_lines.is_empty() {
            return;
        }

        let joined = data_lines.join("\n");
        let payload = joined.trim();
        if payload.is_empty() {
            return;
        }
        if payload == "[DONE]" {
            self.saw_done = true;
            return;
        }

        let Ok(val) = serde_json::from_str::<Value>(payload) else {
            self.disable_cache();
            return;
        };
        let Some(obj) = val.as_object() else {
            self.disable_cache();
            return;
        };
        if obj.get("error").is_some_and(|v| !v.is_null()) {
            self.saw_stream_error = true;
            self.disable_cache();
            return;
        }

        if let Some(usage) = obj.get("usage").and_then(Value::as_object) {
            if let Some(p) = usage
                .get("prompt_tokens")
                .and_then(Value::as_i64)
                .filter(|&v| v > 0)
            {
                self.prompt_tokens = p;
            }
            if let Some(c) = usage
                .get("completion_tokens")
                .and_then(Value::as_i64)
                .filter(|&v| v > 0)
            {
                self.completion_tokens = c;
            }
        }

        if self.cache_enabled
            && self.completion_id.is_none()
            && let Some(id) = obj
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        {
            self.completion_id = Some(id.to_string());
        }
        if self.cache_enabled
            && self.created.is_none()
            && let Some(created) = obj.get("created").and_then(Value::as_i64)
        {
            self.created = Some(created);
        }

        if let Some(choice) = obj
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(Value::as_object)
        {
            if self.cache_enabled
                && let Some(fr) = choice.get("finish_reason").and_then(Value::as_str)
            {
                self.finish_reason = Some(fr.to_string());
            }
            if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
                if self.cache_enabled
                    && let Some(role) = delta
                        .get("role")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                {
                    self.role = role.to_string();
                }
                if let Some(delta_content) = delta.get("content").and_then(Value::as_str)
                    && !delta_content.is_empty()
                {
                    self.output_chars = self
                        .output_chars
                        .saturating_add(delta_content.chars().count());
                    if self.track_captured_bytes(delta_content.len()) {
                        self.content.push_str(delta_content);
                    }
                }
                if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    for raw_tc in tool_calls {
                        let Some(tc) = raw_tc.as_object() else {
                            continue;
                        };
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let id = tc
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty());
                        let call_type = tc
                            .get("type")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty());
                        let fn_obj = tc.get("function").and_then(Value::as_object);
                        let fn_name = fn_obj
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty());
                        let fn_args = fn_obj
                            .and_then(|f| f.get("arguments"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty());

                        if let Some(name_str) = fn_name {
                            self.output_chars =
                                self.output_chars.saturating_add(name_str.chars().count());
                        }
                        if let Some(args_str) = fn_args {
                            self.output_chars =
                                self.output_chars.saturating_add(args_str.chars().count());
                        }

                        if !self.cache_enabled {
                            continue;
                        }
                        let added_bytes = id
                            .map_or(0, str::len)
                            .saturating_add(call_type.map_or(0, str::len))
                            .saturating_add(fn_name.map_or(0, str::len))
                            .saturating_add(fn_args.map_or(0, str::len));
                        if added_bytes > 0 && !self.track_captured_bytes(added_bytes) {
                            continue;
                        }

                        let entry = self.tool_calls.entry(idx).or_default();
                        if let Some(id_str) = id {
                            entry.id = Some(id_str.to_string());
                        }
                        if let Some(ty_str) = call_type {
                            entry.call_type = Some(ty_str.to_string());
                        }
                        if let Some(name_str) = fn_name {
                            entry.name.push_str(name_str);
                        }
                        if let Some(args_str) = fn_args {
                            entry.arguments.push_str(args_str);
                        }
                    }
                }
            }
        }
    }

    fn finish(mut self) -> SseCollectorResult {
        if !self.pending_utf8.is_empty() {
            self.disable_all();
        } else if self.parse_enabled && !self.buffer.is_empty() {
            let frames = self.take_sse_frames(true);
            for frame in frames {
                self.process_frame(&frame);
                if !self.parse_enabled {
                    break;
                }
            }
        }

        let completion = if self.cache_enabled
            && self.parse_enabled
            && self.saw_done
            && !self.saw_stream_error
            && (!self.content.is_empty() || !self.tool_calls.is_empty())
        {
            let mut message = Map::new();
            message.insert("role".to_string(), Value::String(self.role));
            if !self.tool_calls.is_empty() {
                let content_val = if self.content.is_empty() {
                    Value::Null
                } else {
                    Value::String(self.content)
                };
                message.insert("content".to_string(), content_val);
                let tool_calls_arr: Vec<Value> = self
                    .tool_calls
                    .into_iter()
                    .map(|(idx, tc)| {
                        json!({
                            "id": tc.id.unwrap_or_else(|| format!("call_{idx}")),
                            "type": tc.call_type.unwrap_or_else(|| "function".to_string()),
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                        })
                    })
                    .collect();
                message.insert("tool_calls".to_string(), Value::Array(tool_calls_arr));
            } else {
                message.insert("content".to_string(), Value::String(self.content));
            }

            let finish_reason = self.finish_reason.unwrap_or_else(|| {
                if message.contains_key("tool_calls") {
                    "tool_calls".to_string()
                } else {
                    "stop".to_string()
                }
            });

            Some(json!({
                "id": self.completion_id.unwrap_or_else(|| "chatcmpl-local-stream".to_string()),
                "object": "chat.completion",
                "created": self.created.unwrap_or_else(unix_now_sec),
                "model": self.model_used,
                "choices": [{
                    "index": 0,
                    "message": Value::Object(message),
                    "finish_reason": finish_reason
                }],
                "usage": {
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "total_tokens": self.prompt_tokens + self.completion_tokens
                }
            }))
        } else {
            None
        };

        SseCollectorResult {
            completion,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            output_chars: self.output_chars,
            saw_stream_error: self.saw_stream_error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_collector_handles_split_utf8_and_crlf_delimiters() {
        let mut collector = SseCacheCollector::new(true, "Qwen/Qwen3.5-9B".to_string());
        let frame1 = format!(
            "data: {}\r\n\r\n",
            json!({
                "id": "chatcmpl-utf8",
                "created": 1700000100,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant", "content": "Tiếng Việt: ệ" },
                    "finish_reason": null
                }]
            })
        );
        // Split right inside the 3-byte UTF-8 sequence for 'ệ' (0xE1 0xBB 0x87) AND split '\r\n\r\n'
        let raw_bytes = frame1.as_bytes();
        let e_pos = frame1
            .find('ệ')
            .expect("contains 3-byte Vietnamese char 'ệ'");
        let first_split = e_pos + 2; // leaves final 0x87 byte for the next chunk
        let crlf_split = raw_bytes.len() - 1; // leaves final '\n' of '\r\n\r\n' for the next chunk

        collector.push_bytes(&raw_bytes[..first_split]);
        collector.push_bytes(&raw_bytes[first_split..crlf_split]);
        collector.push_bytes(&raw_bytes[crlf_split..]);

        let frame2 = format!(
            "data: {}\r\n\r\ndata: [DONE]\r",
            json!({
                "id": "chatcmpl-utf8",
                "created": 1700000100,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9 }
            })
        );
        collector.push_bytes(frame2.as_bytes());

        let result = collector.finish();
        assert_eq!(result.prompt_tokens, 5);
        assert_eq!(result.completion_tokens, 4);
        assert!(!result.saw_stream_error);
        let completion = result.completion.expect("should assemble valid JSON");
        assert_eq!(
            completion["choices"][0]["message"]["content"],
            "Tiếng Việt: ệ"
        );
        assert_eq!(completion["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn sse_collector_disables_on_invalid_utf8_and_incomplete_eof_utf8() {
        let mut invalid = SseCacheCollector::new(true, "m".to_string());
        invalid.push_bytes(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\xff\"}}]}\n\ndata: [DONE]\n\n",
        );
        assert!(invalid.finish().completion.is_none());

        let mut truncated = SseCacheCollector::new(true, "m".to_string());
        truncated.push_bytes(b"data: [DONE]\n\n\xE1\xBB");
        assert!(truncated.finish().completion.is_none());
    }

    #[test]
    fn sse_collector_accumulates_tool_calls_and_rejects_errors_and_empty_streams() {
        let mut collector = SseCacheCollector::new(true, "Qwen/Qwen3.5-9B".to_string());
        let chunks = [
            json!({
                "id": "chatcmpl-tools",
                "created": 1700000200,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "index": 0,
                            "id": "call_abc",
                            "type": "function",
                            "function": { "name": "get_", "arguments": "{\"city\":" }
                        }]
                    },
                    "finish_reason": null
                }]
            }),
            json!({
                "id": "chatcmpl-tools",
                "created": 1700000200,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": 0,
                            "function": { "name": "weather", "arguments": "\"Hanoi\"}" }
                        }]
                    },
                    "finish_reason": null
                }]
            }),
            json!({
                "id": "chatcmpl-tools",
                "created": 1700000200,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18 }
            }),
        ];
        for c in chunks {
            collector.push_bytes(format!("data: {c}\n\n").as_bytes());
        }
        collector.push_bytes(b"data: [DONE]\n\n");

        let result = collector.finish();
        assert_eq!(result.prompt_tokens, 10);
        assert_eq!(result.completion_tokens, 8);
        let completion = result.completion.expect("tool_calls stream caches");
        let msg = &completion["choices"][0]["message"];
        assert_eq!(msg["content"], Value::Null);
        assert_eq!(msg["tool_calls"][0]["id"], "call_abc");
        assert_eq!(msg["tool_calls"][0]["type"], "function");
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(
            msg["tool_calls"][0]["function"]["arguments"],
            "{\"city\":\"Hanoi\"}"
        );
        assert_eq!(completion["choices"][0]["finish_reason"], "tool_calls");

        // Mid-stream error disables cache capture and flags saw_stream_error
        let mut errored = SseCacheCollector::new(true, "m".to_string());
        errored.push_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n");
        errored.push_bytes(b"data: {\"error\":{\"message\":\"upstream died\"}}\n\n");
        errored.push_bytes(b"data: [DONE]\n\n");
        let err_res = errored.finish();
        assert!(err_res.completion.is_none());
        assert!(err_res.saw_stream_error);

        // Malformed JSON disables cache capture
        let mut malformed = SseCacheCollector::new(true, "m".to_string());
        malformed.push_bytes(b"data: {not-valid-json\n\ndata: [DONE]\n\n");
        assert!(malformed.finish().completion.is_none());

        // Empty stream with only [DONE] does not cache
        let mut empty = SseCacheCollector::new(true, "m".to_string());
        empty.push_bytes(b"data: [DONE]\n\n");
        assert!(empty.finish().completion.is_none());
    }

    #[test]
    fn sse_collector_captures_usage_when_uncacheable_or_over_32kb_and_preserves_nonzero() {
        // 1. allow_cache_write == false still captures usage, output_chars, and stream error
        let mut uncacheable = SseCacheCollector::new(false, "m".to_string());
        uncacheable
            .push_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"hello world\"}}]}\n\n");
        uncacheable
            .push_bytes(b"data: {\"usage\":{\"prompt_tokens\":21,\"completion_tokens\":9}}\n\n");
        // Trailing 0 usage frame must NOT overwrite non-zero usage
        uncacheable
            .push_bytes(b"data: {\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":0}}\n\n");
        uncacheable.push_bytes(b"data: [DONE]\n\n");
        let res = uncacheable.finish();
        assert!(res.completion.is_none());
        assert_eq!(res.prompt_tokens, 21);
        assert_eq!(res.completion_tokens, 9);
        assert_eq!(res.output_chars, 11);
        assert!(!res.saw_stream_error);

        // 2. >32 KiB payload disables cache completion but still captures usage
        let mut oversized = SseCacheCollector::new(true, "m".to_string());
        let chunk_str = "x".repeat(4096);
        for _ in 0..10 {
            let frame = format!(
                "data: {}\n\n",
                json!({ "choices": [{ "delta": { "content": chunk_str } }] })
            );
            oversized.push_bytes(frame.as_bytes());
        }
        oversized
            .push_bytes(b"data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":900}}\n\n");
        oversized.push_bytes(b"data: [DONE]\n\n");
        let big_res = oversized.finish();
        assert!(big_res.completion.is_none());
        assert_eq!(big_res.prompt_tokens, 100);
        assert_eq!(big_res.completion_tokens, 900);
        assert_eq!(big_res.output_chars, 40_960);
    }

    #[test]
    fn schema_enum_matches_numeric_equivalence_and_nfc_unicode() {
        let schema_num: Map<String, Value> = serde_json::from_value(json!({
            "type": "object",
            "properties": {
                "score": { "enum": [1, 2.5, 0] },
                "label": { "enum": ["Tiếng Việt"] }
            },
            "required": ["score", "label"]
        }))
        .unwrap();

        // NFD "Tiếng Việt": "Tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t"
        let nfd_label = "Tie\u{0302}\u{0301}ng Vie\u{0323}\u{0302}t";
        let candidate_ok = json!({
            "score": 1.0,
            "label": nfd_label
        });
        assert!(validate_json_against_schema(&candidate_ok, &schema_num, 0).is_ok());

        let candidate_neg_zero = json!({
            "score": -0.0,
            "label": "Tiếng Việt"
        });
        assert!(validate_json_against_schema(&candidate_neg_zero, &schema_num, 0).is_ok());

        let candidate_bad = json!({
            "score": 1.5,
            "label": "Tiếng Việt"
        });
        assert!(validate_json_against_schema(&candidate_bad, &schema_num, 0).is_err());

        // > 2^53 precision is preserved (9007199254740993 != 9007199254740992.0)
        let schema_big: Map<String, Value> = serde_json::from_value(json!({
            "enum": [9_007_199_254_740_992.0]
        }))
        .unwrap();
        assert!(
            validate_json_against_schema(&json!(9_007_199_254_740_993i64), &schema_big, 0).is_err()
        );
    }
}
