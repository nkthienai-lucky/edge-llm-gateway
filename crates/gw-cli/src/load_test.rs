use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use bytes::Bytes;
use clap::ValueEnum;
use gw_core::scrub_pii;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use reqwest::redirect::Policy;
use reqwest::{Client, StatusCode, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(test)]
use serde_json::json;

use crate::burst::{join_url, percentile, redact_secret};
use crate::control::{CommandOutcome, sanitize_url_for_error};

/// Traffic profile for `gw-cli load-test`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "kebab-case")]
#[serde(rename_all = "kebab-case")]
pub enum LoadTestMode {
    Mixed,
    CacheOnly,
    HealthModels,
}

impl LoadTestMode {
    /// Returns the kebab-case string representation of this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mixed => "mixed",
            Self::CacheOnly => "cache-only",
            Self::HealthModels => "health-models",
        }
    }
}

/// Configuration for `run_load_test`.
#[derive(Debug, Clone)]
pub struct LoadTestConfig {
    pub url: String,
    pub api_key: String,
    pub vus: usize,
    pub requests: usize,
    pub mode: LoadTestMode,
    pub route: String,
    pub timeout_secs: f64,
    pub max_error_rate: f64,
    pub max_429_rate: f64,
    pub max_p95_ms: Option<f64>,
    pub fail_on_1102: bool,
}

impl Default for LoadTestConfig {
    fn default() -> Self {
        Self {
            url: String::new(),
            api_key: String::new(),
            vus: 10,
            requests: 40,
            mode: LoadTestMode::Mixed,
            route: "auto:fastest".to_string(),
            timeout_secs: 30.0,
            max_error_rate: 0.02,
            max_429_rate: 0.0,
            max_p95_ms: None,
            fail_on_1102: true,
        }
    }
}

/// Aggregated JSON summary emitted by `gw-cli load-test`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadTestSummary {
    pub url: String,
    pub api_key_redacted: String,
    pub mode: String,
    pub route: String,
    pub vus: usize,
    pub total_requests: usize,
    pub ok_2xx: usize,
    pub rate_limited_429: usize,
    pub auth_failures_401_403: usize,
    pub errors_other_status: usize,
    pub errors_5xx: usize,
    pub transport_errors: usize,
    pub error_1102: usize,
    pub cache_hits_l1: usize,
    pub cache_hits_l2: usize,
    pub cache_misses: usize,
    pub cache_bypasses: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub elapsed_ms: f64,
    pub rps: f64,
    pub error_rate: f64,
    pub passed: bool,
    pub failures: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CacheOutcome {
    None,
    HitL1,
    HitL2,
    Miss,
    Bypass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestStatusKind {
    Ok2xx,
    RateLimited429,
    AuthFailure401Or403,
    Error5xx,
    OtherStatus,
    TransportError,
}

#[derive(Debug, Clone, Copy)]
struct SingleLoadSample {
    kind: RequestStatusKind,
    is_1102: bool,
    cache: CacheOutcome,
    latency_ms: f64,
}

#[cfg(test)]
enum PlannedRequest {
    GetHealth,
    GetModels,
    PostChat(Value),
}

fn validate_config(cfg: &LoadTestConfig) -> Result<()> {
    if cfg.url.trim().is_empty() {
        bail!("--url must not be empty");
    }
    if cfg.api_key.trim().is_empty() {
        bail!("--api-key must not be empty");
    }
    if !(1..=100).contains(&cfg.vus) {
        bail!("--vus must be between 1 and 100");
    }
    if !(1..=10000).contains(&cfg.requests) {
        bail!("--requests must be between 1 and 10000");
    }
    if !cfg.timeout_secs.is_finite() || cfg.timeout_secs <= 0.0 || cfg.timeout_secs > 3600.0 {
        bail!("--timeout-secs must be a finite positive number <= 3600.0");
    }
    if !cfg.max_error_rate.is_finite() || !(0.0..=1.0).contains(&cfg.max_error_rate) {
        bail!("--max-error-rate must be a finite number between 0.0 and 1.0");
    }
    if !cfg.max_429_rate.is_finite() || !(0.0..=1.0).contains(&cfg.max_429_rate) {
        bail!("--max-429-rate must be a finite number between 0.0 and 1.0");
    }
    if let Some(max_p95) = cfg.max_p95_ms
        && (!max_p95.is_finite() || max_p95 <= 0.0)
    {
        bail!("--max-p95-ms must be a finite positive number");
    }
    if cfg.route.trim().is_empty() {
        bail!("--route must not be empty");
    }
    Ok(())
}

#[cfg(test)]
fn plan_request(mode: LoadTestMode, route: &str, idx: usize) -> PlannedRequest {
    match mode {
        LoadTestMode::HealthModels => {
            if idx.is_multiple_of(2) {
                PlannedRequest::GetHealth
            } else {
                PlannedRequest::GetModels
            }
        }
        LoadTestMode::CacheOnly => PlannedRequest::PostChat(json!({
            "model": route,
            "temperature": 0,
            "max_tokens": 16,
            "stream": false,
            "messages": [
                {
                    "role": "user",
                    "content": "Deterministic cache-only load-test probe."
                }
            ]
        })),
        LoadTestMode::Mixed => {
            let bucket = idx % 10;
            if bucket < 4 {
                // 40% deterministic cacheable chat
                PlannedRequest::PostChat(json!({
                    "model": route,
                    "temperature": 0,
                    "max_tokens": 64,
                    "stream": false,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Deterministic mixed load-test cacheable prompt."
                        }
                    ]
                }))
            } else if bucket < 9 {
                // 50% varied chat prompt
                PlannedRequest::PostChat(json!({
                    "model": route,
                    "temperature": 0.2,
                    "max_tokens": 128,
                    "stream": false,
                    "messages": [
                        {
                            "role": "user",
                            "content": format!("Summarize load-test probe #{idx} concisely.")
                        }
                    ]
                }))
            } else {
                // 10% structured json_schema extraction (enough tokens for reasoning models)
                PlannedRequest::PostChat(json!({
                    "model": route,
                    "temperature": 0,
                    "max_tokens": 256,
                    "stream": false,
                    "messages": [
                        {
                            "role": "user",
                            "content": format!("Return ok=true and item_id={idx} as JSON.")
                        }
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "load_test_extract",
                            "strict": true,
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "ok": { "type": "boolean" },
                                    "item_id": { "type": "integer" }
                                },
                                "required": ["ok", "item_id"],
                                "additionalProperties": false
                            }
                        }
                    }
                }))
            }
        }
    }
}

fn parse_cache_header(header_val: Option<&str>) -> CacheOutcome {
    let Some(raw) = header_val.map(str::trim) else {
        return CacheOutcome::None;
    };
    if raw.eq_ignore_ascii_case("HIT-L1") {
        CacheOutcome::HitL1
    } else if raw.eq_ignore_ascii_case("HIT-L2") {
        CacheOutcome::HitL2
    } else if raw.eq_ignore_ascii_case("MISS") {
        CacheOutcome::Miss
    } else if raw.eq_ignore_ascii_case("BYPASS") {
        CacheOutcome::Bypass
    } else {
        CacheOutcome::None
    }
}

fn remove_request_id_from_json(val: &mut Value) {
    match val {
        Value::Object(map) => {
            map.remove("request_id");
            for child in map.values_mut() {
                remove_request_id_from_json(child);
            }
        }
        Value::Array(arr) => {
            for child in arr {
                remove_request_id_from_json(child);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

fn strip_request_id_from_text(body: &str) -> String {
    let lower = body.to_ascii_lowercase();
    let needle = "request_id";
    let mut out = String::with_capacity(body.len());
    let mut pos = 0usize;

    while let Some(rel) = lower[pos..].find(needle) {
        let match_start = pos + rel;
        let mut copy_start = match_start;
        if match_start > 0 && matches!(body.as_bytes()[match_start - 1], b'"' | b'\'') {
            copy_start = match_start - 1;
        }
        out.push_str(&body[pos..copy_start]);

        let mut cursor = match_start + needle.len();
        let bytes = body.as_bytes();
        if cursor < bytes.len() && matches!(bytes[cursor], b'"' | b'\'') {
            cursor += 1;
        }
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor < bytes.len() && matches!(bytes[cursor], b':' | b'=') {
            cursor += 1;
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            if cursor < bytes.len() && matches!(bytes[cursor], b'"' | b'\'') {
                let quote = bytes[cursor];
                cursor += 1;
                while cursor < bytes.len() {
                    if bytes[cursor] == b'\\' && cursor + 1 < bytes.len() {
                        cursor += 2;
                        continue;
                    }
                    if bytes[cursor] == quote {
                        cursor += 1;
                        break;
                    }
                    cursor += 1;
                }
            } else {
                while cursor < bytes.len()
                    && !bytes[cursor].is_ascii_whitespace()
                    && !matches!(bytes[cursor], b',' | b'}' | b']' | b';')
                {
                    cursor += 1;
                }
            }
        }
        pos = cursor;
    }

    out.push_str(&body[pos..]);
    out
}

fn is_error_1102(status: StatusCode, body: &str) -> bool {
    if status.is_success() {
        return false;
    }
    let normalized = if let Ok(mut parsed) = serde_json::from_str::<Value>(body) {
        remove_request_id_from_json(&mut parsed);
        serde_json::to_string(&parsed).unwrap_or_else(|_| strip_request_id_from_text(body))
    } else {
        strip_request_id_from_text(body)
    };
    let body_lower = normalized.to_ascii_lowercase();
    body_lower.contains("error code: 1102")
        || body_lower.contains("exceededcpu")
        || body_lower.contains("worker exceeded cpu")
        || body_lower.contains("\"code\":1102")
        || body_lower.contains("\"code\": 1102")
}

struct LoadShared {
    client: Client,
    health_url: String,
    models_url: String,
    chat_url: String,
    api_key: String,
    auth_header: Option<HeaderValue>,
    mode: LoadTestMode,
    route: String,
    cache_only_body: Bytes,
    mixed_cacheable_body: Bytes,
}

#[derive(Serialize)]
struct StaticChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
struct StaticChatPayload<'a> {
    model: &'a str,
    temperature: f64,
    max_tokens: u32,
    stream: bool,
    messages: [StaticChatMessage<'a>; 1],
}

fn serialize_static_chat_body(
    route: &str,
    temperature: f64,
    max_tokens: u32,
    content: &str,
) -> Result<Bytes> {
    let payload = StaticChatPayload {
        model: route,
        temperature,
        max_tokens,
        stream: false,
        messages: [StaticChatMessage {
            role: "user",
            content,
        }],
    };
    Ok(Bytes::from(serde_json::to_vec(&payload)?))
}

fn build_mixed_varied_body(route: &str, idx: usize) -> Bytes {
    let msg = format!("Summarize load-test probe #{idx} concisely.");
    let payload = StaticChatPayload {
        model: route,
        temperature: 0.2,
        max_tokens: 128,
        stream: false,
        messages: [StaticChatMessage {
            role: "user",
            content: &msg,
        }],
    };
    Bytes::from(serde_json::to_vec(&payload).unwrap_or_default())
}

#[derive(Serialize)]
struct MixedSchemaProperty {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct MixedSchemaProperties {
    ok: MixedSchemaProperty,
    item_id: MixedSchemaProperty,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MixedSchemaDefinition {
    #[serde(rename = "type")]
    kind: &'static str,
    properties: MixedSchemaProperties,
    required: [&'static str; 2],
    additional_properties: bool,
}

#[derive(Serialize)]
struct MixedJsonSchemaSpec {
    name: &'static str,
    strict: bool,
    schema: MixedSchemaDefinition,
}

#[derive(Serialize)]
struct MixedResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
    json_schema: MixedJsonSchemaSpec,
}

#[derive(Serialize)]
struct MixedSchemaPayload<'a> {
    model: &'a str,
    temperature: u32,
    max_tokens: u32,
    stream: bool,
    messages: [StaticChatMessage<'a>; 1],
    response_format: MixedResponseFormat,
}

fn build_mixed_schema_body(route: &str, idx: usize) -> Bytes {
    let msg = format!("Return ok=true and item_id={idx} as JSON.");
    let payload = MixedSchemaPayload {
        model: route,
        temperature: 0,
        max_tokens: 256,
        stream: false,
        messages: [StaticChatMessage {
            role: "user",
            content: &msg,
        }],
        response_format: MixedResponseFormat {
            kind: "json_schema",
            json_schema: MixedJsonSchemaSpec {
                name: "load_test_extract",
                strict: true,
                schema: MixedSchemaDefinition {
                    kind: "object",
                    properties: MixedSchemaProperties {
                        ok: MixedSchemaProperty { kind: "boolean" },
                        item_id: MixedSchemaProperty { kind: "integer" },
                    },
                    required: ["ok", "item_id"],
                    additional_properties: false,
                },
            },
        },
    };
    Bytes::from(serde_json::to_vec(&payload).unwrap_or_default())
}

async fn execute_single_request(shared: &LoadShared, idx: usize) -> SingleLoadSample {
    let req = match shared.mode {
        LoadTestMode::HealthModels => {
            if idx.is_multiple_of(2) {
                shared.client.get(&shared.health_url)
            } else {
                let b = shared.client.get(&shared.models_url);
                if let Some(ref auth) = shared.auth_header {
                    b.header(AUTHORIZATION, auth.clone())
                } else {
                    b.bearer_auth(&shared.api_key)
                }
            }
        }
        LoadTestMode::CacheOnly => {
            let b = shared
                .client
                .post(&shared.chat_url)
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .body(shared.cache_only_body.clone());
            if let Some(ref auth) = shared.auth_header {
                b.header(AUTHORIZATION, auth.clone())
            } else {
                b.bearer_auth(&shared.api_key)
            }
        }
        LoadTestMode::Mixed => {
            let bucket = idx % 10;
            let body = if bucket < 4 {
                shared.mixed_cacheable_body.clone()
            } else if bucket < 9 {
                build_mixed_varied_body(&shared.route, idx)
            } else {
                build_mixed_schema_body(&shared.route, idx)
            };
            let b = shared
                .client
                .post(&shared.chat_url)
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .body(body);
            if let Some(ref auth) = shared.auth_header {
                b.header(AUTHORIZATION, auth.clone())
            } else {
                b.bearer_auth(&shared.api_key)
            }
        }
    };

    let started = Instant::now();
    let mut resp = match req.send().await {
        Ok(r) => r,
        Err(_) => {
            return SingleLoadSample {
                kind: RequestStatusKind::TransportError,
                is_1102: false,
                cache: CacheOutcome::None,
                latency_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }
    };

    let status = resp.status();
    let cache = parse_cache_header(
        resp.headers()
            .get("x-gw-cache-status")
            .and_then(|v| v.to_str().ok()),
    );

    if status.is_success() {
        while let Some(chunk_res) = resp.chunk().await.transpose() {
            if chunk_res.is_err() {
                return SingleLoadSample {
                    kind: RequestStatusKind::TransportError,
                    is_1102: false,
                    cache,
                    latency_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
        }
        return SingleLoadSample {
            kind: RequestStatusKind::Ok2xx,
            is_1102: false,
            cache,
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let Ok(body) = resp.text().await else {
        return SingleLoadSample {
            kind: RequestStatusKind::TransportError,
            is_1102: false,
            cache,
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
    };

    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    let is_1102 = is_error_1102(status, &body);
    let kind = if status == StatusCode::TOO_MANY_REQUESTS {
        RequestStatusKind::RateLimited429
    } else if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        RequestStatusKind::AuthFailure401Or403
    } else if status.is_server_error() {
        RequestStatusKind::Error5xx
    } else {
        RequestStatusKind::OtherStatus
    };

    SingleLoadSample {
        kind,
        is_1102,
        cache,
        latency_ms,
    }
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

fn round4(val: f64) -> f64 {
    (val * 10000.0).round() / 10000.0
}

/// Runs a bounded-concurrency load test against the gateway and evaluates pass/fail gates.
pub async fn execute_load_test(cfg: &LoadTestConfig) -> Result<LoadTestSummary> {
    validate_config(cfg)?;

    let timeout = Duration::try_from_secs_f64(cfg.timeout_secs).context("invalid timeout_secs")?;
    let mut client_builder = Client::builder()
        .redirect(Policy::none())
        .timeout(timeout)
        .pool_max_idle_per_host(32.max(cfg.vus))
        .tcp_nodelay(true)
        .http2_adaptive_window(true)
        .http2_keep_alive_interval(Some(Duration::from_secs(15)));
    if let Ok(parsed) = Url::parse(&cfg.url)
        && let (Some(host), Some(port)) = (parsed.host_str(), parsed.port_or_known_default())
        && host.parse::<std::net::IpAddr>().is_err()
        && let Ok(addrs) = tokio::net::lookup_host((host, port)).await
    {
        let resolved: Vec<SocketAddr> = addrs.collect();
        if !resolved.is_empty() {
            client_builder = client_builder.resolve_to_addrs(host, &resolved);
        }
    }
    let client = client_builder
        .build()
        .context("failed to build rustls HTTP client")?;

    let shared = Arc::new(LoadShared {
        client,
        health_url: join_url(&cfg.url, "/health"),
        models_url: join_url(&cfg.url, "/v1/models"),
        chat_url: join_url(&cfg.url, "/v1/chat/completions"),
        api_key: cfg.api_key.clone(),
        auth_header: HeaderValue::from_str(&format!("Bearer {}", cfg.api_key)).ok(),
        mode: cfg.mode,
        route: cfg.route.clone(),
        cache_only_body: serialize_static_chat_body(
            &cfg.route,
            0.0,
            16,
            "Deterministic cache-only load-test probe.",
        )?,
        mixed_cacheable_body: serialize_static_chat_body(
            &cfg.route,
            0.0,
            64,
            "Deterministic mixed load-test cacheable prompt.",
        )?,
    });

    if cfg.mode == LoadTestMode::CacheOnly {
        let warmup = execute_single_request(&shared, 0).await;
        if warmup.kind == RequestStatusKind::AuthFailure401Or403 {
            return Ok(LoadTestSummary {
                url: sanitize_url_for_error(&cfg.url),
                api_key_redacted: redact_secret(&cfg.api_key),
                mode: cfg.mode.as_str().to_string(),
                route: cfg.route.clone(),
                vus: cfg.vus,
                total_requests: cfg.requests,
                ok_2xx: 0,
                rate_limited_429: 0,
                auth_failures_401_403: 1,
                errors_other_status: 0,
                errors_5xx: 0,
                transport_errors: 0,
                error_1102: usize::from(warmup.is_1102),
                cache_hits_l1: 0,
                cache_hits_l2: 0,
                cache_misses: 0,
                cache_bypasses: 0,
                p50_ms: round2(warmup.latency_ms),
                p95_ms: round2(warmup.latency_ms),
                p99_ms: round2(warmup.latency_ms),
                elapsed_ms: round2(warmup.latency_ms),
                rps: 0.0,
                error_rate: 0.0,
                passed: false,
                failures: vec!["cache-only warmup failed authentication (401/403)".to_string()],
            });
        }
        if cfg.fail_on_1102 && warmup.is_1102 {
            return Ok(LoadTestSummary {
                url: sanitize_url_for_error(&cfg.url),
                api_key_redacted: redact_secret(&cfg.api_key),
                mode: cfg.mode.as_str().to_string(),
                route: cfg.route.clone(),
                vus: cfg.vus,
                total_requests: cfg.requests,
                ok_2xx: 0,
                rate_limited_429: 0,
                auth_failures_401_403: 0,
                errors_other_status: 0,
                errors_5xx: usize::from(warmup.kind == RequestStatusKind::Error5xx),
                transport_errors: 0,
                error_1102: 1,
                cache_hits_l1: 0,
                cache_hits_l2: 0,
                cache_misses: 0,
                cache_bypasses: 0,
                p50_ms: round2(warmup.latency_ms),
                p95_ms: round2(warmup.latency_ms),
                p99_ms: round2(warmup.latency_ms),
                elapsed_ms: round2(warmup.latency_ms),
                rps: 0.0,
                error_rate: 0.0,
                passed: false,
                failures: vec!["cache-only warmup triggered error_1102".to_string()],
            });
        }
    }

    let next_idx = Arc::new(AtomicUsize::new(0));
    let worker_count = cfg.vus.min(cfg.requests).max(1);
    let total_requests = cfg.requests;
    let per_worker_cap = total_requests.div_ceil(worker_count);
    let mut handles = Vec::with_capacity(worker_count);
    let overall_start = Instant::now();

    for _ in 0..worker_count {
        let shared = Arc::clone(&shared);
        let next_idx = Arc::clone(&next_idx);
        handles.push(tokio::spawn(async move {
            let mut local = Vec::with_capacity(per_worker_cap);
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= total_requests {
                    break;
                }
                local.push(execute_single_request(&shared, idx).await);
            }
            local
        }));
    }

    let mut ok_2xx = 0usize;
    let mut rate_limited_429 = 0usize;
    let mut auth_failures_401_403 = 0usize;
    let mut errors_other_status = 0usize;
    let mut errors_5xx = 0usize;
    let mut transport_errors = 0usize;
    let mut error_1102 = 0usize;
    let mut cache_hits_l1 = 0usize;
    let mut cache_hits_l2 = 0usize;
    let mut cache_misses = 0usize;
    let mut cache_bypasses = 0usize;
    let mut latencies = Vec::with_capacity(cfg.requests);

    for handle in handles {
        match handle.await {
            Ok(worker_samples) => {
                for sample in worker_samples {
                    latencies.push(sample.latency_ms);
                    if sample.is_1102 {
                        error_1102 += 1;
                    }
                    match sample.kind {
                        RequestStatusKind::Ok2xx => ok_2xx += 1,
                        RequestStatusKind::RateLimited429 => rate_limited_429 += 1,
                        RequestStatusKind::AuthFailure401Or403 => auth_failures_401_403 += 1,
                        RequestStatusKind::Error5xx => errors_5xx += 1,
                        RequestStatusKind::OtherStatus => errors_other_status += 1,
                        RequestStatusKind::TransportError => transport_errors += 1,
                    }
                    match sample.cache {
                        CacheOutcome::None => {}
                        CacheOutcome::HitL1 => cache_hits_l1 += 1,
                        CacheOutcome::HitL2 => cache_hits_l2 += 1,
                        CacheOutcome::Miss => cache_misses += 1,
                        CacheOutcome::Bypass => cache_bypasses += 1,
                    }
                }
            }
            Err(_) => {
                transport_errors += 1;
            }
        }
    }

    let elapsed = overall_start.elapsed();
    let elapsed_secs = elapsed.as_secs_f64();
    let elapsed_ms = round2(elapsed_secs * 1000.0);
    let rps = if elapsed_secs > 0.0 {
        round2(cfg.requests as f64 / elapsed_secs)
    } else {
        0.0
    };

    latencies.sort_by(f64::total_cmp);
    let p50_ms = round2(percentile(&latencies, 0.50));
    let p95_ms = round2(percentile(&latencies, 0.95));
    let p99_ms = round2(percentile(&latencies, 0.99));

    let error_rate =
        round4((errors_5xx + transport_errors + errors_other_status) as f64 / cfg.requests as f64);
    let rate_429 = round4(rate_limited_429 as f64 / cfg.requests as f64);

    let mut failures = Vec::new();
    if cfg.fail_on_1102 && error_1102 > 0 {
        failures.push(format!("error_1102 ({error_1102}) > 0"));
    }
    if errors_other_status > 0 {
        failures.push(format!(
            "{errors_other_status} requests returned unexpected 3xx/4xx status"
        ));
    }
    if error_rate > cfg.max_error_rate + 1e-12 {
        failures.push(format!(
            "error_rate ({error_rate:.4}) > max_error_rate ({:.4})",
            cfg.max_error_rate
        ));
    }
    if rate_429 > cfg.max_429_rate + 1e-12 {
        failures.push(format!(
            "rate_429 ({rate_429:.4}) > max_429_rate ({:.4})",
            cfg.max_429_rate
        ));
    }
    if let Some(max_p95) = cfg.max_p95_ms
        && p95_ms > max_p95 + 1e-12
    {
        failures.push(format!("p95_ms ({p95_ms:.2}) > max_p95_ms ({max_p95:.2})"));
    }
    if auth_failures_401_403 > 0 {
        failures.push(format!(
            "{auth_failures_401_403} requests failed authentication (401/403)"
        ));
    }
    if ok_2xx == 0 && failures.is_empty() {
        failures.push(format!(
            "zero 2xx responses across {} requests (rate_limited_429={rate_limited_429}, other_errors={errors_other_status})",
            cfg.requests
        ));
    }

    let passed = failures.is_empty();

    Ok(LoadTestSummary {
        url: sanitize_url_for_error(&cfg.url),
        api_key_redacted: redact_secret(&cfg.api_key),
        mode: cfg.mode.as_str().to_string(),
        route: cfg.route.clone(),
        vus: cfg.vus,
        total_requests: cfg.requests,
        ok_2xx,
        rate_limited_429,
        auth_failures_401_403,
        errors_other_status,
        errors_5xx,
        transport_errors,
        error_1102,
        cache_hits_l1,
        cache_hits_l2,
        cache_misses,
        cache_bypasses,
        p50_ms,
        p95_ms,
        p99_ms,
        elapsed_ms,
        rps,
        error_rate,
        passed,
        failures,
    })
}

/// Runs `gw-cli load-test` and formats the scrubbed JSON `CommandOutcome`.
pub async fn run_load_test(cfg: &LoadTestConfig) -> Result<CommandOutcome> {
    let summary = execute_load_test(cfg).await?;
    let stdout = scrub_pii(&serde_json::to_string_pretty(&summary)?);
    let stderr = if summary.passed {
        String::new()
    } else {
        scrub_pii(&format!(
            "load-test gate failed: {}",
            summary.failures.join("; ")
        ))
    };

    Ok(CommandOutcome {
        success: summary.passed,
        stdout,
        stderr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_plan_distributes_40_50_10() {
        let mut cacheable = 0usize;
        let mut chat = 0usize;
        let mut schema = 0usize;
        for idx in 0..40 {
            match plan_request(LoadTestMode::Mixed, "auto:fastest", idx) {
                PlannedRequest::PostChat(payload) => {
                    if payload.get("response_format").is_some() {
                        schema += 1;
                    } else if payload.get("temperature").and_then(Value::as_f64) == Some(0.0) {
                        cacheable += 1;
                    } else {
                        chat += 1;
                    }
                }
                _ => panic!("expected PostChat for mixed mode"),
            }
        }
        assert_eq!(cacheable, 16);
        assert_eq!(chat, 20);
        assert_eq!(schema, 4);
    }

    #[test]
    fn error_1102_detection_ignores_2xx_and_generic_500() {
        assert!(!is_error_1102(StatusCode::OK, "item_id 1102 exceededCpu"));
        assert!(!is_error_1102(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generic upstream timeout"
        ));
        assert!(!is_error_1102(
            StatusCode::BAD_GATEWAY,
            r#"{"error":{"code":"upstream_error","request_id":"req-1102-abc"}}"#
        ));
        assert!(!is_error_1102(
            StatusCode::BAD_GATEWAY,
            "upstream failure request_id=req-1102-abc"
        ));
        assert!(is_error_1102(
            StatusCode::SERVICE_UNAVAILABLE,
            "error code: 1102"
        ));
        assert!(is_error_1102(
            StatusCode::INTERNAL_SERVER_ERROR,
            r#"{"outcome":"exceededCpu"}"#
        ));
        assert!(is_error_1102(
            StatusCode::SERVICE_UNAVAILABLE,
            r#"{"error":{"code":1102,"request_id":"req-1102-abc"}}"#
        ));
        assert!(is_error_1102(
            StatusCode::SERVICE_UNAVAILABLE,
            "Worker exceeded CPU time limit"
        ));
    }

    #[test]
    fn validate_config_rejects_out_of_range_inputs() {
        let base = LoadTestConfig {
            url: "http://127.0.0.1:8787".to_string(),
            api_key: "gw_live_test_1234567890".to_string(),
            vus: 10,
            requests: 40,
            mode: LoadTestMode::Mixed,
            route: "auto:fastest".to_string(),
            timeout_secs: 30.0,
            max_error_rate: 0.02,
            max_429_rate: 0.0,
            max_p95_ms: None,
            fail_on_1102: true,
        };

        assert!(validate_config(&base).is_ok());
        assert!(
            validate_config(&LoadTestConfig {
                vus: 0,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                vus: 101,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                requests: 0,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                requests: 10001,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                timeout_secs: 0.0,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                timeout_secs: 3600.1,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                timeout_secs: 1e20,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                max_error_rate: 1.5,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                max_429_rate: -0.01,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                max_429_rate: 1.01,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            validate_config(&LoadTestConfig {
                max_p95_ms: Some(-1.0),
                ..base
            })
            .is_err()
        );
    }
}
