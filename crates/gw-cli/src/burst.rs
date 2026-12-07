use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use bytes::Bytes;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use reqwest::{Client, StatusCode};
use serde::Serialize;
use tokio::task::JoinSet;

use crate::control::{build_http_client_with_pool, sanitize_url_for_error};

/// HTTP method supported by the concurrent burst test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BurstMethod {
    Get,
    Post,
}

impl BurstMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
        }
    }
}

/// Configuration for `run_burst_test`.
#[derive(Debug, Clone)]
pub struct BurstConfig {
    pub url: String,
    pub api_key: String,
    pub count: usize,
    pub expect_allowed: usize,
    pub route: String,
    pub path: String,
    pub method: BurstMethod,
}

/// Aggregated results from a concurrent burst test.
#[derive(Debug, Clone, PartialEq)]
pub struct BurstSummary {
    pub total: usize,
    pub ok: usize,
    pub rate_limited: usize,
    pub other_errors: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Clone, Serialize)]
struct BurstChatPayload<'a> {
    model: &'a str,
    messages: [ChatMessage<'a>; 1],
    max_tokens: u32,
    stream: bool,
}

#[derive(Debug, Clone, Copy)]
enum RequestOutcome {
    Ok,
    RateLimited,
    OtherError,
}

/// Joins a base URL and relative path with a single `/` separator, stripping any
/// embedded credentials, query string, or fragment from `base` while preserving
/// any query suffix on `path`.
pub fn join_url(base: &str, path: &str) -> String {
    let clean_path = path.trim_start_matches('/');
    if let Ok(mut parsed) = reqwest::Url::parse(base) {
        let _ = parsed.set_username("");
        let _ = parsed.set_password(None);
        parsed.set_query(None);
        parsed.set_fragment(None);
        let normalized_path = parsed.path().trim_end_matches('/').to_string();
        parsed.set_path(&normalized_path);
        let serialized = parsed.to_string();
        let clean_base = serialized.trim_end_matches('/');
        return if clean_path.is_empty() {
            clean_base.to_string()
        } else {
            format!("{clean_base}/{clean_path}")
        };
    }

    let clean_base = base.trim_end_matches('/');
    if clean_path.is_empty() {
        clean_base.to_string()
    } else {
        format!("{clean_base}/{clean_path}")
    }
}

/// Redacts an API key so secrets are never leaked in CLI summaries.
pub fn redact_secret(secret: &str) -> String {
    let char_count = secret.chars().count();
    if char_count <= 16 {
        return "[REDACTED]".to_string();
    }
    let prefix: String = secret.chars().take(4).collect();
    let suffix: String = secret
        .chars()
        .rev()
        .take(4)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{prefix}...{suffix}")
}

pub(crate) fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (sorted.len() as f64 * p).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

struct BurstShared {
    client: Client,
    target_url: String,
    api_key: String,
    auth_header: Option<HeaderValue>,
    post_body: Option<Bytes>,
    method: BurstMethod,
}

async fn send_single_request(shared: Arc<BurstShared>) -> (RequestOutcome, f64) {
    let start = Instant::now();
    let mut req = match shared.method {
        BurstMethod::Get => shared.client.get(&shared.target_url),
        BurstMethod::Post => shared
            .client
            .post(&shared.target_url)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(shared.post_body.clone().unwrap_or_default()),
    };
    if let Some(ref auth) = shared.auth_header {
        req = req.header(AUTHORIZATION, auth.clone());
    } else {
        req = req.bearer_auth(&shared.api_key);
    }

    let outcome = match req.send().await {
        Ok(mut resp) => {
            let status = resp.status();
            while let Ok(Some(_)) = resp.chunk().await {}
            if status.is_success() {
                RequestOutcome::Ok
            } else if status == StatusCode::TOO_MANY_REQUESTS {
                RequestOutcome::RateLimited
            } else {
                RequestOutcome::OtherError
            }
        }
        Err(_) => RequestOutcome::OtherError,
    };

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    (outcome, elapsed_ms)
}

/// Fires `config.count` concurrent requests and validates `ok == config.expect_allowed && other_errors == 0`.
pub async fn run_burst_test(config: &BurstConfig) -> Result<BurstSummary> {
    let client = build_http_client_with_pool(32.max(config.count))?;
    let target_url = join_url(&config.url, &config.path);
    let auth_header = HeaderValue::from_str(&format!("Bearer {}", config.api_key)).ok();
    let post_body = if config.method == BurstMethod::Post {
        let payload = BurstChatPayload {
            model: &config.route,
            messages: [ChatMessage {
                role: "user",
                content: "ping",
            }],
            max_tokens: 1,
            stream: false,
        };
        Some(Bytes::from(serde_json::to_vec(&payload)?))
    } else {
        None
    };

    let shared = Arc::new(BurstShared {
        client,
        target_url,
        api_key: config.api_key.clone(),
        auth_header,
        post_body,
        method: config.method,
    });
    let mut set = JoinSet::new();

    for _ in 0..config.count {
        let shared = Arc::clone(&shared);
        set.spawn(async move { send_single_request(shared).await });
    }

    let mut ok = 0usize;
    let mut rate_limited = 0usize;
    let mut other_errors = 0usize;
    let mut latencies = Vec::with_capacity(config.count);

    while let Some(joined) = set.join_next().await {
        match joined {
            Ok((RequestOutcome::Ok, ms)) => {
                ok += 1;
                latencies.push(ms);
            }
            Ok((RequestOutcome::RateLimited, ms)) => {
                rate_limited += 1;
                latencies.push(ms);
            }
            Ok((RequestOutcome::OtherError, ms)) => {
                other_errors += 1;
                latencies.push(ms);
            }
            Err(_) => {
                other_errors += 1;
            }
        }
    }

    latencies.sort_by(f64::total_cmp);
    let p50_ms = percentile(&latencies, 0.50);
    let p95_ms = percentile(&latencies, 0.95);
    let passed = ok == config.expect_allowed && other_errors == 0;

    Ok(BurstSummary {
        total: config.count,
        ok,
        rate_limited,
        other_errors,
        p50_ms,
        p95_ms,
        passed,
    })
}

/// Formats a concise human-readable summary with the API key redacted.
pub fn format_summary(summary: &BurstSummary, config: &BurstConfig) -> String {
    let status = if summary.passed { "PASS" } else { "FAIL" };
    let target = sanitize_url_for_error(&join_url(&config.url, &config.path));
    let redacted_key = redact_secret(&config.api_key);
    format!(
        "[{status}] {} {target} (route={}, key={redacted_key})\n  total={} ok={} (expected={}) rate_limited(429)={} other_errors={} p50={:.2}ms p95={:.2}ms",
        config.method.as_str(),
        config.route,
        summary.total,
        summary.ok,
        config.expect_allowed,
        summary.rate_limited,
        summary.other_errors,
        summary.p50_ms,
        summary.p95_ms
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_url_handles_slashes() {
        assert_eq!(
            join_url("https://gw.example.com/", "/v1/chat/completions"),
            "https://gw.example.com/v1/chat/completions"
        );
        assert_eq!(
            join_url("https://gw.example.com", "health"),
            "https://gw.example.com/health"
        );
        assert_eq!(
            join_url("https://gw.example.com/", ""),
            "https://gw.example.com"
        );
    }

    #[test]
    fn join_url_strips_base_credentials_query_fragment_and_keeps_path_query() {
        assert_eq!(
            join_url(
                "https://alice:hunter2@gw.example.com:8443/prefix/?token=secret#frag",
                "/admin/prompts?slug=json-extract"
            ),
            "https://gw.example.com:8443/prefix/admin/prompts?slug=json-extract"
        );
        assert_eq!(
            join_url("not a url/", "/health?check=1"),
            "not a url/health?check=1"
        );
    }

    #[test]
    fn redact_secret_hides_full_key() {
        let full = "gw_live_abcdef1234567890xyz";
        let redacted = redact_secret(full);
        assert!(!redacted.contains("abcdef1234567890"));
        assert_eq!(redacted, "gw_l...0xyz");
        assert_eq!(redact_secret("short-key"), "[REDACTED]");
        assert_eq!(redact_secret("1234567890123456"), "[REDACTED]");
        assert_eq!(redact_secret("12345678901234567"), "1234...4567");
    }

    #[test]
    fn percentile_handles_edge_cases() {
        assert_eq!(percentile(&[], 0.50), 0.0);
        assert_eq!(percentile(&[12.5], 0.95), 12.5);
        let vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        assert_eq!(percentile(&vals, 0.50), 5.0);
        assert_eq!(percentile(&vals, 0.95), 10.0);
    }

    #[test]
    fn format_summary_redacts_api_key() {
        let config = BurstConfig {
            url: "http://alice:hunter2@127.0.0.1:8787?tok=secret#frag".to_string(),
            api_key: "gw_live_super_secret_token_9999".to_string(),
            count: 15,
            expect_allowed: 5,
            route: "auto:fastest".to_string(),
            path: "/v1/chat/completions?foo=bar".to_string(),
            method: BurstMethod::Post,
        };
        let summary = BurstSummary {
            total: 15,
            ok: 5,
            rate_limited: 10,
            other_errors: 0,
            p50_ms: 1.25,
            p95_ms: 3.50,
            passed: true,
        };
        let output = format_summary(&summary, &config);
        assert!(output.contains("[PASS]"));
        assert!(!output.contains("super_secret_token"));
        assert!(!output.contains("hunter2"));
        assert!(!output.contains("alice:"));
        assert!(!output.contains("foo=bar"));
        assert!(output.contains("gw_l...9999"));
    }
}
