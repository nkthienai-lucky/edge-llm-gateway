//! Native Rust Axum local gateway server backed by bundled SQLite (`rusqlite`)
//! and pure `rustls-tls` upstream proxying.

pub mod auth;
pub mod cache;
pub mod db;
pub mod routes;
pub mod upstream;

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::middleware;
use axum::routing::{any, get};
use reqwest::redirect::Policy;

use crate::auth::{auth_and_request_id_middleware, non_empty_trimmed};
use crate::cache::{AuthCache, BodyMemoCache, PromptCache, RateLimitStore, ResponseCache};
use crate::db::LocalDb;

pub const DEFAULT_SQLITE_PATH: &str = "./.wrangler/gw-local.db";
pub const DEFAULT_LLM_BASE_URL: &str = "http://127.0.0.1:8080/v1";
pub const DEFAULT_LLM_MODEL: &str = "Qwen/Qwen3.5-9B";
pub const DEFAULT_MAX_REQUEST_BYTES: usize = 65_536;
pub const DEFAULT_TTFT_TIMEOUT_MS: u64 = 8_000;
pub const DEFAULT_IDLE_CHUNK_TIMEOUT_MS: u64 = 10_000;

/// Runtime configuration for `gw-local`.
#[derive(Debug, Clone)]
pub struct LocalConfig {
    pub sqlite_path: String,
    pub llm_base_url: String,
    pub llm_model: String,
    pub mock_upstream: bool,
    pub admin_token: Option<String>,
    pub key_pepper: Option<String>,
    pub internal_token: Option<String>,
    pub max_request_bytes: usize,
    pub ttft_timeout_ms: u64,
    pub idle_chunk_timeout_ms: u64,
}

impl Default for LocalConfig {
    fn default() -> Self {
        Self {
            sqlite_path: DEFAULT_SQLITE_PATH.to_string(),
            llm_base_url: DEFAULT_LLM_BASE_URL.to_string(),
            llm_model: DEFAULT_LLM_MODEL.to_string(),
            mock_upstream: false,
            admin_token: None,
            key_pepper: None,
            internal_token: None,
            max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
            ttft_timeout_ms: DEFAULT_TTFT_TIMEOUT_MS,
            idle_chunk_timeout_ms: DEFAULT_IDLE_CHUNK_TIMEOUT_MS,
        }
    }
}

impl LocalConfig {
    /// Reads configuration from standard gateway environment variables.
    pub fn from_env() -> Self {
        let non_empty_env = |key: &str| -> Option<String> {
            std::env::var(key)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let bool_env = |key: &str| -> bool {
            std::env::var(key).ok().is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            })
        };

        Self {
            sqlite_path: non_empty_env("LOCAL_SQLITE_PATH")
                .unwrap_or_else(|| DEFAULT_SQLITE_PATH.to_string()),
            llm_base_url: non_empty_env("LOCAL_LLM_BASE_URL")
                .unwrap_or_else(|| DEFAULT_LLM_BASE_URL.to_string()),
            llm_model: non_empty_env("LOCAL_LLM_MODEL")
                .unwrap_or_else(|| DEFAULT_LLM_MODEL.to_string()),
            mock_upstream: bool_env("LOCAL_MOCK_UPSTREAM"),
            admin_token: non_empty_env("ADMIN_TOKEN")
                .or_else(|| non_empty_env("GATEWAY_ADMIN_TOKEN")),
            key_pepper: non_empty_env("KEY_PEPPER"),
            internal_token: non_empty_env("INTERNAL_TOKEN"),
            max_request_bytes: non_empty_env("MAX_REQUEST_BYTES")
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(DEFAULT_MAX_REQUEST_BYTES),
            ttft_timeout_ms: non_empty_env("TTFT_TIMEOUT_MS")
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(DEFAULT_TTFT_TIMEOUT_MS),
            idle_chunk_timeout_ms: non_empty_env("IDLE_CHUNK_TIMEOUT_MS")
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(DEFAULT_IDLE_CHUNK_TIMEOUT_MS),
        }
    }
}

/// Shared application state for the local Axum gateway.
pub struct AppState {
    pub config: LocalConfig,
    pub db: LocalDb,
    pub http_client: reqwest::Client,
    pub upstream_hits: AtomicU64,
    pub response_cache: ResponseCache,
    pub auth_cache: AuthCache,
    pub prompt_cache: PromptCache,
    pub rate_limits: RateLimitStore,
    pub body_memo_cache: BodyMemoCache,
    pub pepper_hmac_key: Option<ring::hmac::Key>,
}

impl AppState {
    /// Flushes queued async writes and executes a synchronous closure against
    /// the SQLite connection, invalidating in-memory caches on mutation.
    pub fn with_db<T, F>(&self, f: F) -> rusqlite::Result<T>
    where
        F: FnOnce(&mut rusqlite::Connection) -> rusqlite::Result<T>,
    {
        self.db.with_conn(|conn| {
            let before = conn.total_changes();
            let res = f(conn);
            if conn.total_changes() != before {
                self.auth_cache.clear();
                self.prompt_cache.clear();
                self.response_cache.purge(None, None);
                self.rate_limits.clear();
                self.body_memo_cache.clear();
            }
            res
        })
    }

    pub fn local_provider_name(&self) -> &'static str {
        if self.config.mock_upstream {
            "local-mock"
        } else {
            "local-llm"
        }
    }
}

/// Opens SQLite, applies migrations `0001..0006` idempotently, and builds the
/// Axum router with fail-closed auth and `X-GW-Request-Id` middleware.
pub fn build_app(config: LocalConfig) -> Result<(Router, Arc<AppState>)> {
    let db = LocalDb::open(&config.sqlite_path)?;
    let http_client = reqwest::Client::builder()
        .redirect(Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .pool_max_idle_per_host(32)
        .tcp_nodelay(true)
        .http2_adaptive_window(true)
        .http2_keep_alive_interval(Some(Duration::from_secs(15)))
        .build()
        .context("failed to build rustls HTTP client")?;

    let pepper_hmac_key = non_empty_trimmed(&config.key_pepper)
        .map(|pepper| ring::hmac::Key::new(ring::hmac::HMAC_SHA256, pepper.as_bytes()));

    let state = Arc::new(AppState {
        config,
        db,
        http_client,
        upstream_hits: AtomicU64::new(0),
        response_cache: ResponseCache::new(),
        auth_cache: AuthCache::new(),
        prompt_cache: PromptCache::new(),
        rate_limits: RateLimitStore::new(),
        body_memo_cache: BodyMemoCache::new(),
        pepper_hmac_key,
    });

    let router = Router::new()
        .route("/health", get(routes::health))
        .route("/admin/keys", any(routes::route_admin_keys))
        .route("/admin/keys/{id}", any(routes::route_admin_key_by_id))
        .route("/admin/overview", any(routes::route_admin_overview))
        .route("/admin/logs", any(routes::route_admin_logs))
        .route("/admin/prompts", any(routes::route_admin_prompts))
        .route("/admin/prompts/{id}", any(routes::route_admin_prompt_by_id))
        .route("/admin/cache/purge", any(routes::route_admin_cache_purge))
        .route("/v1/models", any(routes::route_v1_models))
        .route(
            "/v1/chat/completions",
            any(routes::route_v1_chat_completions),
        )
        .route("/mcp", any(routes::route_mcp))
        .route("/sse", any(routes::route_sse))
        .fallback(routes::not_found_handler)
        .layer(DefaultBodyLimit::disable())
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            auth_and_request_id_middleware,
        ))
        .with_state(Arc::clone(&state));

    Ok((router, state))
}
