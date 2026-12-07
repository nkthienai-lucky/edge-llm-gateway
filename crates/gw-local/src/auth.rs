use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use hmac::{Hmac, Mac};
use rusqlite::{OptionalExtension, params};
use serde_json::json;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::AppState;
use crate::LocalConfig;
use crate::db::unix_now_sec;

const BASE62_ALPHABET: &[u8; 62] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

type HmacSha256 = Hmac<Sha256>;

/// Request ID attached to extensions and every response's `X-GW-Request-Id` header.
#[derive(Debug, Clone)]
pub struct RequestId(pub String);

/// Authenticated tenant and key context matching the edge worker's `AuthContext`.
#[derive(Debug, Clone)]
pub struct AuthContext {
    pub tenant_id: String,
    pub tenant_plan: String,
    pub privacy_mode: String,
    pub daily_budget_usd: f64,
    pub api_key_id: String,
    pub scopes: Vec<String>,
    pub allowed_routes: Vec<String>,
    pub rpm_limit: i64,
    pub rpd_limit: i64,
    pub tpm_limit: i64,
    pub is_internal: bool,
}

impl AuthContext {
    pub fn has_scope(&self, scope: &str) -> bool {
        self.scopes.iter().any(|s| s == scope)
    }

    pub fn allows_route(&self, route: &str) -> bool {
        self.allowed_routes.is_empty() || self.allowed_routes.iter().any(|r| r == route)
    }
}

/// Unified gateway error rendering the JSON envelope without leaking secrets.
#[derive(Debug, Clone)]
pub struct GatewayError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
    pub retry_after_sec: Option<i64>,
}

impl GatewayError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            retry_after_sec: None,
        }
    }

    pub fn rate_limited(message: impl Into<String>, retry_after_sec: i64) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            code: "rate_limit_exceeded",
            message: message.into(),
            retry_after_sec: Some(retry_after_sec),
        }
    }

    pub fn unauthorized() -> Self {
        Self::new(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "Missing or invalid authorization credentials.",
        )
    }

    pub fn misconfigured() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_misconfigured",
            "Gateway is missing required security configuration.",
        )
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", message)
    }

    pub fn method_not_allowed(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
            message,
        )
    }

    pub fn forbidden(message: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, "route_forbidden", message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", message)
    }

    pub fn into_response_with_id(self, request_id: &str) -> Response {
        let body = json!({
            "error": {
                "code": self.code,
                "message": self.message,
                "type": "gateway_error",
                "request_id": request_id,
            }
        });

        let mut res = (self.status, axum::Json(body)).into_response();
        let headers = res.headers_mut();
        if let Ok(val) = HeaderValue::from_str(request_id) {
            headers.insert(HeaderName::from_static("x-gw-request-id"), val);
        }
        if let Some(retry_after) = self.retry_after_sec
            && let Ok(val) = HeaderValue::from_str(&retry_after.to_string())
        {
            headers.insert(HeaderName::from_static("retry-after"), val);
        }
        res
    }
}

pub fn parse_csv_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// Constant-time comparison over SHA-256 digests without early exit.
pub fn constant_time_equal(a: &str, b: &str) -> bool {
    let digest_a = Sha256::digest(a.as_bytes());
    let digest_b = Sha256::digest(b.as_bytes());
    let mut diff = 0u8;
    for (x, y) in digest_a.iter().zip(digest_b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Computes raw 32-byte HMAC-SHA256(pepper, raw_key).
pub fn hmac_key_digest(pepper: &str, raw_key: &str) -> [u8; 32] {
    let mut mac =
        HmacSha256::new_from_slice(pepper.as_bytes()).expect("HMAC accepts keys of any length");
    mac.update(raw_key.as_bytes());
    mac.finalize().into_bytes().into()
}

/// Computes lowercase hex HMAC-SHA256(pepper, raw_key).
pub fn hmac_key_hash(pepper: &str, raw_key: &str) -> String {
    hex::encode(hmac_key_digest(pepper, raw_key))
}

/// Generates an unbiased base62 random secret via OS CSPRNG rejection sampling.
pub fn generate_base62_secret(length: usize) -> Result<String, GatewayError> {
    // 248 is the largest multiple of 62 <= 255.
    const LIMIT: u8 = 248;
    let mut out = String::with_capacity(length);
    let mut buf = vec![0u8; length.saturating_mul(2).max(16)];

    while out.len() < length {
        getrandom::getrandom(&mut buf)
            .map_err(|_| GatewayError::internal("Failed to generate random key material."))?;
        for &byte in &buf {
            if byte < LIMIT {
                out.push(BASE62_ALPHABET[(byte % 62) as usize] as char);
                if out.len() == length {
                    break;
                }
            }
        }
    }
    Ok(out)
}

pub fn non_empty_trimmed(opt: &Option<String>) -> Option<&str> {
    opt.as_deref().map(str::trim).filter(|s| !s.is_empty())
}

pub fn has_required_secrets(config: &LocalConfig) -> bool {
    non_empty_trimmed(&config.admin_token).is_some()
        && non_empty_trimmed(&config.key_pepper).is_some()
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get("authorization")?.to_str().ok()?.trim();
    if raw.len() < 7 {
        return None;
    }
    let (scheme, rest) = raw.split_at(6);
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let token = rest.trim();
    if token.is_empty() { None } else { Some(token) }
}

pub fn verify_admin_auth(headers: &HeaderMap, config: &LocalConfig) -> Result<(), GatewayError> {
    let expected = config
        .admin_token
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(GatewayError::misconfigured)?;
    let token = extract_bearer_token(headers).ok_or_else(GatewayError::unauthorized)?;
    if !constant_time_equal(token, expected) {
        return Err(GatewayError::unauthorized());
    }
    Ok(())
}

pub fn verify_virtual_key_cached(
    headers: &HeaderMap,
    state: &AppState,
) -> Result<Arc<AuthContext>, GatewayError> {
    let pepper = config_pepper(&state.config)?;

    if let Some(configured_internal) = non_empty_trimmed(&state.config.internal_token)
        && let Some(header_val) = headers
            .get("x-internal-token")
            .and_then(|v| v.to_str().ok())
        && !header_val.is_empty()
    {
        if !constant_time_equal(header_val, configured_internal) {
            return Err(GatewayError::unauthorized());
        }
        return Ok(Arc::new(AuthContext {
            tenant_id: "ten_default".to_string(),
            tenant_plan: "internal".to_string(),
            privacy_mode: "standard".to_string(),
            daily_budget_usd: 0.0,
            api_key_id: "internal".to_string(),
            scopes: vec!["chat".to_string(), "embed".to_string(), "mcp".to_string()],
            allowed_routes: vec![
                "auto:fastest".to_string(),
                "auto:smart".to_string(),
                "auto:quota".to_string(),
                "auto:distilled".to_string(),
                "explicit".to_string(),
            ],
            rpm_limit: 1000,
            rpd_limit: 10_000,
            tpm_limit: 1_000_000,
            is_internal: true,
        }));
    }

    let raw_key = extract_bearer_token(headers).ok_or_else(GatewayError::unauthorized)?;
    let digest = hmac_key_digest(pepper, raw_key);
    let now_sec = unix_now_sec();

    if let Some(cached) = state.auth_cache.get(&digest, now_sec) {
        return Ok(cached);
    }
    let auth_gen = state.auth_cache.generation();

    let key_hash = hex::encode(digest);
    let row = state.db.with_conn_gw(|conn| {
        let mut stmt = conn
            .prepare_cached(
                "SELECT
                   k.id AS api_key_id,
                   k.tenant_id,
                   k.scopes,
                   k.allowed_routes,
                   k.rpm_limit,
                   k.rpd_limit,
                   k.tpm_limit,
                   k.is_active AS key_active,
                   k.expires_at,
                   t.plan AS tenant_plan,
                   t.privacy_mode,
                   t.daily_budget_usd,
                   t.is_active AS tenant_active
                 FROM api_keys k
                 JOIN tenants t ON t.id = k.tenant_id
                 WHERE k.key_hash = ?1
                 LIMIT 1",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare virtual key query."))?;
        stmt.query_row(params![key_hash], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)?,
                r.get::<_, Option<i64>>(8)?,
                r.get::<_, String>(9)?,
                r.get::<_, String>(10)?,
                r.get::<_, f64>(11)?,
                r.get::<_, i64>(12)?,
            ))
        })
        .optional()
        .map_err(|_| GatewayError::internal("Failed to query virtual key."))
    })?;

    let Some((
        api_key_id,
        tenant_id,
        scopes,
        allowed_routes,
        rpm_limit,
        rpd_limit,
        tpm_limit,
        key_active,
        expires_at,
        tenant_plan,
        privacy_mode,
        daily_budget_usd,
        tenant_active,
    )) = row
    else {
        return Err(GatewayError::unauthorized());
    };

    if key_active != 1 || tenant_active != 1 {
        return Err(GatewayError::unauthorized());
    }
    if expires_at.is_some_and(|exp| exp <= now_sec) {
        return Err(GatewayError::unauthorized());
    }

    let normalized_plan = match tenant_plan.as_str() {
        "pro" | "internal" => tenant_plan,
        _ => "free".to_string(),
    };
    let normalized_privacy = if privacy_mode == "strict" {
        "strict".to_string()
    } else {
        "standard".to_string()
    };

    let auth = Arc::new(AuthContext {
        tenant_id,
        tenant_plan: normalized_plan,
        privacy_mode: normalized_privacy,
        daily_budget_usd,
        api_key_id,
        scopes: parse_csv_list(&scopes),
        allowed_routes: parse_csv_list(&allowed_routes),
        rpm_limit,
        rpd_limit,
        tpm_limit,
        is_internal: false,
    });
    state
        .auth_cache
        .insert_if_gen(auth_gen, digest, Arc::clone(&auth), expires_at, now_sec);
    Ok(auth)
}

pub fn verify_virtual_key(
    headers: &HeaderMap,
    state: &AppState,
) -> Result<AuthContext, GatewayError> {
    verify_virtual_key_cached(headers, state).map(|arc| (*arc).clone())
}

fn config_pepper(config: &LocalConfig) -> Result<&str, GatewayError> {
    config
        .key_pepper
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(GatewayError::misconfigured)
}

fn is_admin_path(path: &str) -> bool {
    path == "/admin" || path.starts_with("/admin/")
}

fn is_data_or_mcp_path(path: &str) -> bool {
    path == "/v1" || path.starts_with("/v1/") || path == "/mcp" || path == "/sse"
}

/// Outer middleware guaranteeing `X-GW-Request-Id` on all responses and
/// enforcing `503` -> `401` BEFORE `404`/`405`/`410` routing checks.
pub async fn auth_and_request_id_middleware(
    State(state): State<Arc<AppState>>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    let request_id = Uuid::new_v4().to_string();
    let is_health_get = *req.method() == Method::GET && req.uri().path() == "/health";
    let is_admin = !is_health_get && is_admin_path(req.uri().path());
    let is_data_mcp = !is_health_get && !is_admin && is_data_or_mcp_path(req.uri().path());

    req.extensions_mut().insert(RequestId(request_id.clone()));

    if is_admin {
        if !has_required_secrets(&state.config) {
            return GatewayError::misconfigured().into_response_with_id(&request_id);
        }
        if let Err(err) = verify_admin_auth(req.headers(), &state.config) {
            return err.into_response_with_id(&request_id);
        }
    } else if is_data_mcp {
        if !has_required_secrets(&state.config) {
            return GatewayError::misconfigured().into_response_with_id(&request_id);
        }
        match verify_virtual_key_cached(req.headers(), &state) {
            Ok(auth) => {
                req.extensions_mut().insert(auth);
            }
            Err(err) => {
                return err.into_response_with_id(&request_id);
            }
        }
    }

    let mut res = next.run(req).await;
    if let Ok(val) = HeaderValue::from_str(&request_id) {
        res.headers_mut()
            .insert(HeaderName::from_static("x-gw-request-id"), val);
    }
    res
}
