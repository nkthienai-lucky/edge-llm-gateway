use std::cell::RefCell;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use rand::Rng;
use rand::rngs::SmallRng;
use ring::digest::{SHA256, digest};
use ring::hmac;
use rusqlite::{OptionalExtension, params};
use serde_json::json;

use crate::AppState;
use crate::LocalConfig;
use crate::db::unix_now_sec;

const BASE62_ALPHABET: &[u8; 62] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

static HDR_X_GW_REQUEST_ID: HeaderName = HeaderName::from_static("x-gw-request-id");
static HDR_RETRY_AFTER: HeaderName = HeaderName::from_static("retry-after");

thread_local! {
    static FAST_REQ_RNG: RefCell<SmallRng> = RefCell::new(rand::make_rng());
}

/// Request ID attached to extensions and every response's `X-GW-Request-Id` header
/// stored inline as 36 ASCII bytes (`xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx`).
#[derive(Debug, Clone, Copy)]
pub struct RequestId(pub [u8; 36]);

impl RequestId {
    /// Generates a UUIDv4-formatted request ID on the stack using a thread-local fast RNG.
    #[inline]
    pub fn generate() -> Self {
        let mut raw = [0u8; 16];
        FAST_REQ_RNG.with(|cell| {
            cell.borrow_mut().fill_bytes(&mut raw);
        });
        raw[6] = (raw[6] & 0x0f) | 0x40;
        raw[8] = (raw[8] & 0x3f) | 0x80;

        let mut buf = [b'-'; 36];
        const GROUPS: [(usize, usize, usize); 5] =
            [(0, 0, 4), (9, 4, 6), (14, 6, 8), (19, 8, 10), (24, 10, 16)];
        for (out_start, in_start, in_end) in GROUPS {
            for (offset, idx) in (in_start..in_end).enumerate() {
                let byte = raw[idx];
                buf[out_start + offset * 2] = HEX_LOWER[(byte >> 4) as usize];
                buf[out_start + offset * 2 + 1] = HEX_LOWER[(byte & 0x0f) as usize];
            }
        }
        Self(buf)
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap_or("")
    }

    #[inline]
    pub fn to_header_value(&self) -> HeaderValue {
        HeaderValue::from_bytes(&self.0)
            .unwrap_or_else(|_| HeaderValue::from_static("00000000-0000-4000-8000-000000000000"))
    }
}

/// Authenticated tenant and key context matching the edge worker's `AuthContext`.
#[derive(Debug, Clone)]
pub struct AuthContext {
    pub tenant_id: Arc<str>,
    pub tenant_plan: String,
    pub privacy_mode: String,
    pub daily_budget_usd: f64,
    pub api_key_id: Arc<str>,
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
            headers.insert(HDR_X_GW_REQUEST_ID.clone(), val);
        }
        if let Some(retry_after) = self.retry_after_sec {
            let mut buf = itoa::Buffer::new();
            if let Ok(val) = HeaderValue::from_bytes(buf.format(retry_after).as_bytes()) {
                headers.insert(HDR_RETRY_AFTER.clone(), val);
            }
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
    let digest_a = digest(&SHA256, a.as_bytes());
    let digest_b = digest(&SHA256, b.as_bytes());
    let mut diff = 0u8;
    for (&x, &y) in digest_a.as_ref().iter().zip(digest_b.as_ref()) {
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

/// Computes raw 32-byte HMAC-SHA256(key, raw_key) using a precomputed `ring::hmac::Key`.
#[inline]
pub fn hmac_key_digest_with_key(key: &hmac::Key, raw_key: &str) -> [u8; 32] {
    let tag = hmac::sign(key, raw_key.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(tag.as_ref());
    out
}

/// Computes raw 32-byte HMAC-SHA256(pepper, raw_key).
pub fn hmac_key_digest(pepper: &str, raw_key: &str) -> [u8; 32] {
    let key = hmac::Key::new(hmac::HMAC_SHA256, pepper.as_bytes());
    hmac_key_digest_with_key(&key, raw_key)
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
    let pepper_key = state
        .pepper_hmac_key
        .as_ref()
        .ok_or_else(GatewayError::misconfigured)?;

    if let Some(configured_internal) = non_empty_trimmed(&state.config.internal_token)
        && let Some(header_val) = headers
            .get("x-internal-token")
            .and_then(|v| v.to_str().ok())
        && !header_val.is_empty()
    {
        if !constant_time_equal(header_val, configured_internal) {
            return Err(GatewayError::unauthorized());
        }
        return Ok(state.auth_cache.get_internal_or_init(|| {
            Arc::new(AuthContext {
                tenant_id: Arc::from("ten_default"),
                tenant_plan: "internal".to_string(),
                privacy_mode: "standard".to_string(),
                daily_budget_usd: 0.0,
                api_key_id: Arc::from("internal"),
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
            })
        }));
    }

    let raw_key = extract_bearer_token(headers).ok_or_else(GatewayError::unauthorized)?;
    let digest = hmac_key_digest_with_key(pepper_key, raw_key);
    let now_sec = unix_now_sec();

    if let Some(cached) = state.auth_cache.get(&digest, now_sec) {
        return Ok(cached);
    }
    let auth_gen = state.auth_cache.generation();

    let key_hash = hex::encode(digest);
    let row = state.db.with_read_conn_gw(|conn| {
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
        tenant_id: Arc::from(tenant_id.as_str()),
        tenant_plan: normalized_plan,
        privacy_mode: normalized_privacy,
        daily_budget_usd,
        api_key_id: Arc::from(api_key_id.as_str()),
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
    let request_id = RequestId::generate();
    let path = req.uri().path();
    let is_health_get = *req.method() == Method::GET && path == "/health";
    let is_admin = !is_health_get && is_admin_path(path);
    let is_data_mcp = !is_health_get && !is_admin && is_data_or_mcp_path(path);

    req.extensions_mut().insert(request_id);

    if is_admin {
        if !has_required_secrets(&state.config) {
            return GatewayError::misconfigured().into_response_with_id(request_id.as_str());
        }
        if let Err(err) = verify_admin_auth(req.headers(), &state.config) {
            return err.into_response_with_id(request_id.as_str());
        }
    } else if is_data_mcp {
        if !has_required_secrets(&state.config) {
            return GatewayError::misconfigured().into_response_with_id(request_id.as_str());
        }
        match verify_virtual_key_cached(req.headers(), &state) {
            Ok(auth) => {
                req.extensions_mut().insert(auth);
            }
            Err(err) => {
                return err.into_response_with_id(request_id.as_str());
            }
        }
    }

    let mut res = next.run(req).await;
    res.headers_mut()
        .insert(HDR_X_GW_REQUEST_ID.clone(), request_id.to_header_value());
    res
}
