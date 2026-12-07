use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::Extension;
use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures_util::StreamExt;
use gw_core::{CanonicalCacheInputView, canonical_cache_key_digest_ref, scrub_pii_cow};
use rusqlite::{OptionalExtension, params};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::AppState;
use crate::auth::{
    AuthContext, GatewayError, RequestId, generate_base62_secret, hmac_key_hash, parse_csv_list,
};
use crate::cache::{BodyMemoEntry, CachedCompletionEntry, LoadedPrompt, fast_hash_bytes};
use crate::db::{
    QueuedTelemetry, estimate_input_tokens_from_len, load_provider_health,
    lookup_exact_cache_readonly, unix_now_sec,
};
use crate::upstream::{
    build_memory_cache_hit_response, call_upstream_and_respond, validate_json_against_schema,
};

const VIRTUAL_ROUTE_MODELS: &[&str] =
    &["auto:fastest", "auto:smart", "auto:quota", "auto:distilled"];

const VALID_ROLES: &[&str] = &["system", "user", "assistant", "tool"];

fn json_ok(status: StatusCode, payload: Value) -> Response {
    (status, axum::Json(payload)).into_response()
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)?
        .to_str()
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

async fn read_bounded_bytes(
    headers: &HeaderMap,
    body: Body,
    max_bytes: usize,
) -> Result<Bytes, GatewayError> {
    let mut initial_cap = 0usize;
    if let Some(len_header) = headers.get("content-length") {
        let len_str = len_header
            .to_str()
            .map_err(|_| GatewayError::bad_request("Invalid Content-Length header."))?
            .trim();
        let content_len: usize = len_str
            .parse()
            .map_err(|_| GatewayError::bad_request("Invalid Content-Length header."))?;
        if content_len > max_bytes {
            return Err(GatewayError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
                format!("Request body exceeds maximum size of {max_bytes} bytes."),
            ));
        }
        initial_cap = content_len;
    }

    let mut stream = body.into_data_stream();
    let Some(first_res) = stream.next().await else {
        return Ok(Bytes::new());
    };
    let first = first_res.map_err(|_| GatewayError::bad_request("Failed to read request body."))?;
    if first.len() > max_bytes {
        return Err(GatewayError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("Request body exceeds maximum size of {max_bytes} bytes."),
        ));
    }
    let Some(second_res) = stream.next().await else {
        return Ok(first);
    };
    let second =
        second_res.map_err(|_| GatewayError::bad_request("Failed to read request body."))?;
    if first.len().saturating_add(second.len()) > max_bytes {
        return Err(GatewayError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("Request body exceeds maximum size of {max_bytes} bytes."),
        ));
    }

    let mut buf = Vec::with_capacity(initial_cap.max(first.len() + second.len()));
    buf.extend_from_slice(&first);
    buf.extend_from_slice(&second);
    while let Some(chunk_res) = stream.next().await {
        let chunk =
            chunk_res.map_err(|_| GatewayError::bad_request("Failed to read request body."))?;
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(GatewayError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
                format!("Request body exceeds maximum size of {max_bytes} bytes."),
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(Bytes::from(buf))
}

async fn read_bounded_json_with_len(
    headers: &HeaderMap,
    body: Body,
    max_bytes: usize,
) -> Result<(Value, usize), GatewayError> {
    let buf = read_bounded_bytes(headers, body, max_bytes).await?;
    let raw_len = buf.len();
    if raw_len == 0 {
        return Err(GatewayError::bad_request("Request body is required."));
    }
    let text = std::str::from_utf8(&buf)
        .map_err(|_| GatewayError::bad_request("Request body must be valid UTF-8."))?;
    if text.trim().is_empty() {
        return Err(GatewayError::bad_request("Request body is empty."));
    }
    let val = serde_json::from_str::<Value>(text)
        .map_err(|_| GatewayError::bad_request("Malformed JSON request body."))?;
    Ok((val, raw_len))
}

async fn read_bounded_json(
    headers: &HeaderMap,
    body: Body,
    max_bytes: usize,
) -> Result<Value, GatewayError> {
    read_bounded_json_with_len(headers, body, max_bytes)
        .await
        .map(|(v, _)| v)
}

async fn read_bounded_optional_json(
    headers: &HeaderMap,
    body: Body,
    max_bytes: usize,
) -> Result<Value, GatewayError> {
    let buf = read_bounded_bytes(headers, body, max_bytes).await?;
    if buf.is_empty() {
        return Ok(json!({}));
    }
    let text = std::str::from_utf8(&buf)
        .map_err(|_| GatewayError::bad_request("Request body must be valid UTF-8."))?;
    if text.trim().is_empty() {
        return Ok(json!({}));
    }
    let val = serde_json::from_str::<Value>(text)
        .map_err(|_| GatewayError::bad_request("Malformed JSON request body."))?;
    if !val.is_object() {
        return Err(GatewayError::bad_request(
            "Request body must be a JSON object.",
        ));
    }
    Ok(val)
}

fn respond(res: Result<Response, GatewayError>, request_id: &str) -> Response {
    match res {
        Ok(r) => r,
        Err(err) => err.into_response_with_id(request_id),
    }
}

pub async fn health() -> Response {
    json_ok(
        StatusCode::OK,
        json!({
            "status": "ok",
            "region": "local"
        }),
    )
}

pub async fn not_found_handler(Extension(request_id): Extension<RequestId>) -> Response {
    GatewayError::not_found("Route not found.").into_response_with_id(request_id.as_str())
}

pub async fn route_admin_keys(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    Query(query): Query<HashMap<String, String>>,
    method: Method,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let res = match method {
        Method::POST => handle_create_key(&state, &headers, body).await,
        Method::GET => handle_list_keys(&state, &query),
        other => Err(GatewayError::method_not_allowed(format!(
            "Method {other} is not allowed on /admin/keys."
        ))),
    };
    respond(res, request_id.as_str())
}

pub async fn route_admin_key_by_id(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    Path(key_id): Path<String>,
    method: Method,
) -> Response {
    let res = if method == Method::DELETE {
        handle_revoke_key(&state, &key_id)
    } else {
        Err(GatewayError::method_not_allowed(format!(
            "Method {method} is not allowed on /admin/keys/:id."
        )))
    };
    respond(res, request_id.as_str())
}

fn parse_string_list_field(
    val: Option<&Value>,
    field_name: &str,
    fallback: Vec<String>,
) -> Result<Vec<String>, GatewayError> {
    let Some(v) = val else {
        return Ok(fallback);
    };
    if let Some(s) = v.as_str() {
        let items = parse_csv_list(s);
        if items.is_empty() {
            return Err(GatewayError::bad_request(format!(
                "Field '{field_name}' must not be empty."
            )));
        }
        return Ok(items);
    }
    if let Some(arr) = v.as_array() {
        let mut items = Vec::with_capacity(arr.len());
        for entry in arr {
            let Some(s) = entry.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                return Err(GatewayError::bad_request(format!(
                    "Field '{field_name}' must contain non-empty strings."
                )));
            };
            items.push(s.to_string());
        }
        if items.is_empty() {
            return Err(GatewayError::bad_request(format!(
                "Field '{field_name}' must not be empty."
            )));
        }
        return Ok(items);
    }
    Err(GatewayError::bad_request(format!(
        "Field '{field_name}' must be a string or array of strings."
    )))
}

fn parse_positive_int_field(
    val: Option<&Value>,
    field_name: &str,
    fallback: i64,
) -> Result<i64, GatewayError> {
    let Some(v) = val else {
        return Ok(fallback);
    };
    let Some(n) = v.as_i64().filter(|&n| n > 0) else {
        return Err(GatewayError::bad_request(format!(
            "Field '{field_name}' must be a positive integer."
        )));
    };
    Ok(n)
}

async fn handle_create_key(
    state: &AppState,
    headers: &HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let pepper = state
        .config
        .key_pepper
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(GatewayError::misconfigured)?;

    let raw = read_bounded_json(headers, body, state.config.max_request_bytes).await?;
    let obj = raw
        .as_object()
        .ok_or_else(|| GatewayError::bad_request("Request body must be a JSON object."))?;

    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            GatewayError::bad_request("Field 'name' is required and must be a non-empty string.")
        })?;
    if name.len() > 128 {
        return Err(GatewayError::bad_request(
            "Field 'name' must be at most 128 characters.",
        ));
    }

    let tenant_id = match obj.get("tenant_id") {
        None => "ten_default",
        Some(v) => v
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                GatewayError::bad_request("Field 'tenant_id' must be a non-empty string.")
            })?,
    };

    let scopes = parse_string_list_field(
        obj.get("scopes"),
        "scopes",
        vec!["chat".into(), "embed".into(), "mcp".into()],
    )?;
    let allowed_routes = parse_string_list_field(
        obj.get("allowed_routes"),
        "allowed_routes",
        vec![
            "auto:fastest".into(),
            "auto:smart".into(),
            "auto:quota".into(),
            "auto:distilled".into(),
        ],
    )?;
    let rpm_limit = parse_positive_int_field(obj.get("rpm_limit"), "rpm_limit", 20)?;
    let rpd_limit = parse_positive_int_field(obj.get("rpd_limit"), "rpd_limit", 500)?;
    let tpm_limit = parse_positive_int_field(obj.get("tpm_limit"), "tpm_limit", 40_000)?;

    let expires_at: Option<i64> = match obj.get("expires_at") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v.as_i64().filter(|&n| n >= 0).ok_or_else(|| {
                GatewayError::bad_request(
                    "Field 'expires_at' must be a non-negative Unix epoch integer or null.",
                )
            })?;
            Some(n)
        }
    };

    let key_id = format!("key_{}", &Uuid::new_v4().simple().to_string()[..24]);
    let raw_key = format!("gw_live_{}", generate_base62_secret(32)?);
    let key_prefix = raw_key[..12].to_string();
    let key_hash = hmac_key_hash(pepper, &raw_key);
    let created_at = unix_now_sec();

    state.db.with_conn_gw(|conn| {
        let tenant_exists: Option<String> = {
            let mut stmt = conn
                .prepare_cached("SELECT id FROM tenants WHERE id = ?1 AND is_active = 1 LIMIT 1")
                .map_err(|_| GatewayError::internal("Failed to prepare tenant query."))?;
            stmt.query_row(params![tenant_id], |r| r.get(0))
                .optional()
                .map_err(|_| GatewayError::internal("Failed to check tenant."))?
        };
        if tenant_exists.is_none() {
            return Err(GatewayError::bad_request(format!(
                "Active tenant '{tenant_id}' does not exist."
            )));
        }

        let mut stmt = conn
            .prepare_cached(
                "INSERT INTO api_keys (
                   id, tenant_id, name, key_prefix, key_hash,
                   scopes, allowed_routes, rpm_limit, rpd_limit, tpm_limit,
                   is_active, expires_at, created_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 1, ?11, ?12)",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare virtual API key insert."))?;
        stmt.execute(params![
            key_id,
            tenant_id,
            name,
            key_prefix,
            key_hash,
            scopes.join(","),
            allowed_routes.join(","),
            rpm_limit,
            rpd_limit,
            tpm_limit,
            expires_at,
            created_at,
        ])
        .map_err(|_| GatewayError::internal("Failed to store virtual API key."))?;
        Ok(())
    })?;

    Ok(json_ok(
        StatusCode::CREATED,
        json!({
            "id": key_id,
            "tenant_id": tenant_id,
            "name": name,
            "key_prefix": key_prefix,
            "raw_key": raw_key,
            "scopes": scopes,
            "allowed_routes": allowed_routes,
            "rpm_limit": rpm_limit,
            "rpd_limit": rpd_limit,
            "tpm_limit": tpm_limit,
            "is_active": true,
            "expires_at": expires_at,
            "created_at": created_at,
        }),
    ))
}

fn handle_list_keys(
    state: &AppState,
    query: &HashMap<String, String>,
) -> Result<Response, GatewayError> {
    let tenant_filter = query
        .get("tenant_id")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let keys = state.db.with_read_conn_gw(|conn| {
        let mut out = Vec::new();
        let sql = if tenant_filter.is_some() {
            "SELECT id, tenant_id, name, key_prefix, scopes, allowed_routes,
                    rpm_limit, rpd_limit, tpm_limit, is_active, last_used_at, expires_at, created_at
             FROM api_keys WHERE tenant_id = ?1 ORDER BY created_at DESC, id ASC"
        } else {
            "SELECT id, tenant_id, name, key_prefix, scopes, allowed_routes,
                    rpm_limit, rpd_limit, tpm_limit, is_active, last_used_at, expires_at, created_at
             FROM api_keys ORDER BY created_at DESC, id ASC"
        };
        let mut stmt = conn
            .prepare_cached(sql)
            .map_err(|_| GatewayError::internal("Failed to prepare api_keys query."))?;

        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<Value> {
            let scopes_raw: String = r.get(4)?;
            let routes_raw: String = r.get(5)?;
            let active: i64 = r.get(9)?;
            Ok(json!({
                "id": r.get::<_, String>(0)?,
                "tenant_id": r.get::<_, String>(1)?,
                "name": r.get::<_, String>(2)?,
                "key_prefix": r.get::<_, String>(3)?,
                "scopes": parse_csv_list(&scopes_raw),
                "allowed_routes": parse_csv_list(&routes_raw),
                "rpm_limit": r.get::<_, i64>(6)?,
                "rpd_limit": r.get::<_, i64>(7)?,
                "tpm_limit": r.get::<_, i64>(8)?,
                "is_active": active == 1,
                "last_used_at": r.get::<_, Option<i64>>(10)?,
                "expires_at": r.get::<_, Option<i64>>(11)?,
                "created_at": r.get::<_, i64>(12)?,
            }))
        };

        let rows = if let Some(tid) = tenant_filter {
            stmt.query_map(params![tid], map_row)
        } else {
            stmt.query_map([], map_row)
        }
        .map_err(|_| GatewayError::internal("Failed to list api_keys."))?;

        for row in rows {
            out.push(row.map_err(|_| GatewayError::internal("Failed to decode api_keys row."))?);
        }
        Ok(out)
    })?;

    Ok(json_ok(StatusCode::OK, json!({ "keys": keys })))
}

fn handle_revoke_key(state: &AppState, key_id: &str) -> Result<Response, GatewayError> {
    state.db.flush();
    let changed = state.db.with_conn_gw(|conn| {
        let exists: Option<String> = {
            let mut stmt = conn
                .prepare_cached("SELECT id FROM api_keys WHERE id = ?1 LIMIT 1")
                .map_err(|_| GatewayError::internal("Failed to prepare API key query."))?;
            stmt.query_row(params![key_id], |r| r.get(0))
                .optional()
                .map_err(|_| GatewayError::internal("Failed to query API key."))?
        };
        if exists.is_none() {
            return Err(GatewayError::not_found("API key not found."));
        }
        let mut stmt = conn
            .prepare_cached("UPDATE api_keys SET is_active = 0 WHERE id = ?1")
            .map_err(|_| GatewayError::internal("Failed to prepare API key revoke."))?;
        stmt.execute(params![key_id])
            .map_err(|_| GatewayError::internal("Failed to revoke API key."))
    })?;
    let _ = changed;
    state.auth_cache.invalidate_by_key_id(key_id);
    state.rate_limits.invalidate_key(key_id);

    Ok(json_ok(
        StatusCode::OK,
        json!({
            "id": key_id,
            "revoked": true,
            "is_active": false,
        }),
    ))
}

pub async fn route_admin_overview(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    method: Method,
) -> Response {
    if method != Method::GET {
        return GatewayError::method_not_allowed(format!(
            "Method {method} is not allowed on /admin/overview."
        ))
        .into_response_with_id(request_id.as_str());
    }

    state.db.flush();
    let now_sec = unix_now_sec();
    let since_sec = now_sec - 86_400;
    let local_provider = state.local_provider_name();

    let res = state.db.with_read_conn_gw(|conn| {
        let (total_requests, error_count, hit_l1, hit_l2, miss, bypass): (i64, i64, i64, i64, i64, i64) = {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT
                       COUNT(*),
                       COALESCE(SUM(CASE WHEN status_code >= 400 OR error_code IS NOT NULL THEN 1 ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN cache_status = 'HIT-L1' THEN 1 ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN cache_status = 'HIT-L2' THEN 1 ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN cache_status = 'MISS' THEN 1 ELSE 0 END), 0),
                       COALESCE(SUM(CASE WHEN cache_status = 'BYPASS' THEN 1 ELSE 0 END), 0)
                     FROM request_logs
                     WHERE created_at >= ?1",
                )
                .map_err(|_| GatewayError::internal("Failed to prepare request_logs aggregate."))?;
            stmt.query_row(params![since_sec], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                ))
            })
            .map_err(|_| GatewayError::internal("Failed to aggregate request_logs."))?
        };

        let mut ttfts: Vec<i64> = {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT ttft_ms FROM request_logs
                     WHERE created_at >= ?1 AND ttft_ms IS NOT NULL
                     ORDER BY created_at DESC LIMIT 2000",
                )
                .map_err(|_| GatewayError::internal("Failed to query ttft_ms."))?;
            let collected: Vec<i64> = stmt
                .query_map(params![since_sec], |r| r.get::<_, i64>(0))
                .map_err(|_| GatewayError::internal("Failed to iterate ttft_ms."))?
                .filter_map(Result::ok)
                .collect();
            collected
        };
        ttfts.sort_unstable();

        let percentile = |pct: usize| -> Option<i64> {
            if ttfts.is_empty() {
                None
            } else {
                let idx = ((pct * ttfts.len()).div_ceil(100))
                    .saturating_sub(1)
                    .min(ttfts.len() - 1);
                Some(ttfts[idx])
            }
        };

        let hit_rate = if total_requests > 0 {
            (hit_l1 + hit_l2) as f64 / total_requests as f64
        } else {
            0.0
        };

        let providers = load_provider_health(conn, now_sec, local_provider)?;

        Ok(json_ok(
            StatusCode::OK,
            json!({
                "window_hours": 24,
                "total_requests": total_requests,
                "error_count": error_count,
                "cache": {
                    "hit_l1": hit_l1,
                    "hit_l2": hit_l2,
                    "miss": miss,
                    "bypass": bypass,
                    "hit_rate": hit_rate,
                },
                "latency_ms": {
                    "p50_ttft_ms": percentile(50),
                    "p95_ttft_ms": percentile(95),
                },
                "providers": providers,
            }),
        ))
    });

    respond(res, request_id.as_str())
}

pub async fn route_admin_logs(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    Query(query): Query<HashMap<String, String>>,
    method: Method,
) -> Response {
    if method != Method::GET {
        return GatewayError::method_not_allowed(format!(
            "Method {method} is not allowed on /admin/logs."
        ))
        .into_response_with_id(request_id.as_str());
    }

    state.db.flush();

    let res = (|| -> Result<Response, GatewayError> {
        let tenant_id = query
            .get("tenant_id")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());
        let provider = query
            .get("provider")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());

        let status_code: Option<i64> = match query
            .get("status_code")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            None => None,
            Some(raw) => {
                let parsed: i64 = raw.parse().map_err(|_| {
                    GatewayError::bad_request(
                        "Query parameter 'status_code' must be an HTTP status integer (100-599).",
                    )
                })?;
                if !(100..=599).contains(&parsed) {
                    return Err(GatewayError::bad_request(
                        "Query parameter 'status_code' must be an HTTP status integer (100-599).",
                    ));
                }
                Some(parsed)
            }
        };

        let limit: i64 = match query
            .get("limit")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            None => 50,
            Some(raw) => {
                let parsed: i64 = raw.parse().map_err(|_| {
                    GatewayError::bad_request("Query parameter 'limit' must be a positive integer.")
                })?;
                if parsed <= 0 {
                    return Err(GatewayError::bad_request(
                        "Query parameter 'limit' must be a positive integer.",
                    ));
                }
                parsed.min(100)
            }
        };

        let mut conditions = Vec::new();
        let mut binds: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(tid) = tenant_id {
            binds.push(rusqlite::types::Value::Text(tid.to_string()));
            conditions.push(format!("tenant_id = ?{}", binds.len()));
        }
        if let Some(p) = provider {
            binds.push(rusqlite::types::Value::Text(p.to_string()));
            conditions.push(format!("provider = ?{}", binds.len()));
        }
        if let Some(sc) = status_code {
            binds.push(rusqlite::types::Value::Integer(sc));
            conditions.push(format!("status_code = ?{}", binds.len()));
        }
        binds.push(rusqlite::types::Value::Integer(limit));
        let where_clause = if conditions.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", conditions.join(" AND "))
        };
        let sql = format!(
            "SELECT id, tenant_id, api_key_id, route_mode, provider, model_used,
                    prompt_ref, experiment_ref, cache_status, status_code, error_code,
                    ttft_ms, total_ms, prompt_tokens, completion_tokens,
                    estimated_cost_usd, created_at
             FROM request_logs
             {where_clause}
             ORDER BY created_at DESC, id ASC
             LIMIT ?{}",
            binds.len()
        );

        let logs = state.db.with_read_conn_gw(|conn| {
            let mut stmt = conn
                .prepare(&sql)
                .map_err(|_| GatewayError::internal("Failed to prepare request_logs query."))?;
            let param_refs: Vec<&dyn rusqlite::ToSql> =
                binds.iter().map(|v| v as &dyn rusqlite::ToSql).collect();
            let rows = stmt
                .query_map(param_refs.as_slice(), |r| {
                    Ok(json!({
                        "id": r.get::<_, String>(0)?,
                        "tenant_id": r.get::<_, String>(1)?,
                        "api_key_id": r.get::<_, String>(2)?,
                        "route_mode": r.get::<_, String>(3)?,
                        "provider": r.get::<_, String>(4)?,
                        "model_used": r.get::<_, String>(5)?,
                        "prompt_ref": r.get::<_, Option<String>>(6)?,
                        "experiment_ref": r.get::<_, Option<String>>(7)?,
                        "cache_status": r.get::<_, String>(8)?,
                        "status_code": r.get::<_, i64>(9)?,
                        "error_code": r.get::<_, Option<String>>(10)?,
                        "ttft_ms": r.get::<_, Option<i64>>(11)?,
                        "total_ms": r.get::<_, i64>(12)?,
                        "prompt_tokens": r.get::<_, i64>(13)?,
                        "completion_tokens": r.get::<_, i64>(14)?,
                        "estimated_cost_usd": r.get::<_, f64>(15)?,
                        "created_at": r.get::<_, i64>(16)?,
                    }))
                })
                .map_err(|_| GatewayError::internal("Failed to execute request_logs query."))?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row.map_err(|_| GatewayError::internal("Failed to decode log row."))?);
            }
            Ok(out)
        })?;

        Ok(json_ok(
            StatusCode::OK,
            json!({ "logs": logs, "limit": limit }),
        ))
    })();

    respond(res, request_id.as_str())
}

pub async fn route_admin_cache_purge(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    method: Method,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if method != Method::POST {
        return GatewayError::method_not_allowed(format!(
            "Method {method} is not allowed on /admin/cache/purge."
        ))
        .into_response_with_id(request_id.as_str());
    }

    let res = async {
        state.db.flush();
        let raw =
            read_bounded_optional_json(&headers, body, state.config.max_request_bytes).await?;
        let obj = raw
            .as_object()
            .ok_or_else(|| GatewayError::bad_request("Request body must be a JSON object."))?;

        let tenant_id = match obj.get("tenant_id") {
            None => None,
            Some(v) => Some(
                v.as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        GatewayError::bad_request("Field 'tenant_id' must be a non-empty string.")
                    })?
                    .to_string(),
            ),
        };
        let cache_key = match obj.get("cache_key") {
            None => None,
            Some(v) => Some(
                v.as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        GatewayError::bad_request("Field 'cache_key' must be a non-empty string.")
                    })?
                    .to_string(),
            ),
        };
        let reset_circuit_breakers = match obj.get("reset_circuit_breakers") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| {
                GatewayError::bad_request("Field 'reset_circuit_breakers' must be a boolean.")
            })?,
        };

        let mut conditions = Vec::new();
        let mut binds: Vec<String> = Vec::new();
        if let Some(ref tid) = tenant_id {
            binds.push(tid.clone());
            conditions.push(format!("tenant_id = ?{}", binds.len()));
        }
        if let Some(ref ck) = cache_key {
            binds.push(ck.clone());
            conditions.push(format!("cache_key = ?{}", binds.len()));
        }
        let where_clause = if conditions.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", conditions.join(" AND "))
        };
        let delete_sql = format!("DELETE FROM exact_cache {where_clause}");

        let purged_rows = state.db.with_conn_gw(|conn| {
            let param_refs: Vec<&dyn rusqlite::ToSql> =
                binds.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let count = conn
                .execute(&delete_sql, param_refs.as_slice())
                .map_err(|_| GatewayError::internal("Failed to purge exact_cache."))?;

            if reset_circuit_breakers {
                let now_sec = unix_now_sec();
                let mut stmt = conn
                    .prepare_cached(
                        "UPDATE provider_health
                         SET circuit_state = 'CLOSED',
                             consecutive_failures = 0,
                             cooldown_until = 0,
                             last_error_code = NULL,
                             updated_at = ?1",
                    )
                    .map_err(|_| {
                        GatewayError::internal("Failed to prepare provider_health reset.")
                    })?;
                stmt.execute(params![now_sec])
                    .map_err(|_| GatewayError::internal("Failed to reset provider_health."))?;
            }
            Ok(count)
        })?;
        state
            .response_cache
            .purge(tenant_id.as_deref(), cache_key.as_deref());

        Ok(json_ok(
            StatusCode::OK,
            json!({
                "purged_rows": purged_rows,
                "purged_vectors": 0,
                "circuit_breakers_reset": reset_circuit_breakers,
            }),
        ))
    }
    .await;

    respond(res, request_id.as_str())
}

fn parse_prompt_spec(spec: &str) -> Result<(String, Option<i64>), GatewayError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(GatewayError::bad_request(
            "Prompt specification must not be empty.",
        ));
    }
    let valid_slug = |s: &str| {
        !s.is_empty()
            && s.len() <= 128
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
    };

    if let Some(at_idx) = trimmed.find('@') {
        let slug = &trimmed[..at_idx];
        let version_part = &trimmed[at_idx + 1..];
        if !valid_slug(slug) {
            return Err(GatewayError::bad_request(format!(
                "Invalid prompt slug in '{trimmed}'."
            )));
        }
        let num_str = version_part.strip_prefix('v').ok_or_else(|| {
            GatewayError::bad_request(format!(
                "Invalid prompt version in '{trimmed}'; expected '<slug>@v<N>'."
            ))
        })?;
        let version: i64 = num_str.parse().ok().filter(|&v| v >= 1).ok_or_else(|| {
            GatewayError::bad_request(format!("Invalid prompt version number in '{trimmed}'."))
        })?;
        Ok((slug.to_string(), Some(version)))
    } else {
        if !valid_slug(trimmed) {
            return Err(GatewayError::bad_request(format!(
                "Invalid prompt slug '{trimmed}'."
            )));
        }
        Ok((trimmed.to_string(), None))
    }
}

fn load_prompt_by_spec(
    conn: &mut rusqlite::Connection,
    spec: &str,
) -> Result<LoadedPrompt, GatewayError> {
    let (slug, version) = parse_prompt_spec(spec)?;
    let row = if let Some(ver) = version {
        let mut stmt = conn
            .prepare_cached(
                "SELECT slug, version, system_template, json_schema, default_route
                 FROM prompts WHERE slug = ?1 AND version = ?2 AND is_active = 1 LIMIT 1",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare prompt version query."))?;
        stmt.query_row(params![slug, ver], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, String>(4)?,
            ))
        })
        .optional()
    } else {
        let mut stmt = conn
            .prepare_cached(
                "SELECT slug, version, system_template, json_schema, default_route
                 FROM prompts WHERE slug = ?1 AND is_active = 1 ORDER BY version DESC LIMIT 1",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare latest prompt query."))?;
        stmt.query_row(params![slug], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, String>(4)?,
            ))
        })
        .optional()
    }
    .map_err(|_| GatewayError::internal("Failed to query prompts table."))?;

    let Some((slug, version, system_template, json_schema_raw, default_route)) = row else {
        return Err(GatewayError::not_found(format!(
            "Active prompt '{}' was not found.",
            spec.trim()
        )));
    };

    let json_schema = json_schema_raw
        .as_deref()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .filter(|v| v.is_object());

    Ok(LoadedPrompt {
        prompt_ref: Arc::from(format!("{slug}@v{version}")),
        slug,
        version,
        system_template,
        json_schema,
        default_route,
    })
}

fn load_prompt_cached(state: &AppState, spec: &str) -> Result<Arc<LoadedPrompt>, GatewayError> {
    let trimmed = spec.trim();
    if let Some(cached) = state.prompt_cache.get(trimmed) {
        return Ok(cached);
    }
    let loaded = Arc::new(
        state
            .db
            .with_read_conn_gw(|conn| load_prompt_by_spec(conn, trimmed))?,
    );
    state.prompt_cache.insert(trimmed, Arc::clone(&loaded));
    Ok(loaded)
}

pub async fn route_admin_prompts(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    Query(query): Query<HashMap<String, String>>,
    method: Method,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let res = match method {
        Method::GET => handle_list_prompts(&state, &query),
        Method::POST => handle_create_prompt(&state, &headers, body).await,
        other => Err(GatewayError::method_not_allowed(format!(
            "Method {other} is not allowed on /admin/prompts."
        ))),
    };
    respond(res, request_id.as_str())
}

fn handle_list_prompts(
    state: &AppState,
    query: &HashMap<String, String>,
) -> Result<Response, GatewayError> {
    let slug_filter = query
        .get("slug")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let active_only = match query
        .get("active_only")
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
    {
        None => true,
        Some(s) if s == "true" => true,
        Some(s) if s == "false" => false,
        Some(_) => {
            return Err(GatewayError::bad_request(
                "Query parameter 'active_only' must be 'true' or 'false'.",
            ));
        }
    };

    let mut conditions = Vec::new();
    let mut binds: Vec<String> = Vec::new();
    if active_only {
        conditions.push("is_active = 1".to_string());
    }
    if let Some(slug) = slug_filter {
        binds.push(slug.to_string());
        conditions.push(format!("slug = ?{}", binds.len()));
    }
    let where_clause = if conditions.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", conditions.join(" AND "))
    };
    let sql = format!(
        "SELECT id, slug, version, system_template, json_schema, default_route, is_active, created_at
         FROM prompts {where_clause} ORDER BY slug ASC, version DESC"
    );

    let prompts = state.db.with_read_conn_gw(|conn| {
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|_| GatewayError::internal("Failed to query prompts."))?;
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            binds.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt
            .query_map(param_refs.as_slice(), |r| {
                let slug: String = r.get(1)?;
                let version: i64 = r.get(2)?;
                let raw_schema: Option<String> = r.get(4)?;
                let parsed_schema = raw_schema
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    .filter(|v| v.is_object());
                let is_active: i64 = r.get(6)?;
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "slug": slug,
                    "version": version,
                    "prompt_ref": format!("{slug}@v{version}"),
                    "system_template": r.get::<_, String>(3)?,
                    "json_schema": parsed_schema,
                    "default_route": r.get::<_, String>(5)?,
                    "is_active": is_active == 1,
                    "created_at": r.get::<_, i64>(7)?,
                }))
            })
            .map_err(|_| GatewayError::internal("Failed to execute prompts query."))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|_| GatewayError::internal("Failed to decode prompt row."))?);
        }
        Ok(out)
    })?;

    Ok(json_ok(StatusCode::OK, json!({ "prompts": prompts })))
}

async fn handle_create_prompt(
    state: &AppState,
    headers: &HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let raw = read_bounded_json(headers, body, state.config.max_request_bytes).await?;
    let obj = raw
        .as_object()
        .ok_or_else(|| GatewayError::bad_request("Request body must be a JSON object."))?;

    let raw_slug = obj.get("slug").and_then(Value::as_str).ok_or_else(|| {
        GatewayError::bad_request("Field 'slug' is required and must be a string.")
    })?;
    let (slug, parsed_ver) = parse_prompt_spec(raw_slug)?;
    if parsed_ver.is_some() {
        return Err(GatewayError::bad_request(
            "Field 'slug' must not include '@v<N>'; pass optional integer 'version' separately.",
        ));
    }

    let system_template = obj
        .get("system_template")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            GatewayError::bad_request(
                "Field 'system_template' is required and must be a non-empty string.",
            )
        })?;

    let default_route = match obj.get("default_route") {
        None => "auto:smart".to_string(),
        Some(v) => {
            let r = v.as_str().map(str::trim).unwrap_or("");
            if !VIRTUAL_ROUTE_MODELS.contains(&r) {
                return Err(GatewayError::bad_request(
                    "Field 'default_route' must be one of auto:fastest, auto:smart, auto:quota, auto:distilled.",
                ));
            }
            r.to_string()
        }
    };

    let is_active = match obj.get("is_active") {
        None => true,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| GatewayError::bad_request("Field 'is_active' must be a boolean."))?,
    };

    let (schema_text, schema_obj): (Option<String>, Option<Value>) = match obj.get("json_schema") {
        None | Some(Value::Null) => (None, None),
        Some(v) if v.is_object() => (
            Some(
                serde_json::to_string(v)
                    .map_err(|_| GatewayError::bad_request("Invalid json_schema object."))?,
            ),
            Some(v.clone()),
        ),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                (None, None)
            } else {
                let parsed: Value = serde_json::from_str(trimmed).map_err(|_| {
                    GatewayError::bad_request("Field 'json_schema' must be valid JSON.")
                })?;
                if !parsed.is_object() {
                    return Err(GatewayError::bad_request(
                        "Field 'json_schema' must decode to a JSON object.",
                    ));
                }
                (
                    Some(
                        serde_json::to_string(&parsed)
                            .map_err(|_| GatewayError::bad_request("Invalid json_schema."))?,
                    ),
                    Some(parsed),
                )
            }
        }
        Some(_) => {
            return Err(GatewayError::bad_request(
                "Field 'json_schema' must be a JSON object, JSON string, or null.",
            ));
        }
    };

    let explicit_version: Option<i64> = match obj.get("version") {
        None => None,
        Some(v) => {
            let ver = v.as_i64().filter(|&n| n >= 1).ok_or_else(|| {
                GatewayError::bad_request("Field 'version' must be a positive integer.")
            })?;
            Some(ver)
        }
    };

    let prompt_id = format!("prm_{}", &Uuid::new_v4().simple().to_string()[..24]);
    let created_at = unix_now_sec();

    let version = state.db.with_conn_gw(|conn| {
        let ver = if let Some(v) = explicit_version {
            v
        } else {
            let mut stmt = conn
                .prepare_cached("SELECT COALESCE(MAX(version), 0) FROM prompts WHERE slug = ?1")
                .map_err(|_| GatewayError::internal("Failed to prepare max prompt query."))?;
            let max_v: i64 = stmt
                .query_row(params![slug], |r| r.get(0))
                .map_err(|_| GatewayError::internal("Failed to query max prompt version."))?;
            max_v + 1
        };

        let mut stmt = conn
            .prepare_cached(
                "INSERT INTO prompts (
                   id, slug, version, system_template, json_schema, default_route, is_active, created_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare prompt insert."))?;
        let insert_res = stmt.execute(params![
            prompt_id,
            slug,
            ver,
            system_template,
            schema_text,
            default_route,
            if is_active { 1 } else { 0 },
            created_at,
        ]);
        if let Err(err) = insert_res {
            let msg = err.to_string();
            if msg.contains("UNIQUE") {
                return Err(GatewayError::new(
                    StatusCode::CONFLICT,
                    "conflict",
                    format!("Prompt '{slug}@v{ver}' already exists."),
                ));
            }
            return Err(GatewayError::internal("Failed to save prompt."));
        }
        Ok(ver)
    })?;
    state.prompt_cache.invalidate_slug(&slug);

    Ok(json_ok(
        StatusCode::CREATED,
        json!({
            "id": prompt_id,
            "slug": slug,
            "version": version,
            "prompt_ref": format!("{slug}@v{version}"),
            "system_template": system_template,
            "json_schema": schema_obj,
            "default_route": default_route,
            "is_active": is_active,
            "created_at": created_at,
        }),
    ))
}

pub async fn route_admin_prompt_by_id(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    Path(prompt_id): Path<String>,
    method: Method,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let res = if method == Method::PATCH {
        handle_patch_prompt(&state, &prompt_id, &headers, body).await
    } else {
        Err(GatewayError::method_not_allowed(format!(
            "Method {method} is not allowed on /admin/prompts/:id."
        )))
    };
    respond(res, request_id.as_str())
}

async fn handle_patch_prompt(
    state: &AppState,
    prompt_id: &str,
    headers: &HeaderMap,
    body: Body,
) -> Result<Response, GatewayError> {
    let raw = read_bounded_json(headers, body, state.config.max_request_bytes).await?;
    let obj = raw
        .as_object()
        .ok_or_else(|| GatewayError::bad_request("Request body must be a JSON object."))?;

    if obj.is_empty() {
        return Err(GatewayError::bad_request(
            "PATCH requires field 'is_active'.",
        ));
    }
    let unknown_keys: Vec<String> = obj
        .keys()
        .filter(|key| key.as_str() != "is_active")
        .cloned()
        .collect();
    if !unknown_keys.is_empty() {
        return Err(GatewayError::bad_request(format!(
            "Unsupported mutable field(s) on /admin/prompts/:id: {}. Only 'is_active' may be updated.",
            unknown_keys.join(", ")
        )));
    }

    let is_active = obj
        .get("is_active")
        .and_then(Value::as_bool)
        .ok_or_else(|| GatewayError::bad_request("Field 'is_active' must be a boolean."))?;

    struct PromptRow {
        id: String,
        slug: String,
        version: i64,
        system_template: String,
        raw_schema: Option<String>,
        default_route: String,
        created_at: i64,
    }

    let (updated, slug_to_invalidate) = state.db.with_conn_gw(|conn| {
        let existing: Option<PromptRow> = {
            let mut stmt = conn
                .prepare_cached(
                    "SELECT id, slug, version, system_template, json_schema, default_route, created_at
                     FROM prompts
                     WHERE id = ?1
                     LIMIT 1",
                )
                .map_err(|_| GatewayError::internal("Failed to prepare prompt lookup."))?;
            stmt.query_row(params![prompt_id], |r| {
                Ok(PromptRow {
                    id: r.get(0)?,
                    slug: r.get(1)?,
                    version: r.get(2)?,
                    system_template: r.get(3)?,
                    raw_schema: r.get(4)?,
                    default_route: r.get(5)?,
                    created_at: r.get(6)?,
                })
            })
            .optional()
            .map_err(|_| GatewayError::internal("Failed to query prompt."))?
        };

        let Some(row) = existing else {
            return Err(GatewayError::not_found("Prompt not found."));
        };

        let mut stmt = conn
            .prepare_cached("UPDATE prompts SET is_active = ?1 WHERE id = ?2")
            .map_err(|_| GatewayError::internal("Failed to prepare prompt update."))?;
        stmt.execute(params![if is_active { 1 } else { 0 }, prompt_id])
            .map_err(|_| GatewayError::internal("Failed to update prompt."))?;

        let parsed_schema = row
            .raw_schema
            .as_deref()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .filter(|v| v.is_object());

        let slug_copy = row.slug.clone();
        Ok((
            json!({
                "id": row.id,
                "slug": row.slug,
                "version": row.version,
                "prompt_ref": format!("{}@v{}", row.slug, row.version),
                "system_template": row.system_template,
                "json_schema": parsed_schema,
                "default_route": row.default_route,
                "is_active": is_active,
                "created_at": row.created_at,
            }),
            slug_copy,
        ))
    })?;
    state.prompt_cache.invalidate_slug(&slug_to_invalidate);

    Ok(json_ok(StatusCode::OK, updated))
}

pub async fn route_v1_models(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    Extension(auth): Extension<Arc<AuthContext>>,
    method: Method,
) -> Response {
    if method != Method::GET {
        return GatewayError::method_not_allowed(format!(
            "Method {method} is not allowed on /v1/models."
        ))
        .into_response_with_id(request_id.as_str());
    }

    let now_sec = unix_now_sec();
    let res = (|| -> Result<Response, GatewayError> {
        state
            .rate_limits
            .check_and_increment(&state.db, &auth, 0, now_sec)?;
        let mut data = Vec::new();
        for &route in VIRTUAL_ROUTE_MODELS {
            if auth.allows_route(route) {
                data.push(json!({
                    "id": route,
                    "object": "model",
                    "created": 0,
                    "owned_by": "gateway",
                }));
            }
        }
        data.push(json!({
            "id": format!("local:{}", state.config.llm_model),
            "object": "model",
            "created": 0,
            "owned_by": "local",
        }));
        Ok(json_ok(
            StatusCode::OK,
            json!({
                "object": "list",
                "data": data,
            }),
        ))
    })();

    respond(res, request_id.as_str())
}

fn validate_chat_body(raw: &Value) -> Result<(), GatewayError> {
    let obj = raw
        .as_object()
        .ok_or_else(|| GatewayError::bad_request("Request body must be a JSON object."))?;

    let messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| GatewayError::bad_request("Field 'messages' must be a non-empty array."))?;

    for msg in messages {
        let role = msg
            .as_object()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !VALID_ROLES.contains(&role) {
            return Err(GatewayError::bad_request(
                "Each message must have a valid 'role' (system, user, assistant, or tool).",
            ));
        }
    }

    if let Some(stream_val) = obj.get("stream")
        && !stream_val.is_boolean()
    {
        return Err(GatewayError::bad_request(
            "Field 'stream' must be a boolean.",
        ));
    }

    if let Some(temp_val) = obj.get("temperature") {
        let ok = temp_val
            .as_f64()
            .is_some_and(|t| t.is_finite() && (0.0..=2.0).contains(&t));
        if !ok {
            return Err(GatewayError::bad_request(
                "Field 'temperature' must be a finite number between 0 and 2.",
            ));
        }
    }

    if let Some(max_tok) = obj.get("max_tokens")
        && !max_tok.as_i64().is_some_and(|n| n > 0)
    {
        return Err(GatewayError::bad_request(
            "Field 'max_tokens' must be a positive integer.",
        ));
    }

    if let Some(n_val) = obj.get("n")
        && n_val.as_i64() != Some(1)
    {
        return Err(GatewayError::bad_request(
            "Gateway currently supports only n = 1.",
        ));
    }

    Ok(())
}

fn apply_prompt_to_body(
    mut body: Value,
    prompt: &LoadedPrompt,
    mode_header: Option<&str>,
) -> Result<Value, GatewayError> {
    let mode = match mode_header.map(str::to_ascii_lowercase).as_deref() {
        None | Some("") | Some("prepend") => "prepend",
        Some("override") => "override",
        Some(other) => {
            return Err(GatewayError::bad_request(format!(
                "Invalid X-GW-Prompt-Mode value '{other}'; expected 'prepend' or 'override'."
            )));
        }
    };

    let obj = match body.as_object_mut() {
        Some(m) => m,
        None => return Ok(json!({})),
    };
    let existing_msgs = match obj.remove("messages") {
        Some(Value::Array(arr)) => arr,
        _ => Vec::new(),
    };

    let mut merged = Vec::with_capacity(existing_msgs.len() + 1);
    merged.push(json!({
        "role": "system",
        "content": prompt.system_template,
    }));
    for msg in existing_msgs {
        if mode == "override" && msg.get("role").and_then(Value::as_str) == Some("system") {
            continue;
        }
        merged.push(msg);
    }
    obj.insert("messages".to_string(), Value::Array(merged));

    if !obj.contains_key("response_format")
        && let Some(schema) = &prompt.json_schema
    {
        let clean_name: String = prompt
            .slug
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        obj.insert(
            "response_format".to_string(),
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": clean_name,
                    "strict": true,
                    "schema": schema,
                }
            }),
        );
    }

    Ok(body)
}

#[inline]
fn static_route_cow(route: &str) -> Cow<'static, str> {
    match route {
        "auto:fastest" => Cow::Borrowed("auto:fastest"),
        "auto:smart" => Cow::Borrowed("auto:smart"),
        "auto:quota" => Cow::Borrowed("auto:quota"),
        "auto:distilled" => Cow::Borrowed("auto:distilled"),
        "explicit" => Cow::Borrowed("explicit"),
        other => Cow::Owned(other.to_string()),
    }
}

fn resolve_route_and_model(
    headers: &HeaderMap,
    body: &Value,
    auth: &AuthContext,
    prompt_default_route: Option<&str>,
    default_local_model: &str,
) -> Result<(Cow<'static, str>, String, String), GatewayError> {
    if let Some(m) = body.get("model")
        && !m.is_string()
    {
        return Err(GatewayError::bad_request(
            "Field 'model' must be a string when provided.",
        ));
    }

    let header_route = header_str(headers, "x-gw-route");
    let body_model = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (route_mode, explicit_model) = if let Some(hr) = header_route {
        if hr == "explicit" {
            let bm = body_model.ok_or_else(|| {
                GatewayError::bad_request(
                    "Explicit route requires model in '<provider>:<model>' format.",
                )
            })?;
            let (prov, model_part) = bm.split_once(':').ok_or_else(|| {
                GatewayError::bad_request(
                    "Explicit route requires model in '<provider>:<model>' format.",
                )
            })?;
            let trimmed_prov = prov.trim();
            let trimmed_model = model_part.trim();
            if trimmed_prov.is_empty() || trimmed_model.is_empty() {
                return Err(GatewayError::bad_request(
                    "Explicit route requires non-empty provider and model name.",
                ));
            }
            let clean_em = format!("{trimmed_prov}:{trimmed_model}");
            (Cow::Borrowed("explicit"), Some(clean_em))
        } else if let Some(&static_r) = VIRTUAL_ROUTE_MODELS.iter().find(|&&r| r == hr) {
            (Cow::Borrowed(static_r), None)
        } else {
            return Err(GatewayError::bad_request(format!(
                "Invalid X-GW-Route value '{hr}'."
            )));
        }
    } else if let Some(bm) = body_model {
        if bm.starts_with("auto:") {
            let Some(&static_r) = VIRTUAL_ROUTE_MODELS.iter().find(|&&r| r == bm) else {
                return Err(GatewayError::bad_request(format!(
                    "Invalid auto route mode '{bm}'."
                )));
            };
            (Cow::Borrowed(static_r), None)
        } else if matches!(bm, "gpt-4o") {
            (Cow::Borrowed("auto:smart"), None)
        } else if matches!(bm, "gpt-4o-mini" | "gpt-3.5-turbo") {
            (Cow::Borrowed("auto:fastest"), None)
        } else if let Some((prov, model_part)) = bm.split_once(':') {
            let trimmed_prov = prov.trim();
            let trimmed_model = model_part.trim();
            if trimmed_prov.is_empty() || trimmed_model.is_empty() {
                return Err(GatewayError::bad_request(format!(
                    "Unsupported provider or empty model in '{bm}'."
                )));
            }
            let clean_em = format!("{trimmed_prov}:{trimmed_model}");
            (Cow::Borrowed("explicit"), Some(clean_em))
        } else if let Some(pdr) = prompt_default_route
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            (static_route_cow(pdr), Some(bm.trim().to_string()))
        } else {
            (Cow::Borrowed("auto:fastest"), Some(bm.trim().to_string()))
        }
    } else if let Some(pdr) = prompt_default_route
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        (static_route_cow(pdr), None)
    } else {
        (Cow::Borrowed("auto:fastest"), None)
    };

    if !auth.allows_route(&route_mode) {
        return Err(GatewayError::forbidden(format!(
            "Route mode '{route_mode}' is not allowed for this API key."
        )));
    }

    let model_group = if route_mode == "explicit" {
        format!(
            "explicit:{}",
            explicit_model.as_deref().unwrap_or(default_local_model)
        )
    } else if let Some(ref em) = explicit_model {
        format!("{route_mode}:{}", em.trim())
    } else {
        route_mode.as_ref().to_string()
    };

    let upstream_model = match explicit_model {
        Some(em) => {
            if let Some((_, m)) = em.split_once(':') {
                m.trim().to_string()
            } else {
                em.trim().to_string()
            }
        }
        None => default_local_model.to_string(),
    };

    Ok((route_mode, model_group, upstream_model))
}

const NON_CANONICAL_MODIFIERS: &[&str] = &[
    "top_p",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "seed",
    "parallel_tool_calls",
    "reasoning_effort",
];

fn has_cache_control_no_store(headers: &HeaderMap) -> bool {
    headers.get_all("cache-control").iter().any(|val| {
        val.to_str().is_ok_and(|raw| {
            raw.split(',')
                .any(|directive| directive.trim().eq_ignore_ascii_case("no-store"))
        })
    })
}

fn evaluate_cacheability(headers: &HeaderMap, body: &Value, auth: &AuthContext) -> (bool, bool) {
    let cache_hdr = header_str(headers, "x-gw-cache")
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let cache_control_no_store = has_cache_control_no_store(headers);
    let body_cache = body
        .get("cache")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let privacy_hdr = header_str(headers, "x-data-privacy")
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    let temp_uncacheable = body
        .get("temperature")
        .and_then(Value::as_f64)
        .is_some_and(|t| !t.is_finite() || !(0.0..=0.05).contains(&t));
    let multi_n = body
        .get("n")
        .is_some_and(|v| !v.is_null() && v.as_f64() != Some(1.0));
    let is_bypass = cache_hdr == "bypass" || cache_control_no_store || body_cache == "bypass";
    let is_strict = privacy_hdr == "strict" || auth.privacy_mode == "strict";
    let has_non_canonical_modifier = NON_CANONICAL_MODIFIERS
        .iter()
        .any(|field| body.get(*field).is_some_and(|v| !v.is_null()));
    let has_conflicting_max_tokens = match (
        body.get("max_tokens").filter(|v| !v.is_null()),
        body.get("max_completion_tokens").filter(|v| !v.is_null()),
    ) {
        (Some(mt), Some(mct)) => match (mt.as_u64(), mct.as_u64()) {
            (Some(a), Some(b)) => a != b,
            _ => mt != mct,
        },
        _ => false,
    };

    if temp_uncacheable
        || multi_n
        || is_bypass
        || is_strict
        || has_non_canonical_modifier
        || has_conflicting_max_tokens
    {
        (false, false)
    } else {
        (true, true)
    }
}

fn parse_and_validate_chat_bytes(raw_bytes: &[u8]) -> Result<Value, GatewayError> {
    let text = std::str::from_utf8(raw_bytes)
        .map_err(|_| GatewayError::bad_request("Request body must be valid UTF-8."))?;
    if text.trim().is_empty() {
        return Err(GatewayError::bad_request("Request body is empty."));
    }
    let val = serde_json::from_str::<Value>(text)
        .map_err(|_| GatewayError::bad_request("Malformed JSON request body."))?;
    validate_chat_body(&val)?;
    Ok(val)
}

#[allow(clippy::too_many_arguments)]
fn serve_l1_or_l2_hit(
    state: &AppState,
    auth: &AuthContext,
    request_id: RequestId,
    route_mode: Cow<'static, str>,
    prompt_ref: Option<&Arc<str>>,
    cache_key_digest: [u8; 32],
    cache_key_hex: Option<&Arc<str>>,
    is_stream: bool,
    start: Instant,
    now_sec: i64,
) -> Result<(Option<Response>, Option<Arc<str>>), GatewayError> {
    if let Some(mem_hit) =
        state
            .response_cache
            .get_digest(cache_key_digest, &auth.tenant_id, now_sec)
    {
        let total_ms = start.elapsed().as_millis() as i64;
        state.db.enqueue_bump_cache_hit(
            Arc::clone(&mem_hit.cache_key_hex),
            Arc::clone(&auth.tenant_id),
        );
        state.db.enqueue_telemetry(QueuedTelemetry {
            request_id: request_id.0,
            tenant_id: Arc::clone(&auth.tenant_id),
            api_key_id: Arc::clone(&auth.api_key_id),
            route_mode: route_mode.clone(),
            provider: "cache",
            model_used: Arc::clone(&mem_hit.model_used),
            prompt_ref: prompt_ref.cloned(),
            experiment_ref: None,
            cache_status: "HIT-L1",
            status_code: 200,
            error_code: None,
            ttft_ms: Some(total_ms),
            total_ms,
            prompt_tokens: 0,
            completion_tokens: 0,
            estimated_cost_usd: 0.0,
            created_at: now_sec,
        });
        let resp = build_memory_cache_hit_response(
            &mem_hit,
            is_stream,
            request_id.as_str(),
            total_ms,
            prompt_ref.map(|p| p.as_ref()),
        );
        return Ok((Some(resp), Some(mem_hit.cache_key_hex.clone())));
    }

    let ck_hex: Arc<str> = match cache_key_hex {
        Some(h) => Arc::clone(h),
        None => Arc::from(hex::encode(cache_key_digest)),
    };

    if let Some(cached) = state.db.with_read_conn_gw(|conn| {
        lookup_exact_cache_readonly(conn, &ck_hex, &auth.tenant_id, now_sec)
    })? {
        let total_ms = start.elapsed().as_millis() as i64;
        let entry = Arc::new(CachedCompletionEntry::new(
            Arc::clone(&ck_hex),
            Arc::from(cached.model_used.as_str()),
            Arc::from(cached.provider.as_str()),
            Bytes::from(cached.response_json),
            cached.prompt_tokens,
            cached.completion_tokens,
            cached.expires_at,
        ));
        state.response_cache.insert_digest(
            cache_key_digest,
            Arc::clone(&auth.tenant_id),
            Arc::clone(&entry),
        );
        state
            .db
            .enqueue_bump_cache_hit(Arc::clone(&ck_hex), Arc::clone(&auth.tenant_id));
        state.db.enqueue_telemetry(QueuedTelemetry {
            request_id: request_id.0,
            tenant_id: Arc::clone(&auth.tenant_id),
            api_key_id: Arc::clone(&auth.api_key_id),
            route_mode: route_mode.clone(),
            provider: "cache",
            model_used: Arc::clone(&entry.model_used),
            prompt_ref: prompt_ref.cloned(),
            experiment_ref: None,
            cache_status: "HIT-L1",
            status_code: 200,
            error_code: None,
            ttft_ms: Some(total_ms),
            total_ms,
            prompt_tokens: 0,
            completion_tokens: 0,
            estimated_cost_usd: 0.0,
            created_at: now_sec,
        });
        let resp = build_memory_cache_hit_response(
            &entry,
            is_stream,
            request_id.as_str(),
            total_ms,
            prompt_ref.map(|p| p.as_ref()),
        );
        return Ok((Some(resp), Some(ck_hex)));
    }

    Ok((None, Some(ck_hex)))
}

async fn execute_chat_pipeline_bytes(
    state: Arc<AppState>,
    headers: &HeaderMap,
    raw_bytes: Bytes,
    auth: &AuthContext,
    request_id: RequestId,
) -> Result<Response, GatewayError> {
    let start = Instant::now();
    let now_sec = unix_now_sec();

    let route_hdr = header_str(headers, "x-gw-route");
    let model_hdr = header_str(headers, "x-gw-model");
    let cache_hdr = header_str(headers, "x-gw-cache");
    let cache_control_no_store = has_cache_control_no_store(headers);
    let privacy_hdr = header_str(headers, "x-data-privacy");
    let prompt_hdr = header_str(headers, "x-gw-prompt");
    let prompt_mode_hdr = header_str(headers, "x-gw-prompt-mode");
    let prompt_gen = state.prompt_cache.generation();
    let auth_privacy_strict = auth.privacy_mode == "strict";
    let body_hash = fast_hash_bytes(&raw_bytes);

    if let Some(memo) = state.body_memo_cache.get(
        body_hash,
        &raw_bytes,
        &auth.tenant_id,
        route_hdr,
        model_hdr,
        cache_hdr,
        cache_control_no_store,
        privacy_hdr,
        prompt_hdr,
        prompt_mode_hdr,
        auth_privacy_strict,
        prompt_gen,
    ) {
        state
            .rate_limits
            .check_and_increment(&state.db, auth, memo.est_tokens, now_sec)?;

        if !auth.allows_route(&memo.route_mode) {
            return Err(GatewayError::forbidden(format!(
                "Route mode '{}' is not allowed for this API key.",
                memo.route_mode
            )));
        }

        if memo.allow_read
            && let (Some(resp), _) = serve_l1_or_l2_hit(
                &state,
                auth,
                request_id,
                memo.route_mode.clone(),
                memo.prompt_ref.as_ref(),
                memo.cache_key,
                Some(&memo.cache_key_hex),
                memo.is_stream,
                start,
                now_sec,
            )?
        {
            return Ok(resp);
        }

        let raw_body = parse_and_validate_chat_bytes(&raw_bytes)?;
        let effective_body = if let Some(spec) = prompt_hdr {
            let prompt = load_prompt_cached(&state, spec)?;
            apply_prompt_to_body(raw_body, &prompt, prompt_mode_hdr)?
        } else {
            raw_body
        };

        let cache_status = if memo.allow_read { "MISS" } else { "BYPASS" };
        let ck_hex = (memo.allow_read || memo.allow_write).then_some(memo.cache_key_hex);
        return call_upstream_and_respond(
            state,
            auth,
            request_id,
            memo.route_mode,
            &memo.model_used,
            &effective_body,
            memo.cache_key,
            ck_hex,
            cache_status,
            memo.allow_write,
            memo.prompt_ref,
            memo.est_tokens,
            start,
        )
        .await;
    }

    let raw_len = raw_bytes.len();
    let raw_body = parse_and_validate_chat_bytes(&raw_bytes)?;
    let est_tokens = estimate_input_tokens_from_len(raw_len);

    state
        .rate_limits
        .check_and_increment(&state.db, auth, est_tokens, now_sec)?;

    let loaded_prompt = if let Some(spec) = prompt_hdr {
        Some(load_prompt_cached(&state, spec)?)
    } else {
        None
    };

    let effective_body = if let Some(ref prompt) = loaded_prompt {
        apply_prompt_to_body(raw_body, prompt, prompt_mode_hdr)?
    } else {
        raw_body
    };

    let prompt_ref: Option<Arc<str>> = loaded_prompt.as_ref().map(|p| Arc::clone(&p.prompt_ref));
    let prompt_default_route = loaded_prompt.as_ref().map(|p| p.default_route.as_str());

    let (route_mode, model_group, model_used) = resolve_route_and_model(
        headers,
        &effective_body,
        auth,
        prompt_default_route,
        &state.config.llm_model,
    )?;

    let (allow_read, allow_write) = evaluate_cacheability(headers, &effective_body, auth);
    let is_stream = effective_body
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if !allow_read && !allow_write {
        return call_upstream_and_respond(
            state,
            auth,
            request_id,
            route_mode,
            &model_used,
            &effective_body,
            [0u8; 32],
            None,
            "BYPASS",
            false,
            prompt_ref,
            est_tokens,
            start,
        )
        .await;
    }

    let canonical_view = CanonicalCacheInputView {
        tenant_scope: Some(&auth.tenant_id),
        route_mode: Some(route_mode.as_ref()),
        model_group: Some(&model_group),
        prompt_ref: prompt_ref.as_deref(),
        experiment_variant: Some("none"),
        temperature: effective_body.get("temperature").and_then(Value::as_f64),
        max_tokens: effective_body
            .get("max_tokens")
            .and_then(Value::as_u64)
            .or_else(|| {
                effective_body
                    .get("max_completion_tokens")
                    .and_then(Value::as_u64)
            }),
        response_format: effective_body.get("response_format"),
        tools: effective_body.get("tools"),
        tool_choice: effective_body.get("tool_choice"),
        messages: effective_body
            .get("messages")
            .and_then(Value::as_array)
            .map(Vec::as_slice),
    };
    let cache_key_digest = canonical_cache_key_digest_ref(&canonical_view)
        .map_err(|e| GatewayError::bad_request(format!("Invalid cache key input: {e}")))?;

    let (maybe_hit, maybe_hex) = if allow_read {
        serve_l1_or_l2_hit(
            &state,
            auth,
            request_id,
            route_mode.clone(),
            prompt_ref.as_ref(),
            cache_key_digest,
            None,
            is_stream,
            start,
            now_sec,
        )?
    } else {
        (None, None)
    };

    let cache_key_hex: Arc<str> =
        maybe_hex.unwrap_or_else(|| Arc::from(hex::encode(cache_key_digest)));
    state.body_memo_cache.insert(BodyMemoEntry {
        body_hash,
        raw_bytes,
        tenant_id: Arc::clone(&auth.tenant_id),
        route_hdr: route_hdr.map(Box::from),
        model_hdr: model_hdr.map(Box::from),
        cache_hdr: cache_hdr.map(Box::from),
        cache_control_no_store,
        privacy_hdr: privacy_hdr.map(Box::from),
        prompt_hdr: prompt_hdr.map(Box::from),
        prompt_mode_hdr: prompt_mode_hdr.map(Box::from),
        auth_privacy_strict,
        prompt_gen,
        route_mode: route_mode.clone(),
        model_group: Arc::from(model_group.as_str()),
        model_used: Arc::from(model_used.as_str()),
        prompt_ref: prompt_ref.clone(),
        allow_read,
        allow_write,
        is_stream,
        est_tokens,
        cache_key: cache_key_digest,
        cache_key_hex: Arc::clone(&cache_key_hex),
    });

    if let Some(resp) = maybe_hit {
        return Ok(resp);
    }

    let cache_status = if allow_read { "MISS" } else { "BYPASS" };
    call_upstream_and_respond(
        state,
        auth,
        request_id,
        route_mode,
        &model_used,
        &effective_body,
        cache_key_digest,
        Some(cache_key_hex),
        cache_status,
        allow_write,
        prompt_ref,
        est_tokens,
        start,
    )
    .await
}

async fn execute_chat_pipeline_value(
    state: Arc<AppState>,
    headers: &HeaderMap,
    raw_body: Value,
    raw_byte_len: usize,
    auth: &AuthContext,
    request_id: RequestId,
) -> Result<Response, GatewayError> {
    let start = Instant::now();
    let now_sec = unix_now_sec();
    let est_tokens = estimate_input_tokens_from_len(raw_byte_len);

    state
        .rate_limits
        .check_and_increment(&state.db, auth, est_tokens, now_sec)?;

    let prompt_spec = header_str(headers, "x-gw-prompt");
    let loaded_prompt = if let Some(spec) = prompt_spec {
        Some(load_prompt_cached(&state, spec)?)
    } else {
        None
    };

    let effective_body = if let Some(ref prompt) = loaded_prompt {
        apply_prompt_to_body(raw_body, prompt, header_str(headers, "x-gw-prompt-mode"))?
    } else {
        raw_body
    };

    let prompt_ref: Option<Arc<str>> = loaded_prompt.as_ref().map(|p| Arc::clone(&p.prompt_ref));
    let prompt_default_route = loaded_prompt.as_ref().map(|p| p.default_route.as_str());

    let (route_mode, model_group, model_used) = resolve_route_and_model(
        headers,
        &effective_body,
        auth,
        prompt_default_route,
        &state.config.llm_model,
    )?;

    let (allow_read, allow_write) = evaluate_cacheability(headers, &effective_body, auth);
    let is_stream = effective_body
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if !allow_read && !allow_write {
        return call_upstream_and_respond(
            state,
            auth,
            request_id,
            route_mode,
            &model_used,
            &effective_body,
            [0u8; 32],
            None,
            "BYPASS",
            false,
            prompt_ref,
            est_tokens,
            start,
        )
        .await;
    }

    let canonical_view = CanonicalCacheInputView {
        tenant_scope: Some(&auth.tenant_id),
        route_mode: Some(route_mode.as_ref()),
        model_group: Some(&model_group),
        prompt_ref: prompt_ref.as_deref(),
        experiment_variant: Some("none"),
        temperature: effective_body.get("temperature").and_then(Value::as_f64),
        max_tokens: effective_body
            .get("max_tokens")
            .and_then(Value::as_u64)
            .or_else(|| {
                effective_body
                    .get("max_completion_tokens")
                    .and_then(Value::as_u64)
            }),
        response_format: effective_body.get("response_format"),
        tools: effective_body.get("tools"),
        tool_choice: effective_body.get("tool_choice"),
        messages: effective_body
            .get("messages")
            .and_then(Value::as_array)
            .map(Vec::as_slice),
    };
    let cache_key_digest = canonical_cache_key_digest_ref(&canonical_view)
        .map_err(|e| GatewayError::bad_request(format!("Invalid cache key input: {e}")))?;

    let ck_hex = if allow_read {
        let (maybe_hit, maybe_hex) = serve_l1_or_l2_hit(
            &state,
            auth,
            request_id,
            route_mode.clone(),
            prompt_ref.as_ref(),
            cache_key_digest,
            None,
            is_stream,
            start,
            now_sec,
        )?;
        if let Some(resp) = maybe_hit {
            return Ok(resp);
        }
        maybe_hex
    } else {
        Some(Arc::from(hex::encode(cache_key_digest)))
    };

    let cache_status = if allow_read { "MISS" } else { "BYPASS" };
    call_upstream_and_respond(
        state,
        auth,
        request_id,
        route_mode,
        &model_used,
        &effective_body,
        cache_key_digest,
        ck_hex,
        cache_status,
        allow_write,
        prompt_ref,
        est_tokens,
        start,
    )
    .await
}

pub async fn route_v1_chat_completions(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    Extension(auth): Extension<Arc<AuthContext>>,
    method: Method,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if method != Method::POST {
        return GatewayError::method_not_allowed(format!(
            "Method {method} is not allowed on /v1/chat/completions."
        ))
        .into_response_with_id(request_id.as_str());
    }

    let res = async {
        if !auth.has_scope("chat") {
            return Err(GatewayError::forbidden(
                "API key does not have required 'chat' scope.",
            ));
        }
        let raw_bytes = read_bounded_bytes(&headers, body, state.config.max_request_bytes).await?;
        if raw_bytes.is_empty() {
            return Err(GatewayError::bad_request("Request body is required."));
        }
        execute_chat_pipeline_bytes(state, &headers, raw_bytes, &auth, request_id).await
    }
    .await;

    respond(res, request_id.as_str())
}

pub async fn route_sse(Extension(request_id): Extension<RequestId>) -> Response {
    GatewayError::new(
        StatusCode::GONE,
        "gone",
        "Legacy GET /sse endpoint is removed; use POST /mcp for Stateless Streamable HTTP.",
    )
    .into_response_with_id(request_id.as_str())
}

fn json_rpc_result(id: Value, result: Value) -> Response {
    json_ok(
        StatusCode::OK,
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result,
        }),
    )
}

fn json_rpc_error(id: Value, code: i64, message: impl Into<String>) -> Response {
    json_ok(
        StatusCode::OK,
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": code,
                "message": message.into(),
            }
        }),
    )
}

fn mcp_tools_list() -> Value {
    json!([
        {
            "name": "gateway_complete",
            "description": "Execute a chat completion through the local gateway router and L1 cache.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "description": "User prompt text to complete." },
                    "route": { "type": "string", "description": "Optional route mode or <provider>:<model>." },
                    "system": { "type": "string", "description": "Optional system prompt." },
                    "max_tokens": { "type": "integer", "minimum": 1, "description": "Optional max completion tokens." }
                },
                "required": ["prompt"],
                "additionalProperties": false
            }
        },
        {
            "name": "gateway_extract_json",
            "description": "Extract structured JSON from text at temperature=0 and validate against the given JSON Schema.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Input text to extract structured data from." },
                    "json_schema": { "type": "object", "description": "JSON Schema object the extracted JSON must satisfy." },
                    "route": { "type": "string", "description": "Optional route mode or <provider>:<model>." }
                },
                "required": ["text", "json_schema"],
                "additionalProperties": false
            }
        },
        {
            "name": "gateway_provider_status",
            "description": "Read provider circuit-breaker state, EWMA TTFT latency, and daily request counts from SQLite.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": false
            }
        },
        {
            "name": "gateway_eval_prompt",
            "description": "Evaluate an active prompt from the Prompt Registry on sample input with optional JSON Schema verification.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt_slug": { "type": "string", "description": "Prompt slug or <slug>@v<N> specification." },
                    "sample_input": { "type": "string", "description": "Sample user input to evaluate the prompt against." },
                    "expected_schema": { "type": "object", "description": "Optional JSON Schema override for response validation." }
                },
                "required": ["prompt_slug", "sample_input"],
                "additionalProperties": false
            }
        }
    ])
}

async fn run_mcp_chat_tool(
    state: Arc<AppState>,
    source_headers: &HeaderMap,
    auth: &AuthContext,
    request_id: RequestId,
    chat_body: Value,
    route: Option<&str>,
    prompt_spec: Option<&str>,
) -> Result<(String, String, String, String, i64, Option<String>), GatewayError> {
    if !auth.has_scope("chat") {
        return Err(GatewayError::forbidden(
            "API key does not have required 'chat' scope.",
        ));
    }

    let mut synthetic_headers = HeaderMap::new();
    for hdr in ["x-data-privacy", "x-commercial-safe"] {
        if let Some(val) = source_headers.get(hdr) {
            synthetic_headers.insert(hdr, val.clone());
        }
    }
    if let Some(spec) = prompt_spec
        && let Ok(val) = axum::http::HeaderValue::from_str(spec)
    {
        synthetic_headers.insert("x-gw-prompt", val);
    }

    let mut effective_body = chat_body;
    if let Some(r) = route.map(str::trim).filter(|s| !s.is_empty()) {
        if r.contains(':') && !r.starts_with("auto:") {
            synthetic_headers.insert(
                "x-gw-route",
                axum::http::HeaderValue::from_static("explicit"),
            );
            if let Some(obj) = effective_body.as_object_mut() {
                obj.insert("model".to_string(), Value::String(r.to_string()));
            }
        } else if let Ok(val) = axum::http::HeaderValue::from_str(r) {
            synthetic_headers.insert("x-gw-route", val);
        }
    }

    let raw_byte_len = serde_json::to_string(&effective_body).map_or(0, |s| s.len());
    let res = execute_chat_pipeline_value(
        state,
        &synthetic_headers,
        effective_body,
        raw_byte_len,
        auth,
        request_id,
    )
    .await?;
    let res_headers = res.headers().clone();
    let bytes = axum::body::to_bytes(res.into_body(), 4 * 1024 * 1024)
        .await
        .map_err(|_| GatewayError::internal("Failed to buffer MCP chat completion."))?;
    let parsed: Value = serde_json::from_slice(&bytes).unwrap_or(json!({}));

    let text = parsed
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let provider = res_headers
        .get("x-gw-provider")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("unknown")
        .to_string();
    let model = res_headers
        .get("x-gw-model-used")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("unknown")
        .to_string();
    let cache_status = res_headers
        .get("x-gw-cache-status")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("MISS")
        .to_string();
    let ttft_ms = res_headers
        .get("x-gw-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    let prompt_version = res_headers
        .get("x-gw-prompt-version")
        .and_then(|v| v.to_str().ok())
        .map(ToOwned::to_owned);

    Ok((text, provider, model, cache_status, ttft_ms, prompt_version))
}

fn validate_extracted_json(
    raw_text: &str,
    schema: Option<&Map<String, Value>>,
) -> (bool, Value, Option<String>) {
    let parsed = serde_json::from_str::<Value>(raw_text).ok();
    let Some(schema_map) = schema else {
        return (true, parsed.unwrap_or(Value::Null), None);
    };
    let Some(val) = parsed else {
        return (
            false,
            Value::Null,
            Some("Response content is not valid JSON.".to_string()),
        );
    };
    match validate_json_against_schema(&val, schema_map, 0) {
        Ok(()) => (true, val, None),
        Err(reason) => (false, val, Some(reason)),
    }
}

pub async fn route_mcp(
    State(state): State<Arc<AppState>>,
    Extension(request_id): Extension<RequestId>,
    Extension(auth): Extension<Arc<AuthContext>>,
    method: Method,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if method != Method::POST {
        return GatewayError::method_not_allowed(
            "Method not allowed; use POST /mcp for Stateless Streamable HTTP.",
        )
        .into_response_with_id(request_id.as_str());
    }

    if !auth.has_scope("mcp") {
        return GatewayError::forbidden("API key does not have required 'mcp' scope.")
            .into_response_with_id(request_id.as_str());
    }

    let raw = match read_bounded_json(&headers, body, state.config.max_request_bytes).await {
        Ok(v) => v,
        Err(err) if err.code == "invalid_request" => {
            return json_rpc_error(Value::Null, -32700, "Parse error");
        }
        Err(err) => return err.into_response_with_id(request_id.as_str()),
    };

    let Some(obj) = raw.as_object() else {
        return json_rpc_error(Value::Null, -32600, "Invalid Request");
    };

    let has_id = obj.contains_key("id");
    let safe_id = match obj.get("id") {
        None | Some(Value::Null) => Value::Null,
        Some(Value::String(s)) => Value::String(s.clone()),
        Some(Value::Number(n))
            if n.is_i64() || n.is_u64() || n.as_f64().is_some_and(f64::is_finite) =>
        {
            Value::Number(n.clone())
        }
        _ => return json_rpc_error(Value::Null, -32600, "Invalid Request"),
    };

    let jsonrpc_ok = obj.get("jsonrpc").and_then(Value::as_str) == Some("2.0");
    let method_name = obj
        .get("method")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (true, Some(rpc_method)) = (jsonrpc_ok, method_name) else {
        return json_rpc_error(safe_id, -32600, "Invalid Request");
    };

    if rpc_method == "notifications/initialized"
        || (!has_id && rpc_method.starts_with("notifications/"))
    {
        return StatusCode::ACCEPTED.into_response();
    }

    match rpc_method {
        "initialize" => json_rpc_result(
            safe_id,
            json!({
                "protocolVersion": "2025-03-26",
                "capabilities": { "tools": {}, "prompts": {} },
                "serverInfo": {
                    "name": "edge-llm-gateway",
                    "version": "0.2.0"
                }
            }),
        ),
        "tools/list" => json_rpc_result(safe_id, json!({ "tools": mcp_tools_list() })),
        "prompts/list" => {
            let res = state.db.with_read_conn_gw(|conn| {
                let mut stmt = conn
                    .prepare_cached(
                        "SELECT slug, version, default_route, json_schema
                         FROM prompts WHERE is_active = 1 ORDER BY slug ASC, version DESC",
                    )
                    .map_err(|_| GatewayError::internal("Failed to list prompts."))?;
                let rows = stmt
                    .query_map([], |r| {
                        let slug: String = r.get(0)?;
                        let version: i64 = r.get(1)?;
                        let default_route: String = r.get(2)?;
                        let schema_raw: Option<String> = r.get(3)?;
                        let has_schema = schema_raw
                            .as_deref()
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                            .is_some_and(|v| v.is_object());
                        Ok(json!({
                            "name": slug,
                            "title": format!("{slug}@v{version}"),
                            "description": format!("Default route: {default_route}"),
                            "_meta": {
                                "version": version,
                                "default_route": default_route,
                                "has_schema": has_schema,
                            }
                        }))
                    })
                    .map_err(|_| GatewayError::internal("Failed to iterate prompts."))?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row.map_err(|_| GatewayError::internal("Failed to decode prompt."))?);
                }
                Ok(out)
            });
            match res {
                Ok(prompts) => json_rpc_result(safe_id, json!({ "prompts": prompts })),
                Err(err) => err.into_response_with_id(request_id.as_str()),
            }
        }
        "prompts/get" => {
            let Some(name) = obj
                .get("params")
                .and_then(Value::as_object)
                .and_then(|p| p.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json_rpc_error(
                    safe_id,
                    -32602,
                    "Invalid params: 'name' must be a non-empty string.",
                );
            };
            match load_prompt_cached(&state, name) {
                Ok(prompt) => json_rpc_result(
                    safe_id,
                    json!({
                        "description": &*prompt.prompt_ref,
                        "messages": [{
                            "role": "user",
                            "content": { "type": "text", "text": prompt.system_template }
                        }],
                        "_meta": {
                            "version": prompt.version,
                            "default_route": prompt.default_route,
                            "json_schema": prompt.json_schema,
                        }
                    }),
                ),
                Err(err) if err.status == StatusCode::BAD_REQUEST => {
                    json_rpc_error(safe_id, -32602, err.message)
                }
                Err(err) if err.status == StatusCode::NOT_FOUND => {
                    json_rpc_error(safe_id, -32004, err.message)
                }
                Err(err) => err.into_response_with_id(request_id.as_str()),
            }
        }
        "tools/call" => {
            handle_mcp_tools_call(
                state,
                safe_id,
                obj.get("params"),
                &headers,
                &auth,
                request_id,
            )
            .await
        }
        other => json_rpc_error(safe_id, -32601, format!("Method '{other}' not found.")),
    }
}

async fn handle_mcp_tools_call(
    state: Arc<AppState>,
    rpc_id: Value,
    params: Option<&Value>,
    headers: &HeaderMap,
    auth: &AuthContext,
    request_id: RequestId,
) -> Response {
    let Some(params_obj) = params.and_then(Value::as_object) else {
        return json_rpc_error(rpc_id, -32602, "Invalid params: expected an object.");
    };
    let Some(tool_name) = params_obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return json_rpc_error(
            rpc_id,
            -32602,
            "Invalid params: 'name' must be a non-empty string.",
        );
    };

    let args = match params_obj.get("arguments") {
        None => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => {
            return json_rpc_error(
                rpc_id,
                -32602,
                "Invalid params: 'arguments' must be an object when provided.",
            );
        }
    };

    let exec_res: Result<Response, GatewayError> = match tool_name {
        "gateway_complete" => {
            let Some(prompt) = args
                .get("prompt")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return json_rpc_error(
                    rpc_id,
                    -32602,
                    "Invalid params: 'prompt' must be a non-empty string.",
                );
            };
            let route = match args.get("route") {
                None => None,
                Some(Value::String(s)) => Some(s.as_str()),
                Some(_) => {
                    return json_rpc_error(
                        rpc_id,
                        -32602,
                        "Invalid params: 'route' must be a string when provided.",
                    );
                }
            };
            let system = match args.get("system") {
                None => None,
                Some(Value::String(s)) => Some(s.as_str()),
                Some(_) => {
                    return json_rpc_error(
                        rpc_id,
                        -32602,
                        "Invalid params: 'system' must be a string when provided.",
                    );
                }
            };
            let max_tokens = match args.get("max_tokens") {
                None => None,
                Some(v) => match v.as_i64().filter(|&n| n > 0) {
                    Some(n) => Some(n),
                    None => {
                        return json_rpc_error(
                            rpc_id,
                            -32602,
                            "Invalid params: 'max_tokens' must be a positive integer when provided.",
                        );
                    }
                },
            };

            let mut messages = Vec::new();
            if let Some(sys) = system.filter(|s| !s.trim().is_empty()) {
                messages.push(json!({ "role": "system", "content": sys }));
            }
            messages.push(json!({ "role": "user", "content": prompt }));

            let mut body_obj = Map::new();
            body_obj.insert("messages".to_string(), Value::Array(messages));
            body_obj.insert("stream".to_string(), Value::Bool(false));
            if let Some(mt) = max_tokens {
                body_obj.insert("max_tokens".to_string(), json!(mt));
            }

            run_mcp_chat_tool(
                Arc::clone(&state),
                headers,
                auth,
                request_id,
                Value::Object(body_obj),
                route,
                None,
            )
            .await
            .map(|(text, provider, model, cache_status, ttft_ms, _)| {
                let payload = json!({
                    "text": text,
                    "provider": provider,
                    "model": model,
                    "cache_status": cache_status,
                    "ttft_ms": ttft_ms,
                });
                json_rpc_result(
                    rpc_id.clone(),
                    json!({
                        "content": [{ "type": "text", "text": payload.to_string() }],
                        "structuredContent": payload,
                    }),
                )
            })
        }
        "gateway_extract_json" => {
            let Some(text_input) = args
                .get("text")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return json_rpc_error(
                    rpc_id,
                    -32602,
                    "Invalid params: 'text' must be a non-empty string.",
                );
            };
            let Some(schema_obj) = args.get("json_schema").and_then(Value::as_object) else {
                return json_rpc_error(
                    rpc_id,
                    -32602,
                    "Invalid params: 'json_schema' must be a JSON object.",
                );
            };
            let route = match args.get("route") {
                None => None,
                Some(Value::String(s)) => Some(s.as_str()),
                Some(_) => {
                    return json_rpc_error(
                        rpc_id,
                        -32602,
                        "Invalid params: 'route' must be a string when provided.",
                    );
                }
            };

            let chat_body = json!({
                "messages": [
                    {
                        "role": "system",
                        "content": "Extract structured data strictly matching the provided JSON schema. Respond with valid JSON only."
                    },
                    { "role": "user", "content": text_input }
                ],
                "temperature": 0,
                "stream": false,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "mcp_extract",
                        "strict": true,
                        "schema": Value::Object(schema_obj.clone()),
                    }
                }
            });

            run_mcp_chat_tool(
                Arc::clone(&state),
                headers,
                auth,
                request_id,
                chat_body,
                route,
                None,
            )
            .await
            .map(|(raw_out, provider, model, _, ttft_ms, _)| {
                let (valid, data, schema_error) =
                    validate_extracted_json(&raw_out, Some(schema_obj));
                let payload = json!({
                    "valid": valid,
                    "data": data,
                    "raw": raw_out,
                    "schema_error": schema_error,
                    "provider": provider,
                    "model": model,
                    "ttft_ms": ttft_ms,
                });
                json_rpc_result(
                    rpc_id.clone(),
                    json!({
                        "isError": !valid,
                        "content": [{ "type": "text", "text": payload.to_string() }],
                        "structuredContent": payload,
                    }),
                )
            })
        }
        "gateway_provider_status" => {
            let now_sec = unix_now_sec();
            let local_provider = state.local_provider_name();
            state
                .rate_limits
                .check_and_increment(&state.db, auth, 0, now_sec)
                .and_then(|()| {
                    state.db.flush();
                    state.db.with_read_conn_gw(|conn| {
                        load_provider_health(conn, now_sec, local_provider)
                    })
                })
                .map(|providers| {
                    let payload = json!({ "providers": providers });
                    json_rpc_result(
                        rpc_id.clone(),
                        json!({
                            "content": [{ "type": "text", "text": payload.to_string() }],
                            "structuredContent": payload,
                        }),
                    )
                })
        }
        "gateway_eval_prompt" => {
            let Some(prompt_slug) = args
                .get("prompt_slug")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return json_rpc_error(
                    rpc_id,
                    -32602,
                    "Invalid params: 'prompt_slug' must be a non-empty string.",
                );
            };
            let Some(sample_input) = args
                .get("sample_input")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return json_rpc_error(
                    rpc_id,
                    -32602,
                    "Invalid params: 'sample_input' must be a non-empty string.",
                );
            };
            let expected_schema = match args.get("expected_schema") {
                None => None,
                Some(Value::Object(m)) => Some(m.clone()),
                Some(_) => {
                    return json_rpc_error(
                        rpc_id,
                        -32602,
                        "Invalid params: 'expected_schema' must be a JSON object when provided.",
                    );
                }
            };

            if !auth.has_scope("chat") {
                return json_rpc_result(
                    rpc_id,
                    json!({
                        "isError": true,
                        "content": [{ "type": "text", "text": "API key does not have required 'chat' scope." }],
                    }),
                );
            }

            let loaded = match load_prompt_cached(&state, prompt_slug) {
                Ok(p) => p,
                Err(err)
                    if err.status == StatusCode::BAD_REQUEST
                        || err.status == StatusCode::NOT_FOUND =>
                {
                    return json_rpc_error(rpc_id, -32602, err.message);
                }
                Err(err) => {
                    return json_rpc_result(
                        rpc_id,
                        json!({
                            "isError": true,
                            "content": [{ "type": "text", "text": scrub_pii_cow(&err.message).into_owned() }],
                        }),
                    );
                }
            };

            let mut chat_body = json!({
                "messages": [{ "role": "user", "content": sample_input }],
                "temperature": 0,
                "stream": false,
            });
            if let Some(ref exp_schema) = expected_schema {
                chat_body["response_format"] = json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": "mcp_eval",
                        "strict": true,
                        "schema": Value::Object(exp_schema.clone()),
                    }
                });
            }

            let effective_schema = expected_schema
                .as_ref()
                .or_else(|| loaded.json_schema.as_ref().and_then(Value::as_object));

            run_mcp_chat_tool(
                Arc::clone(&state),
                headers,
                auth,
                request_id,
                chat_body,
                None,
                Some(prompt_slug),
            )
            .await
            .map(|(raw_out, provider, model, _, ttft_ms, prompt_version)| {
                let (valid, data, schema_error) =
                    validate_extracted_json(&raw_out, effective_schema);
                let payload = json!({
                    "prompt_ref": prompt_version.unwrap_or_else(|| loaded.prompt_ref.to_string()),
                    "schema_valid": valid,
                    "data": data,
                    "raw": raw_out,
                    "schema_error": schema_error,
                    "provider": provider,
                    "model": model,
                    "ttft_ms": ttft_ms,
                });
                json_rpc_result(
                    rpc_id.clone(),
                    json!({
                        "isError": !valid,
                        "content": [{ "type": "text", "text": payload.to_string() }],
                        "structuredContent": payload,
                    }),
                )
            })
        }
        other => return json_rpc_error(rpc_id, -32602, format!("Unknown tool '{other}'.")),
    };

    match exec_res {
        Ok(res) => res,
        Err(err) => json_rpc_result(
            rpc_id,
            json!({
                "isError": true,
                "content": [{ "type": "text", "text": scrub_pii_cow(&err.message).into_owned() }],
            }),
        ),
    }
}
