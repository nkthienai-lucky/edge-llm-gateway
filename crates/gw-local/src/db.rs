use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::Serialize;

use crate::auth::{AuthContext, GatewayError};

const MIGRATION_0001: &str =
    include_str!("../../../worker/migrations/0001_core_auth_and_limits.sql");
const MIGRATION_0002: &str =
    include_str!("../../../worker/migrations/0002_cache_and_provider_health.sql");
const MIGRATION_0003: &str =
    include_str!("../../../worker/migrations/0003_prompts_experiments_and_telemetry.sql");
const MIGRATION_0004: &str =
    include_str!("../../../worker/migrations/0004_flywheel_and_model_registry.sql");
const MIGRATION_0005: &str =
    include_str!("../../../worker/migrations/0005_m3_flywheel_registry.sql");
const MIGRATION_0006: &str =
    include_str!("../../../worker/migrations/0006_m8_modal_warm_until.sql");

const SECONDS_PER_MINUTE: i64 = 60;
const SECONDS_PER_DAY: i64 = 86_400;
const RPD_EXPIRY_GRACE_SECONDS: i64 = 3600;
const CHARS_PER_TOKEN_ESTIMATE: f64 = 3.2;

pub const DEFAULT_EXACT_CACHE_TTL_SEC: i64 = 3600;
pub const MAX_CACHE_RESPONSE_BYTES: usize = 32_768;

const PROVIDER_FAILURE_THRESHOLD: i64 = 3;
const PROVIDER_BASE_COOLDOWN_SEC: i64 = 60;
const PROVIDER_MAX_COOLDOWN_SEC: i64 = 300;
const PROVIDER_EWMA_ALPHA: f64 = 0.25;
const PROVIDER_DEFAULT_EWMA_TTFT_MS: f64 = 500.0;

/// Thread-safe SQLite database wrapper executing the worker's exact DDL.
pub struct LocalDb {
    conn: Mutex<Connection>,
}

impl LocalDb {
    /// Opens SQLite at `sqlite_path`, enables WAL + foreign keys + busy timeout,
    /// and applies migrations `0001..0006` idempotently.
    pub fn open(sqlite_path: &str) -> Result<Self> {
        let trimmed = sqlite_path.trim();
        let target = if trimmed.is_empty() {
            "./.wrangler/gw-local.db"
        } else {
            trimmed
        };

        if target != ":memory:" && !target.starts_with("file::memory:") {
            let path = Path::new(target);
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create SQLite directory {}", parent.display())
                })?;
            }
        }

        let conn = Connection::open(target)
            .with_context(|| format!("failed to open SQLite database at '{target}'"))?;

        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;
             PRAGMA mmap_size = 268435456;
             PRAGMA cache_size = -65536;
             PRAGMA wal_autocheckpoint = 1000;
             PRAGMA journal_size_limit = 67108864;",
        )
        .context("failed to configure SQLite PRAGMAs")?;

        for (name, sql) in [
            ("0001_core_auth_and_limits.sql", MIGRATION_0001),
            ("0002_cache_and_provider_health.sql", MIGRATION_0002),
            ("0003_prompts_experiments_and_telemetry.sql", MIGRATION_0003),
            ("0004_flywheel_and_model_registry.sql", MIGRATION_0004),
        ] {
            conn.execute_batch(sql)
                .with_context(|| format!("failed to apply migration {name}"))?;
        }

        let (has_abstention_accuracy, has_teacher_field_f1) = {
            let mut stmt = conn
                .prepare("PRAGMA table_info(model_versions)")
                .context("failed to inspect model_versions columns")?;
            let cols = stmt
                .query_map([], |row| row.get::<_, String>(1))
                .context("failed to query model_versions table_info")?;
            let mut abstention = false;
            let mut teacher_f1 = false;
            for col in cols {
                match col
                    .context("failed to decode model_versions column name")?
                    .as_str()
                {
                    "abstention_accuracy" => abstention = true,
                    "teacher_field_f1" => teacher_f1 = true,
                    _ => {}
                }
            }
            (abstention, teacher_f1)
        };

        if !has_abstention_accuracy && !has_teacher_field_f1 {
            conn.execute_batch(MIGRATION_0005)
                .context("failed to apply migration 0005_m3_flywheel_registry.sql")?;
        } else {
            if !has_abstention_accuracy {
                conn.execute_batch(
                    "ALTER TABLE model_versions ADD COLUMN abstention_accuracy REAL NOT NULL DEFAULT 0.0;",
                )
                .context("failed to add model_versions.abstention_accuracy")?;
            }
            if !has_teacher_field_f1 {
                conn.execute_batch("ALTER TABLE model_versions ADD COLUMN teacher_field_f1 REAL;")
                    .context("failed to add model_versions.teacher_field_f1")?;
            }
        }

        let has_warm_until = {
            let mut stmt = conn
                .prepare("PRAGMA table_info(provider_health)")
                .context("failed to inspect provider_health columns")?;
            let cols = stmt
                .query_map([], |row| row.get::<_, String>(1))
                .context("failed to query provider_health table_info")?;
            let mut found = false;
            for col in cols {
                if col.context("failed to decode provider_health column name")? == "warm_until" {
                    found = true;
                    break;
                }
            }
            found
        };

        if !has_warm_until {
            conn.execute_batch(MIGRATION_0006)
                .context("failed to apply migration 0006_m8_modal_warm_until.sql")?;
        }

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn run_blocking<T>(&self, f: impl FnOnce(&mut Connection) -> T) -> T {
        let exec = || {
            let mut guard = self
                .conn
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            f(&mut guard)
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(exec)
            }
            _ => exec(),
        }
    }

    /// Runs a closure with exclusive access to the SQLite connection.
    pub fn with_conn<T, F>(&self, f: F) -> rusqlite::Result<T>
    where
        F: FnOnce(&mut Connection) -> rusqlite::Result<T>,
    {
        self.run_blocking(f)
    }

    /// Runs a closure returning `Result<T, GatewayError>` with exclusive DB access.
    pub fn with_conn_gw<T, F>(&self, f: F) -> Result<T, GatewayError>
    where
        F: FnOnce(&mut Connection) -> Result<T, GatewayError>,
    {
        self.run_blocking(f)
    }
}

/// Returns current Unix epoch seconds.
pub fn unix_now_sec() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Converts a Unix timestamp (seconds) into UTC `(year, month, day, hour)` using
/// Howard Hinnant's civil-from-days algorithm.
fn utc_ymdh(epoch_sec: i64) -> (i64, u32, u32, u32) {
    let days = epoch_sec.div_euclid(SECONDS_PER_DAY);
    let secs_of_day = epoch_sec.rem_euclid(SECONDS_PER_DAY);
    let hour = (secs_of_day / 3600) as u32;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32, hour)
}

pub fn utc_yyyymmdd(epoch_sec: i64) -> String {
    let (y, m, d, _) = utc_ymdh(epoch_sec);
    format!("{y:04}{m:02}{d:02}")
}

pub fn utc_yyyy_mm_dd(epoch_sec: i64) -> String {
    let (y, m, d, _) = utc_ymdh(epoch_sec);
    format!("{y:04}-{m:02}-{d:02}")
}

pub fn utc_bucket_hour(epoch_sec: i64) -> String {
    let (y, m, d, h) = utc_ymdh(epoch_sec);
    format!("{y:04}-{m:02}-{d:02}T{h:02}")
}

pub fn estimate_input_tokens_from_len(byte_len: usize) -> i64 {
    if byte_len == 0 {
        return 0;
    }
    let est = (byte_len as f64 / CHARS_PER_TOKEN_ESTIMATE).ceil();
    if !est.is_finite() || est <= 0.0 {
        0
    } else {
        est.min(i64::MAX as f64) as i64
    }
}

pub fn estimate_input_tokens(serialized_json: &str) -> i64 {
    estimate_input_tokens_from_len(serialized_json.len())
}

/// Atomically checks and increments RPM and RPD counters inside one SQLite
/// transaction so concurrent requests cannot race past `rpm_limit` and `429`
/// bursts never burn `rpd_limit`.
pub fn check_and_increment_rate_limit(
    conn: &mut Connection,
    auth: &AuthContext,
    est_tokens: i64,
    now_sec: i64,
) -> Result<(), GatewayError> {
    let minute_bucket = now_sec.div_euclid(SECONDS_PER_MINUTE);
    let minute_offset = now_sec.rem_euclid(SECONDS_PER_MINUTE);
    let minute_retry_after_sec = SECONDS_PER_MINUTE - minute_offset;

    let day_bucket = now_sec.div_euclid(SECONDS_PER_DAY);
    let utc_midnight = day_bucket * SECONDS_PER_DAY;
    let next_utc_midnight = (day_bucket + 1) * SECONDS_PER_DAY;
    let day_retry_after_sec = next_utc_midnight - now_sec;

    let minute_scope_rpm = format!("rpm:{}:{minute_bucket}", auth.api_key_id);
    let minute_scope_tpm = format!("tpm:{}:{minute_bucket}", auth.api_key_id);
    let minute_expires_at = (minute_bucket + 2) * SECONDS_PER_MINUTE;
    let day_scope_rpd = format!("rpd:{}:{}", auth.api_key_id, utc_yyyymmdd(utc_midnight));
    let rpd_expires_at = next_utc_midnight + RPD_EXPIRY_GRACE_SECONDS;

    if auth.rpm_limit <= 0 {
        return Err(GatewayError::rate_limited(
            format!("Virtual key RPM limit exceeded. Retry after {minute_retry_after_sec}s."),
            minute_retry_after_sec,
        ));
    }

    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|_| GatewayError::internal("Failed to begin rate-limit transaction."))?;

    let rpm_count: Option<i64> = {
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
                 VALUES (?1, 'rpm', 1, ?2)
                 ON CONFLICT(scope_key, window_type) DO UPDATE SET
                   count = count + 1
                 WHERE rate_limit_windows.count < ?3
                 RETURNING count",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare RPM rate-limit query."))?;
        stmt.query_row(
            params![minute_scope_rpm, minute_expires_at, auth.rpm_limit],
            |row| row.get(0),
        )
        .optional()
        .map_err(|_| GatewayError::internal("Failed to update RPM rate-limit counter."))?
    };

    if rpm_count.is_none() {
        return Err(GatewayError::rate_limited(
            format!("Virtual key RPM limit exceeded. Retry after {minute_retry_after_sec}s."),
            minute_retry_after_sec,
        ));
    }

    if auth.rpd_limit <= 0 {
        return Err(GatewayError::rate_limited(
            format!("Virtual key RPD limit exceeded. Retry after {day_retry_after_sec}s."),
            day_retry_after_sec,
        ));
    }

    let rpd_count: Option<i64> = {
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
                 VALUES (?1, 'rpd', 1, ?2)
                 ON CONFLICT(scope_key, window_type) DO UPDATE SET
                   count = count + 1
                 WHERE rate_limit_windows.count < ?3
                 RETURNING count",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare RPD rate-limit query."))?;
        stmt.query_row(
            params![day_scope_rpd, rpd_expires_at, auth.rpd_limit],
            |row| row.get(0),
        )
        .optional()
        .map_err(|_| GatewayError::internal("Failed to update RPD rate-limit counter."))?
    };

    if rpd_count.is_none() {
        return Err(GatewayError::rate_limited(
            format!("Virtual key RPD limit exceeded. Retry after {day_retry_after_sec}s."),
            day_retry_after_sec,
        ));
    }

    if auth.tpm_limit > 0 {
        let current_tpm: i64 = {
            let mut stmt = tx
                .prepare_cached(
                    "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'tpm' LIMIT 1",
                )
                .map_err(|_| GatewayError::internal("Failed to prepare TPM rate-limit query."))?;
            stmt.query_row(params![minute_scope_tpm], |row| row.get(0))
                .optional()
                .map_err(|_| GatewayError::internal("Failed to read TPM rate-limit counter."))?
                .unwrap_or(0)
        };
        if current_tpm.saturating_add(est_tokens.max(0)) > auth.tpm_limit {
            return Err(GatewayError::rate_limited(
                format!("Virtual key TPM limit exceeded. Retry after {minute_retry_after_sec}s."),
                minute_retry_after_sec,
            ));
        }
    }

    if auth.daily_budget_usd > 0.0 {
        let today_spent: f64 = {
            let mut stmt = tx
                .prepare_cached(
                    "SELECT COALESCE(SUM(estimated_cost_usd), 0.0)
                     FROM request_logs
                     WHERE tenant_id = ?1 AND created_at >= ?2 AND created_at < ?3",
                )
                .map_err(|_| GatewayError::internal("Failed to prepare daily budget query."))?;
            stmt.query_row(
                params![auth.tenant_id, utc_midnight, next_utc_midnight],
                |row| row.get(0),
            )
            .map_err(|_| GatewayError::internal("Failed to read daily budget."))?
        };
        if today_spent >= auth.daily_budget_usd {
            return Err(GatewayError::new(
                axum::http::StatusCode::PAYMENT_REQUIRED,
                "budget_exceeded",
                "Tenant daily shadow budget exceeded.",
            ));
        }
    }

    tx.commit()
        .map_err(|_| GatewayError::internal("Failed to commit rate-limit transaction."))?;

    Ok(())
}

#[derive(Debug, Clone)]
pub struct CachedCompletion {
    pub cache_key: String,
    pub tenant_id: string_type::TenantIdAlias,
    pub vector_id: Option<String>,
    pub model_used: String,
    pub provider: String,
    pub response_json: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub expires_at: i64,
}

mod string_type {
    pub type TenantIdAlias = String;
}

pub fn bump_exact_cache_hit(conn: &Connection, cache_key: &str, tenant_id: &str) {
    if let Ok(mut stmt) = conn.prepare_cached(
        "UPDATE exact_cache SET hit_count = hit_count + 1 WHERE cache_key = ?1 AND tenant_id = ?2",
    ) {
        let _ = stmt.execute(params![cache_key, tenant_id]);
    }
}

pub fn lookup_exact_cache(
    conn: &mut Connection,
    cache_key: &str,
    tenant_id: &str,
    now_sec: i64,
) -> Result<Option<CachedCompletion>, GatewayError> {
    let row = {
        let mut stmt = conn
            .prepare_cached(
                "SELECT cache_key, tenant_id, vector_id, model_used, provider,
                        response_json, prompt_tokens, completion_tokens, expires_at
                 FROM exact_cache
                 WHERE cache_key = ?1 AND tenant_id = ?2 AND expires_at > ?3
                 LIMIT 1",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare exact_cache query."))?;
        stmt.query_row(params![cache_key, tenant_id, now_sec], |r| {
            Ok(CachedCompletion {
                cache_key: r.get(0)?,
                tenant_id: r.get(1)?,
                vector_id: r.get(2)?,
                model_used: r.get(3)?,
                provider: r.get(4)?,
                response_json: r.get(5)?,
                prompt_tokens: r.get(6)?,
                completion_tokens: r.get(7)?,
                expires_at: r.get(8)?,
            })
        })
        .optional()
        .map_err(|_| GatewayError::internal("Failed to query exact_cache."))?
    };

    if row.is_some() {
        bump_exact_cache_hit(conn, cache_key, tenant_id);
    }

    Ok(row)
}

pub struct StoreExactCacheInput<'a> {
    pub cache_key: &'a str,
    pub tenant_id: &'a str,
    pub model_used: &'a str,
    pub provider: &'a str,
    pub response_json: &'a str,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub now_sec: i64,
    pub ttl_sec: i64,
}

fn store_exact_cache_inner(
    conn: &Connection,
    entry: &StoreExactCacheInput<'_>,
) -> Result<(), GatewayError> {
    if entry.response_json.is_empty() || entry.response_json.len() > MAX_CACHE_RESPONSE_BYTES {
        return Ok(());
    }
    let expires_at = entry.now_sec + entry.ttl_sec.max(1);
    let mut stmt = conn
        .prepare_cached(
            "INSERT INTO exact_cache (
               cache_key, tenant_id, vector_id, model_used, provider,
               response_json, prompt_tokens, completion_tokens,
               hit_count, created_at, expires_at
             ) VALUES (?1, ?2, NULL, ?3, ?4, ?5, ?6, ?7, 0, ?8, ?9)
             ON CONFLICT(cache_key) DO UPDATE SET
               tenant_id = excluded.tenant_id,
               model_used = excluded.model_used,
               provider = excluded.provider,
               response_json = excluded.response_json,
               prompt_tokens = excluded.prompt_tokens,
               completion_tokens = excluded.completion_tokens,
               expires_at = excluded.expires_at",
        )
        .map_err(|_| GatewayError::internal("Failed to prepare exact_cache insert."))?;
    stmt.execute(params![
        entry.cache_key,
        entry.tenant_id,
        entry.model_used,
        entry.provider,
        entry.response_json,
        entry.prompt_tokens.max(0),
        entry.completion_tokens.max(0),
        entry.now_sec,
        expires_at,
    ])
    .map_err(|_| GatewayError::internal("Failed to persist exact_cache entry."))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn store_exact_cache(
    conn: &mut Connection,
    cache_key: &str,
    tenant_id: &str,
    model_used: &str,
    provider: &str,
    response_json: &str,
    prompt_tokens: i64,
    completion_tokens: i64,
    now_sec: i64,
    ttl_sec: i64,
) -> Result<(), GatewayError> {
    store_exact_cache_inner(
        conn,
        &StoreExactCacheInput {
            cache_key,
            tenant_id,
            model_used,
            provider,
            response_json,
            prompt_tokens,
            completion_tokens,
            now_sec,
            ttl_sec,
        },
    )
}

pub struct TelemetryInput<'a> {
    pub request_id: &'a str,
    pub tenant_id: &'a str,
    pub api_key_id: &'a str,
    pub route_mode: &'a str,
    pub provider: &'a str,
    pub model_used: &'a str,
    pub prompt_ref: Option<&'a str>,
    pub experiment_ref: Option<&'a str>,
    pub cache_status: &'a str,
    pub status_code: i64,
    pub error_code: Option<&'a str>,
    pub ttft_ms: Option<i64>,
    pub total_ms: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub created_at: i64,
}

fn write_telemetry_best_effort_inner(conn: &Connection, t: &TelemetryInput<'_>) {
    if let Ok(mut stmt) = conn.prepare_cached(
        "INSERT OR IGNORE INTO request_logs (
           id, tenant_id, api_key_id, route_mode, provider, model_used,
           prompt_ref, experiment_ref, cache_status, status_code, error_code,
           ttft_ms, total_ms, prompt_tokens, completion_tokens,
           estimated_cost_usd, created_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, 0.0, ?16)",
    ) {
        let _ = stmt.execute(params![
            t.request_id,
            t.tenant_id,
            t.api_key_id,
            t.route_mode,
            t.provider,
            t.model_used,
            t.prompt_ref,
            t.experiment_ref,
            t.cache_status,
            t.status_code,
            t.error_code,
            t.ttft_ms,
            t.total_ms.max(0),
            t.prompt_tokens.max(0),
            t.completion_tokens.max(0),
            t.created_at,
        ]);
    }

    let error_count: i64 = if t.status_code >= 400 || t.error_code.is_some() {
        1
    } else {
        0
    };
    let total_tokens = (t.prompt_tokens.max(0)).saturating_add(t.completion_tokens.max(0));

    if let Ok(mut stmt) = conn.prepare_cached(
        "INSERT INTO hourly_rollups (
           bucket_hour, provider, cache_status,
           req_count, error_count, sum_ttft_ms, sum_total_ms, sum_tokens
         ) VALUES (?1, ?2, ?3, 1, ?4, ?5, ?6, ?7)
         ON CONFLICT(bucket_hour, provider, cache_status) DO UPDATE SET
           req_count = req_count + 1,
           error_count = error_count + excluded.error_count,
           sum_ttft_ms = sum_ttft_ms + excluded.sum_ttft_ms,
           sum_total_ms = sum_total_ms + excluded.sum_total_ms,
           sum_tokens = sum_tokens + excluded.sum_tokens",
    ) {
        let _ = stmt.execute(params![
            utc_bucket_hour(t.created_at),
            t.provider,
            t.cache_status,
            error_count,
            t.ttft_ms.unwrap_or(0).max(0),
            t.total_ms.max(0),
            total_tokens,
        ]);
    }

    if total_tokens > 0 && t.provider != "cache" && t.provider != "none" {
        let minute_bucket = t.created_at.div_euclid(SECONDS_PER_MINUTE);
        let minute_scope_tpm = format!("tpm:{}:{minute_bucket}", t.api_key_id);
        let minute_expires_at = (minute_bucket + 2) * SECONDS_PER_MINUTE;
        if let Ok(mut stmt) = conn.prepare_cached(
            "INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
             VALUES (?1, 'tpm', ?2, ?3)
             ON CONFLICT(scope_key, window_type) DO UPDATE SET
               count = count + excluded.count",
        ) {
            let _ = stmt.execute(params![minute_scope_tpm, total_tokens, minute_expires_at]);
        }
    }

    if t.provider != "cache" && t.provider != "none" {
        let today = utc_yyyy_mm_dd(t.created_at);
        let ok = t.status_code < 400 && t.error_code.is_none();
        if ok {
            let valid_ttft = t.ttft_ms.map(|v| v.max(0) as f64);
            let initial_ewma = valid_ttft
                .map(|v| {
                    PROVIDER_EWMA_ALPHA * v
                        + (1.0 - PROVIDER_EWMA_ALPHA) * PROVIDER_DEFAULT_EWMA_TTFT_MS
                })
                .unwrap_or(PROVIDER_DEFAULT_EWMA_TTFT_MS);
            if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO provider_health (
                   provider, circuit_state, ewma_ttft_ms, consecutive_failures, cooldown_until,
                   daily_requests, daily_tokens, quota_day, last_error_code, updated_at
                 ) VALUES (?1, 'CLOSED', ?2, 0, 0, 1, ?3, ?4, NULL, ?5)
                 ON CONFLICT(provider) DO UPDATE SET
                   circuit_state = 'CLOSED',
                   ewma_ttft_ms = CASE
                     WHEN ?6 IS NOT NULL THEN (?7 * ?6 + (1.0 - ?7) * provider_health.ewma_ttft_ms)
                     ELSE provider_health.ewma_ttft_ms
                   END,
                   consecutive_failures = 0,
                   cooldown_until = 0,
                   daily_requests = CASE
                     WHEN provider_health.quota_day < ?4 THEN 1
                     WHEN provider_health.quota_day = ?4 THEN provider_health.daily_requests + 1
                     ELSE provider_health.daily_requests
                   END,
                   daily_tokens = CASE
                     WHEN provider_health.quota_day < ?4 THEN ?3
                     WHEN provider_health.quota_day = ?4 THEN provider_health.daily_tokens + ?3
                     ELSE provider_health.daily_tokens
                   END,
                   quota_day = CASE
                     WHEN provider_health.quota_day < ?4 THEN ?4
                     ELSE provider_health.quota_day
                   END,
                   last_error_code = NULL,
                   updated_at = MAX(provider_health.updated_at, ?5)",
            ) {
                let _ = stmt.execute(params![
                    t.provider,
                    initial_ewma,
                    total_tokens,
                    today,
                    t.created_at,
                    valid_ttft,
                    PROVIDER_EWMA_ALPHA,
                ]);
            }
        } else {
            let existing = conn
                .prepare_cached(
                    "SELECT circuit_state, consecutive_failures, cooldown_until,
                            daily_requests, daily_tokens, quota_day, updated_at
                     FROM provider_health
                     WHERE provider = ?1
                     LIMIT 1",
                )
                .ok()
                .and_then(|mut stmt| {
                    stmt.query_row(params![t.provider], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, i64>(1)?,
                            r.get::<_, i64>(2)?,
                            r.get::<_, i64>(3)?,
                            r.get::<_, i64>(4)?,
                            r.get::<_, String>(5)?,
                            r.get::<_, i64>(6)?,
                        ))
                    })
                    .optional()
                    .ok()
                    .flatten()
                });

            if let Some((
                prev_state,
                prev_failures,
                prev_cooldown_until,
                prev_daily_requests,
                prev_daily_tokens,
                prev_quota_day,
                prev_updated_at,
            )) = existing
            {
                let next_failures = prev_failures.max(0) + 1;
                let should_open =
                    prev_state == "OPEN" || next_failures >= PROVIDER_FAILURE_THRESHOLD;
                let next_state = if should_open { "OPEN" } else { "CLOSED" };
                let next_cooldown_until = if should_open {
                    let exp_shift =
                        (next_failures - PROVIDER_FAILURE_THRESHOLD).clamp(0, 10) as u32;
                    let cooldown_sec = (PROVIDER_BASE_COOLDOWN_SEC
                        .saturating_mul(1_i64 << exp_shift))
                    .min(PROVIDER_MAX_COOLDOWN_SEC);
                    prev_cooldown_until.max(t.created_at + cooldown_sec)
                } else {
                    0
                };
                let (next_daily_requests, next_daily_tokens, next_quota_day) =
                    if prev_quota_day < today {
                        (0, 0, today)
                    } else {
                        (prev_daily_requests, prev_daily_tokens, prev_quota_day)
                    };
                let next_updated_at = prev_updated_at.max(t.created_at);

                if let Ok(mut stmt) = conn.prepare_cached(
                    "UPDATE provider_health
                     SET circuit_state = ?2,
                         consecutive_failures = ?3,
                         cooldown_until = ?4,
                         daily_requests = ?5,
                         daily_tokens = ?6,
                         quota_day = ?7,
                         last_error_code = ?8,
                         updated_at = ?9
                     WHERE provider = ?1",
                ) {
                    let _ = stmt.execute(params![
                        t.provider,
                        next_state,
                        next_failures,
                        next_cooldown_until,
                        next_daily_requests,
                        next_daily_tokens,
                        next_quota_day,
                        t.error_code,
                        next_updated_at,
                    ]);
                }
            } else if let Ok(mut stmt) = conn.prepare_cached(
                "INSERT INTO provider_health (
                   provider, circuit_state, ewma_ttft_ms, consecutive_failures, cooldown_until,
                   daily_requests, daily_tokens, quota_day, last_error_code, updated_at
                 ) VALUES (?1, 'CLOSED', ?2, 1, 0, 0, 0, ?3, ?4, ?5)",
            ) {
                let _ = stmt.execute(params![
                    t.provider,
                    PROVIDER_DEFAULT_EWMA_TTFT_MS,
                    today,
                    t.error_code,
                    t.created_at,
                ]);
            }
        }
    }
}

/// Records request telemetry into `request_logs`, `hourly_rollups`, and TPM
/// counters without ever failing the caller.
pub fn write_telemetry_best_effort(conn: &mut Connection, t: &TelemetryInput<'_>) {
    write_telemetry_best_effort_inner(conn, t);
}

/// Consolidates optional `exact_cache` write + telemetry writes into one
/// `BEGIN IMMEDIATE ... COMMIT` SQLite transaction.
pub fn store_exact_cache_and_telemetry(
    conn: &mut Connection,
    cache_entry: Option<&StoreExactCacheInput<'_>>,
    telemetry: &TelemetryInput<'_>,
) {
    if let Ok(tx) = conn.transaction_with_behavior(TransactionBehavior::Immediate) {
        if let Some(entry) = cache_entry {
            let _ = store_exact_cache_inner(&tx, entry);
        }
        write_telemetry_best_effort_inner(&tx, telemetry);
        let _ = tx.commit();
    } else {
        if let Some(entry) = cache_entry {
            let _ = store_exact_cache_inner(conn, entry);
        }
        write_telemetry_best_effort_inner(conn, telemetry);
    }
}

/// Consolidates `exact_cache.hit_count` bump + cache-hit telemetry into one
/// `BEGIN IMMEDIATE ... COMMIT` SQLite transaction.
pub fn bump_exact_cache_hit_and_telemetry(
    conn: &mut Connection,
    cache_key: &str,
    tenant_id: &str,
    telemetry: &TelemetryInput<'_>,
) {
    if let Ok(tx) = conn.transaction_with_behavior(TransactionBehavior::Immediate) {
        bump_exact_cache_hit(&tx, cache_key, tenant_id);
        write_telemetry_best_effort_inner(&tx, telemetry);
        let _ = tx.commit();
    } else {
        bump_exact_cache_hit(conn, cache_key, tenant_id);
        write_telemetry_best_effort_inner(conn, telemetry);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderHealthRecord {
    pub provider: String,
    pub circuit_state: String,
    pub ewma_ttft_ms: f64,
    pub consecutive_failures: i64,
    pub cooldown_until: i64,
    pub daily_requests: i64,
    pub daily_tokens: i64,
    pub quota_day: String,
    pub last_error_code: Option<String>,
    pub updated_at: i64,
}

pub fn load_provider_health(
    conn: &mut Connection,
    now_sec: i64,
    local_provider_name: &str,
) -> Result<Vec<ProviderHealthRecord>, GatewayError> {
    let today = utc_yyyy_mm_dd(now_sec);
    let mut stmt = conn
        .prepare_cached(
            "SELECT provider, circuit_state, ewma_ttft_ms, consecutive_failures, cooldown_until,
                    daily_requests, daily_tokens, quota_day, last_error_code, updated_at
             FROM provider_health
             ORDER BY provider ASC",
        )
        .map_err(|_| GatewayError::internal("Failed to query provider_health."))?;

    let rows = stmt
        .query_map([], |r| {
            Ok(ProviderHealthRecord {
                provider: r.get(0)?,
                circuit_state: r.get(1)?,
                ewma_ttft_ms: r.get(2)?,
                consecutive_failures: r.get(3)?,
                cooldown_until: r.get(4)?,
                daily_requests: r.get(5)?,
                daily_tokens: r.get(6)?,
                quota_day: r.get(7)?,
                last_error_code: r.get(8)?,
                updated_at: r.get(9)?,
            })
        })
        .map_err(|_| GatewayError::internal("Failed to iterate provider_health."))?;

    let mut out = Vec::new();
    let mut has_local = false;
    for row_res in rows {
        let mut row =
            row_res.map_err(|_| GatewayError::internal("Failed to decode provider_health."))?;
        if row.provider == local_provider_name {
            has_local = true;
        }
        if row.quota_day < today {
            row.daily_requests = 0;
            row.daily_tokens = 0;
            row.quota_day = today.clone();
        }
        if row.circuit_state == "OPEN" && now_sec >= row.cooldown_until {
            row.circuit_state = "HALF_OPEN".to_string();
        }
        out.push(row);
    }

    if !has_local {
        out.push(ProviderHealthRecord {
            provider: local_provider_name.to_string(),
            circuit_state: "CLOSED".to_string(),
            ewma_ttft_ms: 500.0,
            consecutive_failures: 0,
            cooldown_until: 0,
            daily_requests: 0,
            daily_tokens: 0,
            quota_day: today,
            last_error_code: None,
            updated_at: now_sec,
        });
    }

    Ok(out)
}
