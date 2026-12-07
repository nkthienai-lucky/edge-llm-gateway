use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use bytes::Bytes;
use parking_lot::Mutex;
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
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

pub const SECONDS_PER_MINUTE: i64 = 60;
pub const SECONDS_PER_DAY: i64 = 86_400;
pub const RPD_EXPIRY_GRACE_SECONDS: i64 = 3600;
const CHARS_PER_TOKEN_ESTIMATE: f64 = 3.2;

pub const DEFAULT_EXACT_CACHE_TTL_SEC: i64 = 3600;
pub const MAX_CACHE_RESPONSE_BYTES: usize = 32_768;

const PROVIDER_FAILURE_THRESHOLD: i64 = 3;
const PROVIDER_BASE_COOLDOWN_SEC: i64 = 60;
const PROVIDER_MAX_COOLDOWN_SEC: i64 = 300;
const PROVIDER_EWMA_ALPHA: f64 = 0.25;
const PROVIDER_DEFAULT_EWMA_TTFT_MS: f64 = 500.0;

const DB_WRITE_CHANNEL_CAP: usize = 16_384;
const DB_BATCH_MAX_CMDS: usize = 256;
const DB_BATCH_WINDOW: Duration = Duration::from_millis(50);
const READ_POOL_SIZE: usize = 4;

/// Queued telemetry record flushed asynchronously by the SQLite writer thread.
pub struct QueuedTelemetry {
    pub request_id: [u8; 36],
    pub tenant_id: Arc<str>,
    pub api_key_id: Arc<str>,
    pub route_mode: Cow<'static, str>,
    pub provider: &'static str,
    pub model_used: Arc<str>,
    pub prompt_ref: Option<Arc<str>>,
    pub experiment_ref: Option<Arc<str>>,
    pub cache_status: &'static str,
    pub status_code: i64,
    pub error_code: Option<&'static str>,
    pub ttft_ms: Option<i64>,
    pub total_ms: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub estimated_cost_usd: f64,
    pub created_at: i64,
}

/// Queued exact cache entry persisted asynchronously by the SQLite writer thread.
pub struct QueuedCacheStore {
    pub cache_key: Arc<str>,
    pub tenant_id: Arc<str>,
    pub model_used: Arc<str>,
    pub provider: &'static str,
    pub response_json: Bytes,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub now_sec: i64,
    pub ttl_sec: i64,
}

/// Commands dispatched to the dedicated `"gw-sqlite-writer"` OS thread.
pub enum DbWriteCmd {
    RecordTelemetry(Box<QueuedTelemetry>),
    BumpCacheHit {
        cache_key: Arc<str>,
        tenant_id: Arc<str>,
    },
    StoreExactCache(Box<QueuedCacheStore>),
    RateLimitSync {
        scope_key: String,
        window_type: &'static str,
        delta: i64,
        bucket: i64,
        expires_at: i64,
    },
    ProviderOutcome {
        provider: &'static str,
        ok: bool,
        ttft_ms: Option<i64>,
        total_tokens: i64,
        error_code: Option<&'static str>,
        created_at: i64,
    },
    Flush(SyncSender<()>),
    Shutdown,
}

struct DbReadPool {
    slots: [Mutex<Connection>; READ_POOL_SIZE],
    next: AtomicUsize,
}

impl DbReadPool {
    fn open(target: &str) -> Result<Self> {
        let mut conns = Vec::with_capacity(READ_POOL_SIZE);
        for idx in 0..READ_POOL_SIZE {
            let conn = Connection::open_with_flags(
                target,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )
            .with_context(|| {
                format!("failed to open SQLite read-only pool slot {idx} at '{target}'")
            })?;
            conn.execute_batch(
                "PRAGMA query_only = ON;
                 PRAGMA mmap_size = 268435456;
                 PRAGMA cache_size = -65536;
                 PRAGMA busy_timeout = 5000;
                 PRAGMA temp_store = MEMORY;",
            )
            .with_context(|| {
                format!("failed to configure SQLite read-only PRAGMAs (slot {idx})")
            })?;
            conns.push(Mutex::new(conn));
        }
        let slots: [Mutex<Connection>; READ_POOL_SIZE] = conns
            .try_into()
            .map_err(|_| anyhow::anyhow!("read pool size mismatch"))?;
        Ok(Self {
            slots,
            next: AtomicUsize::new(0),
        })
    }

    fn run<T>(&self, f: impl FnOnce(&mut Connection) -> T) -> T {
        let start = self.next.fetch_add(1, Ordering::Relaxed) % READ_POOL_SIZE;
        for offset in 0..READ_POOL_SIZE {
            let idx = (start + offset) % READ_POOL_SIZE;
            if let Some(mut guard) = self.slots[idx].try_lock() {
                return f(&mut guard);
            }
        }
        run_blocking_inline(|| {
            let mut guard = self.slots[start].lock();
            f(&mut guard)
        })
    }
}

#[inline]
fn run_blocking_inline<T>(f: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(f)
        }
        _ => f(),
    }
}

fn is_memory_sqlite_path(target: &str) -> bool {
    target == ":memory:" || target.contains(":memory:")
}

/// Thread-safe SQLite database wrapper with a dedicated micro-batched OS writer
/// thread (`"gw-sqlite-writer"`) and a 4-slot read-only pool for file-backed DBs.
pub struct LocalDb {
    writer_conn: Arc<Mutex<Connection>>,
    read_pool: Option<DbReadPool>,
    write_tx: Option<SyncSender<DbWriteCmd>>,
    writer_handle: Option<JoinHandle<()>>,
}

impl LocalDb {
    /// Opens SQLite at `sqlite_path`, enables WAL + foreign keys + busy timeout,
    /// applies migrations `0001..0006` idempotently, and starts `"gw-sqlite-writer"`.
    pub fn open(sqlite_path: &str) -> Result<Self> {
        let trimmed = sqlite_path.trim();
        let target = if trimmed.is_empty() {
            "./.wrangler/gw-local.db"
        } else {
            trimmed
        };

        let is_memory = is_memory_sqlite_path(target);
        if !is_memory {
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

        let read_pool = if is_memory {
            None
        } else {
            Some(DbReadPool::open(target)?)
        };

        let writer_conn = Arc::new(Mutex::new(conn));
        let bg_conn = Arc::clone(&writer_conn);
        let (tx, rx) = mpsc::sync_channel::<DbWriteCmd>(DB_WRITE_CHANNEL_CAP);

        let writer_handle = std::thread::Builder::new()
            .name("gw-sqlite-writer".to_string())
            .spawn(move || run_writer_loop(bg_conn, rx))
            .context("failed to spawn gw-sqlite-writer OS thread")?;

        Ok(Self {
            writer_conn,
            read_pool,
            write_tx: Some(tx),
            writer_handle: Some(writer_handle),
        })
    }

    #[inline]
    pub fn try_enqueue(&self, cmd: DbWriteCmd) {
        if let Some(ref tx) = self.write_tx {
            let _ = tx.try_send(cmd);
        }
    }

    #[inline]
    pub fn enqueue_telemetry(&self, telemetry: QueuedTelemetry) {
        self.try_enqueue(DbWriteCmd::RecordTelemetry(Box::new(telemetry)));
    }

    #[inline]
    pub fn enqueue_bump_cache_hit(&self, cache_key: Arc<str>, tenant_id: Arc<str>) {
        self.try_enqueue(DbWriteCmd::BumpCacheHit {
            cache_key,
            tenant_id,
        });
    }

    #[inline]
    pub fn enqueue_store_exact_cache(&self, store: QueuedCacheStore) {
        self.try_enqueue(DbWriteCmd::StoreExactCache(Box::new(store)));
    }

    #[inline]
    pub fn enqueue_rate_limit_sync(
        &self,
        scope_key: String,
        window_type: &'static str,
        delta: i64,
        bucket: i64,
        expires_at: i64,
    ) {
        self.try_enqueue(DbWriteCmd::RateLimitSync {
            scope_key,
            window_type,
            delta,
            bucket,
            expires_at,
        });
    }

    #[inline]
    pub fn enqueue_provider_outcome(
        &self,
        provider: &'static str,
        ok: bool,
        ttft_ms: Option<i64>,
        total_tokens: i64,
        error_code: Option<&'static str>,
        created_at: i64,
    ) {
        self.try_enqueue(DbWriteCmd::ProviderOutcome {
            provider,
            ok,
            ttft_ms,
            total_tokens,
            error_code,
            created_at,
        });
    }

    /// Flushes all pending queued writes synchronously on the writer thread.
    pub fn flush(&self) {
        let Some(ref tx) = self.write_tx else {
            return;
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel::<()>(1);
        run_blocking_inline(|| {
            if tx.send(DbWriteCmd::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        });
    }

    /// Flushes pending writes and runs a closure with exclusive access to the SQLite connection.
    pub fn with_conn<T, F>(&self, f: F) -> rusqlite::Result<T>
    where
        F: FnOnce(&mut Connection) -> rusqlite::Result<T>,
    {
        self.flush();
        run_blocking_inline(|| {
            let mut guard = self.writer_conn.lock();
            f(&mut guard)
        })
    }

    /// Flushes pending writes and runs a closure returning `Result<T, GatewayError>`.
    pub fn with_conn_gw<T, F>(&self, f: F) -> Result<T, GatewayError>
    where
        F: FnOnce(&mut Connection) -> Result<T, GatewayError>,
    {
        self.flush();
        run_blocking_inline(|| {
            let mut guard = self.writer_conn.lock();
            f(&mut guard)
        })
    }

    /// Executes a read-only query using the 4-slot read-only pool on file-backed
    /// DBs or through the flushed writer connection for `:memory:` DBs.
    pub fn with_read_conn_gw<T, F>(&self, f: F) -> Result<T, GatewayError>
    where
        F: FnOnce(&mut Connection) -> Result<T, GatewayError>,
    {
        if let Some(ref pool) = self.read_pool {
            pool.run(f)
        } else {
            self.with_conn_gw(f)
        }
    }
}

impl Drop for LocalDb {
    fn drop(&mut self) {
        if let Some(tx) = self.write_tx.take() {
            let _ = tx.send(DbWriteCmd::Shutdown);
            drop(tx);
        }
        if let Some(handle) = self.writer_handle.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
struct HourlyRollupAgg {
    req_count: i64,
    error_count: i64,
    sum_ttft_ms: i64,
    sum_total_ms: i64,
    sum_tokens: i64,
}

struct ProviderHealthEvent {
    provider: &'static str,
    ok: bool,
    ttft_ms: Option<i64>,
    total_tokens: i64,
    error_code: Option<&'static str>,
    created_at: i64,
}

fn run_writer_loop(writer_conn: Arc<Mutex<Connection>>, rx: mpsc::Receiver<DbWriteCmd>) {
    let mut batch: Vec<DbWriteCmd> = Vec::with_capacity(DB_BATCH_MAX_CMDS);

    loop {
        batch.clear();
        let first = match rx.recv() {
            Ok(cmd) => cmd,
            Err(_) => break,
        };
        batch.push(first);

        let mut saw_flush = matches!(batch[0], DbWriteCmd::Flush(_));
        let mut saw_shutdown = matches!(batch[0], DbWriteCmd::Shutdown);

        if !saw_flush && !saw_shutdown {
            let deadline = Instant::now() + DB_BATCH_WINDOW;
            while batch.len() < DB_BATCH_MAX_CMDS {
                match rx.try_recv() {
                    Ok(cmd) => {
                        if matches!(cmd, DbWriteCmd::Shutdown) {
                            saw_shutdown = true;
                            batch.push(cmd);
                            break;
                        }
                        if matches!(cmd, DbWriteCmd::Flush(_)) {
                            saw_flush = true;
                            batch.push(cmd);
                            break;
                        }
                        batch.push(cmd);
                    }
                    Err(TryRecvError::Empty) => {
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        match rx.recv_timeout(deadline - now) {
                            Ok(cmd) => {
                                if matches!(cmd, DbWriteCmd::Shutdown) {
                                    saw_shutdown = true;
                                    batch.push(cmd);
                                    break;
                                }
                                if matches!(cmd, DbWriteCmd::Flush(_)) {
                                    saw_flush = true;
                                    batch.push(cmd);
                                    break;
                                }
                                batch.push(cmd);
                            }
                            Err(RecvTimeoutError::Timeout) => break,
                            Err(RecvTimeoutError::Disconnected) => {
                                saw_shutdown = true;
                                break;
                            }
                        }
                    }
                    Err(TryRecvError::Disconnected) => {
                        saw_shutdown = true;
                        break;
                    }
                }
            }
        }

        if saw_shutdown {
            while let Ok(cmd) = rx.try_recv() {
                batch.push(cmd);
            }
        } else if saw_flush {
            while batch.len() < DB_BATCH_MAX_CMDS {
                match rx.try_recv() {
                    Ok(cmd) => {
                        if matches!(cmd, DbWriteCmd::Shutdown) {
                            saw_shutdown = true;
                        }
                        batch.push(cmd);
                    }
                    Err(_) => break,
                }
            }
        }

        apply_writer_batch(&writer_conn, &mut batch);

        if saw_shutdown {
            break;
        }
    }
}

fn apply_writer_batch(writer_conn: &Mutex<Connection>, batch: &mut Vec<DbWriteCmd>) {
    let mut telemetries: Vec<Box<QueuedTelemetry>> = Vec::new();
    let mut cache_stores: HashMap<Arc<str>, Box<QueuedCacheStore>> = HashMap::new();
    let mut hit_bumps: HashMap<(Arc<str>, Arc<str>), i64> = HashMap::new();
    let mut rate_limits: HashMap<(String, &'static str), (i64, i64)> = HashMap::new();
    let mut rollups: HashMap<(String, &'static str, &'static str), HourlyRollupAgg> =
        HashMap::new();
    let mut provider_events: Vec<ProviderHealthEvent> = Vec::new();
    let mut flush_acks: Vec<SyncSender<()>> = Vec::new();

    for cmd in batch.drain(..) {
        match cmd {
            DbWriteCmd::RecordTelemetry(t) => {
                let error_count = i64::from(t.status_code >= 400 || t.error_code.is_some());
                let total_tokens = t
                    .prompt_tokens
                    .max(0)
                    .saturating_add(t.completion_tokens.max(0));
                let bucket_hour = utc_bucket_hour(t.created_at);
                let agg = rollups
                    .entry((bucket_hour, t.provider, t.cache_status))
                    .or_default();
                agg.req_count += 1;
                agg.error_count += error_count;
                agg.sum_ttft_ms += t.ttft_ms.unwrap_or(0).max(0);
                agg.sum_total_ms += t.total_ms.max(0);
                agg.sum_tokens += total_tokens;

                if total_tokens > 0 && t.provider != "cache" && t.provider != "none" {
                    let minute_bucket = t.created_at.div_euclid(SECONDS_PER_MINUTE);
                    let minute_scope_tpm = format!("tpm:{}:{minute_bucket}", t.api_key_id);
                    let minute_expires_at = (minute_bucket + 2) * SECONDS_PER_MINUTE;
                    let entry = rate_limits
                        .entry((minute_scope_tpm, "tpm"))
                        .or_insert((0, minute_expires_at));
                    entry.0 += total_tokens;
                    entry.1 = entry.1.max(minute_expires_at);
                }

                if t.provider != "cache" && t.provider != "none" {
                    provider_events.push(ProviderHealthEvent {
                        provider: t.provider,
                        ok: t.status_code < 400 && t.error_code.is_none(),
                        ttft_ms: t.ttft_ms,
                        total_tokens,
                        error_code: t.error_code,
                        created_at: t.created_at,
                    });
                }
                telemetries.push(t);
            }
            DbWriteCmd::BumpCacheHit {
                cache_key,
                tenant_id,
            } => {
                *hit_bumps.entry((cache_key, tenant_id)).or_insert(0) += 1;
            }
            DbWriteCmd::StoreExactCache(store) => {
                cache_stores.insert(Arc::clone(&store.cache_key), store);
            }
            DbWriteCmd::RateLimitSync {
                scope_key,
                window_type,
                delta,
                bucket: _,
                expires_at,
            } => {
                if delta != 0 {
                    let entry = rate_limits
                        .entry((scope_key, window_type))
                        .or_insert((0, expires_at));
                    entry.0 += delta;
                    entry.1 = entry.1.max(expires_at);
                }
            }
            DbWriteCmd::ProviderOutcome {
                provider,
                ok,
                ttft_ms,
                total_tokens,
                error_code,
                created_at,
            } => {
                if provider != "cache" && provider != "none" {
                    provider_events.push(ProviderHealthEvent {
                        provider,
                        ok,
                        ttft_ms,
                        total_tokens,
                        error_code,
                        created_at,
                    });
                }
            }
            DbWriteCmd::Flush(ack) => flush_acks.push(ack),
            DbWriteCmd::Shutdown => {}
        }
    }

    let has_writes = !telemetries.is_empty()
        || !cache_stores.is_empty()
        || !hit_bumps.is_empty()
        || !rate_limits.is_empty()
        || !rollups.is_empty()
        || !provider_events.is_empty();

    if has_writes {
        let mut conn = writer_conn.lock();
        if let Ok(tx) = conn.transaction_with_behavior(TransactionBehavior::Immediate) {
            flush_writes_on_conn(
                &tx,
                &telemetries,
                &cache_stores,
                &hit_bumps,
                &rate_limits,
                &rollups,
                &provider_events,
            );
            if let Err(err) = tx.commit() {
                tracing::error!(error = %err, "failed to commit SQLite writer batch transaction");
            }
        } else {
            flush_writes_on_conn(
                &conn,
                &telemetries,
                &cache_stores,
                &hit_bumps,
                &rate_limits,
                &rollups,
                &provider_events,
            );
        }
    }

    for ack in flush_acks {
        let _ = ack.send(());
    }
}

fn flush_writes_on_conn(
    conn: &Connection,
    telemetries: &[Box<QueuedTelemetry>],
    cache_stores: &HashMap<Arc<str>, Box<QueuedCacheStore>>,
    hit_bumps: &HashMap<(Arc<str>, Arc<str>), i64>,
    rate_limits: &HashMap<(String, &'static str), (i64, i64)>,
    rollups: &HashMap<(String, &'static str, &'static str), HourlyRollupAgg>,
    provider_events: &[ProviderHealthEvent],
) {
    if !cache_stores.is_empty()
        && let Ok(mut stmt) = conn.prepare_cached(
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
    {
        for store in cache_stores.values() {
            if store.response_json.is_empty()
                || store.response_json.len() > MAX_CACHE_RESPONSE_BYTES
            {
                continue;
            }
            if let Ok(json_str) = std::str::from_utf8(&store.response_json) {
                let expires_at = store.now_sec + store.ttl_sec.max(1);
                let _ = stmt.execute(params![
                    &*store.cache_key,
                    &*store.tenant_id,
                    &*store.model_used,
                    store.provider,
                    json_str,
                    store.prompt_tokens.max(0),
                    store.completion_tokens.max(0),
                    store.now_sec,
                    expires_at,
                ]);
            }
        }
    }

    if !hit_bumps.is_empty()
        && let Ok(mut stmt) = conn.prepare_cached(
            "UPDATE exact_cache SET hit_count = hit_count + ?3 WHERE cache_key = ?1 AND tenant_id = ?2",
        )
    {
        for ((cache_key, tenant_id), delta) in hit_bumps {
            if *delta > 0 {
                let _ = stmt.execute(params![&**cache_key, &**tenant_id, *delta]);
            }
        }
    }

    if !rate_limits.is_empty()
        && let Ok(mut stmt) = conn.prepare_cached(
            "INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(scope_key, window_type) DO UPDATE SET
               count = MAX(0, count + excluded.count),
               expires_at = MAX(rate_limit_windows.expires_at, excluded.expires_at)",
        )
    {
        for ((scope_key, window_type), (delta, expires_at)) in rate_limits {
            if *delta != 0 {
                let _ = stmt.execute(params![scope_key, *window_type, *delta, *expires_at]);
            }
        }
    }

    if !telemetries.is_empty()
        && let Ok(mut stmt) = conn.prepare_cached(
            "INSERT OR IGNORE INTO request_logs (
               id, tenant_id, api_key_id, route_mode, provider, model_used,
               prompt_ref, experiment_ref, cache_status, status_code, error_code,
               ttft_ms, total_ms, prompt_tokens, completion_tokens,
               estimated_cost_usd, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
        )
    {
        for t in telemetries {
            let req_id_str = std::str::from_utf8(&t.request_id).unwrap_or("");
            let safe_cost = if t.estimated_cost_usd.is_finite() && t.estimated_cost_usd > 0.0 {
                t.estimated_cost_usd
            } else {
                0.0
            };
            let _ = stmt.execute(params![
                req_id_str,
                &*t.tenant_id,
                &*t.api_key_id,
                t.route_mode.as_ref(),
                t.provider,
                &*t.model_used,
                t.prompt_ref.as_deref(),
                t.experiment_ref.as_deref(),
                t.cache_status,
                t.status_code,
                t.error_code,
                t.ttft_ms,
                t.total_ms.max(0),
                t.prompt_tokens.max(0),
                t.completion_tokens.max(0),
                safe_cost,
                t.created_at,
            ]);
        }
    }

    if !rollups.is_empty()
        && let Ok(mut stmt) = conn.prepare_cached(
            "INSERT INTO hourly_rollups (
               bucket_hour, provider, cache_status,
               req_count, error_count, sum_ttft_ms, sum_total_ms, sum_tokens
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(bucket_hour, provider, cache_status) DO UPDATE SET
               req_count = req_count + excluded.req_count,
               error_count = error_count + excluded.error_count,
               sum_ttft_ms = sum_ttft_ms + excluded.sum_ttft_ms,
               sum_total_ms = sum_total_ms + excluded.sum_total_ms,
               sum_tokens = sum_tokens + excluded.sum_tokens",
        )
    {
        for ((bucket_hour, provider, cache_status), agg) in rollups {
            let _ = stmt.execute(params![
                bucket_hour,
                *provider,
                *cache_status,
                agg.req_count,
                agg.error_count,
                agg.sum_ttft_ms,
                agg.sum_total_ms,
                agg.sum_tokens,
            ]);
        }
    }

    for ev in provider_events {
        apply_provider_health_event(conn, ev);
    }
}

fn apply_provider_health_event(conn: &Connection, ev: &ProviderHealthEvent) {
    let today = utc_yyyy_mm_dd(ev.created_at);
    if ev.ok {
        let valid_ttft = ev.ttft_ms.map(|v| v.max(0) as f64);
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
                ev.provider,
                initial_ewma,
                ev.total_tokens,
                today,
                ev.created_at,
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
                stmt.query_row(params![ev.provider], |r| {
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
            let should_open = prev_state == "OPEN" || next_failures >= PROVIDER_FAILURE_THRESHOLD;
            let next_state = if should_open { "OPEN" } else { "CLOSED" };
            let next_cooldown_until = if should_open {
                let exp_shift = (next_failures - PROVIDER_FAILURE_THRESHOLD).clamp(0, 10) as u32;
                let cooldown_sec = (PROVIDER_BASE_COOLDOWN_SEC.saturating_mul(1_i64 << exp_shift))
                    .min(PROVIDER_MAX_COOLDOWN_SEC);
                prev_cooldown_until.max(ev.created_at + cooldown_sec)
            } else {
                0
            };
            let (next_daily_requests, next_daily_tokens, next_quota_day) = if prev_quota_day < today
            {
                (0, 0, today)
            } else {
                (prev_daily_requests, prev_daily_tokens, prev_quota_day)
            };
            let next_updated_at = prev_updated_at.max(ev.created_at);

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
                    ev.provider,
                    next_state,
                    next_failures,
                    next_cooldown_until,
                    next_daily_requests,
                    next_daily_tokens,
                    next_quota_day,
                    ev.error_code,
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
                ev.provider,
                PROVIDER_DEFAULT_EWMA_TTFT_MS,
                today,
                ev.error_code,
                ev.created_at,
            ]);
        }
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

/// Estimates shadow request cost in USD from provider, model, and token counts
/// matching `worker/src/ratelimit.ts`.
pub fn estimate_request_cost_usd(
    provider: &str,
    model: &str,
    prompt_tokens: i64,
    completion_tokens: i64,
) -> f64 {
    if provider == "cache" || provider == "none" {
        return 0.0;
    }
    let safe_prompt = prompt_tokens.max(0) as f64;
    let safe_completion = completion_tokens.max(0) as f64;
    if safe_prompt == 0.0 && safe_completion == 0.0 {
        return 0.0;
    }

    let normalized_model = model.to_ascii_lowercase();
    let (input_per_1m, output_per_1m) = match provider {
        "groq" => {
            if normalized_model.contains("70b") {
                (0.59, 0.79)
            } else if normalized_model.contains("27b") || normalized_model.contains("32b") {
                (0.2, 0.6)
            } else {
                (0.08, 0.12)
            }
        }
        "gemini" => {
            if normalized_model.contains("pro") {
                (1.25, 10.0)
            } else if normalized_model.contains("lite") {
                (0.1, 0.4)
            } else {
                (0.15, 0.6)
            }
        }
        "mistral" => {
            if normalized_model.contains("large") {
                (2.0, 6.0)
            } else {
                (0.1, 0.3)
            }
        }
        "sambanova" | "openrouter" | "custom-openai" | "proxyllm" => (0.2, 0.6),
        "nvidia-nim" => (0.15, 0.45),
        "cerebras-opt" => (0.1, 0.3),
        "workers-ai" => {
            if normalized_model.contains("embedding") || normalized_model.contains("bge") {
                (0.02, 0.0)
            } else {
                (0.05, 0.1)
            }
        }
        "cf-byo-lora" => (0.08, 0.16),
        "modal-vllm" => (0.1, 0.25),
        _ => (0.15, 0.45),
    };

    (safe_prompt * input_per_1m + safe_completion * output_per_1m) / 1_000_000.0
}

/// Reads the current UTC day's accumulated shadow spend (`estimated_cost_usd`)
/// for `tenant_id` from `request_logs`.
pub fn read_tenant_daily_spend(
    conn: &Connection,
    tenant_id: &str,
    utc_midnight: i64,
    next_utc_midnight: i64,
) -> Result<f64, GatewayError> {
    let mut stmt = conn
        .prepare_cached(
            "SELECT COALESCE(SUM(estimated_cost_usd), 0.0)
             FROM request_logs
             WHERE tenant_id = ?1 AND created_at >= ?2 AND created_at < ?3",
        )
        .map_err(|_| GatewayError::internal("Failed to prepare daily budget query."))?;
    stmt.query_row(params![tenant_id, utc_midnight, next_utc_midnight], |row| {
        row.get::<_, f64>(0)
    })
    .optional()
    .map_err(|_| GatewayError::internal("Failed to read daily budget."))
    .map(|o| o.unwrap_or(0.0))
}

/// Seeds current `rpm`, `rpd`, `tpm`, and `daily_budget_usd` spend from SQLite.
pub fn read_rate_limit_seed(
    conn: &Connection,
    auth: &AuthContext,
    minute_scope_rpm: &str,
    minute_scope_tpm: &str,
    day_scope_rpd: &str,
    utc_midnight: i64,
    next_utc_midnight: i64,
) -> Result<(i64, i64, i64, f64), GatewayError> {
    let rpm_count: i64 = {
        let mut stmt = conn
            .prepare_cached(
                "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpm' LIMIT 1",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare RPM seed query."))?;
        stmt.query_row(params![minute_scope_rpm], |r| r.get(0))
            .optional()
            .map_err(|_| GatewayError::internal("Failed to read RPM seed counter."))?
            .unwrap_or(0)
    };

    let rpd_count: i64 = {
        let mut stmt = conn
            .prepare_cached(
                "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'rpd' LIMIT 1",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare RPD seed query."))?;
        stmt.query_row(params![day_scope_rpd], |r| r.get(0))
            .optional()
            .map_err(|_| GatewayError::internal("Failed to read RPD seed counter."))?
            .unwrap_or(0)
    };

    let tpm_count: i64 = {
        let mut stmt = conn
            .prepare_cached(
                "SELECT count FROM rate_limit_windows WHERE scope_key = ?1 AND window_type = 'tpm' LIMIT 1",
            )
            .map_err(|_| GatewayError::internal("Failed to prepare TPM seed query."))?;
        stmt.query_row(params![minute_scope_tpm], |r| r.get(0))
            .optional()
            .map_err(|_| GatewayError::internal("Failed to read TPM seed counter."))?
            .unwrap_or(0)
    };

    let today_spent: f64 = if auth.daily_budget_usd > 0.0 {
        read_tenant_daily_spend(conn, &auth.tenant_id, utc_midnight, next_utc_midnight)?
    } else {
        0.0
    };

    Ok((rpm_count, rpd_count, tpm_count, today_spent))
}

#[derive(Debug, Clone)]
pub struct CachedCompletion {
    pub cache_key: String,
    pub tenant_id: String,
    pub vector_id: Option<String>,
    pub model_used: String,
    pub provider: String,
    pub response_json: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub expires_at: i64,
}

/// Read-only `exact_cache` lookup without acquiring any SQLite write transaction.
pub fn lookup_exact_cache_readonly(
    conn: &Connection,
    cache_key: &str,
    tenant_id: &str,
    now_sec: i64,
) -> Result<Option<CachedCompletion>, GatewayError> {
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
    .map_err(|_| GatewayError::internal("Failed to query exact_cache."))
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
    conn: &Connection,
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
