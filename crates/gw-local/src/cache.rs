use std::borrow::{Borrow, Cow};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use arc_swap::ArcSwap;
use axum::http::{HeaderValue, StatusCode};
use bytes::Bytes;
use parking_lot::{Mutex, RwLock};
use ring::digest::{SHA256, digest};
use serde_json::Value;

use crate::auth::{AuthContext, GatewayError};
use crate::db::{
    LocalDb, RPD_EXPIRY_GRACE_SECONDS, SECONDS_PER_DAY, SECONDS_PER_MINUTE, read_rate_limit_seed,
    read_tenant_daily_spend, utc_yyyymmdd,
};

/// Maximum in-memory L1 completion cache footprint (64 MiB).
pub const MAX_L1_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const NUM_SHARDS: usize = 64;
const TLS_L0_SLOTS: usize = 16;
const AUTH_CACHE_TTL_SEC: i64 = 5;
const AUTH_CACHE_MAX_ENTRIES_PER_SHARD: usize = 64;
const PROMPT_CACHE_MAX_ENTRIES: usize = 1024;
const RATE_LIMIT_MAX_ENTRIES_PER_SHARD: usize = 1024;

static NEXT_CACHE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Fast non-cryptographic hasher that hashes the first 8 bytes of an already
/// uniformly random cryptographic digest directly.
#[derive(Default)]
pub struct First8DigestHasher(u64);

impl Hasher for First8DigestHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = self.0;
        let (chunks, remainder) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            let word = u64::from_ne_bytes(chunk);
            acc = acc.rotate_left(13) ^ word;
        }
        for &b in remainder {
            acc = acc.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
        self.0 = acc;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.rotate_left(13) ^ i;
    }
}

type DigestBuildHasher = BuildHasherDefault<First8DigestHasher>;

/// Cached completion payload stored in the in-memory L1 cache.
#[derive(Debug)]
pub struct CachedCompletionEntry {
    pub cache_key_hex: Arc<str>,
    pub model_used: Arc<str>,
    pub model_used_header: HeaderValue,
    pub provider: Arc<str>,
    pub response_json: Bytes,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub expires_at: i64,
    pub sse_bytes: OnceLock<Bytes>,
}

impl CachedCompletionEntry {
    /// Constructs a cached entry with pre-validated `x-gw-model-used` header value.
    pub fn new(
        cache_key_hex: Arc<str>,
        model_used: Arc<str>,
        provider: Arc<str>,
        response_json: Bytes,
        prompt_tokens: i64,
        completion_tokens: i64,
        expires_at: i64,
    ) -> Self {
        let model_used_header = HeaderValue::from_str(&model_used)
            .unwrap_or_else(|_| HeaderValue::from_static("unknown"));
        Self {
            cache_key_hex,
            model_used,
            model_used_header,
            provider,
            response_json,
            prompt_tokens,
            completion_tokens,
            expires_at,
            sse_bytes: OnceLock::new(),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct ResponseCacheKey {
    tenant_id: Arc<str>,
    digest: [u8; 32],
}

trait ResponseKeyView {
    fn tenant_id(&self) -> &str;
    fn digest(&self) -> &[u8; 32];
}

impl ResponseKeyView for ResponseCacheKey {
    #[inline]
    fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    #[inline]
    fn digest(&self) -> &[u8; 32] {
        &self.digest
    }
}

struct LookupResponseKey<'a> {
    tenant_id: &'a str,
    digest: &'a [u8; 32],
}

impl ResponseKeyView for LookupResponseKey<'_> {
    #[inline]
    fn tenant_id(&self) -> &str {
        self.tenant_id
    }

    #[inline]
    fn digest(&self) -> &[u8; 32] {
        self.digest
    }
}

impl<'a> Borrow<dyn ResponseKeyView + 'a> for ResponseCacheKey {
    #[inline]
    fn borrow(&self) -> &(dyn ResponseKeyView + 'a) {
        self
    }
}

impl PartialEq for dyn ResponseKeyView + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.digest() == other.digest() && self.tenant_id() == other.tenant_id()
    }
}

impl Eq for dyn ResponseKeyView + '_ {}

impl Hash for dyn ResponseKeyView + '_ {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(u64::from_ne_bytes(self.digest()[..8].try_into().unwrap()));
        state.write(self.tenant_id().as_bytes());
    }
}

impl Hash for ResponseCacheKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(u64::from_ne_bytes(self.digest[..8].try_into().unwrap()));
        state.write(self.tenant_id.as_bytes());
    }
}

struct CacheSlot {
    seq: u64,
    accounted_bytes: usize,
    entry: Arc<CachedCompletionEntry>,
}

struct CacheShard {
    entries: HashMap<ResponseCacheKey, CacheSlot, DigestBuildHasher>,
    queue: VecDeque<(ResponseCacheKey, u64)>,
}

impl Default for CacheShard {
    fn default() -> Self {
        Self {
            entries: HashMap::with_hasher(DigestBuildHasher::default()),
            queue: VecDeque::new(),
        }
    }
}

#[derive(Clone)]
struct L0Slot {
    instance_id: u64,
    purge_gen: u64,
    digest: [u8; 32],
    tenant_id: Arc<str>,
    entry: Arc<CachedCompletionEntry>,
}

thread_local! {
    static RESPONSE_L0: RefCell<[Option<L0Slot>; TLS_L0_SLOTS]> =
        const { RefCell::new([const { None }; TLS_L0_SLOTS]) };
}

#[inline]
fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Converts a 64-char hex SHA-256 string directly to `[u8; 32]`, or hashes
/// arbitrary diagnostic keys (used in unit tests) via SHA-256.
pub fn cache_key_str_to_digest(cache_key: &str) -> [u8; 32] {
    let bytes = cache_key.as_bytes();
    if bytes.len() == 64 {
        let mut out = [0u8; 32];
        let mut ok = true;
        for i in 0..32 {
            let Some(hi) = decode_hex_nibble(bytes[i * 2]) else {
                ok = false;
                break;
            };
            let Some(lo) = decode_hex_nibble(bytes[i * 2 + 1]) else {
                ok = false;
                break;
            };
            out[i] = (hi << 4) | lo;
        }
        if ok {
            return out;
        }
    }
    let d = digest(&SHA256, bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_ref());
    out
}

/// Bounded 64-shard 64 MiB in-memory L1 response cache with a 16-slot TLS L0
/// direct-mapped cache scoped per cache instance and purge generation.
pub struct ResponseCache {
    instance_id: u64,
    shards: [RwLock<CacheShard>; NUM_SHARDS],
    oldest_seq: [AtomicU64; NUM_SHARDS],
    total_bytes: AtomicUsize,
    entry_count: AtomicUsize,
    next_seq: AtomicU64,
    purge_generation: AtomicU64,
}

impl Default for ResponseCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ResponseCache {
    pub fn new() -> Self {
        Self {
            instance_id: NEXT_CACHE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            shards: std::array::from_fn(|_| RwLock::new(CacheShard::default())),
            oldest_seq: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            total_bytes: AtomicUsize::new(0),
            entry_count: AtomicUsize::new(0),
            next_seq: AtomicU64::new(1),
            purge_generation: AtomicU64::new(0),
        }
    }

    #[inline]
    fn shard_idx(digest: &[u8; 32]) -> usize {
        (digest[0] as usize) & (NUM_SHARDS - 1)
    }

    #[inline]
    fn l0_idx(digest: &[u8; 32]) -> usize {
        (digest[0] as usize) & (TLS_L0_SLOTS - 1)
    }

    fn refresh_shard_oldest_seq(&self, shard_idx: usize, shard: &mut CacheShard) {
        while let Some((front_key, front_seq)) = shard.queue.front() {
            if shard
                .entries
                .get(front_key)
                .is_some_and(|slot| slot.seq == *front_seq)
            {
                self.oldest_seq[shard_idx].store(*front_seq, Ordering::Release);
                return;
            }
            shard.queue.pop_front();
        }
        self.oldest_seq[shard_idx].store(u64::MAX, Ordering::Release);
    }

    fn evict_one_oldest_globally(&self) -> bool {
        let mut best_shard = None;
        let mut best_seq = u64::MAX;
        for (idx, seq_atom) in self.oldest_seq.iter().enumerate() {
            let seq = seq_atom.load(Ordering::Acquire);
            if seq < best_seq {
                best_seq = seq;
                best_shard = Some(idx);
            }
        }
        let Some(shard_idx) = best_shard else {
            return false;
        };

        let mut shard = self.shards[shard_idx].write();
        let mut evicted = false;
        while let Some((old_key, old_seq)) = shard.queue.pop_front() {
            if shard
                .entries
                .get(&old_key)
                .is_some_and(|slot| slot.seq == old_seq)
                && let Some(removed) = shard.entries.remove(&old_key)
            {
                self.total_bytes
                    .fetch_sub(removed.accounted_bytes, Ordering::AcqRel);
                self.entry_count.fetch_sub(1, Ordering::AcqRel);
                evicted = true;
                break;
            }
        }
        self.refresh_shard_oldest_seq(shard_idx, &mut shard);
        evicted
    }

    /// Hot-path `[u8; 32]` digest lookup checking TLS L0 first, then the 1/64 shard.
    pub fn get_digest(
        &self,
        digest: [u8; 32],
        tenant_id: &str,
        now_sec: i64,
    ) -> Option<Arc<CachedCompletionEntry>> {
        let cur_gen = self.purge_generation.load(Ordering::Acquire);
        let l0_slot = Self::l0_idx(&digest);

        let l0_hit = RESPONSE_L0.with(|cell| {
            let slots = cell.borrow();
            if let Some(slot) = &slots[l0_slot]
                && slot.instance_id == self.instance_id
                && slot.purge_gen == cur_gen
                && slot.digest == digest
                && now_sec < slot.entry.expires_at
                && slot.tenant_id.as_ref() == tenant_id
            {
                Some(Arc::clone(&slot.entry))
            } else {
                None
            }
        });
        if let Some(entry) = l0_hit {
            return Some(entry);
        }

        let shard_idx = Self::shard_idx(&digest);
        let lookup = LookupResponseKey {
            tenant_id,
            digest: &digest,
        };

        let mut saw_expired = false;
        let hit = {
            let shard = self.shards[shard_idx].read();
            if let Some(slot) = shard.entries.get(&lookup as &dyn ResponseKeyView) {
                if now_sec < slot.entry.expires_at {
                    Some(Arc::clone(&slot.entry))
                } else {
                    saw_expired = true;
                    None
                }
            } else {
                None
            }
        };

        if let Some(entry) = hit {
            let tenant_arc: Arc<str> = Arc::from(tenant_id);
            RESPONSE_L0.with(|cell| {
                let mut slots = cell.borrow_mut();
                slots[l0_slot] = Some(L0Slot {
                    instance_id: self.instance_id,
                    purge_gen: cur_gen,
                    digest,
                    tenant_id: tenant_arc,
                    entry: Arc::clone(&entry),
                });
            });
            return Some(entry);
        }

        if saw_expired {
            let mut shard = self.shards[shard_idx].write();
            let expired_now = shard
                .entries
                .get(&lookup as &dyn ResponseKeyView)
                .is_some_and(|slot| now_sec >= slot.entry.expires_at);
            if expired_now
                && let Some(removed) = shard.entries.remove(&lookup as &dyn ResponseKeyView)
            {
                self.total_bytes
                    .fetch_sub(removed.accounted_bytes, Ordering::AcqRel);
                self.entry_count.fetch_sub(1, Ordering::AcqRel);
                self.refresh_shard_oldest_seq(shard_idx, &mut shard);
            }
        }
        None
    }

    pub fn get(
        &self,
        cache_key: &str,
        tenant_id: &str,
        now_sec: i64,
    ) -> Option<Arc<CachedCompletionEntry>> {
        let digest = cache_key_str_to_digest(cache_key);
        self.get_digest(digest, tenant_id, now_sec)
    }

    pub fn insert_digest(
        &self,
        digest: [u8; 32],
        tenant_id: Arc<str>,
        entry: Arc<CachedCompletionEntry>,
    ) {
        // Reserve ~2x response_json size so lazily synthesized `sse_bytes` stays within the 64 MiB cap.
        let accounted_bytes = 64usize
            .saturating_add(tenant_id.len())
            .saturating_add(entry.response_json.len().saturating_mul(2))
            .saturating_add(256);
        if accounted_bytes > MAX_L1_MEMORY_BYTES {
            return;
        }

        while self
            .total_bytes
            .load(Ordering::Acquire)
            .saturating_add(accounted_bytes)
            > MAX_L1_MEMORY_BYTES
        {
            if !self.evict_one_oldest_globally() {
                break;
            }
        }

        let shard_idx = Self::shard_idx(&digest);
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let key = ResponseCacheKey {
            tenant_id: Arc::clone(&tenant_id),
            digest,
        };

        let replaced = {
            let mut shard = self.shards[shard_idx].write();
            let old = shard.entries.remove(&key);
            if let Some(ref existing) = old {
                self.total_bytes
                    .fetch_sub(existing.accounted_bytes, Ordering::AcqRel);
                self.entry_count.fetch_sub(1, Ordering::AcqRel);
            }
            shard.entries.insert(
                key.clone(),
                CacheSlot {
                    seq,
                    accounted_bytes,
                    entry: Arc::clone(&entry),
                },
            );
            shard.queue.push_back((key, seq));
            self.total_bytes
                .fetch_add(accounted_bytes, Ordering::AcqRel);
            self.entry_count.fetch_add(1, Ordering::AcqRel);
            self.refresh_shard_oldest_seq(shard_idx, &mut shard);
            old.is_some()
        };

        if replaced {
            self.purge_generation.fetch_add(1, Ordering::Release);
        }

        while self.total_bytes.load(Ordering::Acquire) > MAX_L1_MEMORY_BYTES {
            if !self.evict_one_oldest_globally() {
                break;
            }
        }

        let cur_gen = self.purge_generation.load(Ordering::Acquire);
        let l0_slot = Self::l0_idx(&digest);
        RESPONSE_L0.with(|cell| {
            let mut slots = cell.borrow_mut();
            slots[l0_slot] = Some(L0Slot {
                instance_id: self.instance_id,
                purge_gen: cur_gen,
                digest,
                tenant_id,
                entry,
            });
        });
    }

    pub fn insert(&self, cache_key: &str, tenant_id: &str, entry: Arc<CachedCompletionEntry>) {
        let digest = cache_key_str_to_digest(cache_key);
        self.insert_digest(digest, Arc::from(tenant_id), entry);
    }

    pub fn purge(&self, tenant_id: Option<&str>, cache_key: Option<&str>) {
        match (tenant_id, cache_key) {
            (None, None) => {
                for (shard_idx, lock) in self.shards.iter().enumerate() {
                    let mut shard = lock.write();
                    let removed_count = shard.entries.len();
                    let removed_bytes: usize =
                        shard.entries.values().map(|s| s.accounted_bytes).sum();
                    shard.entries.clear();
                    shard.queue.clear();
                    if removed_bytes > 0 {
                        self.total_bytes.fetch_sub(removed_bytes, Ordering::AcqRel);
                    }
                    if removed_count > 0 {
                        self.entry_count.fetch_sub(removed_count, Ordering::AcqRel);
                    }
                    self.oldest_seq[shard_idx].store(u64::MAX, Ordering::Release);
                }
            }
            (Some(tid), None) => {
                for (shard_idx, lock) in self.shards.iter().enumerate() {
                    let mut shard = lock.write();
                    let mut removed_bytes = 0usize;
                    let mut removed_count = 0usize;
                    shard.entries.retain(|k, slot| {
                        if k.tenant_id.as_ref() == tid {
                            removed_bytes = removed_bytes.saturating_add(slot.accounted_bytes);
                            removed_count += 1;
                            false
                        } else {
                            true
                        }
                    });
                    if removed_bytes > 0 {
                        self.total_bytes.fetch_sub(removed_bytes, Ordering::AcqRel);
                    }
                    if removed_count > 0 {
                        self.entry_count.fetch_sub(removed_count, Ordering::AcqRel);
                        self.refresh_shard_oldest_seq(shard_idx, &mut shard);
                    }
                }
            }
            (None, Some(ck)) => {
                let digest = cache_key_str_to_digest(ck);
                let shard_idx = Self::shard_idx(&digest);
                let mut shard = self.shards[shard_idx].write();
                let mut removed_bytes = 0usize;
                let mut removed_count = 0usize;
                shard.entries.retain(|k, slot| {
                    if k.digest == digest {
                        removed_bytes = removed_bytes.saturating_add(slot.accounted_bytes);
                        removed_count += 1;
                        false
                    } else {
                        true
                    }
                });
                if removed_bytes > 0 {
                    self.total_bytes.fetch_sub(removed_bytes, Ordering::AcqRel);
                }
                if removed_count > 0 {
                    self.entry_count.fetch_sub(removed_count, Ordering::AcqRel);
                    self.refresh_shard_oldest_seq(shard_idx, &mut shard);
                }
            }
            (Some(tid), Some(ck)) => {
                let digest = cache_key_str_to_digest(ck);
                let shard_idx = Self::shard_idx(&digest);
                let lookup = LookupResponseKey {
                    tenant_id: tid,
                    digest: &digest,
                };
                let mut shard = self.shards[shard_idx].write();
                if let Some(removed) = shard.entries.remove(&lookup as &dyn ResponseKeyView) {
                    self.total_bytes
                        .fetch_sub(removed.accounted_bytes, Ordering::AcqRel);
                    self.entry_count.fetch_sub(1, Ordering::AcqRel);
                    self.refresh_shard_oldest_seq(shard_idx, &mut shard);
                }
            }
        }
        self.purge_generation.fetch_add(1, Ordering::Release);
    }

    /// Returns `(entry_count, accounted_bytes)` for diagnostics and unit tests.
    #[inline]
    pub fn stats(&self) -> (usize, usize) {
        (
            self.entry_count.load(Ordering::Acquire),
            self.total_bytes.load(Ordering::Acquire),
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct AuthDigestKey([u8; 32]);

impl Hash for AuthDigestKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(u64::from_ne_bytes(self.0[..8].try_into().unwrap()));
    }
}

struct CachedAuthEntry {
    auth: Arc<AuthContext>,
    key_expires_at: Option<i64>,
    cached_until: i64,
}

struct AuthShard {
    entries: HashMap<AuthDigestKey, CachedAuthEntry, DigestBuildHasher>,
}

impl Default for AuthShard {
    fn default() -> Self {
        Self {
            entries: HashMap::with_hasher(DigestBuildHasher::default()),
        }
    }
}

/// 64-shard short-TTL cache for verified virtual keys keyed by `[u8; 32]` HMAC digest.
pub struct AuthCache {
    generation: AtomicU64,
    shards: [RwLock<AuthShard>; NUM_SHARDS],
    internal_auth: OnceLock<Arc<AuthContext>>,
}

impl Default for AuthCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AuthCache {
    pub fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            shards: std::array::from_fn(|_| RwLock::new(AuthShard::default())),
            internal_auth: OnceLock::new(),
        }
    }

    #[inline]
    fn shard_idx(digest: &[u8; 32]) -> usize {
        (digest[0] as usize) & (NUM_SHARDS - 1)
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[inline]
    pub fn get_internal_or_init(
        &self,
        init: impl FnOnce() -> Arc<AuthContext>,
    ) -> Arc<AuthContext> {
        Arc::clone(self.internal_auth.get_or_init(init))
    }

    pub fn get(&self, digest: &[u8; 32], now_sec: i64) -> Option<Arc<AuthContext>> {
        let key = AuthDigestKey(*digest);
        let shard_idx = Self::shard_idx(digest);

        let mut saw_expired = false;
        {
            let shard = self.shards[shard_idx].read();
            if let Some(entry) = shard.entries.get(&key) {
                if now_sec < entry.cached_until
                    && entry.key_expires_at.is_none_or(|exp| exp > now_sec)
                {
                    return Some(Arc::clone(&entry.auth));
                }
                saw_expired = true;
            }
        }

        if saw_expired {
            let mut shard = self.shards[shard_idx].write();
            let still_expired = shard.entries.get(&key).is_some_and(|entry| {
                now_sec >= entry.cached_until
                    || entry.key_expires_at.is_some_and(|exp| exp <= now_sec)
            });
            if still_expired {
                shard.entries.remove(&key);
            }
        }
        None
    }

    pub fn insert(
        &self,
        digest: [u8; 32],
        auth: Arc<AuthContext>,
        key_expires_at: Option<i64>,
        now_sec: i64,
    ) {
        self.insert_if_gen(self.generation(), digest, auth, key_expires_at, now_sec);
    }

    pub fn insert_if_gen(
        &self,
        expected_gen: u64,
        digest: [u8; 32],
        auth: Arc<AuthContext>,
        key_expires_at: Option<i64>,
        now_sec: i64,
    ) {
        let shard_idx = Self::shard_idx(&digest);
        let mut shard = self.shards[shard_idx].write();
        if self.generation.load(Ordering::Acquire) != expected_gen {
            return;
        }
        if shard.entries.len() >= AUTH_CACHE_MAX_ENTRIES_PER_SHARD {
            shard.entries.retain(|_, v| {
                now_sec < v.cached_until && v.key_expires_at.is_none_or(|exp| exp > now_sec)
            });
            if shard.entries.len() >= AUTH_CACHE_MAX_ENTRIES_PER_SHARD {
                shard.entries.clear();
            }
        }
        shard.entries.insert(
            AuthDigestKey(digest),
            CachedAuthEntry {
                auth,
                key_expires_at,
                cached_until: now_sec + AUTH_CACHE_TTL_SEC,
            },
        );
    }

    pub fn invalidate_by_key_id(&self, key_id: &str) {
        self.generation.fetch_add(1, Ordering::Release);
        for lock in &self.shards {
            let mut shard = lock.write();
            shard
                .entries
                .retain(|_, v| v.auth.api_key_id.as_ref() != key_id);
        }
    }

    pub fn clear(&self) {
        self.generation.fetch_add(1, Ordering::Release);
        for lock in &self.shards {
            lock.write().entries.clear();
        }
    }
}

/// Loaded prompt template record cached across requests.
#[derive(Debug, Clone)]
pub struct LoadedPrompt {
    pub slug: String,
    pub version: i64,
    pub prompt_ref: Arc<str>,
    pub system_template: String,
    pub json_schema: Option<Value>,
    pub default_route: String,
}

/// Lock-free read `ArcSwap` prompt lookup cache invalidated on prompt mutations.
pub struct PromptCache {
    map: ArcSwap<HashMap<Arc<str>, Arc<LoadedPrompt>>>,
    write_lock: Mutex<()>,
    generation: AtomicU64,
}

impl Default for PromptCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptCache {
    pub fn new() -> Self {
        Self {
            map: ArcSwap::from_pointee(HashMap::new()),
            write_lock: Mutex::new(()),
            generation: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[inline]
    pub fn get(&self, spec: &str) -> Option<Arc<LoadedPrompt>> {
        self.map.load().get(spec).map(Arc::clone)
    }

    pub fn insert(&self, spec: &str, prompt: Arc<LoadedPrompt>) {
        let _guard = self.write_lock.lock();
        let current = self.map.load();
        let mut next = (**current).clone();
        if next.len() >= PROMPT_CACHE_MAX_ENTRIES {
            next.clear();
        }
        next.insert(Arc::from(spec), prompt);
        self.map.store(Arc::new(next));
    }

    pub fn invalidate_slug(&self, slug: &str) {
        let _guard = self.write_lock.lock();
        let current = self.map.load();
        let mut next = (**current).clone();
        next.retain(|_, v| v.slug != slug);
        self.map.store(Arc::new(next));
        self.generation.fetch_add(1, Ordering::Release);
    }

    pub fn clear(&self) {
        let _guard = self.write_lock.lock();
        self.map.store(Arc::new(HashMap::new()));
        self.generation.fetch_add(1, Ordering::Release);
    }
}

struct BudgetState {
    day_bucket: i64,
    today_spent: f64,
    seeded: bool,
}

struct KeyRateState {
    rpm_packed: AtomicU64,
    rpd_packed: AtomicU64,
    tpm_packed: AtomicU64,
}

impl KeyRateState {
    #[inline]
    fn pack(bucket: u32, count: i64) -> u64 {
        let clamped = count.clamp(0, i64::from(u32::MAX)) as u64;
        (u64::from(bucket) << 32) | clamped
    }

    #[inline]
    fn try_inc_packed(atom: &AtomicU64, bucket: u32, limit: i64) -> bool {
        let mut cur = atom.load(Ordering::Acquire);
        loop {
            let cur_bucket = (cur >> 32) as u32;
            let cur_count = if cur_bucket == bucket {
                (cur & 0xffff_ffff) as i64
            } else {
                0
            };
            if cur_count >= limit {
                return false;
            }
            let next = (u64::from(bucket) << 32) | ((cur_count + 1) as u64);
            match atom.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn dec_packed(atom: &AtomicU64, bucket: u32) {
        let mut cur = atom.load(Ordering::Acquire);
        loop {
            let cur_bucket = (cur >> 32) as u32;
            let cur_count = cur & 0xffff_ffff;
            if cur_bucket != bucket || cur_count == 0 {
                return;
            }
            let next = (u64::from(bucket) << 32) | (cur_count - 1);
            match atom.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn read_packed(atom: &AtomicU64, bucket: u32) -> i64 {
        let cur = atom.load(Ordering::Acquire);
        if (cur >> 32) as u32 == bucket {
            (cur & 0xffff_ffff) as i64
        } else {
            0
        }
    }

    #[inline]
    fn add_packed(atom: &AtomicU64, bucket: u32, delta: i64) {
        if delta <= 0 {
            return;
        }
        let mut cur = atom.load(Ordering::Acquire);
        loop {
            let cur_bucket = (cur >> 32) as u32;
            let cur_count = if cur_bucket == bucket {
                cur & 0xffff_ffff
            } else {
                0
            };
            let next_count = cur_count
                .saturating_add(delta as u64)
                .min(u64::from(u32::MAX));
            let next = (u64::from(bucket) << 32) | next_count;
            match atom.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }
}

type TenantBudgetShard = RwLock<HashMap<Arc<str>, Arc<Mutex<BudgetState>>>>;

/// 64-shard atomic in-memory rate-limit store lazy-seeded from SQLite on first
/// key access and synced asynchronously via `DbWriteCmd::RateLimitSync`.
pub struct RateLimitStore {
    shards: [RwLock<HashMap<Arc<str>, Arc<KeyRateState>>>; NUM_SHARDS],
    tenant_budgets: [TenantBudgetShard; NUM_SHARDS],
}

impl Default for RateLimitStore {
    fn default() -> Self {
        Self::new()
    }
}

impl RateLimitStore {
    pub fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HashMap::new())),
            tenant_budgets: std::array::from_fn(|_| RwLock::new(HashMap::new())),
        }
    }

    #[inline]
    fn shard_idx(key: &str) -> usize {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in key.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (h as usize) & (NUM_SHARDS - 1)
    }

    pub fn clear(&self) {
        for lock in &self.shards {
            lock.write().clear();
        }
        for lock in &self.tenant_budgets {
            lock.write().clear();
        }
    }

    pub fn invalidate_key(&self, api_key_id: &str) {
        let idx = Self::shard_idx(api_key_id);
        self.shards[idx].write().remove(api_key_id);
    }

    fn get_or_create_tenant_budget(&self, tenant_id: &str) -> Arc<Mutex<BudgetState>> {
        let idx = Self::shard_idx(tenant_id);
        {
            let shard = self.tenant_budgets[idx].read();
            if let Some(existing) = shard.get(tenant_id) {
                return Arc::clone(existing);
            }
        }
        let mut shard = self.tenant_budgets[idx].write();
        if let Some(existing) = shard.get(tenant_id) {
            return Arc::clone(existing);
        }
        if shard.len() >= RATE_LIMIT_MAX_ENTRIES_PER_SHARD {
            shard.clear();
        }
        let state = Arc::new(Mutex::new(BudgetState {
            day_bucket: i64::MIN,
            today_spent: 0.0,
            seeded: false,
        }));
        shard.insert(Arc::from(tenant_id), Arc::clone(&state));
        state
    }

    fn check_tenant_budget(
        &self,
        db: &LocalDb,
        auth: &AuthContext,
        day_bucket: i64,
        utc_midnight: i64,
        next_utc_midnight: i64,
    ) -> Result<(), GatewayError> {
        let budget_arc = self.get_or_create_tenant_budget(&auth.tenant_id);
        let mut budget = budget_arc.lock();
        if !budget.seeded || budget.day_bucket != day_bucket {
            db.flush();
            let spent = db.with_read_conn_gw(|conn| {
                read_tenant_daily_spend(conn, &auth.tenant_id, utc_midnight, next_utc_midnight)
            })?;
            budget.day_bucket = day_bucket;
            budget.today_spent = spent;
            budget.seeded = true;
        }
        if budget.today_spent >= auth.daily_budget_usd {
            return Err(GatewayError::new(
                StatusCode::PAYMENT_REQUIRED,
                "budget_exceeded",
                "Tenant daily shadow budget exceeded.",
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_seed_key(
        &self,
        db: &LocalDb,
        auth: &AuthContext,
        minute_bucket: i64,
        day_bucket: i64,
        utc_midnight: i64,
        next_utc_midnight: i64,
        minute_scope_rpm: &str,
        minute_scope_tpm: &str,
        day_scope_rpd: &str,
    ) -> Result<Arc<KeyRateState>, GatewayError> {
        let idx = Self::shard_idx(&auth.api_key_id);
        {
            let shard = self.shards[idx].read();
            if let Some(existing) = shard.get(&*auth.api_key_id) {
                return Ok(Arc::clone(existing));
            }
        }

        let mut shard = self.shards[idx].write();
        if let Some(existing) = shard.get(&*auth.api_key_id) {
            return Ok(Arc::clone(existing));
        }

        db.flush();
        let (rpm, rpd, tpm, today_spent) = db.with_read_conn_gw(|conn| {
            read_rate_limit_seed(
                conn,
                auth,
                minute_scope_rpm,
                minute_scope_tpm,
                day_scope_rpd,
                utc_midnight,
                next_utc_midnight,
            )
        })?;

        if auth.daily_budget_usd > 0.0 {
            let budget_arc = self.get_or_create_tenant_budget(&auth.tenant_id);
            let mut budget = budget_arc.lock();
            if !budget.seeded || budget.day_bucket != day_bucket {
                budget.day_bucket = day_bucket;
                budget.today_spent = today_spent;
                budget.seeded = true;
            }
        }

        if shard.len() >= RATE_LIMIT_MAX_ENTRIES_PER_SHARD {
            shard.clear();
        }

        let min_u32 = minute_bucket as u32;
        let day_u32 = day_bucket as u32;
        let state = Arc::new(KeyRateState {
            rpm_packed: AtomicU64::new(KeyRateState::pack(min_u32, rpm)),
            rpd_packed: AtomicU64::new(KeyRateState::pack(day_u32, rpd)),
            tpm_packed: AtomicU64::new(KeyRateState::pack(min_u32, tpm)),
        });
        shard.insert(Arc::clone(&auth.api_key_id), Arc::clone(&state));
        Ok(state)
    }

    /// Checks and atomically increments `rpm` and `rpd` (rolling back `rpm` on
    /// `rpd`/`tpm`/`budget` failure), then emits async `RateLimitSync` writes.
    pub fn check_and_increment(
        &self,
        db: &LocalDb,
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

        if auth.rpm_limit <= 0 {
            return Err(GatewayError::rate_limited(
                format!("Virtual key RPM limit exceeded. Retry after {minute_retry_after_sec}s."),
                minute_retry_after_sec,
            ));
        }

        let idx = Self::shard_idx(&auth.api_key_id);
        let fast_state = {
            let shard = self.shards[idx].read();
            shard.get(&*auth.api_key_id).map(Arc::clone)
        };

        let minute_scope_rpm = format!("rpm:{}:{minute_bucket}", auth.api_key_id);
        let day_scope_rpd = format!("rpd:{}:{}", auth.api_key_id, utc_yyyymmdd(utc_midnight));

        let key_state = match fast_state {
            Some(s) => s,
            None => {
                let minute_scope_tpm = format!("tpm:{}:{minute_bucket}", auth.api_key_id);
                self.get_or_seed_key(
                    db,
                    auth,
                    minute_bucket,
                    day_bucket,
                    utc_midnight,
                    next_utc_midnight,
                    &minute_scope_rpm,
                    &minute_scope_tpm,
                    &day_scope_rpd,
                )?
            }
        };

        let min_u32 = minute_bucket as u32;
        let day_u32 = day_bucket as u32;

        if !KeyRateState::try_inc_packed(&key_state.rpm_packed, min_u32, auth.rpm_limit) {
            return Err(GatewayError::rate_limited(
                format!("Virtual key RPM limit exceeded. Retry after {minute_retry_after_sec}s."),
                minute_retry_after_sec,
            ));
        }

        if auth.rpd_limit <= 0 {
            KeyRateState::dec_packed(&key_state.rpm_packed, min_u32);
            return Err(GatewayError::rate_limited(
                format!("Virtual key RPD limit exceeded. Retry after {day_retry_after_sec}s."),
                day_retry_after_sec,
            ));
        }

        if !KeyRateState::try_inc_packed(&key_state.rpd_packed, day_u32, auth.rpd_limit) {
            KeyRateState::dec_packed(&key_state.rpm_packed, min_u32);
            return Err(GatewayError::rate_limited(
                format!("Virtual key RPD limit exceeded. Retry after {day_retry_after_sec}s."),
                day_retry_after_sec,
            ));
        }

        if auth.tpm_limit > 0 {
            let current_tpm = KeyRateState::read_packed(&key_state.tpm_packed, min_u32);
            if current_tpm.saturating_add(est_tokens.max(0)) > auth.tpm_limit {
                KeyRateState::dec_packed(&key_state.rpd_packed, day_u32);
                KeyRateState::dec_packed(&key_state.rpm_packed, min_u32);
                return Err(GatewayError::rate_limited(
                    format!(
                        "Virtual key TPM limit exceeded. Retry after {minute_retry_after_sec}s."
                    ),
                    minute_retry_after_sec,
                ));
            }
        }

        if auth.daily_budget_usd > 0.0
            && let Err(err) =
                self.check_tenant_budget(db, auth, day_bucket, utc_midnight, next_utc_midnight)
        {
            KeyRateState::dec_packed(&key_state.rpd_packed, day_u32);
            KeyRateState::dec_packed(&key_state.rpm_packed, min_u32);
            return Err(err);
        }

        let minute_expires_at = (minute_bucket + 2) * SECONDS_PER_MINUTE;
        let rpd_expires_at = next_utc_midnight + RPD_EXPIRY_GRACE_SECONDS;
        db.enqueue_rate_limit_sync(minute_scope_rpm, "rpm", 1, minute_bucket, minute_expires_at);
        db.enqueue_rate_limit_sync(day_scope_rpd, "rpd", 1, day_bucket, rpd_expires_at);

        Ok(())
    }

    /// Updates the in-memory TPM counter for `api_key_id` when actual usage
    /// tokens are known after an upstream response.
    pub fn record_tokens(&self, api_key_id: &str, total_tokens: i64, now_sec: i64) {
        if total_tokens <= 0 {
            return;
        }
        let idx = Self::shard_idx(api_key_id);
        let shard = self.shards[idx].read();
        if let Some(state) = shard.get(api_key_id) {
            let min_u32 = now_sec.div_euclid(SECONDS_PER_MINUTE) as u32;
            KeyRateState::add_packed(&state.tpm_packed, min_u32, total_tokens);
        }
    }

    /// Updates the in-memory per-tenant daily spend for `tenant_id` upon
    /// request completion so `daily_budget_usd` enforces live within the UTC day.
    pub fn record_cost(&self, tenant_id: &str, cost_usd: f64, now_sec: i64) {
        if !cost_usd.is_finite() || cost_usd <= 0.0 {
            return;
        }
        let day_bucket = now_sec.div_euclid(SECONDS_PER_DAY);
        let budget_arc = self.get_or_create_tenant_budget(tenant_id);
        let mut budget = budget_arc.lock();
        if budget.day_bucket == day_bucket {
            budget.today_spent += cost_usd;
        } else {
            budget.day_bucket = day_bucket;
            budget.today_spent = cost_usd;
            budget.seeded = false;
        }
    }
}

const BODY_MEMO_MAX_BYTES: usize = 32_768;
const BODY_MEMO_MAX_PER_SHARD: usize = 32;

/// Fast 64-bit hash of raw request body bytes (paired with exact byte equality check).
#[inline]
pub fn fast_hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0x517c_c1b7_2722_0a95u64 ^ (bytes.len() as u64);
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let w = u64::from_ne_bytes(chunk);
        h = h.rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ w;
    }
    for &b in remainder {
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
    }
    h ^ (h >> 33)
}

/// Memoized routing, cacheability, and SHA-256 canonical key metadata for an
/// exact validated request payload.
#[derive(Clone)]
pub struct BodyMemoEntry {
    pub body_hash: u64,
    pub raw_bytes: Bytes,
    pub tenant_id: Arc<str>,
    pub route_hdr: Option<Box<str>>,
    pub model_hdr: Option<Box<str>>,
    pub cache_hdr: Option<Box<str>>,
    pub cache_control_no_store: bool,
    pub privacy_hdr: Option<Box<str>>,
    pub prompt_hdr: Option<Box<str>>,
    pub prompt_mode_hdr: Option<Box<str>>,
    pub auth_privacy_strict: bool,
    pub prompt_gen: u64,
    pub route_mode: Cow<'static, str>,
    pub model_group: Arc<str>,
    pub model_used: Arc<str>,
    pub prompt_ref: Option<Arc<str>>,
    pub allow_read: bool,
    pub allow_write: bool,
    pub is_stream: bool,
    pub est_tokens: i64,
    pub cache_key: [u8; 32],
    pub cache_key_hex: Arc<str>,
}

/// Bounded 64-shard raw-body canonical-key memo cache skipping JSON DOM parsing
/// and SHA-256 hashing on repeated cacheable payloads.
pub struct BodyMemoCache {
    shards: [RwLock<VecDeque<BodyMemoEntry>>; NUM_SHARDS],
}

impl Default for BodyMemoCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BodyMemoCache {
    pub fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(VecDeque::new())),
        }
    }

    #[inline]
    fn shard_idx(body_hash: u64) -> usize {
        (body_hash as usize) & (NUM_SHARDS - 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get(
        &self,
        body_hash: u64,
        raw_bytes: &[u8],
        tenant_id: &str,
        route_hdr: Option<&str>,
        model_hdr: Option<&str>,
        cache_hdr: Option<&str>,
        cache_control_no_store: bool,
        privacy_hdr: Option<&str>,
        prompt_hdr: Option<&str>,
        prompt_mode_hdr: Option<&str>,
        auth_privacy_strict: bool,
        prompt_gen: u64,
    ) -> Option<BodyMemoEntry> {
        if raw_bytes.len() > BODY_MEMO_MAX_BYTES {
            return None;
        }
        let shard = self.shards[Self::shard_idx(body_hash)].read();
        for entry in shard.iter().rev() {
            if entry.body_hash == body_hash
                && entry.raw_bytes.len() == raw_bytes.len()
                && entry.prompt_gen == prompt_gen
                && entry.auth_privacy_strict == auth_privacy_strict
                && entry.cache_control_no_store == cache_control_no_store
                && entry.tenant_id.as_ref() == tenant_id
                && entry.route_hdr.as_deref() == route_hdr
                && entry.model_hdr.as_deref() == model_hdr
                && entry.cache_hdr.as_deref() == cache_hdr
                && entry.privacy_hdr.as_deref() == privacy_hdr
                && entry.prompt_hdr.as_deref() == prompt_hdr
                && entry.prompt_mode_hdr.as_deref() == prompt_mode_hdr
                && entry.raw_bytes.as_ref() == raw_bytes
            {
                return Some(entry.clone());
            }
        }
        None
    }

    pub fn insert(&self, entry: BodyMemoEntry) {
        if entry.raw_bytes.len() > BODY_MEMO_MAX_BYTES {
            return;
        }
        let idx = Self::shard_idx(entry.body_hash);
        let mut shard = self.shards[idx].write();
        if let Some(pos) = shard.iter().position(|e| {
            e.body_hash == entry.body_hash
                && e.raw_bytes.len() == entry.raw_bytes.len()
                && e.auth_privacy_strict == entry.auth_privacy_strict
                && e.cache_control_no_store == entry.cache_control_no_store
                && e.tenant_id == entry.tenant_id
                && e.route_hdr == entry.route_hdr
                && e.model_hdr == entry.model_hdr
                && e.cache_hdr == entry.cache_hdr
                && e.privacy_hdr == entry.privacy_hdr
                && e.prompt_hdr == entry.prompt_hdr
                && e.prompt_mode_hdr == entry.prompt_mode_hdr
                && e.raw_bytes == entry.raw_bytes
        }) {
            shard.remove(pos);
        } else if shard.len() >= BODY_MEMO_MAX_PER_SHARD {
            shard.pop_front();
        }
        shard.push_back(entry);
    }

    pub fn clear(&self) {
        for lock in &self.shards {
            lock.write().clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_cache_evicts_oldest_entries_at_64_mib_cap() {
        let cache = ResponseCache::new();
        let payload_30kb = Bytes::from(vec![b'a'; 30 * 1024]);
        for idx in 0..1300usize {
            let key = format!("ck_{idx:04}");
            cache.insert(
                &key,
                "ten_default",
                Arc::new(CachedCompletionEntry::new(
                    Arc::from(key.as_str()),
                    Arc::from("Qwen/Qwen3.5-9B"),
                    Arc::from("local-mock"),
                    payload_30kb.clone(),
                    10,
                    20,
                    i64::MAX,
                )),
            );
        }
        let (count, bytes) = cache.stats();
        assert!(
            count > 0 && count < 1300,
            "expected FIFO eviction, got count={count}"
        );
        assert!(
            bytes <= MAX_L1_MEMORY_BYTES,
            "cache exceeded 64 MiB cap: {bytes} > {MAX_L1_MEMORY_BYTES}"
        );
        // Oldest entry evicted, newest retained
        assert!(cache.get("ck_0000", "ten_default", 0).is_none());
        assert!(cache.get("ck_1299", "ten_default", 0).is_some());
    }

    #[test]
    fn rate_limit_store_enforces_live_per_tenant_daily_budget() {
        let db = LocalDb::open(":memory:").expect("open memory db");
        let store = RateLimitStore::new();
        let day1_ts = 1_700_000_000i64;
        let day2_ts = day1_ts + SECONDS_PER_DAY;

        let make_auth = |key_id: &str| AuthContext {
            tenant_id: Arc::from("ten_budget"),
            tenant_plan: "free".to_string(),
            privacy_mode: "standard".to_string(),
            daily_budget_usd: 0.0625,
            api_key_id: Arc::from(key_id),
            scopes: vec!["chat".to_string()],
            allowed_routes: vec!["auto:fastest".to_string()],
            rpm_limit: 100,
            rpd_limit: 1000,
            tpm_limit: 100_000,
            is_internal: false,
        };

        let auth_k1 = make_auth("key_1");
        let auth_k2 = make_auth("key_2");

        // Sequential check + live record_cost within same UTC day
        assert!(
            store
                .check_and_increment(&db, &auth_k1, 10, day1_ts)
                .is_ok()
        );
        store.record_cost(&auth_k1.tenant_id, 0.03125, day1_ts);
        assert!(
            store
                .check_and_increment(&db, &auth_k2, 10, day1_ts)
                .is_ok()
        );

        // Concurrent spend updates across threads accumulate atomically and trip 402 across keys
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    store.record_cost(&auth_k1.tenant_id, 0.0078125, day1_ts);
                });
            }
        });

        let err = store
            .check_and_increment(&db, &auth_k2, 10, day1_ts)
            .expect_err("tenant spend >= 0.0625 must fail with 402 budget_exceeded");
        assert_eq!(err.status, StatusCode::PAYMENT_REQUIRED);
        assert_eq!(err.code, "budget_exceeded");

        // Next UTC day resets budget window cleanly
        assert!(
            store
                .check_and_increment(&db, &auth_k2, 10, day2_ts)
                .is_ok()
        );
    }
}
