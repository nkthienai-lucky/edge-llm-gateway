use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use serde_json::Value;

use crate::auth::AuthContext;

/// Maximum in-memory L1 completion cache footprint (64 MiB).
pub const MAX_L1_MEMORY_BYTES: usize = 64 * 1024 * 1024;
const AUTH_CACHE_TTL_SEC: i64 = 5;
const AUTH_CACHE_MAX_ENTRIES: usize = 4096;
const PROMPT_CACHE_MAX_ENTRIES: usize = 1024;

/// Cached completion payload stored in the in-memory L1 cache.
#[derive(Debug)]
pub struct CachedCompletionEntry {
    pub model_used: Arc<str>,
    pub provider: Arc<str>,
    pub response_json: Bytes,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub expires_at: i64,
    pub sse_bytes: OnceLock<Bytes>,
}

struct CacheSlot {
    seq: u64,
    accounted_bytes: usize,
    entry: Arc<CachedCompletionEntry>,
}

#[derive(Default)]
struct ResponseCacheInner {
    by_tenant: HashMap<String, HashMap<String, CacheSlot>>,
    queue: VecDeque<(String, String, u64)>,
    current_bytes: usize,
    next_seq: u64,
}

/// Bounded 64 MiB in-memory L1 response cache keyed by `(tenant_id, cache_key)`.
#[derive(Default)]
pub struct ResponseCache {
    inner: Mutex<ResponseCacheInner>,
}

impl ResponseCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(
        &self,
        cache_key: &str,
        tenant_id: &str,
        now_sec: i64,
    ) -> Option<Arc<CachedCompletionEntry>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let expired = {
            let tenant_map = guard.by_tenant.get(tenant_id)?;
            let slot = tenant_map.get(cache_key)?;
            if now_sec < slot.entry.expires_at {
                return Some(Arc::clone(&slot.entry));
            }
            true
        };
        if expired {
            let removed_bytes = if let Some(tenant_map) = guard.by_tenant.get_mut(tenant_id) {
                let b = tenant_map
                    .remove(cache_key)
                    .map_or(0, |slot| slot.accounted_bytes);
                if tenant_map.is_empty() {
                    guard.by_tenant.remove(tenant_id);
                }
                b
            } else {
                0
            };
            guard.current_bytes = guard.current_bytes.saturating_sub(removed_bytes);
        }
        None
    }

    pub fn insert(&self, cache_key: &str, tenant_id: &str, entry: Arc<CachedCompletionEntry>) {
        // Reserve ~2x response_json size so lazily synthesized `sse_bytes` stays within the 64 MiB cap.
        let accounted_bytes = cache_key
            .len()
            .saturating_add(tenant_id.len())
            .saturating_add(entry.response_json.len().saturating_mul(2))
            .saturating_add(256);
        if accounted_bytes > MAX_L1_MEMORY_BYTES {
            return;
        }

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if let Some(existing) = guard
            .by_tenant
            .get_mut(tenant_id)
            .and_then(|m| m.remove(cache_key))
        {
            guard.current_bytes = guard.current_bytes.saturating_sub(existing.accounted_bytes);
        }

        while guard.current_bytes.saturating_add(accounted_bytes) > MAX_L1_MEMORY_BYTES {
            let Some((old_tid, old_ck, old_seq)) = guard.queue.pop_front() else {
                break;
            };
            let removed_bytes = if let Some(m) = guard.by_tenant.get_mut(&old_tid) {
                if m.get(&old_ck).is_some_and(|slot| slot.seq == old_seq) {
                    let b = m.remove(&old_ck).map_or(0, |slot| slot.accounted_bytes);
                    if m.is_empty() {
                        guard.by_tenant.remove(&old_tid);
                    }
                    b
                } else {
                    0
                }
            } else {
                0
            };
            guard.current_bytes = guard.current_bytes.saturating_sub(removed_bytes);
        }

        guard.next_seq = guard.next_seq.wrapping_add(1);
        let seq = guard.next_seq;
        guard.current_bytes = guard.current_bytes.saturating_add(accounted_bytes);
        guard
            .by_tenant
            .entry(tenant_id.to_string())
            .or_default()
            .insert(
                cache_key.to_string(),
                CacheSlot {
                    seq,
                    accounted_bytes,
                    entry,
                },
            );
        guard
            .queue
            .push_back((tenant_id.to_string(), cache_key.to_string(), seq));
    }

    pub fn purge(&self, tenant_id: Option<&str>, cache_key: Option<&str>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match (tenant_id, cache_key) {
            (None, None) => {
                guard.by_tenant.clear();
                guard.queue.clear();
                guard.current_bytes = 0;
            }
            (Some(tid), None) => {
                if let Some(m) = guard.by_tenant.remove(tid) {
                    let removed: usize = m.values().map(|s| s.accounted_bytes).sum();
                    guard.current_bytes = guard.current_bytes.saturating_sub(removed);
                }
            }
            (None, Some(ck)) => {
                let mut removed = 0usize;
                guard.by_tenant.retain(|_, m| {
                    if let Some(slot) = m.remove(ck) {
                        removed = removed.saturating_add(slot.accounted_bytes);
                    }
                    !m.is_empty()
                });
                guard.current_bytes = guard.current_bytes.saturating_sub(removed);
            }
            (Some(tid), Some(ck)) => {
                let removed = if let Some(m) = guard.by_tenant.get_mut(tid) {
                    let b = m.remove(ck).map_or(0, |slot| slot.accounted_bytes);
                    if m.is_empty() {
                        guard.by_tenant.remove(tid);
                    }
                    b
                } else {
                    0
                };
                guard.current_bytes = guard.current_bytes.saturating_sub(removed);
            }
        }
    }

    /// Returns `(entry_count, accounted_bytes)` for diagnostics and unit tests.
    pub fn stats(&self) -> (usize, usize) {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let count: usize = guard.by_tenant.values().map(HashMap::len).sum();
        (count, guard.current_bytes)
    }
}

struct CachedAuthEntry {
    auth: Arc<AuthContext>,
    key_expires_at: Option<i64>,
    cached_until: i64,
}

/// Short-TTL cache for verified virtual keys keyed by `[u8; 32]` HMAC digest.
#[derive(Default)]
pub struct AuthCache {
    generation: AtomicU64,
    entries: Mutex<HashMap<[u8; 32], CachedAuthEntry>>,
}

impl AuthCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub fn get(&self, digest: &[u8; 32], now_sec: i64) -> Option<Arc<AuthContext>> {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let valid = {
            let entry = guard.get(digest)?;
            now_sec < entry.cached_until && entry.key_expires_at.is_none_or(|exp| exp > now_sec)
        };
        if valid {
            guard.get(digest).map(|entry| Arc::clone(&entry.auth))
        } else {
            guard.remove(digest);
            None
        }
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
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.generation.load(Ordering::Acquire) != expected_gen {
            return;
        }
        if guard.len() >= AUTH_CACHE_MAX_ENTRIES {
            guard.retain(|_, v| {
                now_sec < v.cached_until && v.key_expires_at.is_none_or(|exp| exp > now_sec)
            });
            if guard.len() >= AUTH_CACHE_MAX_ENTRIES {
                guard.clear();
            }
        }
        guard.insert(
            digest,
            CachedAuthEntry {
                auth,
                key_expires_at,
                cached_until: now_sec + AUTH_CACHE_TTL_SEC,
            },
        );
    }

    pub fn invalidate_by_key_id(&self, key_id: &str) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.generation.fetch_add(1, Ordering::Release);
        guard.retain(|_, v| v.auth.api_key_id != key_id);
    }

    pub fn clear(&self) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.generation.fetch_add(1, Ordering::Release);
        guard.clear();
    }
}

/// Loaded prompt template record cached across requests.
#[derive(Debug, Clone)]
pub struct LoadedPrompt {
    pub slug: String,
    pub version: i64,
    pub prompt_ref: String,
    pub system_template: String,
    pub json_schema: Option<Value>,
    pub default_route: String,
}

/// In-memory prompt lookup cache invalidated on prompt creation or PATCH.
#[derive(Default)]
pub struct PromptCache {
    entries: Mutex<HashMap<String, Arc<LoadedPrompt>>>,
}

impl PromptCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, spec: &str) -> Option<Arc<LoadedPrompt>> {
        let guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.get(spec).map(Arc::clone)
    }

    pub fn insert(&self, spec: &str, prompt: Arc<LoadedPrompt>) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.len() >= PROMPT_CACHE_MAX_ENTRIES {
            guard.clear();
        }
        guard.insert(spec.to_string(), prompt);
    }

    pub fn invalidate_slug(&self, slug: &str) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retain(|_, v| v.slug != slug);
    }

    pub fn clear(&self) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.clear();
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
                Arc::new(CachedCompletionEntry {
                    model_used: Arc::from("Qwen/Qwen3.5-9B"),
                    provider: Arc::from("local-mock"),
                    response_json: payload_30kb.clone(),
                    prompt_tokens: 10,
                    completion_tokens: 20,
                    expires_at: i64::MAX,
                    sse_bytes: OnceLock::new(),
                }),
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
}
