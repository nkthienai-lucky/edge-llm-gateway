//! Shared gateway core primitives: canonical cache hashing and PII scrubbing.

pub mod canonical;
pub mod pii;

pub use canonical::{
    CanonicalCacheInput, CanonicalCacheInputView, CoreError, MAX_CANONICAL_DEPTH,
    canonical_cache_key, canonical_cache_key_digest_ref, canonical_cache_key_ref, canonical_json,
    write_canonical_json,
};
pub use pii::{scrub_pii, scrub_pii_cow};
