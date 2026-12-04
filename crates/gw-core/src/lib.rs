//! Shared gateway core primitives: canonical cache hashing and PII scrubbing.

pub mod canonical;
pub mod pii;

pub use canonical::{
    CanonicalCacheInput, CoreError, MAX_CANONICAL_DEPTH, canonical_cache_key, canonical_json,
};
pub use pii::scrub_pii;
