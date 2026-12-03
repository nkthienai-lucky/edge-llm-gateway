-- 0002_cache_and_provider_health.sql

-- L1 Exact Cache mac dinh (ADR-002): 100k writes/day, 5M reads/day tren D1
-- cache_key = SHA-256(canonical_json({ tenant_scope, route_mode, model_group, prompt_ref, experiment_variant, temperature, max_tokens, response_format, tools, tool_choice, messages }))
CREATE TABLE IF NOT EXISTS exact_cache (
  cache_key       TEXT PRIMARY KEY,
  tenant_id       TEXT NOT NULL,
  vector_id       TEXT,                          -- Nullable Vectorize ID de ho tro purge_vectorize
  model_used      TEXT NOT NULL,
  provider        TEXT NOT NULL,
  response_json   TEXT NOT NULL,                 -- OpenAI chat.completion JSON payload (<= 32 KB)
  prompt_tokens   INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  hit_count       INTEGER NOT NULL DEFAULT 0,
  created_at      INTEGER NOT NULL,
  expires_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exact_cache_expires ON exact_cache(expires_at);

CREATE TABLE IF NOT EXISTS provider_health (
  provider        TEXT PRIMARY KEY,              -- 'groq' | 'gemini' | 'mistral' | 'sambanova' | 'nvidia-nim' | 'openrouter' | 'workers-ai' | 'cf-byo-lora' | 'modal-vllm' | 'cerebras-opt'
  circuit_state   TEXT NOT NULL DEFAULT 'CLOSED',-- 'CLOSED' | 'OPEN' | 'HALF_OPEN'
  ewma_ttft_ms    REAL NOT NULL DEFAULT 500.0,
  consecutive_failures INTEGER NOT NULL DEFAULT 0,
  cooldown_until  INTEGER NOT NULL DEFAULT 0,    -- Unix epoch seconds
  daily_requests  INTEGER NOT NULL DEFAULT 0,
  daily_tokens    INTEGER NOT NULL DEFAULT 0,
  quota_day       TEXT NOT NULL,                 -- 'YYYY-MM-DD' UTC
  last_error_code TEXT,
  updated_at      INTEGER NOT NULL
);
