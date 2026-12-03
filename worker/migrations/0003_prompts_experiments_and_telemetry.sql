-- 0003_prompts_experiments_and_telemetry.sql

CREATE TABLE IF NOT EXISTS prompts (
  id              TEXT PRIMARY KEY,              -- e.g. 'prm_json_extract_v1'
  slug            TEXT NOT NULL,                 -- e.g. 'json-extract'
  version         INTEGER NOT NULL,
  system_template TEXT NOT NULL,
  json_schema     TEXT,                          -- Optional JSON Schema string
  default_route   TEXT NOT NULL DEFAULT 'auto:smart',
  is_active       INTEGER NOT NULL DEFAULT 1,
  created_at      INTEGER NOT NULL,
  UNIQUE(slug, version)
);

CREATE TABLE IF NOT EXISTS experiments (
  id              TEXT PRIMARY KEY,              -- e.g. 'exp_lora_canary_01'
  name            TEXT NOT NULL,
  kind            TEXT NOT NULL,                 -- 'prompt_ab' | 'model_canary' | 'model_shadow'
  control_ref     TEXT NOT NULL,                 -- e.g. 'groq:qwen/qwen3.8-27b' or 'json-extract@v1'
  treatment_ref   TEXT NOT NULL,                 -- e.g. 'cf-byo-lora:mistral-7b-json-v1' or 'json-extract@v2'
  traffic_pct     INTEGER NOT NULL DEFAULT 10,   -- 0..100
  status          TEXT NOT NULL DEFAULT 'active',-- 'draft' | 'active' | 'paused' | 'promoted' | 'rolled_back'
  created_at      INTEGER NOT NULL,
  updated_at      INTEGER NOT NULL
);

-- Chi luu metadata & latency, KHONG luu raw PII trong hot log
CREATE TABLE IF NOT EXISTS request_logs (
  id              TEXT PRIMARY KEY,              -- UUID v4 (X-GW-Request-Id)
  tenant_id       TEXT NOT NULL,
  api_key_id      TEXT NOT NULL,
  route_mode      TEXT NOT NULL,
  provider        TEXT NOT NULL,
  model_used      TEXT NOT NULL,
  prompt_ref      TEXT,
  experiment_ref  TEXT,
  cache_status    TEXT NOT NULL,                 -- 'HIT-L1' | 'HIT-L2' | 'MISS' | 'BYPASS'
  status_code     INTEGER NOT NULL,
  error_code      TEXT,
  ttft_ms         INTEGER,
  total_ms        INTEGER NOT NULL,
  prompt_tokens   INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  estimated_cost_usd REAL NOT NULL DEFAULT 0.0,  -- Shadow pricing de san sang thuong mai hoa
  created_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_req_logs_created ON request_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_req_logs_tenant_created ON request_logs(tenant_id, created_at);

CREATE TABLE IF NOT EXISTS hourly_rollups (
  bucket_hour     TEXT NOT NULL,                 -- 'YYYY-MM-DDTHH' UTC
  provider        TEXT NOT NULL,
  cache_status    TEXT NOT NULL,
  req_count       INTEGER NOT NULL DEFAULT 0,
  error_count     INTEGER NOT NULL DEFAULT 0,
  sum_ttft_ms     INTEGER NOT NULL DEFAULT 0,
  sum_total_ms    INTEGER NOT NULL DEFAULT 0,
  sum_tokens      INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (bucket_hour, provider, cache_status)
);
