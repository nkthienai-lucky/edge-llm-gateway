-- 0001_core_auth_and_limits.sql

CREATE TABLE IF NOT EXISTS tenants (
  id              TEXT PRIMARY KEY,              -- e.g. 'ten_default'
  name            TEXT NOT NULL,
  plan            TEXT NOT NULL DEFAULT 'free',  -- 'free' | 'pro' | 'internal'
  privacy_mode    TEXT NOT NULL DEFAULT 'standard', -- 'standard' | 'strict'
  daily_budget_usd REAL NOT NULL DEFAULT 0.0,
  is_active       INTEGER NOT NULL DEFAULT 1,
  created_at      INTEGER NOT NULL               -- Unix epoch seconds
);

CREATE TABLE IF NOT EXISTS api_keys (
  id              TEXT PRIMARY KEY,              -- e.g. 'key_01J...'
  tenant_id       TEXT NOT NULL REFERENCES tenants(id),
  name            TEXT NOT NULL,
  key_prefix      TEXT NOT NULL,                 -- e.g. 'gw_live_a1b2'
  key_hash        TEXT NOT NULL UNIQUE,          -- HMAC-SHA256(KEY_PEPPER, raw_key) hex
  scopes          TEXT NOT NULL DEFAULT 'chat,embed,mcp',
  allowed_routes  TEXT NOT NULL DEFAULT 'auto:fastest,auto:smart,auto:quota,auto:distilled',
  rpm_limit       INTEGER NOT NULL DEFAULT 20,
  rpd_limit       INTEGER NOT NULL DEFAULT 500,
  tpm_limit       INTEGER NOT NULL DEFAULT 40000,
  is_active       INTEGER NOT NULL DEFAULT 1,
  last_used_at    INTEGER,
  expires_at      INTEGER,
  created_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant_id);

-- Atomic SQLite counter (ADR-003): khong dung CF Rate Limiting binding
CREATE TABLE IF NOT EXISTS rate_limit_windows (
  scope_key       TEXT NOT NULL,                 -- e.g. 'rpm:key_01J:29940210' or 'rpd:key_01J:20261203'
  window_type     TEXT NOT NULL,                 -- 'rpm' | 'rpd' | 'tpm'
  count           INTEGER NOT NULL DEFAULT 0,
  expires_at      INTEGER NOT NULL,              -- Unix epoch seconds for cron cleanup
  PRIMARY KEY (scope_key, window_type)
);
CREATE INDEX IF NOT EXISTS idx_rl_expires ON rate_limit_windows(expires_at);

INSERT OR IGNORE INTO tenants (id, name, plan, privacy_mode, daily_budget_usd, is_active, created_at)
VALUES ('ten_default', 'Default Tenant', 'free', 'standard', 0.0, 1, 0);
