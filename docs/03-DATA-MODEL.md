# 03 — Data Model & Storage Layout

> **Mục tiêu:** Thiết kế toàn bộ schema lưu trữ trên **Cloudflare D1 Free** (`500 MB/DB`, `5M reads/ngày`, `100k writes/ngày`), **Cloudflare Vectorize** (`5M` stored dims, `30M` queried dims/tháng) và **Upstash Redis Free** (tùy chọn) sao cho không đụng trần quota và hỗ trợ thương mại hóa multi-tenant sau này.

---

## 1. Cloudflare D1 SQLite Schema (`worker/migrations/`)

### 1.1 Multi-Tenant, Virtual API Keys & Atomic Rate Limiting

```sql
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
```

**Mẫu truy vấn nguyên tử kiểm tra & tăng RPM + RPD (gom trong 1 `D1.batch()` round-trip):**
```sql
INSERT INTO rate_limit_windows (scope_key, window_type, count, expires_at)
VALUES (?1, 'rpm', 1, ?2)
ON CONFLICT(scope_key, window_type) DO UPDATE SET
  count = count + 1
RETURNING count;
```
> - `rpm` và `rpd` được thực thi đồng bộ trước khi gọi upstream. Nếu `rpm > rpm_limit` hoặc `rpd > rpd_limit` → Worker trả ngay `429 Too Many Requests` kèm `Retry-After`.
> - **Quy tắc `tpm_limit` (Proposed Call):** Để bảo toàn trần `100k writes/ngày` của D1 và không phải chạy tokenizer nặng trên Edge, `tpm_limit` được kiểm tra trước bằng ước lượng `est_input_tokens = ceil(char_len / 3.2)` cộng vào số `tpm` hiện tại trong `rate_limit_windows` (đọc sẵn nếu có), và cộng dồn thực tế (`total_tokens`) bất đồng bộ trong `ctx.waitUntil` sau khi response xong (hoặc dùng Upstash `INCRBY` khi Redis được bật).
> - **Quy tắc `tenants.daily_budget_usd` (Proposed Call):** Giá trị `0.0` nghĩa là **không giới hạn (chế độ shadow cost ledger trên free tier)**; khi `> 0.0`, hệ thống tính chi phí shadow từ bảng giá tham chiếu trong config và trả `402 budget_exceeded` nếu tổng `estimated_cost_usd` trong ngày UTC đạt ngưỡng.

---

### 1.2 L1 Exact Cache & Trạng thái Provider (Circuit Breaker)

```sql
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
```

---

### 1.3 Prompt Registry, Experiments (A/B & Canary) & Telemetry Rollups

```sql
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
```

---

### 1.4 Data Flywheel & Model Registry (Distillation / QLoRA / Quantization)

```sql
-- 0004_flywheel_and_model_registry.sql

CREATE TABLE IF NOT EXISTS flywheel_samples (
  id              TEXT PRIMARY KEY,
  request_id      TEXT NOT NULL,
  tenant_id       TEXT NOT NULL,
  task_type       TEXT NOT NULL DEFAULT 'json_extract', -- 'json_extract' | 'tool_call' | 'chat'
  prompt_slug     TEXT,
  teacher_provider TEXT NOT NULL,
  teacher_model   TEXT NOT NULL,
  input_redacted_json TEXT NOT NULL,             -- Messages da an PII
  output_json     TEXT NOT NULL,
  schema_valid    INTEGER,                       -- 1 | 0 | NULL
  judge_score     REAL,                          -- 0.0 .. 1.0 (feedback hoac LLM/rule judge)
  split           TEXT NOT NULL DEFAULT 'unassigned', -- 'unassigned' | 'train' | 'dpo_pref' | 'excluded'
  created_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_flywheel_task_score ON flywheel_samples(task_type, schema_valid, judge_score);

CREATE TABLE IF NOT EXISTS model_versions (
  id              TEXT PRIMARY KEY,              -- e.g. 'mv_qwen35_4b_json_v1'
  base_model      TEXT NOT NULL,                 -- e.g. 'Qwen/Qwen3.5-4B' | 'Qwen/Qwen3.5-9B' | 'mistralai/Mistral-7B-Instruct-v0.2'
  method          TEXT NOT NULL,                 -- 'qlora_sft' | 'bf16_lora_sft' | 'dpo' | 'grpo'
  quantization    TEXT NOT NULL,                 -- 'unquantized_lora' | 'nvfp4' | 'gguf_dynamic_2_0' | 'gguf_q4_k_m' | 'gguf_iq3_s' | 'awq_4bit' | 'fp8' | 'fp16'
  serving_target  TEXT NOT NULL,                 -- 'cf-byo-lora' | 'modal-vllm' | 'local-llama-server'
  artifact_uri    TEXT NOT NULL,                 -- e.g. 'hf://user/repo@rev' or 'cf-finetune://<id>'
  artifact_sha256 TEXT NOT NULL,
  eval_dataset_sha256 TEXT NOT NULL,
  schema_pass_rate REAL NOT NULL,
  field_f1        REAL NOT NULL,
  p95_ttft_ms     INTEGER NOT NULL,
  status          TEXT NOT NULL DEFAULT 'candidate', -- 'candidate' | 'canary' | 'active' | 'archived'
  created_at      INTEGER NOT NULL
);
```

---

## 2. Cloudflare Vectorize Index (L2 Semantic Cache)

- **Index Name:** `gw-semantic-cache`
- **Embedding Model:** `@cf/qwen/qwen3-embedding-0.6b` trên Cloudflare Workers AI (`1024` dimensions, context tới `32k`, chi phí `~1,075 Neurons / 1M tokens` ≈ `9.3M` tokens/ngày free; fallback `@cf/baai/bge-m3`).
- **Metric:** `cosine`.
- **Metadata Indexes (bắt buộc tạo trước khi `upsert`):** `tenant_id` (string), `model_group` (string), `prompt_ref` (string), `schema_hash` (string), `experiment_variant` (string).
- **Vector ID:** `sc_<tenant_id>_<sha256_prefix_24>` (lưu kèm vào `exact_cache.vector_id` để `POST /admin/cache/purge` có thể gọi `VEC.deleteByIds`).
- **Metadata schema** (nằm gọn dưới giới hạn `10 KiB/vector` của Vectorize):
  ```json
  {
    "tenant_id": "ten_default",
    "model_group": "auto:smart",
    "prompt_ref": "json-extract@v2",
    "schema_hash": "a94f...",
    "experiment_variant": "none",
    "exact_cache_key": "8c12...",
    "expires_at": 1796380000
  }
  ```
- **Cách liên kết L2 → D1:** Vectorize chỉ lưu metadata + `exact_cache_key` (không nhồi cả response JSON vào Vectorize để tránh chạm giới hạn metadata `10 KiB`). Khi cosine `>= 0.96`, Worker đọc payload trả lời tương ứng từ bảng `exact_cache` trong D1.
- **Lưu ý vận hành đã kiểm chứng:** Vectorize lập chỉ mục bất đồng bộ (`~1–2 phút` sau khi `upsert`). Trong lúc chưa index xong, query vẫn MISS an toàn và không gây lỗi.

---

## 3. Upstash Redis Free Keyspace (Tùy chọn L1 Accelerator)

Khi biến môi trường `UPSTASH_REDIS_REST_URL` và `UPSTASH_REDIS_REST_TOKEN` được cấu hình:

| Key Pattern | Kiểu dữ liệu | TTL | Mục đích |
|---|---|---|---|
| `gw:l1:<sha256>` | JSON string (<= 32 KB) | `3600s` | L1 Exact Cache đọc/ghi qua Upstash REST pipeline |
| `gw:rl:rpm:<key_id>:<epoch_min>` | Integer (`INCR` + `EXPIRE`) | `90s` | Rate limit RPM không tốn row write của D1 |
| `gw:rl:rpd:<key_id>:<yyyymmdd>` | Integer (`INCR` + `EXPIRE`) | `90000s` | Rate limit RPD theo ngày UTC |

> **Giới hạn an toàn:** Upstash Free giới hạn `500,000` lệnh/tháng (~`16,000` lệnh/ngày). Để không cạn quota sớm, chỉ bật Upstash cho đường L1/Rate-limit khi cần tối ưu tốc độ tối đa, hoặc bật cờ `UPSTASH_CACHE_ONLY=true` (chỉ cache L1, giữ rate limit ở D1 vì D1 cho phép `100,000` writes/ngày).

---

## 4. Chính sách Dọn dẹp & Giữ dung lượng (6-Hour Cron Retention)

Cron trigger `0 */6 * * *` chạy định kỳ 4 lần/ngày trên Worker nhằm giữ D1 luôn dưới trần `500 MB` và `100k writes/ngày`:

1. Xóa `rate_limit_windows` có `expires_at < now`.
2. Xóa `exact_cache` hết hạn (`expires_at < now`); nếu tổng số dòng > `50,000`, xóa bớt theo LRU (`hit_count ASC, created_at ASC`).
3. Tổng hợp `request_logs` cũ hơn `7 ngày` vào `hourly_rollups` rồi xóa chi tiết cũ (giữ dữ liệu dashboard dài hạn mà D1 vẫn siêu nhẹ).
4. Đặt lại `daily_requests = 0, daily_tokens = 0` trong `provider_health` khi sang ngày UTC mới (`quota_day != today`).
5. Giữ `flywheel_samples` tối đa `20,000` bản ghi chưa xuất (`split = 'unassigned'`); ưu tiên xóa các bản ghi lỗi/điểm thấp cũ hơn `14 ngày`.
