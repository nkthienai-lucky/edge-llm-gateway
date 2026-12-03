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
