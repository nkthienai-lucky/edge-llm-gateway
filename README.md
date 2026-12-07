# edge-llm-gateway

> **Self-Improving Multi-LLM AI Gateway, Distillation Flywheel & LLMOps Platform** — tối ưu toàn diện độ trễ, thông lượng, chất lượng và phần cứng theo mặt bằng **cuối 2026 (12/2026)** ở mức chi phí **$0/tháng**.

`edge-llm-gateway` là một cổng điều phối AI đa giao thức chuẩn OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`), Anthropic (`/v1/messages`), Decisions/Live (`/v1/decisions`, `/v1/live/token`) kèm **Stateless MCP** (`/mcp`), **Deep Ops** (`/admin/health/deep`), và vòng lặp **Data Flywheel → QLoRA/BF16-LoRA + DPO → Quantization (`NVFP4`/`GSQ-RCO`/`GGUF`/`AWQ`) → Serving (`BYO-LoRA`/`vLLM+XGrammar`) → LLMOps Gate**:

1. **Tận dụng tối đa nguồn LLM free & proxy khả dụng 12/2026** (`Groq qwen3.8-27b / openai/gpt-oss-20b`, `Google Gemini 3.5 Flash-Lite`, `Mistral AI`, `SambaNova`, `OpenRouter :free`, `Cloudflare Workers AI`, `Custom OpenAI`, `ProxyLLM (claude-sonnet-5-5)`, và tùy chọn `NVIDIA NIM` phi thương mại) qua Smart Router + Circuit Breaker + Failover tự động.
2. **Tối ưu tốc độ & quota bằng Cache 2 tầng + Prompt Prefix Caching**: L1 Exact Cache (D1 / Upstash Redis) + L2 Semantic Cache (Vectorize + `@cf/qwen/qwen3-embedding-0.6b` `1024d`, ~`9.3M` token/ngày free).
3. **Khai thác trọn phần cứng local & GPU Serverless 0đ**:
   - Local `RTX 5060 (8 GB Blackwell)` + `i7-10700`: train QLoRA `Qwen3.5-4B`, benchmark **`Dynamic NVFP4` / `Unsloth Dynamic 2.0 GGUF`**, và chạy Private MoE Teachers (**`Inkling-2-Mini-GSQ-RCO-IQ3_S` + `dspark`**, **`Qwen3.6-35B-A3B`**) qua `llama-server b12611+` (`--n-cpu-moe`).
   - `Modal Starter ($30/tháng free, GPU L4 24 GB)`: train **BF16 LoRA + DPO/GRPO** cho `Qwen3.5-4B/9B` & `Mistral-7B-v0.2`, và serve **`vLLM V1 + --enable-lora + XGrammar`** với **GPU Memory Snapshots** (rút cold start từ `~118s` xuống **`~12s`**).
4. **Edge Canary `0 ms` cold start**: đưa LoRA unquantized `Mistral-7B-v0.2` lên **Cloudflare Workers AI BYO-LoRA**, chạy Shadow/Canary và chỉ promote qua **Rust Eval Regression Gate**.
5. **LLMOps & Monitoring chuẩn production (`0 ms` overhead)** qua `ctx.waitUntil`: đồng bộ về D1 rollups, **Langfuse Cloud Free** và **Grafana Cloud Free (OTLP)**.

---

## Vòng lặp khép kín (Closed-Loop Architecture)

```mermaid
flowchart LR
    Client["Client / IDE / App\n(OpenAI SDK & MCP)"] --> Edge["Cloudflare Worker\nTypeScript Edge (<5 ms CPU)"]
    Edge -->|"L1 Exact & L2 Semantic Hit\n(qwen3-embedding-0.6b)"| FastResp["Trả ngay (<50 ms, 0 token)"]
    Edge -->|"Cache Miss + Smart Router\n(Privacy & Commercial Filters)"| Teachers["Standing Free Teachers (12/2026)\nGroq · Gemini 3.5/3.8 · Mistral\nSambaNova · OpenRouter · Workers AI"]
    Edge -->|"Shadow / Canary Traffic"| Students["Distilled Student SLM\nCF BYO-LoRA (0 ms, Mistral-7B)\nModal vLLM + XGrammar + Snapshots (~12s)"]
    Edge -.->|"ctx.waitUntil (0 ms latency)"| Obs["LLMOps & Telemetry\nD1 Rollups · Langfuse Cloud\nGrafana OTLP (Tempo/Loki/Prom)"]
    Local["Local RTX 5060 + Modal L4\nInkling-2-Mini-GSQ-RCO / Qwen3.6\n(Zero-Quota Private Teachers)"] -->|"Distill + QLoRA/BF16 + DPO\nNVFP4 / Dynamic GGUF / AWQ"| Train["HF Hub + Rust Eval Gate\n(Schema Pass + EM + TTFT)"]
    Obs -->|"Rust CLI Curator\n(Filter + PII Scrub)"| Train
    Train --> Students
```

---

## Nguồn lực Free Tier được kiểm chứng (12/2026 — Tổng chi phí $0/tháng)

| Thành phần | Dịch vụ | Hạn mức Free Tier đã kiểm chứng (12/2026) | Vai trò trong hệ thống |
|---|---|---|---|
| **Edge Compute** | Cloudflare Workers Free | `100,000 req/ngày`, trần `10 ms CPU/req`, `128 MB` RAM, `50` subreq | Hot-path gateway, router, auth, SSE pass-through, MCP |
| **SQL & Atomic State** | Cloudflare D1 Free | `10 DB`, `500 MB/DB`, `5M` rows read/ngày, `100k` rows write/ngày | Virtual keys, atomic rate limit, L1 exact cache, rollups, flywheel |
| **Vector Cache** | Cloudflare Vectorize | `100` index, `5M` stored dims, `30M` queried dims/tháng | L2 Semantic Cache (cosine `>= 0.96`) |
| **Edge AI & BYO-LoRA** | Cloudflare Workers AI | `10,000 Neurons/ngày`, tối đa `100` BYO-LoRA (`r<=32`, `<300 MB`) | `@cf/qwen/qwen3-embedding-0.6b` (`~9.3M` tok/ngày free), Student BYO-LoRA `0 ms` |
| **Teacher LLM Pool** | Groq / Gemini / Mistral / SambaNova / OpenRouter | Groq `30 RPM`/`1k RPD`/`8k TPM` · Gemini `3.5/3.8 Flash` · Mistral `60 RPM` · SambaNova `20 RPD` · OR `50 RPD` | Pool đứng sẵn $0 không cần thẻ tín dụng *(Cerebras chỉ còn trial 30 ngày; GitHub Models đã đóng)* |
| **Cache/Rate Limit (Tuỳ chọn)** | Upstash Redis Free | `500,000` lệnh/tháng, `256 MB` | Tăng tốc L1 cache & sliding-window rate limit |
| **Serverless GPU + Local** | Modal Starter + `RTX 5060` | `$30/tháng` credit (`~37.5h` L4 `24 GB`, GPU Memory Snapshots `~12s`) + `RTX 5060 8 GB Blackwell` | BF16 LoRA/DPO, `NVFP4`/`GSQ-RCO`/`GGUF`/`AWQ`, `vLLM V1 + XGrammar`, `llama-server b12611+` |
| **LLMOps Tracing & Eval** | Langfuse Cloud Hobby | `50,000` units/tháng, lưu `30 ngày`, `1,000` req/phút | Trace, generation usage, prompt registry, feedback score |
| **Metrics/Logs/Traces** | Grafana Cloud Free | `10k` metric series, `50 GB` Loki, `50 GB` Tempo, `500 VUh` k6, `14 ngày` | OTLP observability, dashboard p50/p95 TTFT, alert rules |
| **Registry & CI/CD** | Hugging Face Hub + GitHub Actions | Free repo + runner miễn phí | Lưu LoRA adapter/GGUF + Eval Regression Gate tự động |

---

## Cấu trúc Repository (M1–M11 Implemented & Live)

> **Trạng thái hiện tại:** Toàn bộ **M1–M11** đã hoàn thành và kiểm chứng live trên cả Cloudflare Staging (`2184c8fc`) & Production (`3e86ca9d`)! Cụ thể: **M1–M5** CI/CD GitHub Actions push gate (`47669242616` PASS), `0` `exceededCpu`; **M6** chưng cất `372` SFT / `372` DPO `0` leak, Modal `L4` `Qwen/Qwen3.5-4B` BF16 LoRA SFT + DPO (`dpo_lr=2e-6`, `delta_F1=0.0114`), CF BYO-LoRA `6dbbf441-c2ac-476d-99e7-7ba0309bfaf7`, promote `mv-qwen35-4b-bf16-dpo-fp8-v1` lên **`active`**; **M7** Langfuse v4 + Grafana Cloud; **M8–M9** tối ưu zero-copy, `86.1k RPS` Rust `gw-local`, `792.1 ms` Modal protected-GDN FP8; **M10** `gemini-decision-1` + `auto:decision` + `/v1/live/token` + `auto-judge` + `paid-overflow`; và **M11** 1-RTT D1 Auth/RL batch (`269.39 RPS @ 200 VUs`), Hedged primary-pair racing (`HEDGE_DELAY_MS=2000`, loại trừ `modal-vllm`/`paid-overflow`), Adaptive Multi-Signal Router, Anthropic `/v1/messages` + OpenAI `/v1/responses`, `/admin/health/deep` + webhook cảnh báo, cùng **Grafana Cloud Mimir cumulative OTLP counters** ingest trực tiếp không cần Alloy (`gw_requests_total`, `gw_cache_hits_total`, `gw_hedged_wins_total`).

```text
edge-llm-gateway/
├── README.md
├── STATUS.md
├── LESSONS.md
├── .env.example
├── .gitignore
├── Cargo.toml                           # [M1-M10] Rust workspace (gw-core, gw-cli, gw-local)
├── docs/                                # Tài liệu chuẩn production & M5-M7 completion spec
│   ├── 01-PRD-AND-SCOPE.md
│   ├── 02-ARCHITECTURE.md
│   ├── 03-DATA-MODEL.md
│   ├── 04-API-AND-MCP-SPEC.md
│   ├── 05-ROUTING-CACHE-AND-FAILOVER.md
│   ├── 06-DISTILLATION-LORA-QUANTIZATION.md
│   ├── 07-LLMOPS-MONITORING-AND-CICD.md
│   ├── 08-RUNBOOKS-AND-INCIDENTS.md
│   ├── 09-MODEL-AND-HARDWARE-RESEARCH.md
│   ├── 10-PRODUCTION-COMPLETION-SPEC.md # [M5-M7] Live CI/CD, Kaggle+Modal L4 Distillation, Langfuse/Grafana Spec
│   └── adr/                             # Architecture Decision Records (ADR-001..006)
├── test-vectors/                        # [M1] Shared cross-language canonical SHA-256 vectors
├── worker/                              # [M1-M10] Edge Hot Path (TypeScript / Cloudflare Workers + [assets])
│   ├── migrations/                      #   D1 SQLite migrations (0001..0006)
│   └── src/
│       ├── index.ts                     #   Entrypoint, fail-closed auth gates, scheduled() cron, SPA asset routing
│       ├── auth.ts / admin-keys.ts      #   HMAC-SHA256 Virtual Keys & /admin/keys CRUD
│       ├── ratelimit.ts                 #   Atomic D1 RPM/RPD/TPM/shadow rate limiting
│       ├── router.ts / providers.ts     #   Smart Router (`auto:decision`, `paid-overflow` Pro/Internal isolation), Modal prewarm & adapters
│       ├── decisions.ts / live.ts       #   [M10] Gemini Decision 1 proxy/classifier/auto-judge & Gemini Live ephemeral token broker
│       ├── circuit-breaker.ts           #   Atomic D1 provider_health & monotonic OPEN cooldowns
│       ├── chat.ts / stream.ts          #   /v1/chat/completions, X-GW-Session, SSE + 401/402/403/408/429/5xx failover
│       ├── canonical.ts / redact.ts     #   NFC/JSON canonical SHA-256 & unified PII/secret redaction
│       ├── telemetry.ts / llmops.ts     #   ctx.waitUntil D1 rollups, Langfuse v4 OTLP & Scores API, and Grafana OTLP HTTP/JSON
│       ├── schema-check.ts              #   [M2] JSON Schema draft validator for structured outputs
│       ├── embeddings.ts                #   [M2] POST /v1/embeddings (@cf/qwen/qwen3-embedding-0.6b 1024d)
│       ├── cache.ts / semantic-cache.ts #   [M2] L1 Exact Cache (D1/Upstash) + L2 Vectorize Semantic Cache
│       ├── prompts.ts / experiments.ts  #   [M2] Prompt Registry lookup, X-GW-Prompt & deterministic A/B/Canary
│       ├── admin-prompts.ts             #   [M2-M3] /admin/prompts, PATCH /admin/prompts/:id & /admin/experiments*
│       ├── admin-cache.ts               #   [M2] POST /admin/cache/purge & chunked Vectorize purge
│       ├── admin-flywheel.ts            #   [M3] /admin/flywheel/*, /admin/feedback & /admin/models* promotion gate
│       └── mcp.ts                       #   [M2] Stateless Streamable HTTP JSON-RPC 2.0 POST /mcp
├── crates/                              # [M1-M10] Rust Workspace (pure rustls, zero openssl-sys)
│   ├── gw-core/                         #   [M1] Canonical NFC/JSON hash, VN-safe PII scrub
│   ├── gw-cli/                          #   [M1-M10] health, key, prompt, experiment, cache, mcp-smoke, burst-test, eval, flywheel (export/score/auto-judge), model, decide, live-token, load-test
│   └── gw-local/                        #   [M2] Local native Axum server (SQLite + Ollama/llama-server/mock)
├── eval/                                # [M3, M6] Frozen bilingual VN/EN datasets (`dev.jsonl`, `held_out.jsonl`, `baseline.json`, `SHA256SUMS`)
├── training/                            # [M3, M6] Python `gw_train` under `training/src/gw_train/` (`common.py`, `_seed_bank.py`, `synth_teacher.py`, `train_qlora_local.py`, `train_modal_bf16_dpo.py`, `quant_benchmark.py`) & `training/kaggle/` (`train_mistral_byo_lora.py`)
├── serving/                             # [M3, M6] Python `gw-serving` (`modal_vllm.py` for vLLM V1+XGrammar+Snapshots+pooled HTTP, `cf_byo_lora_upload.py`)
├── ui/                                  # [M3] Admin Console (React 19 + Vite + TypeScript, served via Wrangler `[assets]` -> `ui/dist`)
├── ops/                                 # [M3-M4] `grafana-dashboard.json`, `grafana-alerts.yaml`, `k6-load.js`, `runbook-drills.sh`, `provision-prod.sh`, `test_ops_artifacts.py`
└── .github/workflows/                   # [M4-M5] CI/CD (`ci.yml`, `deploy.yml` with auto:fastest Streaming Eval & Burst Gate)
```

### API Endpoints & `gw-cli` Commands (M1–M10)

- **Admin Console SPA (`/` & client routes):** Served từ `ui/dist` qua Cloudflare Wrangler `[assets]` (`not_found_handling: "single-page-application"`, `run_worker_first` cho `/v1`, `/v1/*`, `/mcp`, `/mcp/`, `/sse`, `/sse/`, `/admin`, `/admin/*`, `/health`, `/health/`).
- **Data Plane (`/v1/*` & `/mcp`, yêu cầu Virtual Key + atomic rate limit):**
  - `GET /health` — Kiểm tra trạng thái gateway (`200 { status: "ok", region: "asia-southeast1" }`, không cần key).
  - `GET /v1/models` — Danh sách model khả dụng và trạng thái health.
  - `POST /v1/chat/completions` — OpenAI-compatible chat/SSE streaming, 2-tier L1/L2 cache, request headers `X-GW-Route` (gồm `auto:decision` chạy `gemini-decision-1` phân luồng độ phức tạp + phát hiện prompt injection/freshness/escalation), `X-GW-Guardrail` (`flag`|`block`), `X-GW-Cache`, `Cache-Control: no-store` (bypass both L1/L2 cache read & write), `X-GW-No-Fallback`, `X-GW-Prompt`, `X-GW-Session` (1–128 printable ASCII chars không whitespace cho Langfuse session correlation), `X-Data-Privacy`, `X-Commercial-Safe` (response headers `X-GW-Request-Id`, `X-GW-Provider`, `X-GW-Model-Used`, `X-GW-TTFT-Ms`, `X-GW-Prompt-Version`, `X-GW-Experiment`, `X-GW-Cache-Status`, `X-GW-Decision-*`), `json_schema` validation.
  - `POST /v1/decisions` — Calibrated 0-output-token Decisions API proxy (`noul`, `choice`, `score` qua `gemini-decision-1`, tích hợp L0/L1 cache).
  - `POST /v1/live/token` — Ephemeral Auth Token broker qua Gemini `v1beta/auth_tokens` (`bidiGenerateContentSetup`) cho **Gemini Live / Live Thinking / Live Translate / Live Transcribe** (chốt TTL theo `free` `300s` vs `pro`/`internal` `1800s`, khóa `X-GW-Prompt` phía server, 0 CPU WebSocket trên Worker).
  - `POST /v1/embeddings` — OpenAI-compatible embeddings qua Workers AI `@cf/qwen/qwen3-embedding-0.6b` (`1024d`, fallback `@cf/baai/bge-m3`).
  - `POST /mcp` — Stateless Streamable HTTP MCP (JSON-RPC 2.0: `initialize`, `tools/list`, `tools/call` với `gateway_complete`, `gateway_extract_json`, `gateway_provider_status`, `gateway_eval_prompt`, `gateway_decide`; `GET /sse` trả `410 Gone`).
- **Control Plane (`/admin/*`, yêu cầu `ADMIN_TOKEN`):**
  - `GET / POST /admin/keys`, `DELETE /admin/keys/:id` — Quản lý Virtual Keys.
  - `GET /admin/overview`, `GET /admin/logs` — Thống kê tổng quan & log gần nhất.
  - `GET / POST /admin/prompts`, `PATCH /admin/prompts/:id` — Đăng ký, liệt kê và bật/tắt `is_active` cho Prompt Registry có version (`slug@vN`, template giữ immutable).
  - `GET / POST /admin/experiments`, `PATCH /admin/experiments/:id` — Quản lý experiment `prompt_ab`, `model_canary`, `model_shadow`.
  - `POST /admin/cache/purge` — Xóa L1 `exact_cache` (D1/Upstash), tùy chọn `purge_vectorize` & `reset_circuit_breakers`.
  - `GET /admin/flywheel/samples`, `PATCH /admin/flywheel/samples/:id`, `POST /admin/flywheel/auto-judge` (tự động chấm rubric bằng `gemini-decision-1` & phân split `train`/`dpo_pref`/`excluded`), `GET /admin/flywheel/export` — Lọc, chấm điểm/phân split (`train`, `dpo_pref`, `excluded`) và xuất NDJSON flywheel samples đã lọc PII.
  - `POST /admin/feedback` — Ghi feedback (`request_id`, `score` 0..1, optional `expected_json`, optional `comment`); cập nhật `flywheel_samples` nếu đã có shadow sample hoặc có `expected_json` (bỏ qua insert rỗng và trả `flywheel_sample_id: null` khi không có cả hai), đồng thời đẩy score bất đồng bộ sang Langfuse (`ctx.waitUntil`).
  - `GET / POST /admin/models`, `PATCH /admin/models/:id` — `GET` liệt kê các phiên bản kèm `promotion_max_p95_ttft_ms` đang cấu hình; `POST`/`PATCH` đăng ký Student model (`candidate`) và chuyển trạng thái (`canary`, `active`, `archived`) kèm Promotion Gate kiểm tra `schema_pass_rate >= 0.95`, `field_f1 >= 0.90 * teacher_field_f1`, `abstention_accuracy >= 0.90`, `p95_ttft_ms <= PROMOTION_MAX_P95_TTFT_MS` (mặc định `1200`, `2500` trên Staging/Production).
- **Rust CLI (`gw-cli`) & Local Server (`gw-local`):**
  - Biến môi trường `gw-cli`: `GATEWAY_URL`, `GATEWAY_ADMIN_TOKEN`, `GATEWAY_API_KEY`.
  - Lệnh M1–M2: `health`, `key create`, `key revoke <ID>`, `prompt push`, `prompt list`, `cache purge`, `mcp-smoke`, `burst-test`.
  - Lệnh M10: `decide --input <TEXT> --questions-json <JSON>`, `live-token [--mode live|live_thinking|live_translate|live_transcribe] [--target-lang vi] [--show-token]`, `flywheel auto-judge [--limit 20] [--dry-run]`.
  - Lệnh M3–M5 (`gw-cli`):
    - `eval --dataset <PATH> [--limit N] [--route auto:quota] [--baseline eval/baseline.json] [--min-schema-pass 0.95] [--max-p95-multiplier 1.0] [--max-p95-ms MS] [--min-f1-ratio 0.90] [--stream] [--require-provider PROVIDER] [--out-metrics PATH] [--delay-ms MS] [--max-retries N]` — Dùng `--max-p95-ms 2500` khi eval cross-region Modal `L4` khớp `PROMOTION_MAX_P95_TTFT_MS=2500`, `--max-p95-multiplier 5.0` cho reasoning models, và `--delay-ms 2500 --max-retries 2` cho `full_eval` `64` mẫu trên free-tier teachers (`--max-retries` chỉ retry lỗi transport hoặc `429/502/503/504`, không bao giờ retry `400`).
    - `flywheel export --out <PATH> [--min-score 0.85] [--allow-unscored] [--task-type TYPE] [--split SPLIT] [--limit 500]`
    - `flywheel score --input <PATH> --out <PATH> [--teacher-url URL] [--teacher-api-key KEY] [--teacher-model MODEL] [--push-to-gateway]`
    - `model register --id ID --base-model MODEL --method METHOD --quantization QUANT --serving-target TARGET --artifact-uri URI --artifact-sha256 HEX --eval-dataset-sha256 HEX --schema-pass-rate F --field-f1 F --abstention-accuracy F --p95-ttft-ms MS [--teacher-field-f1 F]`
    - `model promote --id ID --target <candidate|canary|active|archived> [--baseline eval/baseline.json] [--teacher-field-f1 F]`
    - `prompt rollback <SLUG> --to <vN|N>` — Kích hoạt lại phiên bản ổn định trước rồi tắt các phiên bản active khác cùng slug.
    - `experiment rollback <ID>` — Chuyển experiment sang `rolled_back` (`traffic_pct = 0`).
    - `load-test [--mode mixed|cache-only|health-models] [--vus 10] [--requests 40] [--route auto:fastest] [--timeout-secs 30.0] [--max-error-rate 0.02] [--max-429-rate 0.0] [--max-p95-ms MS] [--fail-on-1102 true]` — Load test Rust thuần `rustls` kiểm tra `0` lỗi CPU `1102`, gate `3xx`/`4xx`/`429`, và phân bổ L1/L2 cache.
  - Server offline `gw-local`: chạy trên SQLite cục bộ + `llama-server` / Ollama hoặc `LOCAL_MOCK_UPSTREAM=true` (`LISTEN_ADDR`, `LOCAL_SQLITE_PATH`, `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `ADMIN_TOKEN`/`GATEWAY_ADMIN_TOKEN`, `KEY_PEPPER`, `INTERNAL_TOKEN`, `MAX_REQUEST_BYTES`).

---

## Danh mục tài liệu (Documentation Index)

| Tài liệu | Nội dung chính |
|---|---|
| [01 — PRD & Scope](docs/01-PRD-AND-SCOPE.md) | Tầm nhìn, bài toán benchmark JSON Extraction/Tool-Calling, non-goals, anti-goals, 4 milestones M1–M4 |
| [02 — Architecture](docs/02-ARCHITECTURE.md) | Kiến trúc tổng thể, ranh giới TS/Rust/Python, ngân sách `10 ms` CPU, bảo mật, privacy & commercial-safe |
| [03 — Data Model](docs/03-DATA-MODEL.md) | DDL D1 SQLite đầy đủ, index Vectorize, keyspace Upstash Redis, Cron retention `6h` |
| [04 — API & MCP Spec](docs/04-API-AND-MCP-SPEC.md) | Hợp đồng `/v1/*`, header `X-GW-*`, Stateless MCP `POST /mcp`, `/admin/*`, mã lỗi chuẩn |
| [05 — Routing, Cache & Failover](docs/05-ROUTING-CACHE-AND-FAILOVER.md) | Chiến lược định tuyến, EWMA scoring, Circuit Breaker, Timeout, L1/L2 Cache, Groq Prefix Caching |
| [06 — Distillation, LoRA & Quantization](docs/06-DISTILLATION-LORA-QUANTIZATION.md) | Data Flywheel, 3 Track (`Qwen3.5-4B/9B`, `Mistral-7B`, `Inkling-2-Mini-GSQ-RCO`), `NVFP4`/`GGUF`/`AWQ`, `vLLM+XGrammar` |
| [07 — LLMOps, Monitoring & CI/CD](docs/07-LLMOPS-MONITORING-AND-CICD.md) | SLIs/SLOs, `ctx.waitUntil` 0 ms, Langfuse Ingestion, Grafana OTLP, k6/Rust burst test, GitHub Actions |
| [08 — Runbooks & Incidents](docs/08-RUNBOOKS-AND-INCIDENTS.md) | Quy trình ứng cứu sự cố RB-01..RB-06 (bão 429, CPU 1102, cache poisoning, regression rollback) |
| [09 — Model & Hardware Research (12/2026)](docs/09-MODEL-AND-HARDWARE-RESEARCH.md) | Khảo sát chuyên sâu phần cứng local/cloud, catalog model 12/2026, VRAM train, `llama-server b12611+`, Modal GPU Snapshots |
| [10 — Production Completion Spec (M5–M7)](docs/10-PRODUCTION-COMPLETION-SPEC.md) | Kế hoạch hoàn thiện Production M5–M7: ProxyLLM failover, `gw-cli eval --stream --require-provider`, CI/CD live, Kaggle/Modal distillation, quant benchmark & OTLP/Langfuse |
| [ADR-001: Dual-Language Edge TS + Rust](docs/adr/ADR-001-dual-language-edge-ts-rust-control-plane.md) | Vì sao hot path dùng TypeScript (`<5 ms`) còn Control Plane/CLI dùng Rust |
| [ADR-002: D1 Exact Cache + Optional Upstash](docs/adr/ADR-002-d1-exact-cache-and-optional-upstash.md) | Vì sao không dùng `caches.default` trên `workers.dev` hay KV cho L1 Cache |
| [ADR-003: Atomic D1 Rate Limiting](docs/adr/ADR-003-atomic-d1-rate-limiting.md) | Vì sao dùng bộ đếm SQLite/Redis nguyên tử thay cho Cloudflare Rate Limiting binding |
| [ADR-004: Dual Student Serving (BYO-LoRA + Modal vLLM)](docs/adr/ADR-004-dual-student-serving-byo-lora-and-modal-vllm.md) | Kết hợp CF BYO-LoRA (`0 ms`) và Modal `vLLM V1 + XGrammar + GPU Snapshots` (`~12s`) |
| [ADR-005: Zero-Overhead Telemetry](docs/adr/ADR-005-zero-overhead-waituntil-langfuse-grafana-otlp.md) | Gửi telemetry bất đồng bộ `ctx.waitUntil` tới D1 + Langfuse + Grafana OTLP |
| [ADR-006: Late-2026 Free Pool & Model Selection](docs/adr/ADR-006-late-2026-standing-free-provider-pool-and-model-selection.md) | Cập nhật pool free thực tế 12/2026, loại bỏ provider/model đã ngừng hoặc hết free |
| [STATUS.md](STATUS.md) & [LESSONS.md](LESSONS.md) | Trạng thái dự án theo mốc thời gian và nhật ký bài học kỹ thuật |

---

## Lộ trình triển khai (Milestones M1–M10)

| Milestone | Trọng tâm | Tiêu chí nghiệm thu chính |
|---|---|---|
| **M1 — Core Edge Gateway** | Worker TS (`asia-southeast1`), Virtual Key Auth, D1 Atomic Rate Limit, Router (`auto:fastest`/`smart`/`quota`), Circuit Breaker, SSE pass-through | `POST /v1/chat/completions` stream mượt; Rust burst test chứng minh rate limit `429` & failover tự động; CPU median `<5 ms` |
| **M2 — 2-Tier Cache, Prompts, MCP & Rust Local** | L1 D1/Upstash Exact Cache, L2 Vectorize (`@cf/qwen/qwen3-embedding-0.6b`, cosine `>= 0.96`), Prompt Registry + A/B, Stateless `POST /mcp`, Rust `gw-local` | Cache hit `<50 ms`; JSON-RPC `/mcp` pass MCP inspector; `gw-local` chạy qua `llama-server`/mock offline; offline `vitest` & `cargo test` xanh 100% |
| **M3 — Flywheel, QLoRA/DPO, Quantize & LLMOps** | Data Flywheel + Private MoE Teachers (`Inkling-2-Mini-GSQ-RCO`/`Qwen3.6`), QLoRA/BF16-LoRA/DPO (`Qwen3.5-4B/9B` & `Mistral-7B`), `NVFP4`/`GGUF`/`AWQ`, BYO-LoRA & Modal `vLLM + XGrammar + Snapshots`, Langfuse/Grafana/UI | Tập eval đóng băng; bảng benchmark quant có số liệu thật; Student BYO-LoRA đạt Schema Pass `>= 95%` & `>= 90%` Teacher F1; Langfuse + OTLP `0 ms` overhead |
| **M4 — Production Hardening & CI/CD** | GitHub Actions Eval Regression Gate, k6 + Rust load test, Runbook drills, live verification trên Cloudflare | CI chặn tự động bản suy giảm chất lượng; `0` lỗi `Error 1102` dưới tải thử nghiệm; tài liệu & `STATUS.md` khớp thực tế |
| **M5 — Live CI/CD, `ProxyLLM` & Production Telemetry** | `ProxyLLM` (`claude-sonnet-5-5` pinned), upstream `401/402/403/408` failover, `gw-cli eval --stream --require-provider`, GitHub Environments CI/CD, `wrangler tail` CPU & L2 probe | Live GitHub Actions `ci.yml` + `deploy.yml` xanh; `0` `exceededCpu`; `auto:fastest` `eval --stream` pass Gate 2 |
| **M6 — Live Distillation, Quant Benchmark & Student Serving** *(Done 2026-12-06)* | Synth `372` SFT / `372` DPO (0 leak `held_out.jsonl`), Modal L4 (`Qwen/Qwen3.5-4B` BF16+DPO & `Mistral-7B-v0.2` BYO-LoRA + BF16 vs FP8 quant benchmark), `model promote` | Đạt chuẩn: BF16->FP8 `delta_F1=0.0114`, CF BYO-LoRA `6dbbf441...` live, `mv-qwen35-4b-bf16-dpo-fp8-v1` `active` (`schema=95.5%`, `F1=0.863`, `abstain=95.5%`, `P95 TTFT=2338.8 ms`) |
| **M7 — Live Langfuse/Grafana Cloud & Sign-Off** *(Done 2026-12-06)* | Nạp `LANGFUSE_*` / `GRAFANA_*` secrets, migrate Langfuse v4 OTLP + Scores API, import dashboard (`edge-llm-gateway-llmops`) & 6 alert rules, pass `64/64` eval, sync `AI-Engineer-Roadmap` | Langfuse v4 (`f18ccda3a1f04a58`, `c113a190c7cf41cc`, scores `0.95`/`0.98`) + Tempo/Loki/Mimir sạch PII; `64/64` Staging `schema=1.0`, `F1=0.9419`, `errors=0`; Grafana `15` panels & `GW-01..06` live |
| **M8–M9 — Deep Zero-Copy, SIMD & Protected-GDN FP8** *(Done 2026-12-07)* | Edge Worker L0 RAM + `stream.ts` zero-copy + minification (`6.0 ms` CPU); Rust async micro-batched SQLite + 64-shard caches (`86.1k RPS`); Modal offline LoRA merge + protected-GDN FP8 (`792.1 ms` TTFT) | Worker `-57.1%` median CPU; Rust `11.6x–13.4x` RPS; Modal `-58.2%` TTFT tại `schema=0.9545` / `F1=0.8657` |
| **M10 — Gemini Decision 1, Live Ephemeral Broker & Quota Resilience** *(Done 2026-12-07)* | `POST /v1/decisions` + L0/L1 cache, `auto:decision` router/guardrail/freshness, `POST /admin/flywheel/auto-judge`, `gateway_decide` MCP, `POST /v1/live/token` (`bidiGenerateContentSetup`), `GEMINI_SMART_MODEL=gemini-4-hydrogen`, Tier-2 `paid-overflow` (cô lập `pro`/`internal`), error-preserving telemetry, `gw-cli` + Admin UI Auto-Judge | Staging (`46af1417`) & Production (`053a2b0a`) live verified: `/v1/decisions` (`347 ms` MISS -> `HIT-L1`), `auto:decision` + `guardrail_blocked`, `/v1/live/token` (`live` + `live_translate` + Gemini 4 Live overrides `200`, `token_len=76`), `167/167` Worker / `102/102` Rust / `7/7` UI / `79/79` Python |

---

## Quick Start 5 Phút (Cho Ứng Dụng Ngoài & Dev Local)

### 1. Gọi Gateway Live bằng OpenAI SDK hoặc `curl` (chỉ cần 1 Virtual Key)

```bash
export GATEWAY_URL="https://edge-llm-gateway.khackho01125.workers.dev"
export GATEWAY_API_KEY="gw_live_..."   # Tạo bằng gw-cli key create hoặc Admin Console (/)

# Chat / JSON Extraction / Failover tự động qua Smart Router
curl -sS "$GATEWAY_URL/v1/chat/completions" \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -H "X-GW-Session: my-app-session-01" \
  -d '{
    "model": "auto:fastest",
    "messages": [{"role": "user", "content": "Tóm tắt lợi ích edge AI gateway trong 1 câu."}],
    "temperature": 0.2
  }'
```

- Tương thích drop-in với **OpenAI Python/TS SDK**: chỉ cần đổi `base_url="$GATEWAY_URL/v1"` (`OPENAI_BASE_URL`) và `api_key="$GATEWAY_API_KEY"` (`OPENAI_API_KEY`), dùng `model="auto:fastest"` (ưu tiên tốc độ), `"auto:smart"` (reasoning/context dài), `"auto:quota"` (chia tải quota), `"auto:distilled"` (Student SLM đã promote), hoặc chỉ định thẳng `"groq:openai/gpt-oss-20b"` / `"modal-vllm:qwen35-4b-bf16-dpo"`.
- Kết nối **MCP Clients** (Claude Code / Cursor / Antigravity): trỏ Streamable HTTP endpoint tới `POST $GATEWAY_URL/mcp` kèm `Authorization: Bearer $GATEWAY_API_KEY`.

### 2. Chạy Kiểm Chứng Offline 100% Trên Máy Local (Không Cần Cloud)

```bash
git clone https://github.com/nkthienai-lucky/edge-llm-gateway.git && cd edge-llm-gateway
(cd ui && npm ci && npm test && npm run build)
(cd worker && npm ci && npm test && npm run typecheck)
cargo test --workspace && cargo build --release -p gw-cli
PYTHONPATH=training/src python3 -B -m unittest discover -s training/tests -v
PYTHONPATH=serving python3 -B -m unittest discover -s serving/tests -v
REQUIRE_PYYAML=1 python3 -B -m unittest discover -s ops -v
(cd eval && sha256sum -c SHA256SUMS)
```

### 3. Deploy Lên Cloudflare Free + Kết Nối Langfuse Cloud v4 & Grafana Cloud

1. **Build Admin UI, cài dependency cho Worker và biên dịch `gw-cli`** (bắt buộc trước khi `wrangler deploy` vì `[assets]` đọc từ `ui/dist`):

```bash
(cd ui && npm ci && npm run build)
(cd worker && npm ci)
cargo build --release -p gw-cli
```

2. **Cấp phát D1 + Vectorize + Apply Migrations:**
   - **Staging (tạo tài nguyên Staging thủ công):** Tạo D1 `gw-staging-db`, Vectorize `gw-semantic-cache-staging` (`1024` dims, `cosine`) + đủ 5 string metadata index; nếu deploy trên Cloudflare account riêng của bạn, nhớ cập nhật `env.staging.d1_databases[0].database_id` trong `worker/wrangler.jsonc` rồi chạy migration:

```bash
cd worker
npx --no-install wrangler d1 create gw-staging-db --location=apac --update-config=false
npx --no-install wrangler vectorize create gw-semantic-cache-staging --dimensions=1024 --metric=cosine --update-config=false
for field in tenant_id model_group prompt_ref schema_hash experiment_variant; do
  npx --no-install wrangler vectorize create-metadata-index gw-semantic-cache-staging --propertyName="$field" --type=string
done
# Nếu dùng Cloudflare account riêng: cập nhật env.staging.d1_databases[0].database_id trong worker/wrangler.jsonc
npx --no-install wrangler d1 migrations apply DB --remote --env staging --force
```

   - **Production (dùng script tự động):** `ops/provision-prod.sh` **chỉ phục vụ Production** và **không có cờ `--env`** — xem trước bằng `./ops/provision-prod.sh --dry-run` rồi chạy `./ops/provision-prod.sh --apply` (sau khi cập nhật `env.production.d1_databases[0].database_id` nếu dùng account mới), rồi deploy bằng `--env production`.

3. **Nạp secrets, deploy Staging, tạo Virtual Key & chạy Eval Regression Gate:**

```bash
# Trong thư mục worker/ — secrets tối thiểu + LLM free providers:
npx --no-install wrangler secret put ADMIN_TOKEN --env staging
npx --no-install wrangler secret put KEY_PEPPER --env staging
npx --no-install wrangler secret put GROQ_API_KEY --env staging
npx --no-install wrangler secret put GEMINI_API_KEY --env staging
# Optional LLMOps (0 ms overhead qua ctx.waitUntil):
npx --no-install wrangler secret put LANGFUSE_PUBLIC_KEY --env staging
npx --no-install wrangler secret put LANGFUSE_SECRET_KEY --env staging
npx --no-install wrangler secret put GRAFANA_OTLP_ENDPOINT --env staging
npx --no-install wrangler secret put GRAFANA_INSTANCE_ID --env staging
npx --no-install wrangler secret put GRAFANA_API_TOKEN --env staging

# Deploy Worker + Admin Console SPA và quay về repo root
npx --no-install wrangler deploy --env staging && cd ..

# Khai báo env vars chuẩn cho gw-cli (GATEWAY_URL / GATEWAY_ADMIN_TOKEN / GATEWAY_API_KEY)
export GATEWAY_URL="https://<your-staging-worker>.workers.dev"
export GATEWAY_ADMIN_TOKEN="<ADMIN_TOKEN bạn vừa nạp>"

# Tạo Virtual Key & nạp GATEWAY_API_KEY từ JSON trả về
export GATEWAY_API_KEY="$(
  ./target/release/gw-cli key create --name quickstart \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["raw_key"])'
)"

# Kiểm tra health & chạy Eval Regression Gate
./target/release/gw-cli health
./target/release/gw-cli eval --dataset eval/dev.jsonl --limit 20 --route auto:fastest --stream --baseline eval/baseline.json --max-p95-multiplier 5.0
```
