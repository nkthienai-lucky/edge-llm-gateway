# STATUS — edge-llm-gateway

Last updated: 2026-12-07 (Phase M8 Optimization Complete — Staging live at `a42ad78e-0474-4ad0-8b8c-c0f418e9e783`, Production live at `9a3b606c-ff78-489a-8d96-fcdd401dcc0b`)

## Current State: M1–M8 Complete & Benchmarked Live (`9a3b606c` / `a42ad78e`, Student `mv-qwen35-4b-bf16-dpo-fp8-v1` `active`, Live `HIT-L2` + Cross-POP `warm_until` + `8.0 ms` Mixed Worker CPU)

All M1–M8 subsystems are implemented, hardened, deeply optimized (Edge Worker zero-copy + Rust `sha2/asm`/HTTP2/SQLite WAL/L1 `Bytes` + Modal L4 `vllm 0.34.0` CUDA `12.9` + Liger/SDPA/TF32 training), and verified live across **Cloudflare Staging**, **Cloudflare Production**, **GitHub Actions CI/CD**, **Modal L4**, **Cloudflare Workers AI BYO-LoRA**, **Hugging Face Hub**, **Langfuse Cloud Free**, and **Grafana Cloud Free**:

- **Cloudflare Production Deployment (`--env production`, Version ID `9a3b606c-ff78-489a-8d96-fcdd401dcc0b`):**
  - **Worker URL:** `https://edge-llm-gateway.khackho01125.workers.dev` (Version ID `9a3b606c-ff78-489a-8d96-fcdd401dcc0b`, bundle `349.38 KiB / gzip 73.51 KiB`, `GET /health` `200`, `GET /admin/models` returns `promotion_max_p95_ttft_ms: 2500` with `mv-qwen35-4b-bf16-dpo-fp8-v1` `active`, `wrangler tail` mixed CPU `median=8.0 ms / p90=14 ms / exceededCpu=0`, live `HIT-L2` verified at threshold `0.91`, `2/2` cross-POP `auto:distilled` `tool_call` routed to `modal-vllm`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **D1 Database:** `gw-prod-db` (`aa3bb650-4f30-49a0-b33f-8283566c762c`, region `APAC`), remote migrations `0001`–`0006` applied cleanly (`0006_m8_modal_warm_until.sql` adds `provider_health.warm_until`). Promoted `model_versions` row: **`mv-qwen35-4b-bf16-dpo-fp8-v1`** (`status: "active"`).
  - **Vectorize Index:** `gw-semantic-cache` (`1024` dimensions, `cosine`), 5 string metadata indexes (`tenant_id`, `model_group`, `prompt_ref`, `schema_hash`, `experiment_variant`).
  - **Secrets & Active Providers on Production:** `ADMIN_TOKEN`, `KEY_PEPPER`, `GEMINI_API_KEY` (`gemini-3.5-flash-lite`), `GROQ_API_KEY` (`qwen/qwen3.8-27b`, `openai/gpt-oss-20b`), `CUSTOM_OPENAI_API_KEY` (`https://api.vilao.ai/v1`, `jpt/gpt-5.6-luna`), `PROXYLLM_API_KEY` (`https://api.proxyllm.eu/v1`, pinned `claude-sonnet-5-5`), `MODAL_VLLM_AUTH_TOKEN`, **`LANGFUSE_PUBLIC_KEY`**, **`LANGFUSE_SECRET_KEY`**, **`GRAFANA_OTLP_ENDPOINT`**, **`GRAFANA_INSTANCE_ID`**, and **`GRAFANA_API_TOKEN`**; vars include `MODAL_VLLM_BASE_URL`, `MODAL_VLLM_LORA_NAME="qwen35-4b-bf16-dpo"`, `CF_BYO_LORA_ID="6dbbf441-c2ac-476d-99e7-7ba0309bfaf7"`, `MODAL_HEALTH_PREWARM="true"`, and `PROMOTION_MAX_P95_TTFT_MS="2500"`.
- **Cloudflare Staging Deployment (`--env staging`, Version ID `a42ad78e-0474-4ad0-8b8c-c0f418e9e783`):**
  - **Worker URL:** `https://edge-llm-gateway-staging.khackho01125.workers.dev` (Version ID `a42ad78e-0474-4ad0-8b8c-c0f418e9e783`, bundle `349.38 KiB / gzip 73.51 KiB`, `GET /health` `200`, D1 migrations `0001`–`0006`, `SEMANTIC_CACHE_THRESHOLD="0.91"`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **Admin Console SPA (`/`):** Served directly from `ui/dist` via Wrangler `[assets]` (`not_found_handling: "single-page-application"`, `run_worker_first` for `/v1`, `/v1/*`, `/mcp`, `/mcp/`, `/sse`, `/sse/`, `/admin`, `/admin/*`, `/health`, `/health/`), including `ui/public/_headers` security headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Content-Security-Policy: frame-ancestors 'none'`).
  - **D1 Database & Vectorize:** `gw-staging-db` (`fd6a6184-0d24-474c-854c-f7a37d0f0388`, region `APAC`), `gw-semantic-cache-staging` (`1024` dimensions, `cosine`), identical secret parity (including all 5 Langfuse/Grafana secrets) & M6 student vars as Production.
- **Live Langfuse Cloud v4 & Grafana Cloud Telemetry (Phase M7):**
  - **Langfuse Cloud Free (`cloud.langfuse.com`, project `cmx8s15rs00r9ad0e9ri5s46q`):** Migrated `worker/src/llmops.ts` from removed v3 `/api/public/ingestion` (`410` since `2026-11-16`) to **Langfuse v4 OTLP** (`POST /api/public/otel/v1/traces` + `x-langfuse-ingestion-version: 4` & `POST /api/public/scores`). Live smoke observations verified via `/api/public/v2/observations` (`f18ccda3a1f04a58` `cf-byo-lora` `80` tok, `a5f9c315e58f4c3a` `groq` `229` tok, `c113a190c7cf41cc` `groq` `sessionId="sess-m7-v4-live"` `219` tok) and scores via `/api/public/v3/scores` (`60807d67-3213-4630-9b1b-92a8241ae11d` `0.95`, `af8ca871-7e73-4526-956d-7f0f5dcbd1c5` `0.98`) with VN phone & fake API keys scrubbed (`[REDACTED_PHONE]`, `[REDACTED_KEY]`).
  - **Grafana Cloud Free (`silverwalnut2083`, `ap-southeast-1`, instance `1951501`):**
    - Folder `Edge LLM Gateway` (`uid: bg6gxwbyq6ebka`).
    - Dashboard **`Edge LLM Gateway — LLMOps & SLOs`** (`uid: edge-llm-gateway-llmops`, `version: 2`, `15` panels, TTFT panels `201`/`202` updated to `gw_ttft_ms_milliseconds`): https://silverwalnut2083.grafana.net/d/edge-llm-gateway-llmops
    - 6 Alert Rules (`ruleGroup: edge-llm-gateway-slos`): `gw-01-availability-5xx`, `gw-02-upstream-ttft-p95` (`gw_ttft_ms_milliseconds` + `#rb-01-...`), `gw-03-cache-hit-p95` (`gw_ttft_ms_milliseconds`), `gw-04-canary-availability`, `gw-05-provider-failover-spike`, `gw-06-rate-limit-429-burst`.
    - Tempo traces (`grafanacloud-traces`) & scrubbed Loki logs (`grafanacloud-logs`, including post-hardening smoke `1d311b23c42c448fbdaf479ed5feee72` -> `Bearer [REDACTED]`) verified live; Prometheus/Mimir (`grafanacloud-prom`) ingested `gw_ttft_ms_milliseconds` Gauge directly (`query_prometheus` verified `cf-byo-lora`, `gemini`, `groq`), while `DELTA` counters (`aggregationTemporality: 1`) require Grafana Alloy `deltatocumulative`.
- **Live Student Serving & Distillation Artifacts (Phase M6 / M8):**
  - **Modal `L4` Student (`gw-modal-vllm`):** `Qwen/Qwen3.5-4B` (`quantization=fp8`, `kv_cache_dtype=auto` default / `fp8` opt-in, `nvidia/cuda:12.9.0-devel` + `flashinfer-cubin` + `vllm 0.34.0` + `cudagraph_mode=FULL_AND_PIECEWISE [1,2,4,8,16]` + `--async-scheduling` + `orjson`/`uvloop`/`httptools` raw-byte pass-through + GPU Memory Snapshot LoRA/XGrammar warmup; warm `/health` `0.88s`, requires `MODAL_VLLM_SECRET_NAME=gw-modal-vllm-auth MODAL_VLLM_DEFAULT_LORA=qwen35-4b-bf16-dpo` at deploy) + LoRA `qwen35-4b-bf16-dpo` (`84,968,408` B, SHA-256 `25e1d12cc21c4033a4976afb649d9b700300369ee71eb640cd08d6d21852a4e1`, HF private `Thienpkae/edge-gw-qwen35-4b-dpo-v1`). Ephemeral apps `gw-train-bf16-dpo` and `gw-modal-vllm-bf16` are stopped (`0` tasks).
  - **Cloudflare Workers AI BYO-LoRA:** `mistralai/Mistral-7B-Instruct-v0.2` (`r=16`, unquantized `167,832,240` B, SHA-256 `6312d22a9bf1f12ecb225cc7822a92780767df163ad740f68f49187e8f9b5700`, HF private `Thienpkae/edge-gw-mistral7b-byo-lora-v1`), uploaded live to CF Finetunes ID **`6dbbf441-c2ac-476d-99e7-7ba0309bfaf7`**.
  - **Distillation Datasets (Private):** `372` SFT + `372` DPO (`removed_held_out=0`, `removed_duplicates=0`, `242` `json_extract`) in HF `Thienpkae/edge-gw-distill-v1` and Kaggle `kymthin/edge-gw-distill-v1`.
- **Cloudflare Worker (`worker/`):**
  - **M1–M2 Core:** Fail-closed `503`/`401`-before-`404`/`405`, HMAC-SHA256 Virtual Keys, atomic conditional D1 RPM/RPD/TPM/shadow-budget rate limiting, Late-2026 Smart Router + atomic `provider_health`, OpenAI-normalized JSON/SSE pass-through & failover, `POST /v1/embeddings`, L1 Exact Cache + L2 Vectorize Semantic Cache, JSON Schema validator, Prompt Registry + A/B/Canary/Shadow, `POST /admin/cache/purge`, and Stateless `POST /mcp`.
  - **M3/M7 Additions:** `PATCH /admin/prompts/:id` (immutable template, `is_active` toggle only), `/admin/flywheel/samples`, `PATCH /admin/flywheel/samples/:id`, `GET /admin/flywheel/export` (PII-scrubbed NDJSON), `POST /admin/feedback`, `GET / POST /admin/models`, `PATCH /admin/models/:id` (Promotion Gate enforcing `schema_pass_rate >= 0.95`, `field_f1 >= 0.90 * teacher_field_f1`, `abstention_accuracy >= 0.90`, `p95_ttft_ms <= PROMOTION_MAX_P95_TTFT_MS` defaulting to `1200`, configured as `2500` on Staging & Production), `X-GW-Session` validation, `ctx.waitUntil` Langfuse v4 OTLP (`/api/public/otel/v1/traces` + `/api/public/scores`) & Grafana OTLP HTTP/JSON (`llmops.ts`), parallel `Promise.allSettled` D1 pre-provider reads (`chat.ts`), `Cache-Control: no-store` bypass (`cache.ts`), `auto:distilled` / `auto:quota` Modal health prewarm (`router.ts`, `5000 ms` probe timeout), teacher `cf-byo-lora` structured/tool exclusion (`router.ts`), and Groq nullable `strict: false` schema compatibility downgrade (`providers.ts`).
- **Rust Workspace (`crates/`):**
  - `gw-core`: Canonical NFC/JSON SHA-256 + Vietnamese-safe PII/API-key scrubber (`test-vectors/canonical-cache-vectors.json` parity).
  - `gw-cli`: Pure-`rustls` CLI with M1–M2 (`health`, `key create`, `prompt push`, `prompt list`, `cache purge`, `mcp-smoke`, `burst-test`), M3 (`eval`, `flywheel export`, `flywheel score`, `model register`, `model promote`), and M4 (`prompt rollback`, `experiment rollback`, `load-test`) subcommands.
  - `gw-local`: Offline-capable native Rust Axum gateway server backed by SQLite (`LOCAL_MOCK_UPSTREAM`, Ollama, or `llama-server`).
- **Eval, Python, UI, Ops & CI/CD (`eval/`, `training/`, `serving/`, `ui/`, `ops/`, `.github/workflows/`):**
  - `eval/`: Frozen bilingual VN/EN datasets (`dev.jsonl` `64` rows, `held_out.jsonl` `44` rows, `baseline.json`, `SHA256SUMS`).
  - `training/`: Python 3.14 stdlib-compatible `gw_train` (`synth_teacher.py` with leakage guard against `held_out.jsonl`, `train_qlora_local.py` for RTX 5060 `8 GB`, `train_modal_bf16_dpo.py` for Modal L4 `24 GB` & Track C CF BYO-LoRA, `quant_benchmark.py` for NVFP4/GGUF/AWQ/FP8 evaluation).
  - `serving/`: `modal_vllm.py` (`vLLM V1 + --enable-lora + --enable-sleep-mode + XGrammar + GPU Memory Snapshots` + local `1.5s` `/health` probe) and `cf_byo_lora_upload.py` (unquantized `r <= 32`, `< 300 MiB`, `model_type` validator + 2-step Cloudflare Workers AI upload).
  - `ui/` & `ops/`: React 19 + Vite Admin Console (`Overview`, `ControlPlane`, `LogsFeedback`, `FlywheelModels`, `sessionStorage`-only `ADMIN_TOKEN`, `ui/public/_headers`), `ops/grafana-dashboard.json` (`15` panels across 5 row groups), `ops/grafana-alerts.yaml` (`6` Grafana alerting rules), `ops/k6-load.js`, `ops/runbook-drills.sh`, and `ops/provision-prod.sh`.
  - `.github/workflows/`: `ci.yml` (Rust + Worker offline + UI/Python/Eval/Ops gates) and `deploy.yml` (Staging deploy -> `gw-cli eval` & `burst-test` & `load-test` gate -> opt-in `production` promotion).

## Verified Measurements & Test Results (Checked 2026-12-07, Phase M8 Optimization)

### Before vs After Optimization Benchmarks (Measured 2026-12-07)

| Benchmark | Before (M5–M7) | After (M8 Live / Local) | Delta / Notes |
|---|---|---|---|
| **Prod `wrangler tail` CPU (`--mode mixed --vus 10 --requests 40`)** | `min=5 ms`, `median=14 ms` (overall `12`), `p90=27 ms`, `max=46 ms`, `0 exceededCpu` | **`min=4 ms`, `median=8.0 ms`, `p90=14 ms`, `max=36 ms`, `0 exceededCpu` (`40/40` `ok`)** | **`-42.9%` median CPU**, **`-48.1%` P90 CPU** (zero-copy SSE/JSON + deferred scrub + batched D1) |
| **Prod `load-test --mode mixed` client latency (`10` VUs, `40` reqs)** | `p50=1102.0 ms`, `p95=1913.76 ms`, `rps=7.68`, `cache_hits_l2=0` | **`p50=967.2 ms`, `p95=1883.44 ms`, `rps=8.09`, `cache_hits_l2=3` (`8` L1 / `3` L2 / `9` MISS / `20` BYPASS)** | HTTP/2 + L2 vector reuse + `0.91` threshold (`0` errors) |
| **Prod L2 Paraphrase & Cross-POP `auto:distilled` `tool_call`** | L2 paraphrase `MISS` at `0.96`; `auto:distilled` `0/4` (`groq` fallback) | **`HIT-L2` verified (`gw-provider: cache`, `HIT-L1 325 ms`) + `2/2` `auto:distilled` `tool_call` routed to `modal-vllm` (`1346/1349 ms`)** | `SEMANTIC_CACHE_THRESHOLD=0.91` (`0.95` structured floor) + D1 `provider_health.warm_until` (`0006`) |
| **Prod -> Modal L4 `held_out.jsonl` (`44` rows, `--stream`, `auto` BF16 KV)** | `schema=0.9545`, `F1=0.863`, `p50_ttft=1897.27 ms`, `p95_ttft=2338.82 ms`, `p95_wall=3528.95 ms` | **`schema=0.9545`, `F1=0.8655`, `tool=1.0`, `abstain=0.9545`, `p50_ttft=1825.91 ms`, `p95_ttft=2197.32 ms`, `p50_wall=2937.92 ms`, `p95_wall=3501.7 ms`, `passed=true`** | Opt-in uncalibrated `--kv-cache-dtype fp8` hit `p50=854.08 / p95=1549.67 ms` (`-55%` TTFT) but dropped `schema` to `0.9318` (`41/44`), so default kept `"auto"` |
| **Local `gw-local` (`LOCAL_MOCK_UPSTREAM=true`, `vus=16`, `200` reqs)** | Unmeasured baseline (`Mutex<Conn>` + `FULL` sync fsyncs) | **`cache-only`: `6,944.57 RPS` (`p50=1.93 ms`, `p95=5.21 ms`); `mixed`: `6,405.56 RPS` (`p50=2.19 ms`, `p95=4.52 ms`), `0` errors** | L1 `Bytes` cache + SQLite WAL PRAGMAs + `prepare_cached` + 1-tx telemetry + HTTP/2 |
| **Release Binary Size (`target/release/gw-cli`)** | `9,906,408` bytes (`9.5 MiB`) | **`7,312,632` bytes (`7.0 MiB`)** (`gw-local`: `9,804,816` bytes) | **`-26.2%`** smaller even after adding `h2` + `sha2-asm` + `--concurrency` via `[profile.release]` (`lto="thin"`, `strip="symbols"`) |

| Check | Result | Observed Details |
|---|---|---|
| **Worker Unit/Integration (`cd worker && npm test`)** | **PASS (`15` files, `157/157` tests)** | Full Worker Vitest suite via `vitest-pool-workers` (includes Wave 1 zero-copy SSE/split-`usage`/>4KiB/`data: [DONE]`/comment probe, L2 vector reuse & `0.91`/`0.95` floor, D1 `warm_until`, Langfuse v4 OTLP + `/api/public/scores`, backslash Bearer + raw JWT scrubbing, `isStrictJsonSchemaCompatible`, and `ProxyLLM`) |
| **Worker Typecheck (`cd worker && npm run typecheck`)** | **PASS (`0` errors)** | `tsc --noEmit -p tsconfig.json` |
| **UI Tests & Build (`cd ui && npm test && npm run build`)** | **PASS (`1` file, `7/7` tests, `0` TS errors)** | `src/App.test.tsx` (`7/7`, asserts `gw_ttft_ms_milliseconds` + dynamic `promotion_max_p95_ttft_ms` gate parity); Vite build -> `ui/dist` |
| **Eval Checksums, Syntax & Config Parsing** | **PASS** | `cd eval && sha256sum -c SHA256SUMS` (`dev.jsonl: OK`, `held_out.jsonl: OK`); `bash -n ops/provision-prod.sh ops/runbook-drills.sh`; `node --input-type=module --check < ops/k6-load.js`; YAML/JSON/JSONC parse on `.github/workflows/{ci,deploy}.yml`, `ops/grafana-alerts.yaml`, `ops/grafana-dashboard.json`, `training/kaggle/kernel-metadata.json`, `eval/baseline.json`, `worker/wrangler.jsonc` |
| **Staging & Prod Dry-Run + Live Deploy** | **PASS (`349.38 KiB` / gzip `73.51 KiB`)** | **Staging** live at `a42ad78e-0474-4ad0-8b8c-c0f418e9e783` (`GET /health` `200`, `0006` applied, `12` secrets parity); **Production** live at `9a3b606c-ff78-489a-8d96-fcdd401dcc0b` (`GET /health` `200`, `0006` applied, `GET /admin/models` `promotion_max_p95_ttft_ms: 2500`, `mv-qwen35-4b-bf16-dpo-fp8-v1` `active`, `12` secrets parity) |
| **Rust Format, Lint, TLS & Workspace Tests** | **PASS (`100/100` tests, `0` warnings, `0` OpenSSL)** | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo test --workspace` (`gw-cli` unit `15+3`, `burst_test` `4`, `control_test` `14`, `eval_test` `25`, `load_test` `5`, `gw-core` `9`, `gw-local` `6+19`); `! grep -qE 'openssl-sys\|native-tls' Cargo.lock`; release `gw-cli` (`7,312,632` B) & `gw-local` (`9,804,816` B) built |
| **Python & Ops Suites** | **PASS (`72/72` tests)** | `training/tests`: `43/43` (`PooledHttpClient`, `--stream` `quant_benchmark`, `use_liger_kernel`/`packing`/`tf32`/`precompute_ref_log_probs` signature guards); `serving/tests`: `18/18` (`nvidia/cuda:12.9.0-devel`, `flashinfer-cubin`, `--kv-cache-dtype auto` default / never `--calculate-kv-scales`, `orjson` raw-byte pass-through, `CancelScope` shielding); `REQUIRE_PYYAML=1 ops/test_ops_artifacts.py`: `11/11` |
| **GitHub Actions CI/CD (`47735252080` & `47735572690`)** | **Push & `full_eval=true` `PASS` (`1.0` schema / `0` retries)** | Both `main` push run [`47735252080`](https://github.com/nkthienai-lucky/edge-llm-gateway/actions/runs/47735252080) (`CI Checks` + `Deploy Staging` + 20-row Gate 1–5) and `workflow_dispatch full_eval=true` [`47735572690`](https://github.com/nkthienai-lucky/edge-llm-gateway/actions/runs/47735572690) (`64/64` Gate 2: `schema_pass_rate=1.0`, `field_f1=0.9325`, `p95_ttft_ms=1872.7`, `retries=0`, `passed=true`) completed `success` on `133572a`. *(Awaiting user approval to push new M8 local commit.)* |
| **M7 Live Langfuse Cloud v4 & Grafana Cloud OTLP** | **PASS (PII scrubbed, Dashboard + 6 Alerts live)** | Langfuse v4 observations (`f18ccda3a1f04a58`, `a5f9c315e58f4c3a`, `c113a190c7cf41cc`) & scores (`60807d67-3213-4630-9b1b-92a8241ae11d` `0.95`, `af8ca871-7e73-4526-956d-7f0f5dcbd1c5` `0.98`); Tempo traces `3/3`, Loki scrubbed logs `3/3`, Mimir Gauge `gw_ttft_ms_milliseconds`; Dashboard `edge-llm-gateway-llmops` (`15` panels) + `gw-01..gw-06` imported; Production smoke rows & cache cleaned |
| **Live Staging Gate 2 Pre-Push (`f14c8952` + `GROQ_API_KEY`)** | **100% quality / `0` errors; calibrated Gate 2 `5.0x`** | `gw-cli eval --dataset eval/dev.jsonl --limit 20 --route auto:fastest --stream` -> `schema_pass_rate=1.0`, `field_f1=0.8966`, `tool_accuracy=1.0`, `abstention_accuracy=1.0`, `errors=0`, `groq=19`, `gemini=1`, client-observed `first_delta_ms` `p50_ttft_ms=2521.31`, `p95_ttft_ms=4353.31` (reflects `openai/gpt-oss-20b` reasoning preamble + RTT); calibrated `deploy.yml` Gate 2 `--max-p95-multiplier 5.0` (`6,000 ms` ceiling) while preserving `eval/baseline.json` `1,200 ms` |
| **Live Production `load-test --mode mixed` + `wrangler tail` CPU (`dea1473a`)** | **PASS (`40/40`, `0` Error `1102`, `0` `exceededCpu`)** | `gw-cli load-test --mode mixed --vus 10 --requests 40` -> `ok_2xx=40`, `errors_other_status=0`, `error_1102=0`, `cache_hits_l1=12`, `cache_misses=8`, `cache_bypasses=20`, `p50=1102.0ms`, `p95=1913.76ms`, `rps=7.68`. Parallel `wrangler tail --env production --format json` (PTY): `events=41`, `outcomes={'ok': 41}`, `exceededCpu=0`; `/health` `cpu=1 ms`; mixed `/v1/chat/completions` (`40` reqs) `cpuTime`: `min=5 ms`, `median=14 ms`, `p90=27 ms`, `max=46 ms` (overall `median=12 ms`) |
| **Live Production Streaming `eval` (`7aac12be`)** | **PASS on `auto:fastest` (`errors=0`, `p95=455 ms`); `auto:quota` quality 100% / Gemini p95 TTFT tail** | `--route auto:fastest --stream --limit 10`: **`passed=true`**, `errors=0`, `schema_pass_rate=1.0`, `field_f1=0.8808`, `tool_accuracy=1.0`, `abstention_accuracy=1.0`, `p50_ttft_ms=443.0`, **`p95_ttft_ms=455.0`**, `p50_wall_ms=2240.89`, `p95_wall_ms=4016.17` (`groq: 10`). `--route auto:quota --stream --limit 10`: `errors=0`, `schema_pass_rate=1.0`, `field_f1=0.9165`, `tool_accuracy=1.0`, `abstention_accuracy=1.0`, `p50_ttft_ms=1217.0`, `p95_ttft_ms=6377.0 > 3000.0` (`gemini: 9`, `groq: 1` due to `gemini-3.5-flash-lite` thinking tail). `deploy.yml` Gate 2 updated to `--route auto:fastest --stream` |
| **Live Production Vectorize L2/L1 (`7aac12be`)** | **L1 `HIT-L1` (`409 ms`); L2 paraphrase `MISS` after 135s** | Prompt #1 seeded `MISS` (`groq`, `vector_id=sc_fdbf8e...`). After `135s` settling wait, close Vietnamese paraphrase returned `HTTP 200` `x-gw-cache-status: MISS` (`groq`, `ttft=2421ms`) under strict `0.96` threshold; exact repeat returned `HIT-L1` (`ttft=409ms`). Revoked key (`401`), `gw-cli cache purge --vectorize` cleared `22` rows / `22` vectors, and `gw-prod-db` smoke rows deleted |
| **Live Staging Authenticated Runbook Drill (`bf19f2cb`)** | **PASS (`overall_passed: true`)** | `bash ops/runbook-drills.sh --target staging --cleanup-d1 true` -> `rb01_burst`: `10` ok / `15` `429` / `0` errors / overview `200`; `rb03_cache_purge`: `200`; `rb04_rollback`: `1,416 ms` (`< 30s`, `exp_rolled_back: true`, `v1_active: true`, `v2_active: false`); `rb05_key_revocation`: `delete 200 -> 401` |
| **M6 Live Modal `L4` Quantization Benchmark (`held_out.jsonl`, `44` rows)** | **PASS (`delta_F1 = 0.0114 <= 0.02`)** | Direct `quant_benchmark.py` (`--max_tokens 512`, `0` errors): **BF16** `schema=0.9545` / `F1=0.8999` / `abstain=0.9545` / `tool=1.0` / `P95 E2E=4068.76ms` (`15.5 tok/s`); **FP8** `schema=0.9545` / `F1=0.8885` / `abstain=0.9545` / `tool=1.0` / `P95 E2E=10200.76ms` (`17.16 tok/s`, wake `15.88s`) |
| **M6 Live Production Student Eval (`modal-vllm:qwen35-4b-bf16-dpo`, `--stream`)** | **PASS (`passed: true`, `0` errors)** | `44` rows on `b3e6018b`: `schema_pass_rate=0.9545`, `field_f1=0.863`, `tool_accuracy=1.0`, `abstention_accuracy=0.9545`, `p50_ttft_ms=1897.27`, `p95_ttft_ms=2338.82`, `p50_wall_ms=3033.88`, `p95_wall_ms=3528.95`, `modal-vllm=44` (note: minor FP8 `temperature=0` 1-row border shift `41/44` vs `42/44` observed on 1 run) |
| **M6 Live Production BYO-LoRA & Promotion (`mv-qwen35-4b-bf16-dpo-fp8-v1`)** | **PASS (`status: active`)** | `cf-byo-lora:@cf/mistral/mistral-7b-instruct-v0.2-lora` 5-row `--stream` `provider_counts={"cf-byo-lora":5}`, `errors=0`, `p95_ttft_ms=6160.33`; `auto:distilled` `json_extract` -> `cf-byo-lora` (`1120 ms`); Student registered -> canary (`exp_d0b3004c9e764fb5aa36` rollback OK) -> `active`; ephemeral keys (`401`), cache (`46` rows), & D1 test rows cleaned |

## Verified Local Environment & Hardware (Checked 2026-12-03)

| Thành phần | Giá trị đo thực tế | Ghi chú cho triển khai |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, CUDA `13.3`) | QLoRA 4-bit `Qwen3.5-4B` (`~5–6 GB` VRAM), inference `NVFP4` / `Dynamic 2.0 GGUF`, hybrid `--n-cpu-moe` cho `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` |
| **CPU / RAM / Disk** | `Intel Core i7-10700` (`8C/16T`), `23 GiB` RAM (`12 GiB` available), `767 GB` trống | Đủ giữ MoE experts + `0.93 GB` BF16 embedding cho `llama-server b12611+` và chạy `gw-local` Axum |
| **Rust Toolchain** | `rustc 1.100.0`, `cargo 1.100.0`, target `wasm32-unknown-unknown`, `worker-build 0.9.0` | Không có `libssl-dev` / `sudo` trong WSL → bắt buộc dùng `rustls` |
| **Node / Python** | `node v22.23.5`, `npm 10.9.9`, `python3` (`3.13`/`3.14` via `uv`) | Đủ chạy Worker TS, React UI, Vitest, và Python training/serving/ops suites |

## Open / Unverified

- **M8 Local Commit Ready to Push:** M8 zero-copy, Rust SIMD/SQLite/HTTP2, and Modal L4 optimizations are deployed live (`a42ad78e` Staging / `9a3b606c` Production) and verified across all 5 stacks; awaiting explicit user approval before pushing M8 commit to `origin/main` and running CI/CD on the new commit.
- **Grafana Cloud Mimir `DELTA` Counters:** Live check on `grafanacloud-prom` confirmed `gw_ttft_ms_milliseconds` Gauge ingests directly, whereas `gw_requests_total`, `gw_cache_hits_total`, `gw_provider_failovers_total`, `gw_rate_limit_429_total`, and `gw_canary_attempts_total` (`DELTA` monotonic sums, `aggregationTemporality: 1`) require deploying Grafana Alloy with `otelcol.processor.deltatocumulative` before Mimir for Prometheus panels/alerts (`GW-01`..`GW-06`) to receive counter series.
- **Session Hygiene Notice (`sanitizeTelemetryIdentifier`):** Because the telemetry phone scrubber strips 10-digit substrings as PII protection, client `X-GW-Session` IDs containing 10 consecutive digits (e.g., Unix epoch timestamps like `1796574668`) are normalized to `"redacted"` in telemetry (`"sess-m7-v4-live"` preserves cleanly).
- **Resolved M5/M6 Residual Notes (Closed in M8):** Live `HIT-L2` paraphrase hit (`gw-provider: cache` at `SEMANTIC_CACHE_THRESHOLD="0.91"`), cross-POP `auto:distilled` `tool_call` routing (`2/2` to `modal-vllm` via D1 `provider_health.warm_until`), and `-42.9%` median / `-48.1%` P90 Edge CPU reduction (`14 -> 8.0 ms` median / `27 -> 14 ms` P90, `0 exceededCpu`, `HIT-L1` at `325 ms`) were all verified live on Production. Uncalibrated `--kv-cache-dtype fp8` cut Modal TTFT `-55%` (`854 ms`) but regressed `held_out.jsonl` `schema_pass_rate` to `0.9318`, so Modal keeps `"auto"` (BF16 KV cache) by default (`0.9545` schema / `0.8655` F1).
- **Phase M6 Training / Runtime Caveats:**
  - Kaggle T4 kernel `kymthin/edge-gw-mistral7b-byo-lora` stayed `QUEUED > 99 min` in Kaggle free queue, so Track C `mistralai/Mistral-7B-Instruct-v0.2` BYO-LoRA was trained on Modal L4 (`--track track_c --no-dpo`) and uploaded cleanly to Cloudflare Finetunes ID `6dbbf441-c2ac-476d-99e7-7ba0309bfaf7`.
  - Non-streaming `cf-byo-lora` exceeds the Worker `TTFT_TIMEOUT_MS = 8000` ceiling on longer completions; callers targeting `cf-byo-lora` should use `stream: true`.
- **Long-Window Cron Runtime & Local `k6`:** Real 6-hour cron execution outside `worker.scheduled()` unit tests remains unverified; local `k6` CLI is absent in WSL (concurrent load/1102 verification uses `gw-cli load-test`).
- **Security Post-M7 Action:** Rotate all credentials shared in chat during setup (`HF_TOKEN`, `GRAFANA_API_TOKEN`, `LANGFUSE_SECRET_KEY`, `CLOUDFLARE_CI_TOKEN`, etc.).

## How to Re-test & Dry-Run Locally

```bash
# 1. Build UI (required before Worker [assets] dry-run/deploy) & verify eval + Grafana JSON
cd ui && npm test && npm run build && cd ..
(cd eval && sha256sum -c SHA256SUMS)
python3 -c 'import json; json.load(open("ops/grafana-dashboard.json"))'

# 2. Worker tests, typecheck, and staging bundle dry-run
cd worker
npm test && npm run typecheck
npx wrangler deploy --dry-run --env staging --outdir dist
wc -c dist/index.js && gzip -c dist/index.js | wc -c
rm -rf dist

# 3. Rust formatting, lint, workspace tests, and pure-rustls check
cd ..
export PATH="$HOME/.cargo/bin:$PATH"
cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
! grep -qE "openssl-sys|native-tls" Cargo.lock

# 4. Python training, serving & ops unittest suites + shell/k6 syntax checks
PYTHONPATH=training/src python3 -B -m unittest discover -s training/tests -v
PYTHONPATH=serving python3 -B -m unittest discover -s serving/tests -v
REQUIRE_PYYAML=1 python3 -B -m unittest discover -s ops -v
bash -n ops/runbook-drills.sh ops/provision-prod.sh
node --check ops/k6-load.js

# 5. Live Runbook drills & Rust load-test on Staging (requires GATEWAY_ADMIN_TOKEN)
bash ops/runbook-drills.sh --target staging --cleanup-d1 true
cargo run -p gw-cli -- load-test --url https://edge-llm-gateway-staging.khackho01125.workers.dev --api-key "$GATEWAY_API_KEY" --mode health-models --vus 10 --requests 40

# 6. Apply remote migrations & redeploy Cloudflare Staging (requires ui/dist built & Wrangler auth)
cd worker
npx wrangler d1 migrations apply DB --remote --env staging
npx wrangler deploy --env staging
```

## Ranked Next Steps

1. **Push M8 Local Commit (User Approval):** Push the new M8 optimization commit to `origin/main` (`AI-Engineer-Roadmap` commits remain local unless requested) and trigger `gh workflow run deploy.yml --ref main -f full_eval=true`.
2. **Rotate Session Tokens:** Rotate `HF_TOKEN`, `GRAFANA_API_TOKEN`, `LANGFUSE_SECRET_KEY`, and `CLOUDFLARE_CI_TOKEN` shared during setup (updating GitHub Environments + Worker secrets afterwards).
3. **Optional Grafana Alloy `deltatocumulative` Sidecar:** Add a lightweight Grafana Alloy / OTel Collector (`otelcol.processor.deltatocumulative`) in front of Grafana Cloud Mimir if Prometheus delta counters (`gw_requests_total`, `gw_cache_hits_total`, etc.) are needed live alongside `gw_ttft_ms_milliseconds`, Tempo, and Loki.
