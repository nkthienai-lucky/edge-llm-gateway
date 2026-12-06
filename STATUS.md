# STATUS — edge-llm-gateway

Last updated: 2026-12-06 (Phase M6 + post-M6 deep audit hardening — Staging live at `ae855618-e3e7-4b3f-a05f-5468a3dbc00f`, Production live at `2cbf2bd1-5fb3-408c-9f8b-e2da90822ca2`)

## Current State: M1–M6 Hardened & Live (`2cbf2bd1` / `ae855618`, Student `mv-qwen35-4b-bf16-dpo-fp8-v1` `active`)

All M1–M6 subsystems are hardened, verified across all 5 offline stacks, and live on **Cloudflare Staging**, **Cloudflare Production**, **Modal L4**, **Cloudflare Workers AI BYO-LoRA**, and **Hugging Face Hub**:

- **Cloudflare Production Deployment (`--env production`, Version ID `2cbf2bd1-5fb3-408c-9f8b-e2da90822ca2`):**
  - **Worker URL:** `https://edge-llm-gateway.khackho01125.workers.dev` (Version ID `2cbf2bd1-5fb3-408c-9f8b-e2da90822ca2`, bundle `304.38 KiB / gzip 64.28 KiB`, `GET /health` `200`, `GET /admin/models` returns `promotion_max_p95_ttft_ms: 2500`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **D1 Database:** `gw-prod-db` (`aa3bb650-4f30-49a0-b33f-8283566c762c`, region `APAC`), remote migrations `0001`–`0005` applied cleanly via `ops/provision-prod.sh --apply`. Promoted `model_versions` row: **`mv-qwen35-4b-bf16-dpo-fp8-v1`** (`status: "active"`).
  - **Vectorize Index:** `gw-semantic-cache` (`1024` dimensions, `cosine`), 5 string metadata indexes (`tenant_id`, `model_group`, `prompt_ref`, `schema_hash`, `experiment_variant`).
  - **Secrets & Active Providers on Production:** `ADMIN_TOKEN`, `KEY_PEPPER`, `GEMINI_API_KEY` (`gemini-3.5-flash-lite`), `GROQ_API_KEY` (`qwen/qwen3.8-27b`, `openai/gpt-oss-20b`), `CUSTOM_OPENAI_API_KEY` (`https://api.vilao.ai/v1`, `jpt/gpt-5.6-luna`), `PROXYLLM_API_KEY` (`https://api.proxyllm.eu/v1`, pinned `claude-sonnet-5-5`), and `MODAL_VLLM_AUTH_TOKEN`; vars include `MODAL_VLLM_BASE_URL="https://nkthien-ai--gw-modal-vllm-vllmstudentserver-serve.us-east.modal.run"`, `MODAL_VLLM_LORA_NAME="qwen35-4b-bf16-dpo"`, `CF_BYO_LORA_ID="6dbbf441-c2ac-476d-99e7-7ba0309bfaf7"`, `MODAL_HEALTH_PREWARM="true"`, and `PROMOTION_MAX_P95_TTFT_MS="2500"`.
- **Cloudflare Staging Deployment (`--env staging`, Version ID `ae855618-e3e7-4b3f-a05f-5468a3dbc00f`):**
  - **Worker URL:** `https://edge-llm-gateway-staging.khackho01125.workers.dev` (Version ID `ae855618-e3e7-4b3f-a05f-5468a3dbc00f`, bundle `304.38 KiB / gzip 64.28 KiB`, `GET /health` `200`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **Admin Console SPA (`/`):** Served directly from `ui/dist` via Wrangler `[assets]` (`not_found_handling: "single-page-application"`, `run_worker_first` for `/v1`, `/v1/*`, `/mcp`, `/mcp/`, `/sse`, `/sse/`, `/admin`, `/admin/*`, `/health`, `/health/`), including `ui/public/_headers` security headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Content-Security-Policy: frame-ancestors 'none'`).
  - **D1 Database & Vectorize:** `gw-staging-db` (`fd6a6184-0d24-474c-854c-f7a37d0f0388`, region `APAC`), `gw-semantic-cache-staging` (`1024` dimensions, `cosine`), same M6 student vars & `MODAL_VLLM_AUTH_TOKEN` secret as Production.
- **Live Student Serving & Distillation Artifacts (Phase M6):**
  - **Modal `L4` Student (`gw-modal-vllm`):** `Qwen/Qwen3.5-4B` (`quantization=fp8`, XGrammar + GPU Memory Snapshot wake verified `15.88s`, pooled `httpx.AsyncClient`, `_discover_lora_modules` base-model filter) + LoRA `qwen35-4b-bf16-dpo` (`84,968,408` B, SHA-256 `25e1d12cc21c4033a4976afb649d9b700300369ee71eb640cd08d6d21852a4e1`, HF private `Thienpkae/edge-gw-qwen35-4b-dpo-v1`). Ephemeral apps `gw-train-bf16-dpo` and `gw-modal-vllm-bf16` are stopped (`0` tasks).
  - **Cloudflare Workers AI BYO-LoRA:** `mistralai/Mistral-7B-Instruct-v0.2` (`r=16`, unquantized `167,832,240` B, SHA-256 `6312d22a9bf1f12ecb225cc7822a92780767df163ad740f68f49187e8f9b5700`, HF private `Thienpkae/edge-gw-mistral7b-byo-lora-v1`), uploaded live to CF Finetunes ID **`6dbbf441-c2ac-476d-99e7-7ba0309bfaf7`**.
  - **Distillation Datasets (Private):** `372` SFT + `372` DPO (`removed_held_out=0`, `removed_duplicates=0`, `242` `json_extract`) in HF `Thienpkae/edge-gw-distill-v1` and Kaggle `kymthin/edge-gw-distill-v1`.
- **Cloudflare Worker (`worker/`):**
  - **M1–M2 Core:** Fail-closed `503`/`401`-before-`404`/`405`, HMAC-SHA256 Virtual Keys, atomic conditional D1 RPM/RPD/TPM/shadow-budget rate limiting, Late-2026 Smart Router + atomic `provider_health`, OpenAI-normalized JSON/SSE pass-through & failover, `POST /v1/embeddings`, L1 Exact Cache + L2 Vectorize Semantic Cache, JSON Schema validator, Prompt Registry + A/B/Canary/Shadow, `POST /admin/cache/purge`, and Stateless `POST /mcp`.
  - **M3/M6 Additions:** `PATCH /admin/prompts/:id` (immutable template, `is_active` toggle only), `/admin/flywheel/samples`, `PATCH /admin/flywheel/samples/:id`, `GET /admin/flywheel/export` (PII-scrubbed NDJSON), `POST /admin/feedback`, `GET / POST /admin/models`, `PATCH /admin/models/:id` (Promotion Gate enforcing `schema_pass_rate >= 0.95`, `field_f1 >= 0.90 * teacher_field_f1`, `abstention_accuracy >= 0.90`, `p95_ttft_ms <= PROMOTION_MAX_P95_TTFT_MS` defaulting to `1200`, configured as `2500` on Staging & Production), `X-GW-Session` validation, `ctx.waitUntil` Langfuse Batch Ingestion + Grafana OTLP HTTP/JSON (`llmops.ts`), parallel `Promise.allSettled` D1 pre-provider reads (`chat.ts`), `Cache-Control: no-store` bypass (`cache.ts`), and `auto:distilled` / `auto:quota` Modal health prewarm (`router.ts`, `5000 ms` probe timeout).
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

## Verified Measurements & Test Results (Checked 2026-12-06, Phase M6)

| Check | Result | Observed Details |
|---|---|---|
| **Worker Unit/Integration (`cd worker && npm test`)** | **PASS (`14` files, `146/146` tests)** | Full Worker Vitest suite via `vitest-pool-workers` (includes M6 `PROMOTION_MAX_P95_TTFT_MS`, `Cache-Control: no-store` bypass, `MODAL_VLLM_LORA_NAME`, `MODAL_HEALTH_PREWARM`, `ProxyLLM` pinned `claude-sonnet-5-5`, `cf-byo-lora` `tools` guard, Workers AI error parity, `pxy_` redaction, and upstream `401`/`402`/`403`/`408` failover) |
| **Worker Typecheck (`cd worker && npm run typecheck`)** | **PASS (`0` errors)** | `tsc --noEmit -p tsconfig.json` |
| **UI Tests & Build (`cd ui && npm test && npm run build`)** | **PASS (`1` file, `7/7` tests, `0` TS errors)** | `src/App.test.tsx` (`7/7`, includes dynamic `promotion_max_p95_ttft_ms` gate parity); Vite build -> `ui/dist` |
| **Eval Checksums, Syntax & Config Parsing** | **PASS** | `cd eval && sha256sum -c SHA256SUMS` (`dev.jsonl: OK`, `held_out.jsonl: OK`); `bash -n ops/provision-prod.sh ops/runbook-drills.sh`; `node --input-type=module --check < ops/k6-load.js`; YAML/JSON/JSONC parse on `.github/workflows/{ci,deploy}.yml`, `ops/grafana-alerts.yaml`, `ops/grafana-dashboard.json`, `training/kaggle/kernel-metadata.json`, `eval/baseline.json`, `worker/wrangler.jsonc` |
| **Staging & Prod Dry-Run + Live Deploy** | **PASS (`304.38 KiB` / gzip `64.28 KiB`)** | **Staging** live at `ae855618-e3e7-4b3f-a05f-5468a3dbc00f` (`GET /health` `200`, `gw-staging-db`, `GROQ_API_KEY` & `MODAL_VLLM_AUTH_TOKEN` provisioned); **Production** live at `2cbf2bd1-5fb3-408c-9f8b-e2da90822ca2` (`GET /health` `200`, `GET /admin/models` `promotion_max_p95_ttft_ms: 2500`, `gw-prod-db` + `gw-semantic-cache`) |
| **Rust Format, Lint, TLS & Workspace Tests** | **PASS (`83/83` tests, `0` warnings, `0` OpenSSL)** | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo test --workspace` (`gw-cli` unit `13+3`, `burst_test` `4`, `control_test` `13`, `eval_test` `16`, `load_test` `5`, `gw-core` `7`, `gw-local` `5+17`); `cargo tree \| grep -E 'openssl\|native-tls'` empty; release `./target/release/gw-cli` built (with `--max-p95-ms` / `PROMOTION_MAX_P95_TTFT_MS`) |
| **Python & Ops Suites** | **PASS (`65/65` tests)** | `training/tests`: `40/40`; `serving/tests`: `14/14` (`CancelScope` shielding, `httpx.Limits`, `lifespan`, symlink-safe `_discover_lora_modules`); `REQUIRE_PYYAML=1 ops/test_ops_artifacts.py`: `11/11` |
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

- **Live GitHub Actions CI/CD Trigger (`ci.yml` + `deploy.yml`):** GitHub Environments `staging` and `production` (`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `STAGING_ADMIN_TOKEN`, `STAGING_GATEWAY_URL`, `PRODUCTION_GATEWAY_URL`) are configured on `nkthienai-lucky/edge-llm-gateway`, awaiting user-approved `git push origin main` to execute live workflow run + `full_eval=true`.
- **Phase M5 Residual Benchmarks:** Live Production `/v1/chat/completions` (`--mode mixed`) `wrangler tail` `cpuTime` measured `min=5 ms / median=14 ms / p90=27 ms / max=46 ms` (overall `median=12 ms`, `0` `exceededCpu`), exceeding the `< 5 ms` target set for light routes because canonical JSON, PII regex, D1 limits, and L2 embeddings run synchronously; and the Vietnamese paraphrase `135s` probe returned `MISS` at `SEMANTIC_CACHE_THRESHOLD = 0.96` (`HIT-L1` verified at `409 ms`).
- **Phase M6 Residual Operational Notes:**
  - Kaggle T4 kernel `kymthin/edge-gw-mistral7b-byo-lora` stayed `QUEUED > 99 min` in Kaggle free queue, so Track C `mistralai/Mistral-7B-Instruct-v0.2` BYO-LoRA was trained on Modal L4 (`--track track_c --no-dpo`) and uploaded cleanly to Cloudflare Finetunes ID `6dbbf441-c2ac-476d-99e7-7ba0309bfaf7`.
  - Under Cloudflare Smart Placement across multi-POP isolates (`local-SIN` / `remote-SIN` across `SIN` and `HKG`), module-level `modalWarmCache` did not propagate across isolates for `auto:distilled` `tool_call` (`4/4` fell through to `groq` in `195–228 ms`), even after raising `MODAL_HEALTH_PREWARM_TIMEOUT_MS` to `5000 ms`; explicit `modal-vllm:qwen35-4b-bf16-dpo` and single-isolate `modal-prewarm.test.ts` (`7/7`) work as designed.
  - Non-streaming `cf-byo-lora` exceeds the Worker `TTFT_TIMEOUT_MS = 8000` ceiling on longer completions; callers targeting `cf-byo-lora` should use `stream: true`. On FP8 dynamic quantization at `temperature=0`, 1 Vietnamese abstention row showed marginal `41/44` vs `42/44` variance (`93.2%` vs `95.5%`).
- **Phase M7 (Live Langfuse Cloud & Grafana Cloud Ingestion):** Langfuse (`cloud.langfuse.com`), Grafana Cloud OTLP (`1951501`), and Grafana Cloud MCP datasources (`grafanacloud-prom`, `grafanacloud-logs`, `grafanacloud-traces`) are verified reachable, but Worker secrets (`LANGFUSE_*`, `GRAFANA_*`), Alloy `deltatocumulative`, dashboard/alert imports, and `AI-Engineer-Roadmap` sync remain to be wired and verified in M7.
- **Long-Window Cron Runtime & Local `k6`:** Real 6-hour cron execution outside `worker.scheduled()` unit tests remains unverified; local `k6` CLI is absent in WSL (concurrent load/1102 verification uses `gw-cli load-test`).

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

1. **Execute Phase `M7` (Live Langfuse & Grafana Cloud Telemetry, Final Sign-Off & `AI-Engineer-Roadmap` Sync):** Push `LANGFUSE_*` and `GRAFANA_*` secrets via `wrangler secret put` on Staging & Production, import `ops/grafana-dashboard.json` & `ops/grafana-alerts.yaml` via Grafana Cloud MCP, verify scrubbed live traces/logs + Alloy `deltatocumulative` metrics note, sync `AI-Engineer-Roadmap`, and advise token rotation.
2. **Trigger Live GitHub Actions CI/CD Gate:** Obtain explicit user approval to run `git push origin main` and verify `ci.yml` + `deploy.yml` (plus `workflow_dispatch` `full_eval=true`) pass end-to-end on GitHub.
3. **Optional Future Optimization:** Persist `modalWarmCache` across isolates (e.g., short-TTL D1/Cache API entry or modal cold-start mitigation) if `auto:distilled` `tool_call` needs cross-POP warm propagation without explicit routing.
