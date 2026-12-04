# STATUS — edge-llm-gateway

Last updated: 2026-12-04 (M1 + M2 + M3 implemented from branch `feat/m3-flywheel-qlora-quant-llmops`, code commit `52e302d` live-deployed on Cloudflare Staging `92899864-ca6d-4717-9dc7-6dd9c29d6c5c`)

## Current State: M1 + M2 + M3 Implemented & Live on Cloudflare Staging (M4 & Live GPU/Telemetry Credentials Pending)

Core M1 edge gateway, M2 capabilities (2-tier L1/L2 cache, embeddings, JSON schema validator, Prompt Registry/A-B, Stateless Streamable HTTP `POST /mcp`, native Rust `gw-local`), and all M3 modules (Data Flywheel & Model Registry control plane, `X-GW-Session`, 3-target Langfuse + Grafana OTLP telemetry, Modal `vLLM` health prewarm, frozen bilingual `eval/` suite, `training/` QLoRA/BF16-LoRA/DPO/quantization pipelines, `serving/` Modal vLLM + CF BYO-LoRA specs, React 19 Admin Console `ui/` via Wrangler `[assets]`, `ops/grafana-dashboard.json`, and `gw-cli` M3 subcommands) are implemented, verified offline across all 4 stacks, and deployed live from commit `52e302d` to Cloudflare Staging (`92899864-ca6d-4717-9dc7-6dd9c29d6c5c`):

- **Cloudflare Staging Deployment (`--env staging`, M3 commit `52e302d`):**
  - **Worker URL:** `https://edge-llm-gateway-staging.khackho01125.workers.dev` (Version ID `92899864-ca6d-4717-9dc7-6dd9c29d6c5c`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **Admin Console SPA (`/`):** Served directly from `ui/dist` via Wrangler `[assets]` (`not_found_handling: "single-page-application"`, `run_worker_first` for `/v1`, `/v1/*`, `/mcp`, `/sse`, `/admin`, `/admin/*`, `/health`).
  - **D1 Database:** `gw-staging-db` (`fd6a6184-0d24-474c-854c-f7a37d0f0388`, region `APAC`), remote migrations `0001`–`0005` applied (`0005_m3_flywheel_registry.sql` added `abstention_accuracy` and `teacher_field_f1` to `model_versions`). Note: `m2-smoke-prompt@v1` created during M2 staging verification remains in D1 `prompts` (can now be deactivated via `PATCH /admin/prompts/:id` `{ "is_active": false }`).
  - **Vectorize Index:** `gw-semantic-cache-staging` (`1024` dimensions, `cosine`), 5 string metadata indexes (`tenant_id`, `model_group`, `prompt_ref`, `schema_hash`, `experiment_variant`).
  - **Secrets & Active Providers on Staging:** `ADMIN_TOKEN`, `KEY_PEPPER`, `GEMINI_API_KEY` (`gemini-3.5-flash-lite`), and `CUSTOM_OPENAI_API_KEY` (`https://api.vilao.ai/v1`, `jpt/gpt-5.6-luna`) configured as Cloudflare staging secrets; `CF_WORKERS_AI_CHAT_MODEL = "@cf/meta/llama-3.1-8b-instruct-fast"` and `CF_EMBEDDING_MODEL = "@cf/qwen/qwen3-embedding-0.6b"` active via `env.AI`.
- **Cloudflare Worker (`worker/`):**
  - **M1–M2 Core:** Fail-closed `503`/`401`-before-`404`/`405`, HMAC-SHA256 Virtual Keys, atomic conditional D1 RPM/RPD/TPM/shadow-budget rate limiting, Late-2026 Smart Router + atomic `provider_health`, OpenAI-normalized JSON/SSE pass-through & failover, `POST /v1/embeddings`, L1 Exact Cache + L2 Vectorize Semantic Cache, JSON Schema validator, Prompt Registry + A/B/Canary/Shadow, `POST /admin/cache/purge`, and Stateless `POST /mcp`.
  - **M3 Additions:** `PATCH /admin/prompts/:id` (immutable template, `is_active` toggle only), `/admin/flywheel/samples`, `PATCH /admin/flywheel/samples/:id`, `GET /admin/flywheel/export` (PII-scrubbed NDJSON), `POST /admin/feedback`, `GET / POST /admin/models`, `PATCH /admin/models/:id` (Promotion Gate enforcing `schema_pass_rate >= 0.95`, `field_f1 >= 0.90 * teacher_field_f1`, `abstention_accuracy >= 0.90`, `p95_ttft_ms <= 1200`), `X-GW-Session` validation, `ctx.waitUntil` Langfuse Batch Ingestion + Grafana OTLP HTTP/JSON (`llmops.ts`), and `auto:distilled` / `auto:quota` Modal health prewarm (`router.ts`).
- **Rust Workspace (`crates/`):**
  - `gw-core`: Canonical NFC/JSON SHA-256 + Vietnamese-safe PII/API-key scrubber (`test-vectors/canonical-cache-vectors.json` parity).
  - `gw-cli`: Pure-`rustls` CLI with M1–M2 (`health`, `key create`, `prompt push`, `prompt list`, `cache purge`, `mcp-smoke`, `burst-test`) and M3 (`eval`, `flywheel export`, `flywheel score`, `model register`, `model promote`) subcommands.
  - `gw-local`: Offline-capable native Rust Axum gateway server backed by SQLite (`LOCAL_MOCK_UPSTREAM`, Ollama, or `llama-server`).
- **Eval, Python Training/Serving, UI & Ops (`eval/`, `training/`, `serving/`, `ui/`, `ops/`):**
  - `eval/`: Frozen bilingual VN/EN datasets (`dev.jsonl` `64` rows, `held_out.jsonl` `44` rows, `baseline.json`, `SHA256SUMS`).
  - `training/`: Python 3.14 stdlib-compatible `gw-train` (`synth_teacher.py` with leakage guard against `held_out.jsonl`, `train_qlora_local.py` for RTX 5060 `8 GB`, `train_modal_bf16_dpo.py` for Modal L4 `24 GB` & Track C CF BYO-LoRA, `quant_benchmark.py` for NVFP4/GGUF/AWQ/FP8 evaluation).
  - `serving/`: `modal_vllm.py` (`vLLM V1 + --enable-lora + --enable-sleep-mode + XGrammar + GPU Memory Snapshots` + local `1.5s` `/health` probe) and `cf_byo_lora_upload.py` (unquantized `r <= 32`, `< 300 MiB`, `model_type` validator + Cloudflare Workers AI upload).
  - `ui/` & `ops/`: React 19 + Vite Admin Console (`Overview`, `ControlPlane`, `LogsFeedback`, `FlywheelModels`, `sessionStorage`-only `ADMIN_TOKEN`) and `ops/grafana-dashboard.json` (`15` panels across 5 row groups).

## Verified Measurements & Test Results (Checked 2026-12-04)

| Check | Result | Observed Details |
|---|---|---|
| **Worker Unit/Integration (`cd worker && npm test`)** | **PASS (`14` files, `130/130` tests)** | Includes M1–M2 (`107`) + M3 `flywheel-and-models.test.ts` (8), `llmops-telemetry.test.ts` (9), `modal-prewarm.test.ts` (6) via `vitest-pool-workers` |
| **Worker Typecheck (`cd worker && npm run typecheck`)** | **PASS (`0` errors)** | `tsc --noEmit -p tsconfig.json` |
| **UI Tests & Build (`cd ui && npm test && npm run build`)** | **PASS (`5/5` tests, `0` TS errors)** | `src/App.test.tsx` (5); Vite build -> `ui/dist` (`277,141` B total: `index.html` `0.59 kB`, CSS `5.22 kB`, JS `271.33 kB`) |
| **Eval Checksums & Grafana JSON** | **PASS** | `cd eval && sha256sum -c SHA256SUMS` (`dev.jsonl: OK`, `held_out.jsonl: OK`); `ops/grafana-dashboard.json` valid JSON (`15` panels) |
| **Staging Dry-Run & Live Deploy (`npx wrangler deploy --env staging`)** | **PASS** | `Uploaded 2 files` (`1` already uploaded); Total Upload `286.76 KiB` / gzip `60.70 KiB`; `dist/index.js`: `293,644` B raw / `61,970` B gzipped via `gzip -c` (`~1.97%` of Cloudflare Free `3 MiB` limit); `0005_m3_flywheel_registry.sql` applied (`3` cmds in `1.13ms`); `Version ID: 92899864-ca6d-4717-9dc7-6dd9c29d6c5c` |
| **Rust Format, Lint & TLS Gate** | **PASS (`0` warnings, `0` OpenSSL)** | `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `! grep -qE "openssl-sys\|native-tls" Cargo.lock` |
| **Rust Workspace Tests (`cargo test --workspace`)** | **PASS (`48/48` tests)** | `gw-cli` unit (`4` + `3`), `gw-cli` integration (`burst_test` `4` + `control_test` `7` + `eval_test` `6`), `gw-core` (`6`), `gw-local` unit (`4`) + integration (`14`) |
| **Python Suites (`training/` + `serving/`)** | **PASS (`28/28` tests)** | `training/tests`: `19/19` (`test_quant_benchmark.py` `5` + `test_training_pipeline.py` `14`) in `3.414s`; `serving/tests`: `9/9` (`test_serving_specs.py`) in `0.157s` |
| **Live Cloudflare Staging M3 E2E (`https://edge-llm-gateway-staging.khackho01125.workers.dev`)** | **PASS (verified & cleaned up)** | On `3bfd54fe` + hardened redeploy `92899864-ca6d-4717-9dc7-6dd9c29d6c5c`: `GET /` -> `200 text/html` (`594` B, SPA title verified); `GET /admin` & `GET /v1` (no auth) -> `401`; `GET /health` -> `200 {"status":"ok","region":"asia-southeast1"}`; `POST /v1/chat/completions` (`X-GW-Session: m3-smoke-session`) -> `200` (`gemini-3.5-flash-lite`, `837ms`); `gw-cli eval --limit 5 --route auto:fastest --baseline eval/baseline.json` -> `sample_count=5`, `schema_pass_rate=1.0`, `field_f1=0.9464`, `tool_accuracy=1.0`, `abstention_accuracy=1.0`, `errors=0`, `p50=2200.15ms`, `p95=2588.8ms` (exited `1` as expected on E2E latency > `1440ms` baseline max); `POST /admin/feedback` -> `200` (`flywheel_sample_id: null` when no shadow sample/expected JSON, `judge_score=1`); `gw-cli model register` (`m3-smoke-gate-test`, `schema_pass_rate=0.80`) -> `201`, followed by `gw-cli model promote --target canary --baseline eval/baseline.json` -> rejected with `HTTP 400` (`exit=1`); cleanup verified (`DELETE /admin/keys/...` -> `200`, `GET /v1/models` -> `401`, `cache purge --vectorize` -> `purged_rows=6, purged_vectors=6`, D1 temp rows deleted) |

## Verified Local Environment & Hardware (Checked 2026-12-03)

| Thành phần | Giá trị đo thực tế | Ghi chú cho triển khai |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, CUDA `13.3`) | QLoRA 4-bit `Qwen3.5-4B` (`~5–6 GB` VRAM), inference `NVFP4` / `Dynamic 2.0 GGUF`, hybrid `--n-cpu-moe` cho `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` |
| **CPU / RAM / Disk** | `Intel Core i7-10700` (`8C/16T`), `23 GiB` RAM (`12 GiB` available), `767 GB` trống | Đủ giữ MoE experts + `0.93 GB` BF16 embedding cho `llama-server b12611+` và chạy `gw-local` Axum |
| **Rust Toolchain** | `rustc 1.100.0`, `cargo 1.100.0`, target `wasm32-unknown-unknown`, `worker-build 0.9.0` | Không có `libssl-dev` / `sudo` trong WSL → bắt buộc dùng `rustls` |
| **Node / Python** | `node v22.23.5`, `npm 10.9.9`, `python3` (`3.14`) | Đủ chạy Worker TS, React UI, Vitest, và stdlib `unittest` training/serving suites |

## Open / Unverified

- **Real GPU Training & Quantization Run (Local RTX 5060 & Modal L4):** `training/` scripts and `serving/` Modal/CF BYO-LoRA specs passed offline unit tests (`28/28`) and dry-run spec checks, but actual local RTX 5060 QLoRA/GGUF weights training (`Qwen3.5-4B`) and real `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6` teacher synthesis have not been executed on live GPU weights yet.
- **Live Modal `vllm serve` GPU Container & CF BYO-LoRA Adapter Deploy:** `MODAL_VLLM_BASE_URL`, `MODAL_VLLM_AUTH_TOKEN`, `CF_BYO_LORA_ID`, `CF_ACCOUNT_ID`, and `CF_API_TOKEN` are not yet provisioned on staging, so live Modal `~12s` GPU Memory Snapshot wakeups and live `0 ms` BYO-LoRA inference remain unverified end-to-end.
- **Live Langfuse Cloud & Grafana Cloud Ingestion:** `llmops.ts` 3-target telemetry passed offline Worker tests (`9/9`), but live `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` and `GRAFANA_INSTANCE_ID`/`GRAFANA_API_TOKEN` secrets are not yet configured on staging, so live ingestion into Langfuse/Grafana Cloud awaits credentials.
- **M4 Production Provisioning & CI/CD:** `.github/workflows/`, `ops/` k6 scripts & alert rules, `production` D1/Vectorize IDs in `worker/wrangler.jsonc` (`production-placeholder-database-id`), remaining free-tier provider secrets (`GROQ_API_KEY`, `MISTRAL_API_KEY`, `SAMBANOVA_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_NIM_API_KEY`), settled L2 `HIT-L2` timing, and 6h cron runtime verification remain pending for M4.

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

# 4. Python training & serving unittest suites
PYTHONPATH=training/src python3 -B -m unittest discover -s training/tests -v
PYTHONPATH=serving python3 -B -m unittest discover -s serving/tests -v

# 5. Apply remote migrations & redeploy Cloudflare Staging (requires ui/dist built & Wrangler auth)
cd worker
npx wrangler d1 migrations apply DB --remote --env staging
npx wrangler deploy --env staging
```

## Ranked Next Steps

1. **M4 — Production Hardening, CI/CD & Live GPU/Telemetry Credentials:** Provision Cloudflare `production` D1/Vectorize bindings and free-tier teacher + Langfuse/Grafana Cloud secrets, execute real RTX 5060 QLoRA + Modal L4 BF16-LoRA/DPO + `vllm serve` GPU Snapshot & CF BYO-LoRA runs, add `.github/workflows/` CI/Eval Regression Gate and `ops/` k6 load tests + alert rules, and drill Runbooks (`docs/08`).
