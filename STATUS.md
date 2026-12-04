# STATUS — edge-llm-gateway

Last updated: 2026-12-04 (M1–M4 implemented on branch `feat/m4-production-cicd-drills` at code commit `a8d2a37`; M1–M3 live-deployed & M4-drilled on Cloudflare Staging `f4e06cd0-000d-4278-864e-442861e26dc8`)

## Current State: M1–M4 Implemented & Staging-Drilled (Live Production Provisioning & Remote Secrets Pending)

Core M1 edge gateway, M2 capabilities (2-tier L1/L2 cache, embeddings, JSON schema validator, Prompt Registry/A-B, Stateless Streamable HTTP `POST /mcp`, native Rust `gw-local`), M3 subsystems (Data Flywheel & Model Registry control plane, `X-GW-Session`, 3-target Langfuse + Grafana OTLP telemetry, Modal `vLLM` health prewarm, frozen bilingual `eval/` suite, `training/`, `serving/`, React 19 Admin Console `ui/` via Wrangler `[assets]`, `ops/grafana-dashboard.json`), and all M4 operational tooling (`gw-cli` `prompt rollback`, `experiment rollback`, `load-test`; `ops/k6-load.js`, `ops/grafana-alerts.yaml`, `ops/runbook-drills.sh`, `ops/provision-prod.sh`, `ops/test_ops_artifacts.py`; `.github/workflows/{ci,deploy}.yml`; updated `docs/08-RUNBOOKS-AND-INCIDENTS.md`) are implemented at commit `a8d2a37`, verified across all 5 offline suites, and verified via live Runbook drills & Rust load tests on Cloudflare Staging (`f4e06cd0-000d-4278-864e-442861e26dc8`):

- **Cloudflare Staging Deployment (`--env staging`, M3 hardened commit `8390a9b`):**
  - **Worker URL:** `https://edge-llm-gateway-staging.khackho01125.workers.dev` (Version ID `f4e06cd0-000d-4278-864e-442861e26dc8`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **Admin Console SPA (`/`):** Served directly from `ui/dist` via Wrangler `[assets]` (`not_found_handling: "single-page-application"`, `run_worker_first` for `/v1`, `/v1/*`, `/mcp`, `/mcp/`, `/sse`, `/sse/`, `/admin`, `/admin/*`, `/health`, `/health/`), including `ui/public/_headers` security headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Content-Security-Policy: frame-ancestors 'none'`).
  - **D1 Database:** `gw-staging-db` (`fd6a6184-0d24-474c-854c-f7a37d0f0388`, region `APAC`), remote migrations `0001`–`0005` applied (`0005_m3_flywheel_registry.sql` added `abstention_accuracy` and `teacher_field_f1` to `model_versions`). Note: `m2-smoke-prompt@v1` created during M2 staging verification remains in D1 `prompts` (can now be deactivated via `PATCH /admin/prompts/:id` `{ "is_active": false }`).
  - **Vectorize Index:** `gw-semantic-cache-staging` (`1024` dimensions, `cosine`), 5 string metadata indexes (`tenant_id`, `model_group`, `prompt_ref`, `schema_hash`, `experiment_variant`).
  - **Secrets & Active Providers on Staging:** `ADMIN_TOKEN`, `KEY_PEPPER`, `GEMINI_API_KEY` (`gemini-3.5-flash-lite`), and `CUSTOM_OPENAI_API_KEY` (`https://api.vilao.ai/v1`, `jpt/gpt-5.6-luna`) configured as Cloudflare staging secrets; `CF_WORKERS_AI_CHAT_MODEL = "@cf/meta/llama-3.1-8b-instruct-fast"` and `CF_EMBEDDING_MODEL = "@cf/qwen/qwen3-embedding-0.6b"` active via `env.AI`.
- **Cloudflare Worker (`worker/`):**
  - **M1–M2 Core:** Fail-closed `503`/`401`-before-`404`/`405`, HMAC-SHA256 Virtual Keys, atomic conditional D1 RPM/RPD/TPM/shadow-budget rate limiting, Late-2026 Smart Router + atomic `provider_health`, OpenAI-normalized JSON/SSE pass-through & failover, `POST /v1/embeddings`, L1 Exact Cache + L2 Vectorize Semantic Cache, JSON Schema validator, Prompt Registry + A/B/Canary/Shadow, `POST /admin/cache/purge`, and Stateless `POST /mcp`.
  - **M3 Additions:** `PATCH /admin/prompts/:id` (immutable template, `is_active` toggle only), `/admin/flywheel/samples`, `PATCH /admin/flywheel/samples/:id`, `GET /admin/flywheel/export` (PII-scrubbed NDJSON), `POST /admin/feedback`, `GET / POST /admin/models`, `PATCH /admin/models/:id` (Promotion Gate enforcing `schema_pass_rate >= 0.95`, `field_f1 >= 0.90 * teacher_field_f1`, `abstention_accuracy >= 0.90`, `p95_ttft_ms <= 1200`), `X-GW-Session` validation, `ctx.waitUntil` Langfuse Batch Ingestion + Grafana OTLP HTTP/JSON (`llmops.ts`), and `auto:distilled` / `auto:quota` Modal health prewarm (`router.ts`).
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

## Verified Measurements & Test Results (Checked 2026-12-04)

| Check | Result | Observed Details |
|---|---|---|
| **Worker Unit/Integration (`cd worker && npm test`)** | **PASS (`14` files, `133/133` tests)** | Full Worker Vitest suite via `vitest-pool-workers` (includes M1–M3 coverage across auth, routing/prewarm, streaming, shadow timeout/cap, LLMOps failover attribution, flywheel/model concurrency & PII redaction) |
| **Worker Typecheck (`cd worker && npm run typecheck`)** | **PASS (`0` errors)** | `tsc --noEmit -p tsconfig.json` |
| **UI Tests & Build (`cd ui && npm test && npm run build`)** | **PASS (`6/6` tests, `0` TS errors)** | `src/App.test.tsx` (6); Vite build -> `ui/dist` (`278,201` B total: `index.html` `650` B, CSS `5,219` B, JS `272,190` B, `_headers` `142` B) |
| **Eval Checksums & Grafana JSON** | **PASS** | `cd eval && sha256sum -c SHA256SUMS` (`dev.jsonl: OK`, `held_out.jsonl: OK`); `ops/grafana-dashboard.json` valid JSON (`15` panels) |
| **Staging Dry-Run & Live Deploy (`npx wrangler deploy --env staging`)** | **PASS** | Total Upload `296.76 KiB` / gzip `62.66 KiB`; `dist/index.js`: `303,884` B raw / `63,974` B gzipped via `gzip -c` (`~2.03%` of Cloudflare Free `3 MiB` limit); `0005_m3_flywheel_registry.sql` applied (`3` cmds in `1.13ms`); `Version ID: f4e06cd0-000d-4278-864e-442861e26dc8` |
| **Rust Format, Lint & TLS Gate** | **PASS (`0` warnings, `0` OpenSSL)** | `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `! grep -qE "openssl-sys\|native-tls" Cargo.lock` |
| **Rust Workspace Tests (`cargo test --workspace`)** | **PASS (`68/68` tests)** | `gw-cli` unit (`9` + `3`), `gw-cli` integration (`burst_test` `4` + `control_test` `11` + `eval_test` `9` + `load_test` `4`), `gw-core` (`7`), `gw-local` unit (`5`) + integration (`16`) |
| **Python & Ops Suites (`training/` + `serving/` + `ops/`)** | **PASS (`45/45` tests + `bash -n`)** | `training/tests`: `25/25` in `8.857s`; `serving/tests`: `11/11` in `0.191s`; `ops/test_ops_artifacts.py`: `9/9` in `0.083s`; `bash -n ops/runbook-drills.sh ops/provision-prod.sh` + `--dry-run` OK |
| **Live Cloudflare Staging M3–M4 Drills & Load Tests (`https://edge-llm-gateway-staging.khackho01125.workers.dev`)** | **PASS (verified & cleaned up)** | On `f4e06cd0-000d-4278-864e-442861e26dc8`: `ops/runbook-drills.sh --target staging --cleanup-d1 true` -> `overall_passed: true` (`RB-01`: `10` ok / `15` `429` / `0` errors / overview `200`; `RB-03`: purge `200`; `RB-04`: `experiment rollback` + `prompt rollback --to v1` elapsed `1,617 ms < 30s`, `v1_active=true`, `v2_active=false`; `RB-05`: delete `200` -> `401`); `gw-cli load-test --mode health-models --vus 10 --requests 40` -> `40/40` `2xx`, `0` `Error 1102`, P50 `240.0ms`, P95 `850.55ms`, P99 `898.05ms`, `21.21 RPS`; `--mode cache-only --vus 4 --requests 8` -> `8/8` `2xx`, `4` `HIT-L1` / `4` `MISS`, `0` `Error 1102`; L2 Vectorize probe (`REQ1` `MISS gemini` -> `75s` -> `PARAPHRASE_CLOSE` returned `MISS` while `cache purge --vectorize` cleared `purged_rows=2, purged_vectors=2`) |

## Verified Local Environment & Hardware (Checked 2026-12-03)

| Thành phần | Giá trị đo thực tế | Ghi chú cho triển khai |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, CUDA `13.3`) | QLoRA 4-bit `Qwen3.5-4B` (`~5–6 GB` VRAM), inference `NVFP4` / `Dynamic 2.0 GGUF`, hybrid `--n-cpu-moe` cho `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` |
| **CPU / RAM / Disk** | `Intel Core i7-10700` (`8C/16T`), `23 GiB` RAM (`12 GiB` available), `767 GB` trống | Đủ giữ MoE experts + `0.93 GB` BF16 embedding cho `llama-server b12611+` và chạy `gw-local` Axum |
| **Rust Toolchain** | `rustc 1.100.0`, `cargo 1.100.0`, target `wasm32-unknown-unknown`, `worker-build 0.9.0` | Không có `libssl-dev` / `sudo` trong WSL → bắt buộc dùng `rustls` |
| **Node / Python** | `node v22.23.5`, `npm 10.9.9`, `python3` (`3.14`) | Đủ chạy Worker TS, React UI, Vitest, và stdlib `unittest` training/serving suites |

## Open / Unverified

- **Real GPU Training & Quantization Run (Local RTX 5060 & Modal L4):** `training/` scripts and `serving/` Modal/CF BYO-LoRA specs passed offline unit tests (`36/36`) and dry-run spec checks, but actual local RTX 5060 QLoRA/GGUF weights training (`Qwen3.5-4B`) and real `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6` teacher synthesis have not been executed on live GPU weights yet.
- **Live Modal `vllm serve` GPU Container & CF BYO-LoRA Adapter Deploy:** `MODAL_VLLM_BASE_URL`, `MODAL_VLLM_AUTH_TOKEN`, `CF_BYO_LORA_ID`, `CF_ACCOUNT_ID`, and `CF_API_TOKEN` are not yet provisioned on staging, so live Modal `~12s` GPU Memory Snapshot wakeups and live `0 ms` BYO-LoRA inference remain unverified end-to-end.
- **Live Langfuse Cloud & Grafana Cloud Ingestion:** `llmops.ts` 3-target telemetry passed offline Worker tests, but live `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` and `GRAFANA_INSTANCE_ID`/`GRAFANA_API_TOKEN` secrets are not yet configured on staging, so live ingestion into Langfuse/Grafana Cloud awaits credentials.
- **M4 Production Provisioning, GitHub Secrets & External k6 CLI Run:** `production` D1/Vectorize IDs in `worker/wrangler.jsonc` still hold `production-placeholder-database-id` pending operator run of `bash ops/provision-prod.sh --apply` + `wrangler secret put --env production` and setting GitHub Actions environment secrets/variables (`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `STAGING_ADMIN_TOKEN`, `STAGING_GATEWAY_URL`, `PRODUCTION_GATEWAY_URL`). Local `k6` binary is not installed in WSL (syntax of `ops/k6-load.js` verified via Node ESM `--check`, while live concurrency/1102 verification on staging ran via `gw-cli load-test`). Live L2 Vectorize settling (`PARAPHRASE_CLOSE` returned `MISS` at `75s` with `purged_vectors=2`) also awaits a >2m index settling window or threshold tuning evaluation (`0.96`).
- **Remaining Free-Tier Provider Secrets & Long-Window Cron Runtime:** `GROQ_API_KEY`, `MISTRAL_API_KEY`, `SAMBANOVA_API_KEY`, `OPENROUTER_API_KEY`, and optional `NVIDIA_NIM_API_KEY` are not yet provisioned on staging; real 6-hour cron runtime execution remains unverified outside `worker.scheduled()` unit tests.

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

# 4. Python training, serving & ops unittest suites + shell syntax checks
PYTHONPATH=training/src python3 -B -m unittest discover -s training/tests -v
PYTHONPATH=serving python3 -B -m unittest discover -s serving/tests -v
python3 -B -m unittest discover -s ops -v
bash -n ops/runbook-drills.sh ops/provision-prod.sh

# 5. Live Runbook drills & Rust load-test on Staging (requires GATEWAY_ADMIN_TOKEN)
bash ops/runbook-drills.sh --target staging --cleanup-d1 true
cargo run -p gw-cli -- load-test --url https://edge-llm-gateway-staging.khackho01125.workers.dev --api-key "$GATEWAY_API_KEY" --mode health-models --vus 10 --requests 40

# 6. Apply remote migrations & redeploy Cloudflare Staging (requires ui/dist built & Wrangler auth)
cd worker
npx wrangler d1 migrations apply DB --remote --env staging
npx wrangler deploy --env staging
```

## Ranked Next Steps

1. **Provision Cloudflare Production & GitHub Environment Secrets:** Run `bash ops/provision-prod.sh --apply`, replace `production-placeholder-database-id` in `worker/wrangler.jsonc`, add remaining provider/telemetry secrets (`GROQ_API_KEY`, `MISTRAL_API_KEY`, `LANGFUSE_*`, `GRAFANA_*`), configure GitHub `staging`/`production` secrets, and promote via `.github/workflows/deploy.yml` (`deploy_production=true`).
2. **Execute Live RTX 5060 / Modal GPU Runs & Settled L2 HIT-L2 Verification:** Run real `Qwen3.5-4B/9B` QLoRA/BF16-LoRA/DPO + `quant_benchmark.py` and `serving/modal_vllm.py`, plus re-test L2 semantic paraphrase after `>= 120s` Vectorize index settling.
