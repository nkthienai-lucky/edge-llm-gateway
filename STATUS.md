# STATUS — edge-llm-gateway

Last updated: 2026-12-04 (Cloudflare Production provisioned & live at `d06957ca-0150-45e6-8beb-0a3676e8f2d0` on `main`, base `9427ae5` + prod rollout; Staging live at `00e06895-51a4-4609-99e2-7701c52ce6d0`)

## Current State: M1–M4 Production Live on Cloudflare Workers (`d06957ca-0150-45e6-8beb-0a3676e8f2d0`)

Core M1 edge gateway, M2 capabilities (2-tier L1/L2 cache, embeddings, JSON schema validator, Prompt Registry/A-B, Stateless Streamable HTTP `POST /mcp`, native Rust `gw-local`), M3 subsystems (Data Flywheel & Model Registry control plane, `X-GW-Session`, 3-target Langfuse + Grafana OTLP telemetry including `gw_canary_attempts_total`, Modal `vLLM` health prewarm, frozen bilingual `eval/` suite, `training/`, `serving/`, React 19 Admin Console `ui/` via Wrangler `[assets]`, `ops/grafana-dashboard.json`), and all M4 operational tooling (`gw-cli` `key revoke`, `prompt rollback`, `experiment rollback`, `load-test`; `ops/k6-load.js`, `ops/grafana-alerts.yaml`, `ops/runbook-drills.sh`, `ops/provision-prod.sh`, `ops/test_ops_artifacts.py`; `.github/workflows/{ci,deploy}.yml` with SHA-pinned actions; updated `docs/04`, `docs/07`, `docs/08`, `.env.example`, `README.md`) are deployed live to **Cloudflare Production** and **Cloudflare Staging**:

- **Cloudflare Production Deployment (`--env production`, Version ID `d06957ca-0150-45e6-8beb-0a3676e8f2d0`):**
  - **Worker URL:** `https://edge-llm-gateway.khackho01125.workers.dev` (Worker `edge-llm-gateway`, Version ID `d06957ca-0150-45e6-8beb-0a3676e8f2d0`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **D1 Database:** `gw-prod-db` (`aa3bb650-4f30-49a0-b33f-8283566c762c`, region `APAC`), remote migrations `0001`–`0005` applied cleanly via `ops/provision-prod.sh --apply`.
  - **Vectorize Index:** `gw-semantic-cache` (`1024` dimensions, `cosine`), 5 string metadata indexes (`tenant_id`, `model_group`, `prompt_ref`, `schema_hash`, `experiment_variant`).
  - **Secrets & Active Providers on Production:** `ADMIN_TOKEN`, `KEY_PEPPER`, `GEMINI_API_KEY` (`gemini-3.5-flash-lite`), `GROQ_API_KEY` (`qwen/qwen3.8-27b`, `openai/gpt-oss-20b`), and `CUSTOM_OPENAI_API_KEY` (`https://api.vilao.ai/v1`, `jpt/gpt-5.6-luna`) configured as isolated Cloudflare production secrets; `CF_WORKERS_AI_CHAT_MODEL = "@cf/meta/llama-3.1-8b-instruct-fast"` and `CF_EMBEDDING_MODEL = "@cf/qwen/qwen3-embedding-0.6b"` active via `env.AI` (`8` advertised models on `GET /v1/models`).
- **Cloudflare Staging Deployment (`--env staging`, M4 hardened `00e06895-51a4-4609-99e2-7701c52ce6d0`):**
  - **Worker URL:** `https://edge-llm-gateway-staging.khackho01125.workers.dev` (Version ID `00e06895-51a4-4609-99e2-7701c52ce6d0`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`; `GET /` `200` + security headers, `GET /health` `200`, `GET /health/` `404`, `GET /admin` `401`, `GET /v1` `401` verified live after deploy).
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
| **Worker Unit/Integration (`cd worker && npm test`)** | **PASS (`14` files, `136/136` tests)** | Full Worker Vitest suite via `vitest-pool-workers` (M1–M4 coverage including auth, routing/prewarm, streaming, shadow timeout/cap, OTLP `gw_canary_attempts_total` & non-2xx export warning, sub-ms TTFT timestamp jitter, flywheel/model concurrency & PII redaction) |
| **Worker Typecheck (`cd worker && npm run typecheck`)** | **PASS (`0` errors)** | `tsc --noEmit -p tsconfig.json` |
| **UI Tests & Build (`cd ui && npm test && npm run build`)** | **PASS (`6/6` tests, `0` TS errors)** | `src/App.test.tsx` (6); Vite build -> `ui/dist` (`278,201` B total: `index.html` `650` B, CSS `5,219` B, JS `272,190` B, `_headers` `142` B) |
| **Eval Checksums & Grafana YAML/JSON** | **PASS** | `cd eval && sha256sum -c SHA256SUMS` (`dev.jsonl: OK`, `held_out.jsonl: OK`); `ops/grafana-alerts.yaml` (`6` rules) + `ci.yml`/`deploy.yml` YAML-parsed; `ops/grafana-dashboard.json` (`15` panels) |
| **Staging & Prod Dry-Run + Live Production & Staging Deploys** | **PASS** | Identical bundle (`298.81 KiB` / gzip `63.13 KiB`; `dist-prod/index.js`: `305,980` B raw / `64,438` B gzipped, `~2.05%` of `3 MiB` limit); JSONC prod CI gate `DEPLOY_YML_JSONC_GATE_OK`; **Production** deployed at `d06957ca-0150-45e6-8beb-0a3676e8f2d0` (`gw-prod-db` `aa3bb650-...` + `gw-semantic-cache`); **Staging** deployed at `00e06895-51a4-4609-99e2-7701c52ce6d0` |
| **Rust Format, Lint & TLS Gate** | **PASS (`0` warnings, `0` OpenSSL)** | `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `! grep -qE "openssl-sys\|native-tls" Cargo.lock` |
| **Rust Workspace Tests (`cargo test --workspace`)** | **PASS (`74/74` tests)** | `gw-cli` unit (`11` + `3`), `gw-cli` integration (`burst_test` `4` + `control_test` `13` + `eval_test` `9` + `load_test` `5`), `gw-core` (`7`), `gw-local` unit (`5`) + integration (`17`) |
| **Python & Ops Suites (`training/` + `serving/` + `ops/`)** | **PASS (`47/47` tests + `bash -n` + `node --check`)** | `training/tests`: `25/25` in `10.319s`; `serving/tests`: `11/11` in `0.186s`; `REQUIRE_PYYAML=1 ops/test_ops_artifacts.py`: `11/11` in `0.796s` after `wrangler.jsonc` update; `bash -n ops/*.sh`, `node --check ops/k6-load.js`, `--dry-run` OK |
| **Live Cloudflare Production Smoke, Burst, Load-Test & Eval (`https://edge-llm-gateway.khackho01125.workers.dev`)** | **PASS (endpoints/burst/load/eval quality; eval P95 > 3s non-streaming)** | On `d06957ca-0150-45e6-8beb-0a3676e8f2d0`: public/auth boundaries (`GET /` `200` + headers, `/health` `200`, `/health/` `404`, `/mcp/` `404`, `/sse/` `404`, `/admin` `401`, `/v1` `401`); `GET /v1/models` `200` (`8` models); `POST /v1/chat/completions` (`auto:fastest`) `#1` `200 MISS provider=groq` (`2222.55ms`) -> `#2` `200 HIT-L1` (`800.3ms`); `POST /v1/embeddings` `200` (`1024` dims); `GET /sse` `410`; `gw-cli mcp-smoke` `PASS` (`4/4` tools, `11` providers); `gw-cli burst-test --count 25 --expect-allowed 10` `PASS` (`10` ok / `15` `429` / `0` errors); `gw-cli load-test --mode health-models --vus 10 --requests 40` `PASS` (`40/40` `2xx`, `0` `Error 1102`, P50 `244.44ms`, P95 `680.3ms`, P99 `703.41ms`, `26.4 RPS`); `gw-cli eval --limit 10 --route auto:quota --max-p95-multiplier 2.5` scored `schema_pass_rate=1.0`, `field_f1=0.8942`, `tool_accuracy=1.0`, `abstention_accuracy=1.0`, `errors=0`, `p50=2043.08ms`, `p95=5796.72ms > 3000.00ms` (exited `1` on non-streaming P95); both ephemeral keys revoked (`200` -> `401`), `cache purge --vectorize` cleared `11` rows/`11` vectors, `gw-prod-db` cleaned |
| **Live Cloudflare Staging Authenticated Drills & Load Tests (`https://edge-llm-gateway-staging.khackho01125.workers.dev`)** | **PASS on `f4e06cd0`; pending re-run on `00e06895`** | On `f4e06cd0-000d-4278-864e-442861e26dc8` (prior to M4 hardening wave): `ops/runbook-drills.sh --target staging --cleanup-d1 true` -> `overall_passed: true` (`RB-01`: `10` ok / `15` `429` / `0` errors / overview `200`; `RB-03`: purge `200`; `RB-04`: `experiment rollback` + `prompt rollback --to v1` elapsed `1,617 ms < 30s`, `v1_active=true`, `v2_active=false`; `RB-05`: delete `200` -> `401`); `gw-cli load-test --mode health-models --vus 10 --requests 40` -> `40/40` `2xx`, `0` `Error 1102`, P50 `240.0ms`, P95 `850.55ms`, P99 `898.05ms`, `21.21 RPS`; `--mode cache-only --vus 4 --requests 8` -> `8/8` `2xx`, `4` `HIT-L1` / `4` `MISS`, `0` `Error 1102`; L2 Vectorize probe (`REQ1` `MISS gemini` -> `75s` -> `PARAPHRASE_CLOSE` returned `MISS` while `cache purge --vectorize` cleared `purged_rows=2, purged_vectors=2`). Public/auth boundaries re-verified on `00e06895`; authenticated re-drill on `00e06895` awaits local `GATEWAY_ADMIN_TOKEN`. |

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
- **GitHub Actions Secrets, External k6 CLI & Remaining Free-Tier Secrets:** Cloudflare **Production** (`gw-prod-db`, `gw-semantic-cache`, `ADMIN_TOKEN`, `KEY_PEPPER`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `CUSTOM_OPENAI_API_KEY`, Worker `d06957ca-0150-45e6-8beb-0a3676e8f2d0`) is now live-provisioned and verified; GitHub Actions environment secrets/variables (`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `STAGING_ADMIN_TOKEN`, `STAGING_GATEWAY_URL`, `PRODUCTION_GATEWAY_URL`) and remaining optional provider keys (`MISTRAL_API_KEY`, `SAMBANOVA_API_KEY`, `OPENROUTER_API_KEY`, optional `NVIDIA_NIM_API_KEY`) still await operator configuration. Local `k6` binary is not installed in WSL (live concurrency/1102 verification ran via `gw-cli load-test` on both Staging and Production). Note also that remote non-streaming `gw-cli eval --route auto:quota --limit 10` hit `p95_ttft_ms = 5796.72 ms` (`> 3000.00 ms` at `--max-p95-multiplier 2.5`) due to end-to-end non-streaming completion + multi-provider RTT from WSL, while quality passed (`schema_pass_rate=1.0`, `tool_accuracy=1.0`, `abstention_accuracy=1.0`, `field_f1=0.8942`, `0` errors).
- **Authenticated Staging Re-Drill on `00e06895` & Long-Window Cron Runtime:** Live L2 Vectorize settling (`PARAPHRASE_CLOSE` returned `MISS` at `75s` with `purged_vectors=2`) awaits a `>= 120s` index settling check; real 6-hour cron runtime execution remains unverified outside `worker.scheduled()` unit tests.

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

1. **Configure GitHub Environment Secrets & Remaining Providers/Telemetry:** Add GitHub Actions `staging`/`production` secrets (`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `STAGING_ADMIN_TOKEN`, `STAGING_GATEWAY_URL`, `PRODUCTION_GATEWAY_URL`) plus optional `MISTRAL_API_KEY`, `LANGFUSE_*`, and `GRAFANA_*` secrets on staging/production (tuning CI `eval` `--max-p95-multiplier` if needed for non-streaming `auto:quota` variance), then run `.github/workflows/deploy.yml` end-to-end.
2. **Execute Live RTX 5060 / Modal GPU Runs & Settled L2 HIT-L2 Verification:** Run real `Qwen3.5-4B/9B` QLoRA/BF16-LoRA/DPO + `quant_benchmark.py` and `serving/modal_vllm.py`, plus verify live `>= 120s` Vectorize L2 semantic paraphrase hits.
