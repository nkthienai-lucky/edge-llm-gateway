# STATUS — edge-llm-gateway

Last updated: 2026-12-04 (Hardened M1+M2 deployed & live-verified on Cloudflare Staging `622cc006-f3f7-4e08-a93c-20140d9bc8e6` from `main` code commit `dfc92a0`; M3 planned)

## Current State: M1 + M2 Hardened & Live on Cloudflare Staging (Production & M3–M4 Pending)

Core M1 edge gateway plus all M2 capabilities (`worker/` L1/L2 cache, embeddings, JSON schema validator, Prompt Registry & A/B/Canary/Shadow experiments, Stateless Streamable HTTP `POST /mcp`, cache purge; `crates/gw-core`; `crates/gw-cli`; and native Rust `crates/gw-local` Axum server) are implemented, hardened against the 3-agent M1+M2 security/parity audit (`850dfd3` + `dfc92a0`), verified offline (`107/107` Worker, `40/40` Rust), and redeployed live to Cloudflare Staging (`622cc006-f3f7-4e08-a93c-20140d9bc8e6`):

- **Cloudflare Staging Deployment (`--env staging`, hardened `dfc92a0`):**
  - **Worker URL:** `https://edge-llm-gateway-staging.khackho01125.workers.dev` (Version ID `622cc006-f3f7-4e08-a93c-20140d9bc8e6`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **D1 Database:** `gw-staging-db` (`fd6a6184-0d24-474c-854c-f7a37d0f0388`, region `APAC`), remote migrations `0001`–`0004` applied (`11` tables, `ten_default` verified). Note: `m2-smoke-prompt@v1` created during M2 staging verification remains in D1 `prompts` (no prompt delete endpoint exists).
  - **Vectorize Index:** `gw-semantic-cache-staging` (`1024` dimensions, `cosine`), 5 string metadata indexes created (`tenant_id`, `model_group`, `prompt_ref`, `schema_hash`, `experiment_variant`).
  - **Secrets & Active Providers on Staging:** `ADMIN_TOKEN`, `KEY_PEPPER`, `GEMINI_API_KEY` (`gemini-3.5-flash-lite` via AI Studio OpenAI-compat), and `CUSTOM_OPENAI_API_KEY` (`CUSTOM_OPENAI_BASE_URL=https://api.vilao.ai/v1`, `CUSTOM_OPENAI_MODEL=jpt/gpt-5.6-luna`) configured as Cloudflare staging secrets (local tokens in `.env.staging`, gitignored); `CF_WORKERS_AI_CHAT_MODEL = "@cf/meta/llama-3.1-8b-instruct-fast"` and `CF_EMBEDDING_MODEL = "@cf/qwen/qwen3-embedding-0.6b"` active via `env.AI`.
- **Cloudflare Worker (`worker/`):**
  - **M1 Core:** Fail-closed `503 service_misconfigured` & `401`-before-`404`/`405`, HMAC-SHA256 Virtual Keys (`/admin/keys`), atomic conditional D1 RPM/RPD/TPM/shadow-budget rate limiting (zero RPD burn on `429`), Late-2026 tiered router + atomic SQL `provider_health`, OpenAI-normalized JSON/SSE pass-through & failover with SSRF/`redirect: "error"`/4 MiB cap/secret redaction, `ctx.waitUntil` telemetry, `GET /v1/models`, `GET /admin/overview`, `GET /admin/logs`, and bounded `scheduled()` cron retention.
  - **M2 Features:** `POST /v1/embeddings` (`embeddings.ts`), L1 Exact Cache in D1/Upstash (`cache.ts`), L2 Vectorize Semantic Cache (`semantic-cache.ts`, cosine `>= 0.96`, single-turn `>= 16` chars, isolated by `tenant_id`/`model_group`/`prompt_ref`/`schema_hash`/`experiment_variant`), JSON Schema validator (`schema-check.ts`), Prompt Registry + deterministic FNV-1a A/B & Canary/Shadow experiments (`prompts.ts`, `experiments.ts`, `admin-prompts.ts`), `POST /admin/cache/purge` with chunked Vectorize `deleteByIds` (`admin-cache.ts`), and Stateless Streamable HTTP `POST /mcp` (`mcp.ts`; `GET /sse` returns `410 Gone`).
- **Rust Workspace (`crates/`):**
  - `gw-core`: NFC + deterministic JSON canonical cache key SHA-256 (`test-vectors/canonical-cache-vectors.json` parity with `worker/src/canonical.ts`) and Vietnamese-safe PII scrubber.
  - `gw-cli`: Pure-`rustls` CLI (`health`, `key create`, `prompt push`, `prompt list`, `cache purge`, `mcp-smoke`, `burst-test`) with zero `openssl-sys` or `native-tls` dependencies in `Cargo.lock`.
  - `gw-local`: Offline-capable native Rust Axum gateway server backed by bundled SQLite (`LOCAL_MOCK_UPSTREAM`, Ollama, or `llama-server`), supporting `/health`, `/v1/models`, `/v1/chat/completions` (JSON + SSE + L1 exact cache), `/mcp` (`GET /mcp` -> `405`, `GET /sse` -> `410`), and `/admin/{keys,keys/:id,overview,logs,prompts,cache/purge}` with atomic SQLite rate limiting.

## Verified Measurements & Test Results (Checked 2026-12-04)

| Check | Result | Observed Details |
|---|---|---|
| **Worker Unit/Integration (`cd worker && npm test`)** | **PASS (`11` files, `107/107` tests)** | `canonical.test.ts` (4), `health-and-gate.test.ts` (7), `ratelimit.test.ts` (7), `auth-keys.test.ts` (6), `router-breaker.test.ts` (23), `chat-stream-failover.test.ts` (25), `embeddings-and-schema.test.ts` (6), `l1-cache-and-purge.test.ts` (8), `l2-semantic-cache.test.ts` (6), `prompts-and-experiments.test.ts` (10), `mcp.test.ts` (5) via `vitest-pool-workers` |
| **Worker Typecheck (`cd worker && npm run typecheck`)** | **PASS (`0` errors)** | `tsc --noEmit -p tsconfig.json` |
| **Staging Deploy & Dry-Run (`npx wrangler deploy --env staging`)** | **PASS** | Uploaded `224.03 KiB` raw / `48.64 KiB` gzip (`dist/index.js`: `229,411` B raw / `49,653` B gzipped via `gzip -c`), `Version ID: 622cc006-f3f7-4e08-a93c-20140d9bc8e6`, `~1.55%` of Cloudflare Free `3 MiB` (`3,145,728` B) limit |
| **Rust Format & Lint (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`)** | **PASS (`0` warnings)** | `gw-core`, `gw-cli`, and `gw-local` clean |
| **Rust Tests (`cargo test --workspace`)** | **PASS (`40/40` tests)** | `gw-cli` unit (`4` + `3`), `gw-cli` integration (`burst_test` `4` + `control_test` `6`), `gw-core` (`6`), `gw-local` unit (`4`) + integration (`13`) |
| **TLS Dependency Gate (`! grep -qE "openssl-sys\|native-tls" Cargo.lock`)** | **PASS (`0` matches)** | Pure `rustls` verified |
| **Local `gw-local` Live E2E (`127.0.0.1:18788`, `LOCAL_MOCK_UPSTREAM=true`, M2 baseline snapshot)** | **PASS (exit `0`)** | Ran prior to final offline hardening fixes (`dfc92a0`; hardened `gw-local` behaviors verified by `13` Rust integration tests): `gw-cli health` -> `200 {"region":"local","status":"ok"}`; `POST /v1/chat/completions` (`temperature: 0`, `stream: false`) #1 `200` `X-GW-Cache-Status: MISS` (`X-GW-Provider: local-mock`) -> #2 `200` `X-GW-Cache-Status: HIT-L1` (`X-GW-Provider: cache`); `gw-cli mcp-smoke` -> `PASS` (`initialize=ok`, `initialized=202`, `tools/list=4/4`, `gateway_provider_status=ok`, `providers=1`); `gw-cli burst-test --count 15 --expect-allowed 5 --path /v1/models --method GET` -> `PASS` (`ok=5`, `429=10`, `other_errors=0`, `p50=3.98ms`, `p95=4.66ms`) |
| **Live Cloudflare Staging M2 E2E (`https://edge-llm-gateway-staging.khackho01125.workers.dev`)** | **PASS (exit `0`)** | Verified live on hardened `622cc006-f3f7-4e08-a93c-20140d9bc8e6`: `gw-cli health` -> `200 {"status":"ok","region":"asia-southeast1"}`; `POST /v1/embeddings` (`@cf/qwen/qwen3-embedding-0.6b`) -> `200` (`dims=1024`, `total_tokens=13`); `POST /v1/chat/completions` (`workers-ai:@cf/meta/llama-3.1-8b-instruct-fast`, `temperature: 0`, `stream: false`) #1 `200` `X-GW-Cache-Status: MISS` (`X-GW-Provider: workers-ai`) -> #2 `200` `X-GW-Cache-Status: HIT-L1` (`X-GW-Provider: cache`); `gw-cli mcp-smoke` -> `PASS` (`initialize=ok`, `initialized=202`, `tools/list=4/4`, `gateway_provider_status=ok`, `providers=11`); `gw-cli cache purge --vectorize` -> `purged_rows=1, purged_vectors=1`; `DELETE /admin/keys/...` -> `200` + subsequent `GET /v1/models` -> `401` (prior snapshot `ed96072b-d904-4ba5-bb18-dad7a09268a9` also verified `POST /admin/prompts` -> `201` + `X-GW-Prompt: m2-smoke-prompt` -> `200` and Vectorize `purged_vectors=3`) |

## Verified Local Environment & Hardware (Checked 2026-12-03)

| Thành phần | Giá trị đo thực tế | Ghi chú cho triển khai |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, CUDA `13.3`) | QLoRA 4-bit `Qwen3.5-4B` (`~5–6 GB` VRAM), inference `NVFP4` / `Dynamic 2.0 GGUF`, hybrid `--n-cpu-moe` cho `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` |
| **CPU / RAM / Disk** | `Intel Core i7-10700` (`8C/16T`), `23 GiB` RAM (`12 GiB` available), `767 GB` trống | Đủ giữ MoE experts + `0.93 GB` BF16 embedding cho `llama-server b12611+` và chạy `gw-local` Axum |
| **Rust Toolchain** | `rustc 1.100.0`, `cargo 1.100.0`, target `wasm32-unknown-unknown`, `worker-build 0.9.0` | Không có `libssl-dev` / `sudo` trong WSL → bắt buộc dùng `rustls` |
| **Node / Python** | `node v22.23.5`, `npm 10.9.9`, `python3` | Đủ chạy Worker TS, React UI, Vitest, và training pipeline |

## Open / Unverified

- **Remaining Free-Tier Provider Secrets & Production Provisioning:** `GROQ_API_KEY`, `MISTRAL_API_KEY`, `SAMBANOVA_API_KEY`, `OPENROUTER_API_KEY`, and optional `NVIDIA_NIM_API_KEY` are not yet added to `staging`; `production` still holds `production-placeholder-database-id` in `worker/wrangler.jsonc`.
- **Live L2 `HIT-L2` Settling, Edge CPU ms & Cron Schedule Runtime:** Live staging verified L2 Vectorize upserts (`purged_vectors=3` on `cache purge --vectorize`), while an immediate 5-second paraphrase returned `MISS` because Vectorize async indexing takes ~1–2 minutes to become queryable; live `HIT-L2` after index settling, Cloudflare PoP `asia-southeast1` per-request CPU ms, and real 6-hour cron execution (`scheduled()`) await longer-window live observation.
- **Prompt Deactivation/Delete Admin Endpoint:** `POST /admin/prompts` creates immutable versions and `GET /admin/prompts` lists them, but no `PATCH`/`DELETE /admin/prompts` route exists yet (so `m2-smoke-prompt@v1` remains active on staging).
- **M3–M4 Components:** `eval/`, `training/`, `ui/`, `ops/`, and `.github/workflows/` (Data Flywheel Curator, QLoRA/BF16-LoRA/DPO, `NVFP4`/`GGUF`/`AWQ`, CF BYO-LoRA + Modal `vLLM + XGrammar + GPU Snapshots`, Langfuse + Grafana OTLP, Admin UI, and GitHub Actions Eval Gate) are not yet implemented.

## How to Re-test & Dry-Run Locally

```bash
# 1. Worker tests, typecheck, and staging bundle dry-run
cd worker
npm test && npm run typecheck
npx wrangler deploy --dry-run --env staging --outdir dist
wc -c dist/index.js && gzip -c dist/index.js | wc -c

# 2. Rust formatting, lint, tests, and OpenSSL exclusion
cd ..
export PATH="$HOME/.cargo/bin:$PATH"
cargo fmt --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
! grep -qE "openssl-sys|native-tls" Cargo.lock

# 3. Local native gw-local server + gw-cli M2 smoke & burst test
TMP_DB=$(mktemp /tmp/gw-local-smoke.XXXXXX.db)
LOCAL_MOCK_UPSTREAM=true ADMIN_TOKEN=local-m2-admin-token KEY_PEPPER=local-m2-pepper-0123456789abcdef \
  cargo run -p gw-local -- --listen 127.0.0.1:18788 --sqlite-path "$TMP_DB"
# (In another shell)
cargo run -p gw-cli -- health --url http://127.0.0.1:18788
RAW_KEY=$(cargo run -q -p gw-cli -- key create --url http://127.0.0.1:18788 --admin-token local-m2-admin-token --name m2-smoke --rpm 20 --rpd 500 --allowed-routes auto:fastest,explicit | python3 -c 'import sys,json; print(json.load(sys.stdin)["raw_key"])')
cargo run -p gw-cli -- mcp-smoke --url http://127.0.0.1:18788 --api-key "$RAW_KEY"
BURST_KEY=$(cargo run -q -p gw-cli -- key create --url http://127.0.0.1:18788 --admin-token local-m2-admin-token --name m2-burst --rpm 5 --rpd 500 --allowed-routes auto:fastest,explicit | python3 -c 'import sys,json; print(json.load(sys.stdin)["raw_key"])')
cargo run -p gw-cli -- burst-test --url http://127.0.0.1:18788 --api-key "$BURST_KEY" --count 15 --expect-allowed 5 --path /v1/models --method GET

# 4. Apply remote migrations & redeploy Cloudflare Staging (requires CLOUDFLARE_API_TOKEN)
cd worker
npx wrangler d1 migrations apply DB --remote --env staging
npx wrangler deploy --env staging
```

## Ranked Next Steps

1. **M3 — Flywheel, QLoRA/DPO, Quantization, Serving & LLMOps:** Build frozen bilingual/Vietnamese JSON & Tool datasets (`eval/`), run domain distillation/quantization benchmarks (`training/` on RTX 5060 & Modal L4), deploy BYO-LoRA / Modal `vLLM --enable-lora`, and integrate Langfuse + Grafana OTLP + Admin UI (`ui/`).
2. **M4 — Production Hardening & CI/CD:** Provision Cloudflare `production` D1/Vectorize bindings and free-tier provider secrets, verify settled Vectorize `HIT-L2`, measure live PoP `asia-southeast1` CPU/TTFT, enable GitHub Actions Eval Gate (`.github/workflows/`), run k6/Rust load tests (`ops/`), and drill Runbooks.
