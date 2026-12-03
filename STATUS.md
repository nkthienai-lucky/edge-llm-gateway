# STATUS — edge-llm-gateway

Last updated: 2026-12-03 (M1 — Live Cloudflare Staging Deployed & Verified; Post-Staging Adversarial Audit + Fix Wave Complete)

## Current State: M1 Live on Cloudflare Staging (`workers-ai` Active; Production & M2–M4 Pending)

Core M1 edge gateway (`worker/`), shared parity vectors (`test-vectors/`), and Rust control-plane/CLI workspace (`crates/gw-core`, `crates/gw-cli`) are implemented, audited, and live on Cloudflare Staging:

- **Cloudflare Staging Deployment (`--env staging`):**
  - **Worker URL:** `https://edge-llm-gateway-staging.khackho01125.workers.dev` (Version ID `e81055b3-3fa1-4c30-b3cc-25e09f6d9cc8`, `placement: { "region": "gcp:asia-southeast1" }`, cron trigger `0 */6 * * *` -> `scheduled()`).
  - **D1 Database:** `gw-staging-db` (`fd6a6184-0d24-474c-854c-f7a37d0f0388`, region `APAC`), remote migrations `0001`–`0004` applied (`11` tables, `ten_default` verified).
  - **Vectorize Index:** `gw-semantic-cache-staging` (`1024` dimensions, `cosine`), 5 string metadata indexes created (`tenant_id`, `model_group`, `prompt_ref`, `schema_hash`, `experiment_variant`).
  - **Secrets & Models:** `ADMIN_TOKEN` and `KEY_PEPPER` configured as Cloudflare staging secrets (local `.env.staging`, gitignored); default `CF_WORKERS_AI_CHAT_MODEL = "@cf/meta/llama-3.1-8b-instruct-fast"` active via `env.AI`.
- **Cloudflare Worker (`worker/`):** Pure-TypeScript gateway enforcing fail-closed `503 service_misconfigured` & `401`-before-`404`/`405`, HMAC-SHA256 Virtual Keys (`/admin/keys`), atomic conditional D1 RPM/RPD/TPM/shadow-budget rate limiting (zero RPD burn on `429`), Late-2026 tiered router (`auto:fastest`, `auto:smart`, `auto:quota`, `auto:distilled`, `explicit`) with atomic SQL `provider_health` (`daily_requests`, `daily_tokens`, EWMA TTFT, monotonic `OPEN` cooldowns), OpenAI-normalized Workers AI JSON/SSE pass-through & failover with SSRF/`redirect: "error"`/4 MiB cap/secret redaction, `ctx.waitUntil` telemetry, `GET /v1/models`, `GET /admin/overview` (bounded TTFT percentile scan), `GET /admin/logs`, and bounded `scheduled()` cron retention + Vectorize L2 purge hook.
- **Rust Workspace (`crates/`):**
  - `gw-core`: NFC + deterministic JSON canonical cache key SHA-256 (`test-vectors/canonical-cache-vectors.json` parity with `worker/src/canonical.ts`) and Vietnamese-safe PII scrubber (incl. Gemini `AIza...`, NVIDIA NIM `nvapi-...`, Hugging Face `hf_...`, and 3-3-4/4-3-3 VN phones).
  - `gw-cli`: Pure-`rustls` CLI (`health`, `key create`, `burst-test`) with zero `openssl-sys` or `native-tls` dependencies in `Cargo.lock`.

## Verified Measurements & Test Results (Checked 2026-12-03)

| Check | Result | Observed Details |
|---|---|---|
| **Worker Unit/Integration (`cd worker && npm test`)** | **PASS (`6` files, `61/61` tests)** | `canonical.test.ts` (3), `health-and-gate.test.ts` (6), `ratelimit.test.ts` (5), `auth-keys.test.ts` (6), `router-breaker.test.ts` (22), `chat-stream-failover.test.ts` (19) via `vitest-pool-workers` |
| **Worker Typecheck (`cd worker && npm run typecheck`)** | **PASS (`0` errors)** | `tsc --noEmit -p tsconfig.json` |
| **Staging Dry-Run & Bundle (`npx wrangler deploy --dry-run --env staging --outdir dist`)** | **PASS** | Wrangler upload report: `97.97 KiB` raw / `22.74 KiB` gzip (`worker/dist/index.js`: `100,324` bytes raw, `23,226` bytes via `gzip -c`), `< 0.8%` of Cloudflare Free `3 MiB` (`3,145,728` bytes) limit |
| **Rust Format & Lint (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`)** | **PASS (`0` warnings)** | `gw-core` and `gw-cli` clean |
| **Rust Tests (`cargo test --workspace`)** | **PASS (`15/15` tests)** | `gw-cli` unit (`4` + `3`), `gw-cli` integration (`4`), `gw-core` vector/PII integration (`4`) |
| **TLS Dependency Gate (`! grep -qE "openssl-sys\|native-tls" Cargo.lock`)** | **PASS (`0` matches)** | Pure `rustls` verified |
| **Live Cloudflare Staging (`https://edge-llm-gateway-staging.khackho01125.workers.dev`)** | **PASS (exit `0`)** | `gw-cli health` -> `200 {"status":"ok","region":"asia-southeast1"}`; `5/5` unauth & bad-key checks -> `401` before `404`; `gw-cli burst-test --count 15 --expect-allowed 5 --path /v1/models --method GET` -> `ok=5 rate_limited(429)=10 other_errors=0 p50=708.21ms p95=767.58ms`; Workers AI non-stream (`200`, `"Đáp án là 4."`, `total_tokens=62`) + SSE stream (`200`, `12` frames, uniform `id`/`model`, `cf_keys=[]`, `after_stop_choices=0`, `total_tokens=63`, `[DONE]`); `/admin/overview` -> `daily_requests=4`, `daily_tokens=125`, `ewma_ttft_ms=427.48`; smoke keys revoked (`200`) & re-checked (`401`) |
| **Adversarial & Scoped Audit (`pro` + `flash`)** | **PASS (after Fix Wave)** | Initial `pro` live-staging audit (`7f42d003`): `0` Critical, `8` Important -> all `8` + `3` security minors fixed, re-deployed live (`e81055b3`), and verified `11/11 ADDRESSED, 0 Critical/Important breakage` by `flash` re-reviewer (`25a8b1d5`) |

## Verified Local Environment & Hardware (Checked 2026-12-03)

| Thành phần | Giá trị đo thực tế | Ghi chú cho triển khai |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, CUDA `13.3`) | QLoRA 4-bit `Qwen3.5-4B` (`~5–6 GB` VRAM), inference `NVFP4` / `Dynamic 2.0 GGUF`, hybrid `--n-cpu-moe` cho `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` |
| **CPU / RAM / Disk** | `Intel Core i7-10700` (`8C/16T`), `23 GiB` RAM (`12 GiB` available), `767 GB` trống | Đủ giữ MoE experts + `0.93 GB` BF16 embedding cho `llama-server b12611+` và chạy `gw-local` Axum |
| **Rust Toolchain** | `rustc 1.100.0`, `cargo 1.100.0`, target `wasm32-unknown-unknown`, `worker-build 0.9.0` | Không có `libssl-dev` / `sudo` trong WSL → bắt buộc dùng `rustls` |
| **Node / Python** | `node v22.23.5`, `npm 10.9.9`, `python3` | Đủ chạy Worker TS, React UI, Vitest, và training pipeline |

## Open / Unverified

- **Third-Party Teacher Secrets on Staging & Production Provisioning:** Third-party free-tier API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `SAMBANOVA_API_KEY`, `OPENROUTER_API_KEY`, optional `NVIDIA_NIM_API_KEY`) have not yet been added to `staging` via `wrangler secret put --env staging`, so cross-provider upstream failover has only been exercised offline against mocked `fetch`. `production` still holds `production-placeholder-database-id` in `worker/wrangler.jsonc`.
- **Cloudflare Edge CPU ms & Cron Schedule Runtime:** Cloudflare PoP `asia-southeast1` per-request CPU ms and real 6-hour cron execution (`scheduled()`) await live Cloudflare Dashboard / `wrangler tail` observation under sustained multi-provider traffic (`scheduled()` itself was verified locally against D1 + mocked `VEC`).
- **M2–M4 Components & M2 Audit Carryovers:** L1/L2 cache, Prompt Registry + A/B split, Stateless `POST /mcp`, `crates/gw-local`, `ui/`, `training/`, and GitHub Actions Eval Gate are not yet implemented; when wiring M2 Vectorize L2 cache, align `scheduled()` Vectorize `deleteByIds` limit (`500` -> chunked `5000` + LRU evictions) and Workers AI non-streaming failover `totalMs`/`releaseLock()`.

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

# 3. Local wrangler dev + gw-cli burst test
cd worker && npx wrangler d1 migrations apply DB --local --config wrangler.test.jsonc
npx wrangler dev --config wrangler.test.jsonc --port 18787 --var ADMIN_TOKEN:local-m1-admin-token --var KEY_PEPPER:local-m1-pepper-0123456789abcdef
# (In another shell)
cargo run -p gw-cli -- health --url http://127.0.0.1:18787
RAW_KEY=$(cargo run -q -p gw-cli -- key create --url http://127.0.0.1:18787 --admin-token local-m1-admin-token --name m1-burst-key --rpm 5 --rpd 500 | python3 -c 'import sys,json; print(json.load(sys.stdin)["raw_key"])')
cargo run -p gw-cli -- burst-test --url http://127.0.0.1:18787 --api-key "$RAW_KEY" --count 15 --expect-allowed 5 --path /v1/models --method GET
```

## Ranked Next Steps

1. **M2 — 2-Tier Cache, Prompts, MCP & Local Axum:** Implement L1 D1 Exact Cache (`exact_cache`) + L2 Vectorize Semantic Cache (`@cf/qwen/qwen3-embedding-0.6b`), Prompt Registry + A/B split, Stateless `POST /mcp`, and `crates/gw-local`.
2. **M3 — Flywheel, QLoRA/DPO, Quantization, Serving & LLMOps:** Run domain JSON Extraction/Tool-Calling benchmark (RTX 5060 & Modal L4), deploy BYO-LoRA / Modal `vLLM --enable-lora`, and integrate Langfuse + Grafana OTLP + Admin UI.
3. **M4 — Production Hardening & CI/CD:** Provision Cloudflare `staging`/`production` bindings and secrets, measure live PoP `asia-southeast1` CPU/TTFT, enable GitHub Actions Eval Gate, run k6/Rust load tests, and drill Runbooks.
