# STATUS — edge-llm-gateway

Last updated: 2026-12-03 (M1 — Core Edge Gateway Complete, Local & Offline Verified; `HEAD` `eecb497` + Task 8 `/v1/models` rate-limit fix & `cargo fmt` pending commit)

## Current State: M1 Complete (Local & Offline Verified; Live Cloudflare Provisioning Pending)

Core M1 edge gateway (`worker/`) and Rust control-plane/CLI workspace (`crates/gw-core`, `crates/gw-cli`) are implemented and verified locally:

- **Cloudflare Worker (`worker/`):** Pure-TypeScript gateway targeting `placement: { region: "gcp:asia-southeast1" }`, D1 migrations `0001`–`0004` (`11` tables, `ten_default` seeded), HMAC-SHA256 Virtual Key management (`/admin/keys`), atomic D1 `db.batch()` RPM/RPD/TPM/shadow-budget rate limiting, Late-2026 multi-LLM router (`auto:fastest`, `auto:smart`, `auto:quota`, `auto:distilled`, `explicit`) with D1 circuit breaker, zero-buffer SSE UTF-8/CRLF-safe pass-through & failover with SSRF/redirect/body-secret redaction, `ctx.waitUntil` telemetry (`request_logs`, `hourly_rollups`), `GET /v1/models`, `GET /admin/overview`, and `GET /admin/logs`.
- **Rust Workspace (`crates/`):**
  - `gw-core`: NFKC + deterministic JSON canonical cache key SHA-256 (`test-vectors/canonical-cache-vectors.json` parity with TypeScript `worker/src/canonical.ts`) and Vietnamese-safe PII scrubber.
  - `gw-cli`: Pure-`rustls` CLI (`health`, `key create`, `burst-test`) with zero `openssl-sys` or `native-tls` dependencies in `Cargo.lock`.

## Verified Measurements & Test Results (Checked 2026-12-03)

| Check | Result | Observed Details |
|---|---|---|
| **Worker Unit/Integration (`cd worker && npm test`)** | **PASS (`6` files, `51/51` tests)** | `canonical.test.ts` (3), `health-and-gate.test.ts` (5), `ratelimit.test.ts` (5), `auth-keys.test.ts` (6), `router-breaker.test.ts` (17), `chat-stream-failover.test.ts` (15) via `vitest-pool-workers` |
| **Worker Typecheck (`cd worker && npm run typecheck`)** | **PASS (`0` errors)** | `tsc --noEmit -p tsconfig.json` |
| **Staging Dry-Run & Bundle (`npx wrangler deploy --dry-run --env staging --outdir dist`)** | **PASS** | Wrangler upload report: `90.51 KiB` raw / `21.35 KiB` gzip (`worker/dist/index.js`: `92,684` bytes raw, `21,808` bytes via `gzip -c`), well under Cloudflare Free `3 MiB` (`3,145,728` bytes) limit |
| **Rust Format & Lint (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`)** | **PASS (`0` warnings)** | `gw-core` and `gw-cli` clean |
| **Rust Tests (`cargo test --workspace`)** | **PASS (`14/14` tests)** | `gw-cli` unit (`4` + `3`), `gw-cli` integration (`4`), `gw-core` vector/PII integration (`3`) |
| **TLS Dependency Gate (`! grep -qE "openssl-sys\|native-tls" Cargo.lock`)** | **PASS (`0` matches)** | Pure `rustls` verified |
| **Local E2E (`wrangler dev --config wrangler.test.jsonc --port 18787` + D1 `--local` + `gw-cli`)** | **PASS (exit `0`)** | `gw-cli health` -> `{"status":"ok","region":"asia-southeast1"}`; `gw-cli key create --rpm 5 --rpd 500` -> `201 Created`; `gw-cli burst-test --count 15 --expect-allowed 5 --path /v1/models --method GET` -> `total=15 ok=5 (expected=5) rate_limited(429)=10 other_errors=0 p50=1061.65ms p95=1062.16ms` |

## Verified Local Environment & Hardware (Checked 2026-12-03)

| Thành phần | Giá trị đo thực tế | Ghi chú cho triển khai |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, CUDA `13.3`) | QLoRA 4-bit `Qwen3.5-4B` (`~5–6 GB` VRAM), inference `NVFP4` / `Dynamic 2.0 GGUF`, hybrid `--n-cpu-moe` cho `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` |
| **CPU / RAM / Disk** | `Intel Core i7-10700` (`8C/16T`), `23 GiB` RAM (`12 GiB` available), `767 GB` trống | Đủ giữ MoE experts + `0.93 GB` BF16 embedding cho `llama-server b12611+` và chạy `gw-local` Axum |
| **Rust Toolchain** | `rustc 1.100.0`, `cargo 1.100.0`, target `wasm32-unknown-unknown`, `worker-build 0.9.0` | Không có `libssl-dev` / `sudo` trong WSL → bắt buộc dùng `rustls` |
| **Node / Python** | `node v22.23.5`, `npm 10.9.9`, `python3` | Đủ chạy Worker TS, React UI, Vitest, và training pipeline |

## Open / Unverified

- **Live Cloudflare Deployment & Secrets:** `worker/wrangler.jsonc` still holds placeholder `database_id` values (`staging-placeholder-database-id`, `production-placeholder-database-id`); D1 databases, Vectorize indexes, Workers AI BYO-LoRA, and `wrangler secret` provider API keys have not yet been provisioned or deployed to Cloudflare.
- **Live Upstream & Edge CPU Telemetry:** M1 chat completions, streaming failover, and circuit breaker paths were verified against mocked `fetch` in `vitest-pool-workers`; real provider latency and Cloudflare PoP `asia-southeast1` CPU ms remain unmeasured until live staging deployment.
- **M2–M4 Components:** L1/L2 cache, Prompt Registry + A/B split, Stateless `POST /mcp`, `crates/gw-local`, `ui/`, `training/`, and GitHub Actions Eval Gate are not yet implemented.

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
