# LESSONS — edge-llm-gateway

Append-only log. Format mỗi mục: ngày, phân loại (`SUCCESS` / `WARNING` / `FAILURE`), chuyện gì xảy ra, vì sao, lần sau làm gì.

---

## 2026-12-03 WARNING: Rust/WASM (`workers-rs`) vượt trần 10 ms CPU của Cloudflare Workers Free

- **What happened:** Tham chiếu phép đo thực tế từ dự án tiền nhiệm (`knowledge-assistant/LESSONS.md`) cho thấy request path viết bằng `workers-rs` tiêu tốn `20 ms` median / `31 ms` p90 CPU (ngay cả bản Rust tối ưu vẫn mất `17.5 ms`), trong khi TypeScript thuần chỉ mất `5 ms` median / `9 ms` max.
- **Why:** Chi phí khởi tạo WASM isolate và marshaling FFI giữa JS runtime và WASM ăn hết ngân sách `10 ms` CPU hard cap của gói Workers Free.
- **Next time:** Dùng **TypeScript thuần** cho toàn bộ Cloudflare Edge Hot Path (`worker/`) nhằm giữ CPU `<5 ms`; dùng **Rust (`crates/`)** cho Control Plane CLI, local native Axum server, Eval Regression Runner, Burst Load Tester và Flywheel Curator. (Xem [ADR-001](docs/adr/ADR-001-dual-language-edge-ts-rust-control-plane.md).)

## 2026-12-03 WARNING: `caches.default` là silent no-op trên `*.workers.dev` và KV Free bị nghẽn `1,000 writes/ngày`

- **What happened:** Khảo sát giới hạn Cloudflare Workers Free cho thấy `caches.default.match()`/`put()` âm thầm không lưu cache (luôn MISS) nếu Worker chỉ chạy trên subdomain `*.workers.dev` mà chưa gắn Custom Domain; đồng thời Workers KV Free giới hạn chỉ `1,000 writes/ngày`.
- **Why:** Cache API truyền thống gắn với Cloudflare Zone của Custom Domain, còn KV tối ưu read-heavy nên quota ghi miễn phí rất thấp.
- **Next time:** Dùng bảng **D1 `exact_cache`** (`100k writes/ngày`, `5M reads/ngày`) làm L1 Exact Cache mặc định (và tùy chọn **Upstash Redis Free** `500k cmds/tháng`), tuyệt đối không dựa vào `caches.default` trên `workers.dev`. (Xem [ADR-002](docs/adr/ADR-002-d1-exact-cache-and-optional-upstash.md).)

## 2026-12-03 WARNING: Cloudflare Rate Limiting binding không chặn được concurrent burst

- **What happened:** Kết quả kiểm thử burst thực tế từ dự án tiền nhiệm (`vision-assistant/LESSONS.md`) ghi nhận 12 request song song (giới hạn 6/phút) và 300 request song song (giới hạn 120/phút) đều lọt qua Rate Limiting binding mà không bị `429`.
- **Why:** Cơ chế đồng bộ bộ đếm phân tán của Rate Limiting binding có độ trễ nhất quán cuối cùng (eventual consistency), không khóa chặt được burst đồng thời trong cùng tích tắc.
- **Next time:** Triển khai rate limit bằng **atomic SQLite counter trên D1** (`INSERT ... ON CONFLICT DO UPDATE RETURNING count`) hoặc Upstash Redis atomic `INCR/EXPIRE`, và luôn kiểm chứng bằng bài **Rust concurrent burst test** thực tế. (Xem [ADR-003](docs/adr/ADR-003-atomic-d1-rate-limiting.md).)

## 2026-12-03 WARNING: Google Gemini API trả HTTP 400 từ Cloudflare Hong Kong colo

- **What happened:** Kinh nghiệm vận hành thực tế (`knowledge-assistant/worker/wrangler.jsonc`) cho thấy các request đi ra từ Cloudflare PoP Hong Kong tới Gemini API đều bị Google từ chối với HTTP 400, trong khi chạy tại Singapore hoạt động bình thường.
- **Why:** Ràng buộc vùng địa lý từ phía Google AI Studio đối với dải IP/PoP Hong Kong.
- **Next time:** Bắt buộc cấu hình `"placement": { "region": "gcp:asia-southeast1" }` trong mọi môi trường `staging` và `production` của `wrangler.jsonc`.

## 2026-12-03 WARNING: Cloudflare Workers AI BYO-LoRA bắt buộc unquantized weights và `model_type`

- **What happened:** Tra cứu đặc tả Workers AI BYO-LoRA (2026) cho thấy adapter phải ở dạng **không lượng tử hóa (unquantized)**, rank `r <= 32`, kích thước `<300 MB`, đúng tên file `adapter_model.safetensors` + `adapter_config.json` có trường `model_type` tường minh (`"gemma"`, `"mistral"`, `"llama"`).
- **Why:** Workers AI dùng kernel Punica tải nhiều LoRA lên cùng 1 base model unquantized dùng chung trên GPU của Cloudflare; file quantized hoặc thiếu `model_type` sẽ bị từ chối khi upload.
- **Next time:** Tách rõ **2 artifact đầu ra** từ pipeline QLoRA: (1) LoRA adapter unquantized `r<=32` cho Cloudflare Workers AI BYO-LoRA (`0 ms` cold start), và (2) bản merged quantized (`GGUF`/`AWQ`) cho RTX 5060 local và Modal `vLLM`. (Xem [ADR-004](docs/adr/ADR-004-dual-student-serving-byo-lora-and-modal-vllm.md).)

## 2026-12-03 WARNING: WSL thiếu `libssl-dev` và `sudo` — cấm dùng `native-tls` trong Rust

- **What happened:** Trong môi trường WSL hiện tại, `worker-build` từng lỗi biên dịch khi kéo theo phụ thuộc OpenSSL hệ thống (`native-tls`) vì không có `libssl-dev` và không có quyền `sudo`.
- **Why:** Các crate HTTP/TLS mặc định dùng `openssl-sys` sẽ fail khi không có header C của OpenSSL.
- **Next time:** Mọi crate Rust trong `crates/` (`reqwest`, `tokio-tungstenite`, `sqlx`, v.v.) bắt buộc bật feature `rustls-tls` / `rustls` và tắt `default-features` nếu có `native-tls`.

## 2026-12-03 WARNING: `ai` binding khiến `vitest-pool-workers` mở remote session khi chạy test

- **What happened:** Ghi nhận từ `knowledge-assistant/LESSONS.md`: nếu cấu hình Wrangler dùng cho test có `"ai": { "binding": "AI" }`, `vitest-pool-workers` sẽ cố kết nối `api.cloudflare.com` lúc khởi tạo và fail trong môi trường offline.
- **Why:** Workers AI binding luôn đòi remote preview session trong Miniflare/workerd.
- **Next time:** Duy trì file `worker/wrangler.test.jsonc` riêng không khai báo `ai` binding và inject mock/fake cho `AI`/`VEC` trong unit test; đồng thời ghim `compatibility_date` khớp phiên bản `workerd` đã cài.

## 2026-12-03 WARNING: Thay đổi lớn mặt bằng Free-Tier Cloud cuối 2026 (Cerebras, GitHub Models, Groq, Gemini)

- **What happened:** Kiểm chứng trực tiếp các API free tháng 12/2026 cho thấy: (1) **Cerebras** bỏ free tier thường trực, chuyển sang `$5` trial 30 ngày đòi thẻ; (2) **GitHub Models** đóng cửa vĩnh viễn ngày `2026-07-30`; (3) **GroqCloud** gỡ `llama-3.3-70b-versatile` và `llama-3.1-8b-instant`, chuyển sang `qwen/qwen3.8-27b` và `openai/gpt-oss-120b`/`20b` với trần `8,000 TPM` nhưng **miễn tính token trong cached prompt prefix**; (4) **Google Gemini** deprecate `gemini-2.5-flash` từ `2026-12-01` để chuyển sang `gemini-3.5-flash-lite` và `gemini-3.8-flash`.
- **Why:** Các hãng tái phân bổ năng lực phần cứng sang thế hệ model cuối 2026 và siết điều khoản free-tier.
- **Next time:** Dùng pool free đứng sẵn gồm **Groq + Gemini 3.5/3.8 + Mistral + SambaNova + OpenRouter `:free` + Workers AI**, cấu hình model ID qua env var chứ không hardcode, và đặt system prompt tĩnh ở đầu để ăn Groq prompt caching. (Xem [ADR-006](docs/adr/ADR-006-late-2026-standing-free-provider-pool-and-model-selection.md).)

## 2026-12-03 WARNING: `NVIDIA NIM` free tier chỉ dành cho thử nghiệm phi thương mại

- **What happened:** Tra cứu điều khoản `build.nvidia.com` cho thấy gói Developer Prototyping miễn phí (`~40 RPM`) chỉ cho phép đánh giá/thử nghiệm phi thương mại.
- **Why:** Vi phạm điều khoản nếu chuyển trực tiếp sang tenant trả phí thương mại.
- **Next time:** Gắn flag `X-Commercial-Safe: true` (hoặc `tenant.plan == 'pro'`) để Router tự động bỏ qua `nvidia-nim` khi chạy traffic thương mại.

## 2026-12-03 WARNING: Lưu ý huấn luyện `Qwen3.5` 4-bit trên RTX 5060 `8 GB` & Tối ưu Modal `vLLM`

- **What happened:** Tài liệu Unsloth (2026) ghi nhận train `Qwen3.5` bằng QLoRA 4-bit có thể phát sinh sai số quant cao hơn bình thường, và bản BF16 LoRA (`~10 GB` cho `4B`) hoặc DPO/GRPO (`~12–18 GB`) đều vượt `8,151 MiB` VRAM của `RTX 5060`. Đồng thời, Modal **GPU Memory Snapshots** (`enable_gpu_snapshot=True` + `vllm serve --enable-sleep-mode`) cắt cold start xuống `~12s` (từ `~118s`).
- **Why:** Kiến trúc hybrid của `Qwen3.5` nhạy với sai số 4-bit khi backprop và DPO cần giữ đồng thời policy + reference model.
- **Next time:** Dùng `RTX 5060` cho QLoRA `Qwen3.5-4B` thử nghiệm nhanh và inference `Dynamic NVFP4` / `Unsloth Dynamic 2.0 GGUF`; chạy bản release **BF16 LoRA + DPO/GRPO** trên **Modal L4 (`24 GB`, `$30/mo` free)** và phục vụ qua `vLLM V1 + XGrammar + GPU Memory Snapshots`.

## 2026-12-03 SUCCESS: `Inkling-2-Mini-GSQ-RCO-GGUF` và `@cf/qwen/qwen3-embedding-0.6b`

- **What happened:** Kiểm chứng Hugging Face & Cloudflare catalog cho thấy `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` (`IQ3_S`, `3.50 bpw`, `10.50 GB` GPU + `0.93 GB` CPU RAM) đạt `99.2%` điểm base `26.07B` MoE và chạy hybrid được trên `RTX 5060 + 23 GiB RAM` với `llama-server b12611+` (`--n-cpu-moe 4 --spec-type draft-dspark`); còn `@cf/qwen/qwen3-embedding-0.6b` (`1024d`, `32k` ctx) chỉ tốn `~1,075 Neurons / 1M tokens` (~`9.3M` tokens/ngày free).
- **Why:** Mixed-precision GSQ-RCO giữ attention/output ở bit cao còn MoE experts có thể offload sang RAM; `qwen3-embedding-0.6b` khớp chuẩn `1024` dims của Vectorize với chi phí Neuron cực thấp.
- **Next time:** Đặt `@cf/qwen/qwen3-embedding-0.6b` làm embedding mặc định cho L2 Semantic Cache và `/v1/embeddings`, và dùng `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` làm Private Zero-Quota Teacher trong pipeline distillation.

## 2026-12-03 FAILURE: `GET /v1/models` bypassed `checkAndIncrementRateLimit` in M1 E2E burst test (Fixed)

- **What happened:** During Task 8 live integration verification against `wrangler dev --config wrangler.test.jsonc --port 18787`, running `gw-cli burst-test --count 15 --expect-allowed 5 --path /v1/models --method GET` against a key with `rpm_limit=5` returned `ok=15, rate_limited(429)=0` (`exit code 1`) instead of `ok=5, rate_limited=10`.
- **Why:** `handleChatCompletions` in `worker/src/chat.ts` invoked `checkAndIncrementRateLimit`, whereas `handleListModels` queried D1 `provider_health` without calling `checkAndIncrementRateLimit`.
- **Next time:** Enforce `checkAndIncrementRateLimit(env.DB, auth, 0, nowSec)` uniformly across every `/v1/*` and `/mcp` data-plane endpoint, add a Vitest concurrency test per endpoint (`GET /v1/models enforces atomic RPM rate limits`), and keep the live `wrangler dev` + `gw-cli burst-test` gate in every milestone.

## 2026-12-03 WARNING: `workerd` local test config must stay isolated from `fetch_redirect_error` and `ai`

- **What happened:** While `worker/wrangler.jsonc` enables `compatibility_flags: ["fetch_redirect_error"]` and `"ai": { "binding": "AI" }` for staging/production, local `workerd` (`1.20260310.1`) rejects `fetch_redirect_error` and `ai` triggers remote session setup in `vitest-pool-workers` and `wrangler dev` offline runs.
- **Why:** Local Miniflare/`workerd` runtime capabilities lag behind edge compatibility flags and Workers AI has no local GPU emulator.
- **Next time:** Always run offline tests and local `wrangler dev` smoke checks with `worker/wrangler.test.jsonc` (omitting `ai` and `fetch_redirect_error`), and additionally run `npx wrangler deploy --dry-run --env staging --outdir dist` so full staging config and bundle limits are still validated.

## 2026-12-03 SUCCESS: M1 Worker bundle stays at `21.35 KiB` gzipped with `51/51` TS + `14/14` Rust tests green

- **What happened:** Full M1 verification passed after fixing `/v1/models` rate limiting: `vitest` (`6` files, `51` tests), `tsc --noEmit` (`0` errors), staging dry-run bundle (`90.51 KiB` raw / `21.35 KiB` gzip; `worker/dist/index.js` = `92,684` B raw / `21,808` B gzipped via `gzip -c`, <1% of Cloudflare Free `3 MiB` cap), `cargo fmt --check` + `cargo clippy -- -D warnings` + `cargo test --workspace` (`14` tests, zero `openssl-sys`/`native-tls`), and live `wrangler dev` + `gw-cli burst-test` (`total=15, ok=5, rate_limited(429)=10, other_errors=0`).
- **Why:** Keeping the Cloudflare edge hot path in dependency-free TypeScript avoids WASM/bundle bloat while `crates/` handles canonical vector parity, PII scrubbing, and pure-`rustls` concurrent burst verification.
- **Next time:** Re-measure `gzip -c worker/dist/index.js | wc -c` and re-run the live `wrangler dev` + `gw-cli burst-test` gate after M2/M3 feature additions so bundle size and atomic rate limiting never regress.

## 2026-12-03 WARNING: M1 final-review hardening catches (400/422 breaker isolation, OPEN cooldown preservation, stream idle/cancel guards, NFC doc accuracy)

- **What happened:** Final code review of M1 caught four subtle edge-case bugs: (1) upstream `400`/`422` client payload rejections were pushed into `failedAttempts`, allowing 3 malformed client requests to trip the global `provider_health` circuit breaker to `OPEN`; (2) repeat/concurrent failures arriving while `effectiveState === "OPEN"` overwrote `cooldown_until = ts + 60` and `updated_at = ts`, shrinking `300s` backoff and breaking `cooldown_until - updated_at`; (3) non-streaming `idle_chunk_timeout` leaked the upstream reader without `cancel()` and was misclassified as `502 network_error` instead of `504 upstream_timeout`, while client-cancelled SSE streams hit an unguarded `streamController.close()`; and (4) `STATUS.md` cited `NFKC` instead of `NFC`.
- **Why:** Client `4xx` validation errors are tenant-scoped, `OPEN` cooldowns must be monotonic, Web Stream readers require explicit `cancel()` on timeout and `!cancelled` checks around `close()`, and documentation must match the implemented Unicode normalization (`NFC`).
- **Next time:** Never feed client `400`/`422` errors into global circuit-breaker state, preserve monotonic `OPEN` `cooldown_until`/`updated_at`, pair every stream timeout/cancel path with reader cancellation + controller state guards, and verify doc claims (`NFC`, bundle bytes, test counts) directly against code and command output (`57/57` TS, `15/15` Rust, `21.53 KiB` gzip).

## 2026-12-03 WARNING: Live Cloudflare Staging findings (Wrangler `(Y/n)` prompts, Workers AI hybrid SSE chunks, Neuron & D1 counter hygiene)

- **What happened:** First live provisioning & verification on Cloudflare Staging (`https://edge-llm-gateway-staging.khackho01125.workers.dev`, `gw-staging-db` in `APAC`, `placement.region = "gcp:asia-southeast1"` accepted on Free plan) worked cleanly (`5/15` burst pass at `p50=708ms`), AND combined with an adversarial `pro` audit exposed real runtime mismatches that offline mocks missed: (1) `wrangler d1 create` and `wrangler vectorize create` emit interactive `? Would you like Wrangler to add it on your behalf? › (Y/n)` prompts; (2) live Workers AI `@cf/meta/llama-3.1-8b-instruct-fast` emits hybrid SSE frames carrying *both* OpenAI `choices` and CF-only keys (`response`, `p`, `model: "...-fast-v2"`), plus a trailing `"response": ""` usage-only frame that `processSseFrame` turned into a post-`stop` `finish_reason: null` frame with a different `id`; (3) `provider_health.daily_tokens` stayed `0` on staging and JS read-modify-write could lose concurrent counters or regress `quota_day` across UTC midnight; (4) `workers-ai` (`421ms` EWMA) could outrank untouched primary free teachers and burn CF Free's `10,000 Neurons/day` budget (`~0.50` Neurons per 62-token chat call); and (5) `429` bursts incremented `rpd` in D1.
- **Why:** Upstream mocks modeled only simplified `{ response }` chunks rather than Workers AI's real hybrid OpenAI/legacy stream, `recordProviderOutcome` had no token argument or SQL monotonicity guard, fallback providers lacked tier separation, and RPM/RPD ran unconditionally in one batch.
- **Next time:** Re-normalize *all* Workers AI SSE/JSON frames to uniform `id`/`model` with `choices: []` on trailing usage summaries, update `provider_health` counters atomically in SQL (`quota_day < excluded.quota_day` monotonicity + `RETURNING *`), tier fallback/Neuron-shared providers below primary teachers, check conditional RPM before touching RPD, and test live staging again right after fixes (`61/61` TS, `15/15` Rust, live `daily_tokens=125`, `after_stop_choices=0`, `22.74 KiB` gzip).

## 2026-12-03 SUCCESS: Live multi-provider staging verification (`gemini` `AQ.` key + `custom-openai` Vilao + automatic failover)

- **What happened:** Added `custom-openai` (`CUSTOM_OPENAI_BASE_URL`, `CUSTOM_OPENAI_API_KEY`, `CUSTOM_OPENAI_MODEL`) and verified both real APIs on Cloudflare Staging (`38f157d9-3496-40ce-bc56-aff0fdfb4ba2`): (1) `AQ.` Gemini keys work directly with `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` (`Authorization: Bearer`) on `gemini-3.5-flash-lite` (`HTTP 200`, `798ms` non-stream, `1075ms` `auto:fastest`), whereas `aiplatform.googleapis.com` returned `403` without GCP API activation and `gemini-2.0-flash` / `gemini-2.5-flash*` returned `404` deprecated as documented; (2) Vilao `custom-openai` (`jpt/gpt-5.6-luna`) succeeded live on both non-stream (`1385ms`) and SSE (`1169ms`); (3) an `8000ms` TTFT timeout during explicit `gemini` SSE streaming automatically failed over to `custom-openai` (`1271ms` TTFT, `total_ms=9354ms`, `HTTP 200`); and (4) `auto:fastest` chose Tier-0 `gemini` (`500ms` default) ahead of `workers-ai` (`427ms`), confirming Tier-0 vs Tier-1 isolation works live.
- **Why:** Direct live probing prevented unnecessary Vertex Express translation code, validated late-2026 Gemini model IDs (`gemini-3.5-flash-lite`), and proved end-to-end failover across two live providers.
- **Next time:** Keep `AQ.` prefix in `gw-core` PII scrubbing regex (`RE_API_KEY`), keep generic `custom-openai` opt-in per env via `CUSTOM_OPENAI_*`, and rotate any API keys pasted into chat after live smoke verification.


## 2026-12-04 SUCCESS: M2 full verification offline, local `gw-local`, and live Cloudflare Staging (`46.21 KiB` gzipped)

- **What happened:** Completed full M2 verification across offline suites (`11` Worker test files `91/91`, `tsc --noEmit` `0` errors, `29/29` Rust workspace tests across `gw-core`/`gw-cli`/`gw-local` with `0` clippy warnings and zero `openssl-sys`/`native-tls`), local `gw-local` (`127.0.0.1:18788`, `LOCAL_MOCK_UPSTREAM=true`: L1 `MISS` -> `HIT-L1`, `mcp-smoke` 4/4 tools, `burst-test` `ok=5, 429=10, other_errors=0` at `p50=3.98ms`), and live Cloudflare Staging (`Version ID: ed96072b-d904-4ba5-bb18-dad7a09268a9`, `209.70 KiB` raw / `46.21 KiB` gzip, `~1.5%` of Cloudflare Free `3 MiB` cap): `/v1/embeddings` (`@cf/qwen/qwen3-embedding-0.6b`, `1024d`), Vietnamese L1 `MISS` -> `HIT-L1`, `POST /admin/prompts` (`m2-smoke-prompt@v1`) + `X-GW-Prompt` header resolution, `gw-cli mcp-smoke` (`providers=11`), `gw-cli cache purge --vectorize` (`purged_rows=3, purged_vectors=3`), and `DELETE /admin/keys/... -> 200` + subsequent `GET /v1/models -> 401`.
- **Why:** Keeping M2 features (`schema-check`, `embeddings`, 2-tier cache, prompts/experiments, stateless `/mcp`) in zero-dependency TypeScript kept the Worker bundle under `47 KiB` gzipped while Rust `gw-local` and `gw-cli` provide offline SQLite parity and automated E2E gates.
- **Next time:** Note two live staging nuances: (1) Vectorize L2 semantic cache upserts execute asynchronously (~1–2 minutes to become queryable, so a paraphrase sent `5s` after L1 store still returns `MISS` even though `cache purge --vectorize` confirms `purged_vectors=3` stored); (2) no `PATCH`/`DELETE /admin/prompts` route exists yet, so smoke prompts remain registered on staging unless cleaned up via SQL or a future M3 admin endpoint; also use a separate key or wait for the 60s window when running `gw-cli burst-test --expect-allowed 5` after other calls on the same key.

## 2026-12-04 WARNING: M2 whole-branch review catches (`502` embedding TPM/rollup leak, `prompt_ab` schema mismatch in `gateway_eval_prompt`, depth/null/test-mock gaps)

- **What happened:** Final whole-branch review caught two substantive edge-case bugs plus three small hardening gaps: (1) failed `502` `POST /v1/embeddings` passed `promptTokens: estTokens` into `writeTelemetryWaitUntil` and `writeTelemetryNow` called `recordActualTokens` without checking `record.ok`, burning virtual-key TPM quota and inflating `hourly_rollups.sum_tokens` on upstream outages; (2) `gateway_eval_prompt` validated `prompt_ab` output against the upfront `loadPromptBySpec(slug)` (`v2` latest) schema even when `executeChatPipeline` -> `resolvePromptAndExperiment` selected `control` (`v1`) with a different `json_schema`; and (3) `serializeDeterministicJson` lacked a recursion depth guard (`> 32`), `extractSingleTurnSemanticText` rejected explicit `tool_choice: null`, and `mcp_smoke_fails_cleanly_when_tools_missing_or_is_error_true` only exercised the missing-tools path without hitting `isError: true`.
- **Why:** Embeddings telemetry diverged from `/v1/chat/completions` (`promptTokens: 0` on error) and `telemetry.ts` lacked a defense-in-depth `record.ok` gate; `mcp.ts` pre-loaded `promptSpec` outside `executeChatPipeline` before A/B assignment occurred.
- **Next time:** Gate `recordActualTokens` on `record.ok` in `telemetry.ts` and zero `promptTokens` on failed responses; thread `onPromptResolved` from `executeChatPipeline` back to `gateway_eval_prompt` so schema validation always matches the actually evaluated variant; guard recursive JSON normalizers at depth `> 32`; treat `tool_choice: null` identically to `undefined`; and verify offline suite after final fixes (`11` Worker files `93/93`, `0` typecheck errors, dry-run `210.29 KiB` raw / `46.33 KiB` gzip, `29/29` Rust tests; note staging `ed96072b-d904-4ba5-bb18-dad7a09268a9` ran prior to these final offline fixes).

## 2026-12-04 SUCCESS: 3-agent M1+M2 post-merge audit hardening (`107/107` Worker, `40/40` Rust, `48.64 KiB` gzip)

- **What happened:** Executed a 3-agent parallel adversarial audit across `main` (`36d4fc5`) and fixed all `3` Critical (`gw-local` bare-model L1 cache collision, cached SSE `delta.tool_calls` missing `index`, unbounded non-2xx upstream error body reads) and `19` Important findings across `worker/` (`850dfd3`) and `crates/` (`dfc92a0`): added `MAX_CANONICAL_DEPTH`/`MAX_REDACT_DEPTH`, `1 MiB` `MAX_SSE_BUFFER_BYTES`, read-before-write rate-limit order (`0` RPM/RPD burn on TPM/budget rejections), streaming TPM token estimator fallback, unsampled `rate_limit_windows` `cost` tracking + pricing estimator, unified `redact.ts` + expanded `gw-core` `RE_API_KEY`, `:commercial` cache isolation + `json_object` `schema_hash` + extra parameter bypass, `buildDiagnosticHeaders` ByteString guard, HTTP 200 error payload guard, `sc_<48>` Vectorize ID cap + `topK: 5` stale-vector skip, `model_canary` JSON Schema Teacher fallback, decoupled `gw-local` SSE usage/circuit-breaker/TTFT+idle timeouts, and `gw-cli prompt list --include-inactive`. Offline suite grew cleanly to `11` Worker test files (`107/107`), `0` TS errors, `224.03 KiB` raw / `48.64 KiB` gzipped staging bundle (`229,411` / `49,653` B), `40/40` Rust tests, `0` clippy warnings, and `0` OpenSSL matches.
- **Why:** Post-merge cross-layer adversarial audits (security, Rust parity, spec conformance) caught subtle interactions that per-task reviews missed—notably non-2xx streaming RAM bounds, shared tier cache key leakage, and rate-limit burn ordering under load.
- **Next time:** Keep Edge and Rust cache-key/redaction/circuit-breaker parity invariants tested side-by-side (`107` TS + `40` Rust tests), mock `Date.now()` around clock-boundary rate-limit tests, and re-deploy `staging` when transitioning from M2 hardening into M3 (`622cc006-f3f7-4e08-a93c-20140d9bc8e6` deployed & smoke-verified live on `2026-12-04`).

## 2026-12-04 SUCCESS: Hardened M1+M2 live on Cloudflare Staging (`622cc006-f3f7-4e08-a93c-20140d9bc8e6`, `48.64 KiB` gzip)

- **What happened:** Redeployed hardened `main` (`dfc92a0`, `224.03 KiB` raw / `48.64 KiB` gzip) to Cloudflare Staging (`https://edge-llm-gateway-staging.khackho01125.workers.dev`, Version ID `622cc006-f3f7-4e08-a93c-20140d9bc8e6`) and verified live E2E (`gw-cli health` -> `200`, `/v1/embeddings` `1024d` -> `200`, Vietnamese chat `MISS` -> `HIT-L1`, `gw-cli mcp-smoke` `4/4` tools / `providers=11`, `gw-cli cache purge --vectorize` -> `purged_rows=1, purged_vectors=1`, and `DELETE /admin/keys/...` -> `200` / `GET /v1/models` -> `401`).
- **Why:** Deploying hardened `dfc92a0` immediately after audit verification ensures live staging matches the audited `main` branch (`850dfd3`/`dfc92a0`) ahead of M3 development.
- **Next time:** Drafted M3 implementation plan (`docs/superpowers/plans/2026-12-04-m3-flywheel-qlora-quant-llmops.md`, gitignored); keep staging re-deployed and smoke-tested with temporary keys + `--vectorize` cache cleanup on every milestone transition.

## 2026-12-04 WARNING: Python 3.14 environment lacks `pytest`/`modal` — keep `training/` & `serving/` stdlib `unittest`-clean

- **What happened:** The local Python `3.14` environment runs without third-party test runners or ML packages (`pytest`, `modal`, `httpx`, `torch`), so any top-level third-party import or pytest-only fixture would fail offline verification.
- **Why:** Training/serving packages target GPU/Modal containers (`pyproject.toml`), while local CI and offline dev need fast deterministic validation of leakage guards, schemas, CLI builders, and specs.
- **Next time:** Keep top-level modules in `training/` and `serving/` zero-third-party-import (lazy imports inside GPU/live functions), write tests with stdlib `unittest` (`test_zero_top_level_third_party_imports`), and run `PYTHONPATH=training/src python3 -B -m unittest discover -s training/tests -v` and `PYTHONPATH=serving python3 -B -m unittest discover -s serving/tests -v` (`28/28` total).

## 2026-12-04 WARNING: Wrangler `[assets]` dry-run/deploy requires `ui/dist` built first, and `wrangler.test.jsonc` must remain isolated

- **What happened:** Enabling `[assets]` (`"directory": "../ui/dist"`) in `worker/wrangler.jsonc` means `npx wrangler deploy --dry-run --env staging` and `wrangler deploy --env staging` fail if `ui/dist` has not been built first, while `worker/wrangler.test.jsonc` continues omitting `[assets]`, `ai`, and `fetch_redirect_error` so `vitest-pool-workers` runs offline (`14` files, `129/129`).
- **Why:** Wrangler validates the asset directory eagerly during config/bundle resolution, whereas `workerd` local test pool should not require frontend build artifacts or remote AI sessions.
- **Next time:** Always run `cd ui && npm test && npm run build` before `cd worker && npx wrangler deploy --dry-run --env staging --outdir dist` or live `wrangler deploy`, and clean `worker/dist` afterwards.

## 2026-12-04 WARNING: Modal `vllm serve` prewarm must be route-scoped with a `1.5s` `/health` probe

- **What happened:** Without route scoping and a short-lived warm cache, probing Modal on every request would add latency to teacher routes (`auto:fastest`), and cold Modal wakeups exceed Worker CPU/TTFT budgets unless handled separately.
- **Why:** Modal `vLLM` with GPU Memory Snapshots still needs `~12s` on cold wake (`503` while loading) and should only be prewarmed for `auto:distilled` or `auto:quota` routes.
- **Next time:** Keep `MODAL_HEALTH_PREWARM` scoped strictly to `auto:distilled` and `auto:quota` (`1,500 ms` probe timeout, `30,000 ms` warm-state cache TTL in `worker/src/router.ts`, and `1.5s` `probe_local_vllm_health` in `serving/modal_vllm.py`).

## 2026-12-04 SUCCESS: M3 full 4-stack verification & live Cloudflare Staging smoke (`3bfd54fe-015e-48cd-8bb8-f1f8a3856a6a`, `60.33 KiB` gzip)

- **What happened:** Verified all 4 stacks offline (`ui` `4/4` + `276,470` B `ui/dist`, `eval/SHA256SUMS` OK, `ops/grafana-dashboard.json` `15` panels valid, `worker` `14` files `129/129` + `0` TS errors + `61,583` B gzipped `dist/index.js`, Rust `48/48` + `0` clippy warnings + pure `rustls`, Python `training` `19/19` + `serving` `9/9`), applied D1 `0005_m3_flywheel_registry.sql`, deployed staging (`Version ID: 3bfd54fe-015e-48cd-8bb8-f1f8a3856a6a`, `284.94 KiB` / `60.33 KiB` gzip), and verified live M3 smoke (`GET /` `200` SPA, `X-GW-Session` `200` at `837ms`, `gw-cli eval --limit 5` `schema_pass_rate=1.0` / `field_f1=0.9464` / `errors=0`, `POST /admin/feedback` `200`, `gw-cli flywheel export` `1` NDJSON row, `gw-cli model register` `201` + `gw-cli model promote` gate rejection `HTTP 400`, plus full key/cache/D1 cleanup).
- **Why:** Note that `gw-cli eval --limit 5` measured end-to-end client-to-edge-to-Gemini latency (`p50=2200.15ms`, `p95=2588.8ms`), triggering the `baseline.json` `1.2 * 1200ms = 1440ms` latency regression gate (`exit=1`) even though schema/F1/tool/abstention hit `1.0`/`0.9464`/`1.0`/`1.0`.
- **Next time:** When running `gw-cli eval` from a remote client against `eval/baseline.json`, account for round-trip non-streaming generation time vs TTFT in `--max-p95-multiplier` or `baseline.json`, and run live GPU/Modal/Langfuse/Grafana verification once those M4 credentials are provisioned.

## 2026-12-04 SUCCESS: M3 whole-branch Pro audit fix pass (`130/130` Worker, `48/48` Rust, `5/5` UI, `28/28` Python)

- **What happened:** Resolved all 4 Important findings (`[I-1]` `POST /admin/feedback` no longer creates synthetic empty `flywheel_samples` rows without `expected_json`, preserves existing `schema_valid`/`output_json`, guards concurrent duplicate `request_id` inserts, and updates UI feedback labels; `[I-2]` constrained `429` route telemetry and `llmops.ts` `gw.route` attributes against untrusted headers/models; `[I-3]` fixed `ops/grafana-dashboard.json` Loki `failover_count > 0`, PromQL `max by (...) (quantile_over_time(...))`, removed nonexistent `gw_worker_cpu_ms`, and scoped Panel 102 `0.02` red threshold to Ref `C`; `[I-4]` added exact `"/v1"` and `"/admin"` to `worker/wrangler.jsonc` `run_worker_first`) plus safe Minor fixes (`[M-1]` independent `0005` column migration checks, `[M-2]`/`[M-3]` UTF-8 Basic Auth and `BigInt` finiteness guards, `[M-4]` `gw-cli eval` `errors == 0` and `abstention_accuracy >= 0.90` gates, `[M-5]` unshadowed negative `assertRaises`, `[M-8]` `gguf_iq3_s` option, `encodeURIComponent` IDs, and URL-normalized `assertRelativeAdminPath`, `[M-11]` corrected Modal prewarm route wording above).
- **Why:** Whole-branch cross-layer review caught subtle edge cases in feedback data integrity, strict-privacy `429` telemetry, Grafana query validity, and `[assets]` exact-path routing.
- **Next time:** Re-deploy Cloudflare staging from the main session after final review so live staging reflects these post-audit fixes.

## 2026-12-04 SUCCESS: M3 3-agent parallel adversarial audit & full hardening pass (`133/133` Worker, `57/57` Rust, `6/6` UI, `36/36` Python, live Staging `f4e06cd0-000d-4278-864e-442861e26dc8`)

- **What happened:** After merging `feat/m3-flywheel-qlora-quant-llmops` to `main`, 3 parallel `Pro` auditors surfaced 3 Critical (`urllib` redirect `Authorization` leaks/unbounded reads, `fp16` quantization gate bypass, CF BYO-LoRA 2-step upload/safetensors bounds), 11 Important (`model_shadow` unbounded fetch, `sessionId`/`modelUsed` strict-privacy leaks, `PATCH` TOCTOU & lifecycle skips, cron deleting `dpo_pref`, failover metric attribution, Grafana 100%-failure empty vector & `BYPASS` TTFT, Rust↔Edge VN PII parity, `gw-cli eval` `1200ms` parity, diacritic/wrapped leakage + dataset/DPO ref policy, `modal_vllm.py` `@modal.concurrent` & `--structured-outputs-config.backend`), and all remaining Minor findings (including `+84-24` VN landline precedence before IPv4 in `redact.ts`, `gw-local` `502` mid-stream error status, and MCP tool-level `429` OTLP `gw_rate_limit_429_total`)—all fixed across `ad411cd` & `8390a9b`, re-verified offline (`6/6` UI, `133/133` Worker, `57/57` Rust, `36/36` Python, `eval/SHA256SUMS` OK), and live-deployed to Cloudflare Staging (`f4e06cd0-000d-4278-864e-442861e26dc8`).
- **Why:** Cross-stack adversarial audits expose subtle boundary drifts (such as Python `urllib` forwarding `Bearer` tokens across 30x redirects, DPO `disable_adapter()` referencing pre-SFT base weights, `14d` SQL retention missing `AND split = 'unassigned'`, and Grafana empty-vector division) that unit tests in isolation miss.
- **Next time:** Keep Edge `redact.ts` and Rust `gw-core::pii` synchronized via shared test cases, enforce `no-redirect` + byte-capped HTTP clients in every Python script too, and never exempt baseline variants from schema/error gates in benchmarks.

## 2026-12-04 SUCCESS & NOTE: M4 CI/CD, Load Testing, Production Provisioning & Live Staging Drills (`93c9422`)

- **What happened:** Implemented M4 (`gw-cli` `prompt rollback`, `experiment rollback`, `load-test`; `ops/k6-load.js`, `ops/grafana-alerts.yaml`, `ops/runbook-drills.sh`, `ops/provision-prod.sh`, `ops/test_ops_artifacts.py`; `.github/workflows/{ci,deploy}.yml`; `docs/08` updates), hardened `gw-cli load-test` auth/`429` gates and `deploy.yml` in `93c9422`, and executed live drills on Staging (`f4e06cd0-000d-4278-864e-442861e26dc8`): `ops/runbook-drills.sh` passed RB-01 (`10/25` ok, `15` `429`), RB-03 purge, RB-04 rollback in `1,617 ms` (`< 30s`), and RB-05 `401` revocation; `gw-cli load-test` passed `10 VUs x 40 reqs` (`40/40`, `0` Error `1102`, P95 `850.55 ms`, `21.21 RPS`) + `4 VUs x 8 reqs` `cache-only` (`4` `HIT-L1` / `4` `MISS`). Also observed Python `urllib` default `User-Agent` triggering HTTP `403` against Cloudflare edge and Vectorize L2 paraphrase returning `MISS` at `75s` (even though `cache purge --vectorize` cleared `purged_vectors=2`).
- **Why:** Cloudflare bot protection may challenge `Python-urllib` user agents without an explicit `User-Agent`, and Vectorize async indexing / `0.96` cosine threshold can keep close Vietnamese paraphrases at `MISS` within `75s`.
- **Next time:** Always send an explicit client `User-Agent` in Python HTTP smoke scripts targeting Cloudflare Workers, run `ops/provision-prod.sh --apply` before enabling `deploy_production=true` in GitHub Actions, and wait `>= 120s` (or log raw cosine score in staging debug runs) when testing L2 Vectorize `HIT-L2`.

## 2026-12-04 SUCCESS & WARNING: M4 3-agent parallel adversarial audit & full hardening pass (`136/136` Worker, `74/74` Rust, `6/6` UI, `47/47` Python+Ops, Staging `00e06895-51a4-4609-99e2-7701c52ce6d0`)

- **What happened:** After fast-forward merging `feat/m4-production-cicd-drills` (`93c9422`) to `main`, 3 parallel `Pro` auditors surfaced 8 Critical and 15 Important findings plus Minor polish items across Wrangler config, GitHub Actions, OTLP telemetry, Grafana alerts, k6, Rust CLI, `gw-local`, shell drills, and docs. Fixed everything on `main`, re-verified all 5 offline suites (`136/136` Worker, `74/74` Rust + `gw-local`, `6/6` UI, `47/47` Python+Ops with `REQUIRE_PYYAML=1`, `eval/SHA256SUMS` OK, staging+prod dry-runs identical at `63.13 KiB` gzip), and redeployed Cloudflare Staging to Version ID `00e06895-51a4-4609-99e2-7701c52ce6d0` (`GET /` `200`, `/health` `200`, `/health/` `404`, `/admin` `401`, `/v1` `401`).
- **Why:** Several subtle production hazards were caught only by cross-layer adversarial auditing:
  1. Top-level `wrangler.jsonc` `name` (`edge-llm-gateway`) and Vectorize `index_name` collided with `env.production` (resolved by renaming top-level to `-dev` and pinning explicit `env.staging.name = "edge-llm-gateway-staging"`).
  2. Stateless Workers emit OTLP `DELTA` (`aggregationTemporality: 1`) monotonic sums that Grafana Cloud Mimir rejects without Grafana Alloy `otelcol.processor.deltatocumulative`, while `postJsonExport` silently discarded HTTP 400s and `GW-04` conflated `explicit` `429` (`provider="none"`) with canary failures (resolved via `gw_canary_attempts_total`, sanitized `console.warn`, microsecond jitter on `timeUnixNano`, `$__env{GRAFANA_PROMETHEUS_UID}`, and `execErrState: Error`).
  3. `gw-cli load-test` passed `health-models` even if `/v1/models` returned `404`/`402`/partial `429` whenever `/health` supplied `ok_2xx > 0`, and `ops/runbook-drills.sh` risked aborting before emitting failure JSON or targeting an exported prod `GATEWAY_URL` (all closed with explicit `errors_other_status == 0`, `rate_429 <= max_429_rate`, `EXIT`-trap JSON emission, loopback/staging URL guards, and mock `401` subprocess tests in `ops/test_ops_artifacts.py`).
- **Next time:** Always isolate top-level Wrangler dev names/indexes from `env.production` (with explicit `env.staging.name`), gate GitHub `workflow_dispatch` promotions on `refs/heads/main` + full 64-sample evals with SHA-pinned actions, keep JSON failure emission in `EXIT` traps under `set -euo pipefail`, and verify Cloudflare Grafana Alloy `deltatocumulative` forwarding when live Grafana OTLP credentials are added.

## 2026-12-04 SUCCESS & NOTE: Cloudflare Production rollout & live verification (`d06957ca-0150-45e6-8beb-0a3676e8f2d0`, `gw-prod-db` `aa3bb650-4f30-49a0-b33f-8283566c762c`)

- **What happened:** Provisioned isolated Cloudflare Production bindings via two-pass idempotent `ops/provision-prod.sh --apply` (`gw-prod-db` in `APAC`, `gw-semantic-cache` 1024d cosine + 5 metadata indexes, remote D1 migrations `0001`–`0005`), configured isolated `ADMIN_TOKEN`, `KEY_PEPPER`, `GEMINI_API_KEY`, `GROQ_API_KEY`, and `CUSTOM_OPENAI_API_KEY` secrets on `--env production`, deployed `edge-llm-gateway` (`https://edge-llm-gateway.khackho01125.workers.dev`, Version ID `d06957ca-0150-45e6-8beb-0a3676e8f2d0`, `298.81 KiB / 63.13 KiB` gzip), and verified live endpoints (`/` `200`, `/health` `200`, `/*/404`, `/admin` `401`, `/v1` `401`, `/v1/models` `200`, chat `MISS` -> `HIT-L1` on Groq, `/v1/embeddings` `1024` dims, `/sse` `410`, `gw-cli mcp-smoke` `4/4` tools, `gw-cli burst-test` `10/25` ok / `15` `429`, `gw-cli load-test` `40/40` `2xx` at `26.4 RPS` & `0` Error `1102`), then cleanly revoked ephemeral keys (`401`), purged cache (`11` rows/`11` vectors), and cleared smoke rows from `gw-prod-db`.
- **Why:** Re-running `ops/provision-prod.sh --apply` after replacing `production-placeholder-database-id` proved the new idempotent reuse paths (`d1 list --json`, `vectorize get --json`) work end-to-end before migrations. Also observed that non-streaming `gw-cli eval --route auto:quota --limit 10` from WSL hit `p95=5796.72ms > 3000.00ms` (with `schema_pass_rate=1.0`, `field_f1=0.8942`, `tool=1.0`, `abstention=1.0`, `errors=0`) because non-streaming `--route auto:quota` round-trips full JSON completion across slower quota pools.
- **Next time:** Keep `deploy.yml` CI `eval` `--max-p95-multiplier` calibrated (or use streaming/higher threshold for `auto:quota` full-completion eval) when GitHub Actions environment secrets are connected, and configure `MISTRAL_API_KEY` / Langfuse / Grafana Cloud secrets when activating full multi-provider failover and remote observability.

## 2026-12-04 WARNING: Upstream `402` billing exhaustion caused client `502` instead of `auto:*` failover

- **What happened:** Live Production `gw-cli eval --stream --route auto:quota` failed `3/10` requests with `HTTP 502` (`"Upstream provider rejected request with status 402"`) when `custom-openai` (`https://api.vilao.ai/v1`) returned `402 Payment Required` (account balance exhausted), and `worker/src/stream.ts` threw `GatewayFailoverError` without failing over to healthy `groq` or `gemini` candidates.
- **Why:** Non-`429` `4xx` responses were uniformly treated as non-retryable, conflating client payload errors (`400`/`422`) with upstream provider auth/billing/timeout failures (`401`/`402`/`403`/`408`).
- **Next time:** Use `isRetryableUpstreamStatus` (`401`, `402`, `403`, `408`, `429`, `>= 500`) so provider-side auth/billing/timeout rejections record failures in `provider_health` (opening the circuit after `FAILURE_THRESHOLD = 3`) and fail over seamlessly, while keeping `400`/`422` fail-fast without tripping the circuit breaker.

## 2026-12-04 WARNING: `LoadTestMode::Mixed` `max_tokens: 32` truncated reasoning models & `workers-ai` dropped `response_format`/`tools` on `auto:*`

- **What happened:** Live Production `gw-cli load-test --mode mixed` initially returned `errors_other_status=4` because Groq `openai/gpt-oss-20b` (a reasoning model) exhausted `max_tokens: 32` before emitting valid JSON (`400 json_validate_failed`). Separately, `auto:quota` routed structured-JSON eval rows into `@cf/meta/llama-3.1-8b-instruct-fast` (`workers-ai`), which strips `response_format` and `tools`.
- **Why:** Reasoning models consume output tokens for chain-of-thought before emitting structured JSON, and the router lacked a request capability guard excluding `workers-ai` when `response_format` or `tools` are required on `auto:*` routes.
- **Next time:** Keep `LoadTestMode::Mixed` output budgets at `64`/`128`/`256` tokens (`crates/gw-cli/src/load_test.rs`) and keep `requiresStructuredOrTools` in `worker/src/router.ts` skipping `workers-ai` on `auto:*` routes when `response_format` or `tools` is present.

## 2026-12-04 WARNING: `auto:quota` routes to slower `gemini-3.5-flash-lite` thinking tails whereas `auto:fastest` meets CI TTFT SLOs

- **What happened:** On Production (`7aac12be`), live `gw-cli eval --limit 10 --stream --route auto:quota` achieved `errors=0` and `100%` schema/tool/abstention accuracy (`field_f1=0.9165`), but hit `p95_ttft_ms=6377.0 > 3000.0` because `auto:quota` directed `9/10` requests to `gemini-3.5-flash-lite` (`ewma_ttft_ms=3082.4`), which buffers internal thinking for ~6s before the first SSE delta on 3 prompts. Re-running with `--route auto:fastest --stream` passed all gates (`p50_ttft_ms=443.0`, `p95_ttft_ms=455.0`, `schema=1.0`, `field_f1=0.8808`, `errors=0`).
- **Why:** `auto:quota` balances daily quota utilization % rather than EWMA TTFT, making it sensitive to slow-TTFT provider tails under a 3s Gate 2 ceiling.
- **Next time:** Keep Gate 2 in `.github/workflows/deploy.yml` on `--route auto:fastest --stream` (aligned with `DEFAULT_ROUTE_MODE`) so CI gates TTFT regressions cleanly without flaking on `auto:quota` Gemini thinking tails.

## 2026-12-04 SUCCESS & NOTE: `wrangler tail` PTY CPU profiling, `ProxyLLM`, Staging drill (`bf19f2cb`), and 135s Vectorize probe (`7aac12be`)

- **What happened:** Running `wrangler tail --env production --format json` over a piped subprocess yielded `0` events due to TTY buffering, whereas driving it via `pty.openpty()` + `SIGINT` during `gw-cli load-test --mode mixed --vus 10 --requests 40` (`40/40` `2xx`, `0` Error `1102`) captured all `41` JSON events (`outcomes={'ok': 41}`, `exceededCpu=0`; `/health` `cpu=1 ms`; mixed `/v1/chat/completions` `cpuTime` `min=5 ms`, `median=14 ms`, `p90=27 ms`, `max=46 ms`, overall `median=12 ms`). Integrated `ProxyLLM` (`claude-sonnet-5-5`, `FALLBACK_TIER_PROVIDERS`, excluded from `QUOTA_TIE_ORDER`), configured GitHub Environments `staging` + `production` via `gh`, re-passed `ops/runbook-drills.sh --target staging` on `bf19f2cb` (`overall_passed: true`, RB-04 `1,416 ms`), verified `HIT-L1` (`409 ms`) while a Vietnamese paraphrase returned `MISS` at `135s` under `0.96` threshold, and re-passed all 5 offline stacks (`77/77` Rust, `6/6` UI, `140/140` Worker, `47/47` Python+Ops, `eval/SHA256SUMS` OK).
- **Why:** `wrangler tail` buffers/suppresses JSON output unless attached to a PTY and gracefully terminated with `SIGINT`, and the full mixed `/v1/chat/completions` pipeline (`HMAC + canonical JSON + PII regex + D1 + L2 embedding`) measures `~14 ms` median CPU while still completing with `0` `exceededCpu` errors.
- **Next time:** Always drive `wrangler tail --format json` via a PTY + `SIGINT` when collecting live CPU metrics, and continue directly into Phase M6 (`Kaggle T4` + `Modal L4` distillation, `quant_benchmark.py`, and student serving) once `git push origin main` triggers live CI/CD.





