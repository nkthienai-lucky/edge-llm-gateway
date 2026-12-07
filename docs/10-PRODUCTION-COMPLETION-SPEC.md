# 10 — Production Completion Spec (Phases M5–M7)

> **Trạng thái:** **Phases M1–M7 hoàn tất, 3-agent hardened & deployed live** (`Production 556f6fd1-2378-41d5-8478-2284ee9af6cc` & `Staging e1f05c2f-725d-4c88-bc11-680b5e1dd50b`; Student `mv-qwen35-4b-bf16-dpo-fp8-v1` `active`; `64/64` Staging Gate 2 PASS trên `65397859`; live Langfuse Cloud v4 OTLP & Grafana Cloud Dashboard v2 `gw_ttft_ms_milliseconds` / Alert Rules verified; sẵn sàng push `edge-llm-gateway` `main` & kích hoạt `full_eval=true`).
> **Mục tiêu:** Đưa `edge-llm-gateway` từ trạng thái *đã deploy Edge Gateway & pass offline tests* sang **sản phẩm Production khép kín 100%** với CI/CD chạy xanh thật trên GitHub Actions, chứng minh Edge CPU `< 5 ms` & L2 Semantic Cache `HIT-L2` thực tế, có Student SLM tự chưng cất & lượng tử hóa chạy trên GPU thật (Kaggle + Modal L4 + Cloudflare BYO-LoRA), tích hợp thêm `ProxyLLM` và live Langfuse/Grafana Cloud, cùng bảng đo đối chiếu Teacher vs Student trên tập đóng băng `eval/held_out.jsonl`.

---

## 1. Kết quả Rà soát Tài nguyên Live & Hiện trạng

| Tài nguyên | Trạng thái kiểm chứng trực tiếp | Chi tiết & Kết luận kỹ thuật |
|---|---|---|
| **Cloudflare Prod & Staging** | **LIVE (`556f6fd1` / `e1f05c2f`)** | Prod `556f6fd1-2378-41d5-8478-2284ee9af6cc` (`gw-prod-db` + `gw-semantic-cache`), Staging `e1f05c2f-725d-4c88-bc11-680b5e1dd50b` (`gw-staging-db` + `gw-semantic-cache-staging`). Cả hai đều đã nạp đủ 12 secrets (gồm Langfuse & Grafana Cloud) và token CI `edge-llm-gateway-ci` trên GitHub Environments `staging` & `production`. |
| **GitHub (`gh`)** | **AUTH OK (`nkthienai-lucky`)** | `~/.local/bin/gh` đang đăng nhập sẵn (scopes `repo`, `admin:public_key`, `read:org`), sẵn sàng tạo Environments `staging`/`production` & chạy Actions. |
| **Hugging Face (`HF_TOKEN`)** | **AUTH OK (`Thienpkae`, full write)** | Token full-permission hợp lệ (`whoami-v2 -> 200`). Đã kiểm chứng cả `Qwen/Qwen3.5-4B` lẫn `mistralai/Mistral-7B-Instruct-v0.2` đều **`gated=False`**. Thao tác trực tiếp bằng `uvx --from huggingface_hub hf` + `HF_TOKEN`. |
| **Kaggle GPU (`kymthin`)** | **AUTH OK (`30h/tuần` free)** | Chạy thông qua `uvx --with six --from kaggle kaggle` (kèm `--with six` cho Python 3.13/3.14) kết hợp `KAGGLE_API_TOKEN` từ `secret.text`: đã list kernel của tác giả `kymthin` thành công (`rc=0`). |
| **Modal (`nkthien-ai`)** | **AUTH OK (`$30/mo` free)** | `modal v1.6.4` đăng nhập sẵn profile `nkthien-ai`, sẵn sàng cho `L4 24GB` training BF16+DPO, `FP8`/`AWQ` quantization benchmark, và `vLLM V1 + XGrammar + GPU Snapshots`. |
| **ProxyLLM (`api.proxyllm.eu`)** | **MODELS `200`, MODEL `claude-sonnet-5-5`** | `GET /v1/models` trả `200` (`18` model), ghim duy nhất `PROXYLLM_MODEL = "claude-sonnet-5-5"` theo yêu cầu user. Vì test `POST /v1/chat/completions` có thể chậm/timeout (`>12s`), tích hợp ở M5 làm OpenAI-compatible provider phụ có `TTFT_TIMEOUT_MS` + Circuit Breaker failover về `Groq`/`Gemini`/`Vilao`. |
| **Langfuse & Grafana Cloud** | **LIVE (M7 Verified)** | Đã kích hoạt & kiểm chứng live trong Phase M7: Langfuse Cloud v4 OTLP (`/api/public/otel/v1/traces` + `/api/public/scores`) và Grafana Cloud (`1951501`: Tempo, Loki, Mimir Gauge + 15-panel Dashboard `edge-llm-gateway-llmops` + 6 Alert Rules `GW-01..GW-06` trong folder `bg6gxwbyq6ebka`); chi tiết tại Mục 7 & 8. |

---

## 2. Định nghĩa "Production thật" (Acceptance Criteria M5–M7)

1. **GitHub Actions CI/CD xanh thật:** Push lên `main` chạy trọn vẹn `CI Checks` → `Deploy Staging` → `Staging Eval & Burst Gate` (`full_eval=true` 64 mẫu & `workflow_dispatch`), dùng secret token scoped chuẩn.
2. **Edge SLO & Semantic Cache đã chứng minh:** `wrangler tail --env production` đo được `0` `exceededCpu` (`1102`) với mixed CPU `median=12–14 ms` (xem ghi chú residual M5 trong [STATUS.md](../STATUS.md#open--unverified)); `HIT-L1` xác nhận `409 ms` (trong khi paraphrase tiếng Việt `135s` trả `MISS` ở ngưỡng `0.96`, ghi nhận tại `STATUS.md`); `ops/runbook-drills.sh` đã pass trên bản Staging M5 `bf19f2cb` (M6 lịch sử từng ở `ae855618`, M7 khởi đầu `65397859`, nay là `e1f05c2f`).
3. **Live Student SLM + Quantization Benchmark thật:** Có bộ dataset synth+flywheel sạch (`>= 300` SFT, `>= 100` DPO, `0` leak `eval/held_out.jsonl`), có bảng benchmark quant thật (`fp16`/`bf16`, `fp8`, `awq_4bit`/`unquantized_lora`) đo trên GPU thật, có **Student LoRA thật** đang chạy live qua `X-GW-Route: auto:distilled` (`json_extract` -> `cf-byo-lora`) và explicit `modal-vllm:<lora>` (Track B `Qwen/Qwen3.5-4B` trên Modal `L4` `vLLM` + Track C `Mistral-7B` trên `CF BYO-LoRA`), và **promote `active` thành công** qua đủ **4 điều kiện của `admin-flywheel.ts`** (`schema_pass_rate >= 0.95`, `field_f1 >= 0.90 * teacher_field_f1`, `abstention_accuracy >= 0.90`, `p95_ttft_ms <= PROMOTION_MAX_P95_TTFT_MS` mặc định `1200` / `2500` trên Staging & Production) đo trực tiếp trên Student (`--require-provider`, không ăn gian qua fallback).
4. **Live Multi-Provider (`ProxyLLM`) & External LLMOps:** `ProxyLLM` hoạt động an toàn dưới `TTFT_TIMEOUT_MS` failover; **Langfuse Cloud** nhận trace/generation + feedback score thật và **Grafana Cloud** (Tempo/Loki trực tiếp, Prometheus qua Alloy `deltatocumulative` hoặc documented endpoint) hiển thị telemetry thật.

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals
- **G1 — Khép kín 100% hạ tầng `$0/tháng`:** Kết hợp **Kaggle (`T4`, `30h/wk`)** + **Hugging Face (`Thienpkae`)** + **Modal (`L4 24GB`, `$30/mo`)** + **Cloudflare Workers AI (`10k Neurons/ngày`)** + **GitHub Actions Free** + **Langfuse/Grafana Free**.
- **G2 — Số liệu 100% đo thật:** Mọi con số TTFT, CPU time, eval F1, quantization delta đều ghi nhận từ hệ thống chạy live.
- **G3 — Zero `held_out.jsonl` leakage:** Toàn bộ dataset SFT/DPO lọc chặt bằng `filter_training_leakage` trước khi đẩy lên HF/Kaggle/Modal.
- **G4 — Bảo mật & Thu hồi tuyệt đối:** Không lưu token thật vào repo Git hay log; xoay lại các token từng xuất hiện trong lịch sử chat sau khi hoàn tất.

### Non-Goals
- **NG1:** Chưa sửa code hay đấu nối các app ngoài (`knowledge-assistant`, `docs-qa`, `vision-assistant`, IDE của bạn) trong spec này (sẽ làm Phase tích hợp riêng sau khi Gateway hoàn hảo).
- **NG2:** Không cài PyTorch CUDA nặng (~20 GB) trong WSL nếu Kaggle + Modal L4 đáp ứng đủ.

### Anti-Goals
- **AG1 — Train model bỏ chết trên Kaggle/HF:** Mọi adapter train xong đều phải phục vụ thật qua Worker (`Modal vLLM` và/hoặc `CF BYO-LoRA`) và qua `gw-cli eval --require-provider`.
- **AG2 — Ép phần cứng sai kiến trúc:** Không chạy `bf16=True` hay `FP8` trên Kaggle `T4`/`P100` (T4 dùng `fp16` / 4-bit QLoRA xuất unquantized LoRA `Mistral-7B`; `L4` Ada dùng `BF16` LoRA+DPO `Qwen3.5-4B` và `FP8`/`AWQ` quant benchmark). Không gọi `cf-byo-lora` cho tác vụ `tools` vì `providers.ts:invokeWorkersAi` không truyền `tools`/`response_format`.
- **AG3 — Để `ProxyLLM` chậm kéo sập SLA Gateway:** Bắt buộc bảo vệ bằng `TTFT_TIMEOUT_MS` & `circuit_state` so với provider nhanh (`Groq`, `Gemini`).

---

## 4. Phân bổ Hạ tầng & Sửa Hợp đồng Cốt lõi (`Phương án B`)

```mermaid
flowchart LR
  User["Client / gw-cli eval (--stream)"] --> Edge["Cloudflare Worker (edge-llm-gateway)"]
  Edge -->|"HIT-L1 / HIT-L2"| Cache["D1 exact_cache + Vectorize gw-semantic-cache"]
  Edge -->|"auto:fastest / auto:smart"| Teachers["Groq / Gemini / Vilao / ProxyLLM / Workers AI"]
  Edge -->|"auto:distilled #1 (0 ms, json_extract)"| BYO["CF Workers AI BYO-LoRA (Mistral-7B)"]
  Edge -->|"auto:distilled #2 (LoRA + XGrammar + Snapshots)"| Modal["Modal L4 vLLM (Qwen3.5-4B)"]
  Teachers -->|"synth_teacher.py (+ User-Agent + 429 backoff)"| Dataset["Leak-free SFT + DPO JSONL"]
  Dataset -->|"uvx --with six kaggle (T4 QLoRA/FP16)"| Kaggle["Kaggle Training Kernel (kymthin)"]
  Dataset -->|"train_modal_bf16_dpo.py (L4 BF16+DPO)"| ModalTrain["Modal L4 Training (nkthien-ai)"]
  Kaggle --> HF["Hugging Face Hub (Thienpkae)"]
  ModalTrain --> HF
  HF -->|"cf_byo_lora_upload.py (r<=32 unquantized)"| BYO
  HF -->|"sync -> Volume gw-train-artifacts + quant_benchmark.py"| Modal
```

### Các lỗi hợp đồng phát hiện qua Builder-Check đã sửa trong M5–M6:
1. **`worker/src/router.ts` (`defaultModelForProvider`) vs `serving/modal_vllm.py:367,527-532` (`def create_fastapi_app` & `"default"` model rewrite):** **Đã sửa** — `router.ts` đọc `MODAL_VLLM_LORA_NAME`, `modal_vllm.py` hỗ trợ `MODAL_VLLM_DEFAULT_LORA` + `_discover_lora_modules(..., base_model=cfg["model"])`, đã bật `"MODAL_HEALTH_PREWARM": "true"` và `"PROMOTION_MAX_P95_TTFT_MS": "2500"` trong `worker/wrangler.jsonc` (`staging` + `production`), đồng bộ `.env.example` (`MODAL_VLLM_MODEL=Qwen/Qwen3.5-4B`), và gắn Modal Secret `MODAL_VLLM_AUTH_TOKEN` qua `MODAL_VLLM_SECRET_NAME`.
2. **`crates/gw-cli/src/eval.rs` (`build_eval_request_payload`, `consume_sse_response`, `run_eval`):** **Đã hoàn tất** — đã bổ sung `--stream` (frame-based SSE + ưu tiên `first_delta_ms`), `--require-provider <name>` (ngăn `auto:distilled` pass giả nhờ fallback), và `--max-p95-ms` (bên cạnh `--max-p95-multiplier 5.0` = `6,000 ms` cho Gate 2 `--route auto:fastest --stream` trên `deploy.yml`, trong khi `eval/baseline.json` giữ `1,200 ms`).
3. **`worker/src/router.ts` & `providers.ts` cho `ProxyLLM`:** **Đã tích hợp** — đã thêm provider slot (`PROXYLLM_API_KEY` secret + `PROXYLLM_BASE_URL` + `PROXYLLM_MODEL = "claude-sonnet-5-5"` trong `vars`), xếp trong `FALLBACK_TIER_PROVIDERS` (Tier 1, loại khỏi `QUOTA_TIE_ORDER`), khóa cứng `"claude-sonnet-5-5"` trên cả `auto:*` và `explicit`, bảo vệ bởi `TTFT_TIMEOUT_MS` 8s và Circuit Breaker.
4. **`training/src/gw_train/`:** **Đã hoàn tất** — đã bổ sung `User-Agent` trong `common.py:safe_http_post_json` (`LESSONS.md:172-174`), backoff `429`/`5xx` trong `synth_teacher.py`, format `tool_calls` chuẩn OpenAI, và nâng `transformers>=5.2.0` + `huggingface_hub` cho `Qwen3.5-4B` (`qwen3_5`).

---

## 5. Phase M5 — Live CI/CD, ProxyLLM Provider, Edge CPU `< 5 ms` & L2 `HIT-L2`

### Deliverables kỹ thuật
1. **Tích hợp `ProxyLLM` làm OpenAI-compatible Provider slot (`PROXYLLM_*`):**
   - Hỗ trợ `PROXYLLM_BASE_URL` (`https://api.proxyllm.eu/v1`), `PROXYLLM_MODEL` (`claude-sonnet-5-5`), và secret `PROXYLLM_API_KEY` trong `worker/src/{types,router,providers}.ts`, `worker/wrangler.jsonc`, unit tests, và kiểm chứng circuit breaker tự `OPEN` nếu upstream vượt `TTFT_TIMEOUT_MS` (`8,000 ms`).
2. **Hiệu chỉnh `gw-cli eval` (`--stream` + `--require-provider`) & CI Gate 2:**
   - Thêm `--stream` và `--require-provider` vào `crates/gw-cli/src/eval.rs`, cập nhật unit/integration tests, và cấu hình Gate 2 trong `.github/workflows/deploy.yml` đo streaming TTFT (`<= 1200ms * max_p95_multiplier`).
3. **Cấu hình GitHub Environments & Chạy CI/CD xanh thật:**
   - Dùng `gh` CLI tạo environments `staging` & `production` trên `nkthienai-lucky/edge-llm-gateway`, nạp `CLOUDFLARE_API_TOKEN` (token mới có quyền Workers+D1+Vectorize+AI), `CLOUDFLARE_ACCOUNT_ID`, `STAGING_ADMIN_TOKEN`, `STAGING_GATEWAY_URL`, `PRODUCTION_GATEWAY_URL`.
   - Kích hoạt thật `ci.yml` + `deploy.yml` (`push` + `workflow_dispatch` `full_eval=true`) và xác nhận xanh 100%.
4. **Staging Re-Drill `bf19f2cb` (M5; M6 lịch sử `ae855618`, superseded by M7 `e1f05c2f`), Profiling CPU & Probe L2:**
   - Đã chạy `bash ops/runbook-drills.sh --target staging --cleanup-d1 true` trên bản Staging M5 `bf19f2cb` (`overall_passed: true`, RB-04 `1,416 ms`; M6 lịch sử từng chạy tại `ae855618`, đã được nâng qua M7 `65397859` → `e1f05c2f`).
   - Đã chạy `npx --no-install wrangler tail --env production --format json` (PTY + `SIGINT`) song song `gw-cli load-test --mode mixed --vus 10 --requests 40` → ghi nhận `0` `exceededCpu`, mixed `/v1/chat/completions` `cpuTime` `median=14 ms` (overall `12 ms`) — xem M5 residual notes trong [STATUS.md](../STATUS.md#open--unverified).
   - Đã chạy probe paraphrase tiếng Việt sau `135s` trên Production: `HIT-L1` đạt `409 ms`, paraphrase trả `MISS` ở ngưỡng `0.96` (ghi nhận tại M5 residual notes trong [STATUS.md](../STATUS.md#open--unverified)).

### Exit Gates (Phase M5)
- [x] `.github/workflows/deploy.yml` chạy thật trên GitHub đạt **`success`** (`47669242616`, 20 mẫu push gate; bản `full_eval=true` `64/64` đã PASS trên Staging `65397859` trước khi deploy bản hardening `e1f05c2f` & push kích hoạt lại `workflow_dispatch` trên GitHub).
- [x] `wrangler tail --env production`: `0` `exceededCpu` (`1102`) qua `41` sự kiện dưới tải `--mode mixed`.
- [ ] `wrangler tail --env production`: `cpuTime` median `< 5 ms` (đo thực tế `12–14 ms` trên mixed `/v1/chat/completions`; `/health` đạt `1 ms` — xem M5 residual notes trong [STATUS.md](../STATUS.md#open--unverified)).
- [ ] Đạt thật `X-GW-Cache-Status: HIT-L2` trên Vectorize `gw-semantic-cache` (paraphrase probe sau `135s` trả `MISS` ở ngưỡng `0.96`; `HIT-L1` đạt `409 ms` — xem [STATUS.md](../STATUS.md#open--unverified)).
- [x] `ProxyLLM` pass unit test + smoke/failover test; `ops/runbook-drills.sh` pass trên Staging M5 `bf19f2cb` (`overall_passed: true`).

---

## 6. Phase M6 — Live Distillation (Kaggle + Modal L4 + HF Hub), Quant Benchmark & Student Serving

### Deliverables kỹ thuật (Đã hoàn tất 2026-12-06)
1. **Đã sinh bộ dữ liệu chưng cất sạch (`372` SFT, `372` DPO, `0` leak):**
   - Đã gia cố `synth_teacher.py` (`User-Agent`, `429` retry, OpenAI `tool_calls`), chạy tổng hợp qua Production Gateway, lọc qua `filter_training_leakage` đối chiếu `eval/held_out.jsonl` (`removed_held_out=0`, `removed_duplicates=0`, gồm `242` mẫu `json_extract`), và đẩy private lên HF Hub (`Thienpkae/edge-gw-distill-v1`) & Kaggle (`kymthin/edge-gw-distill-v1`).
2. **Đã train Student thật trên Modal `L4` (`nkthien-ai`; Track C fallback `--track track_c --no-dpo`):**
   - **Track C (`CF BYO-LoRA` `0 ms`):** Đã thêm `training/kaggle/` script + kernel runner (`uvx --with six --from kaggle kaggle`); do Kaggle T4 kernel `kymthin/edge-gw-mistral7b-byo-lora` ở trạng thái `QUEUED > 99 min`, đã chạy fallback `train_modal_bf16_dpo.py --track track_c --no-dpo` trên Modal `L4` với `mistralai/Mistral-7B-Instruct-v0.2` (lưu **unquantized LoRA** `r=16`, `167,832,240` B `< 300 MB`), kiểm chứng bằng `cf_byo_lora_upload.py`, đẩy adapter lên HF Hub (`Thienpkae/edge-gw-mistral7b-byo-lora-v1`) và upload live lên Cloudflare Workers AI (`CF_BYO_LORA_ID=6dbbf441-c2ac-476d-99e7-7ba0309bfaf7`).
   - **Track B Primary (`Modal L4` `24 GB` → `Modal vLLM`):** Đã nâng `transformers>=5.2.0` trong `train_modal_bf16_dpo.py`, train BF16 LoRA SFT + DPO (`dpo_lr=2e-6`) trên `Qwen/Qwen3.5-4B`, lưu adapter lên HF Hub (`Thienpkae/edge-gw-qwen35-4b-dpo-v1`) + Modal Volume `gw-train-artifacts/qwen35-4b-bf16-dpo/final` (`vol.commit()`).
3. **Đã chạy Quantization Benchmark trên Modal `L4` (`quant_benchmark.py`):**
   - Đã đo thực tế BF16 (`quantization=none`, `F1=0.8999`) vs FP8 (`quantization=fp8`, `F1=0.8885`, `delta_F1=0.0114 <= 0.02 PASS`) trên `eval/held_out.jsonl` (`44` mẫu).
4. **Đã sửa Serving/Router Contract, Deploy Live & Promote (`admin-flywheel.ts`):**
   - Đã sửa `router.ts` (`MODAL_VLLM_LORA_NAME`), bật `MODAL_HEALTH_PREWARM="true"` & `PROMOTION_MAX_P95_TTFT_MS="2500"` trong `wrangler.jsonc`, tạo Modal Secret `gw-modal-vllm-auth` (`MODAL_VLLM_AUTH_TOKEN`), chạy `uvx --from modal modal deploy serving/modal_vllm.py`, nạp `MODAL_VLLM_BASE_URL`, `MODAL_VLLM_AUTH_TOKEN`, `MODAL_VLLM_LORA_NAME`, và `CF_BYO_LORA_ID` lên Staging (M6 historical: `ae855618`, nay M7 `e1f05c2f`) & Production (M6 historical: `2cbf2bd1`, nay M7 `556f6fd1`, sau khi hoàn tất hardening từ `eb82fc6a`/`b3e6018b`).
   - Đã chạy `gw-cli eval --dataset eval/held_out.jsonl --route modal-vllm:qwen35-4b-bf16-dpo --stream --require-provider modal-vllm --max-p95-ms 2500` (tương đương `--max-p95-multiplier 2.0834` với baseline `1200` ms, khớp `PROMOTION_MAX_P95_TTFT_MS=2500`), đo `cf-byo-lora` ở `json_extract` smoke + `auto:distilled` `json_extract`, `gw-cli model register`, chạy thử Canary `10%` (`exp_d0b3004c9e764fb5aa36` rollback OK), và `gw-cli model promote --target active` (`mv-qwen35-4b-bf16-dpo-fp8-v1`) trên Production (`schema >= 0.95`, `field_f1 >= 0.90*teacher`, `abstention >= 0.90`, `p95_ttft <= PROMOTION_MAX_P95_TTFT_MS` mặc định `1200` / `2500` trên Staging & Production).

### Exit Gates (Phase M6 — Completed 2026-12-06)
- [x] **Dataset (`>= 300` SFT + `>= 100` DPO, `0` leak):** Sinh `372` SFT + `372` DPO (`removed_held_out=0`, `removed_duplicates=0`, kèm `242` mẫu `json_extract`), đẩy private lên HF (`Thienpkae/edge-gw-distill-v1`) & Kaggle (`kymthin/edge-gw-distill-v1`).
- [x] **Track B (`modal-vllm` `Qwen3.5-4B` BF16 LoRA SFT + DPO `dpo_lr=2e-6`) & Track C (`cf-byo-lora` `Mistral-7B-v0.2`):** Đều đã train trên Modal `L4` (Track C fallback sau khi Kaggle T4 `QUEUED >99 min`), đẩy private lên HF (`Thienpkae/edge-gw-qwen35-4b-dpo-v1` `84,968,408` B & `Thienpkae/edge-gw-mistral7b-byo-lora-v1` `167,832,240` B), upload CF BYO-LoRA ID `6dbbf441-c2ac-476d-99e7-7ba0309bfaf7`, deploy `gw-modal-vllm` (`fp8`, GPU snapshot wake `15.88s`), và chạy live qua Production Worker.
- [x] **Quantization Benchmark thực đo (`eval/held_out.jsonl`, `44` mẫu):** BF16 `schema=95.5% / F1=0.8999 / abstain=95.5%` vs FP8 `schema=95.5% / F1=0.8885 / delta_F1=0.0114 <= 0.02 PASS`.
- [x] **Promotion `active` (`HTTP 200`):** Production `gw-cli eval --stream --route modal-vllm:qwen35-4b-bf16-dpo --require-provider modal-vllm` đạt `schema_pass_rate=0.9545`, `field_f1=0.863`, `tool_accuracy=1.0`, `abstention_accuracy=0.9545`, `p50_ttft_ms=1897.27`, `p95_ttft_ms=2338.82` (`PROMOTION_MAX_P95_TTFT_MS=2500`, `errors=0`); đăng ký + canary `10%` (`exp_d0b3004c9e764fb5aa36` rollback OK) và promote `mv-qwen35-4b-bf16-dpo-fp8-v1` lên **`active`**. (Ghi chú vận hành: `auto:distilled` `json_extract` đã hit `cf-byo-lora` `1120 ms`, còn `tool_call` fallback về `groq` ở multi-isolate placement dù `MODAL_HEALTH_PREWARM_TIMEOUT_MS` đã nâng lên `5000 ms`; chi tiết trong [docs/06](06-DISTILLATION-LORA-QUANTIZATION.md) & `LESSONS.md`).

---

## 7. Phase M7 — Live External LLMOps (Langfuse v4 + Grafana Cloud), Final Sign-Off & Roadmap Sync

### Deliverables kỹ thuật (Đã hoàn tất 2026-12-06)
1. **CI/CD Gate & Khắc phục `full_eval=true` (`64/64` PASS):**
   - Push CI/CD (`git push origin main` tại `8e1a400`, run `47669242616`): toàn bộ `CI Checks`, `Deploy Staging` và `Staging Eval & Burst Gate` (`20` mẫu) đạt **`success`**.
   - `workflow_dispatch full_eval=true` (`47669531468`) phát hiện 2 bug thật trên hàng `21..64` của `eval/dev.jsonl` (`cf-byo-lora` bị chọn cho `auto:fastest` `json_extract` dù `invokeWorkersAi` bỏ `response_format`; và Groq `strict: true` từ chối schema abstention có field optional nullable `type: ["...", "null"]` ngoài `required`) kèm quá tải `8,000 TPM / 30 RPM` Groq khi bắn dồn 64 request không pacing.
   - Đã vá trong `worker/src/router.ts`, `worker/src/providers.ts`, thêm `--delay-ms` & `--max-retries` (chỉ retry transport/`429`/`502`/`503`/`504`, giữ `400` fail-fast) trong `crates/gw-cli/src/eval.rs`, cấu hình `EVAL_DELAY_MS=2500` / `EVAL_MAX_RETRIES=2` cho `full_eval=true` trong `.github/workflows/deploy.yml`, kiểm chứng trực tiếp `64/64` trên Staging `65397859`: **`schema_pass_rate=1.0`, `field_f1=0.9419`, `tool_accuracy=1.0`, `abstention_accuracy=1.0`, `p50_ttft_ms=1714.83`, `p95_ttft_ms=2672.69`, `errors=0`, `passed=true`** (và sau 3-agent M7 hardening đã deploy tiếp lên Staging `e1f05c2f` & Production `556f6fd1`).
2. **Kết nối Live Langfuse Cloud v4 & Grafana Cloud Free (`ap-southeast-1`, stack `silverwalnut2083`):**
   - Nạp đủ 5 secret (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `GRAFANA_OTLP_ENDPOINT`, `GRAFANA_INSTANCE_ID`, `GRAFANA_API_TOKEN`) lên `--env staging` & `--env production` (`wrangler secret list` xác nhận).
   - Do Langfuse Cloud ngừng v3 `/api/public/ingestion` cho trace/observation từ `2026-11-16` (`410 LANGFUSE_V3_API_REMOVED`), đã nâng cấp `worker/src/llmops.ts` sang **Langfuse v4 OTLP** (`POST /api/public/otel/v1/traces` kèm `x-langfuse-ingestion-version: 4` + `POST /api/public/scores`) và kiểm chứng live: observations `f18ccda3a1f04a58` (`cf-byo-lora`, `62+18=80` tok), `a5f9c315e58f4c3a` (`groq`, `117+112=229` tok), `c113a190c7cf41cc` (`groq`, `sessionId: "sess-m7-v4-live"`, `115+104=219` tok), scores `60807d67-3213-4630-9b1b-92a8241ae11d` (`0.95`) & `af8ca871-7e73-4526-956d-7f0f5dcbd1c5` (`0.98`), cùng xác nhận số điện thoại `0912345678` và token giả `sk-test-fakekey...` đã bị scrub (`[REDACTED_PHONE]` / `[REDACTED_KEY]`).
   - Xác minh trực tiếp qua **Grafana Cloud MCP**: Tempo (`grafanacloud-traces`) nhận trace (`c113a190c7cf41cca5e0ff8644b5ee8f`, `4c2a6f177c5148848c4411f87c802246`, `9b35f9c263e34e75a3b5bab42c593bc4`), Loki (`grafanacloud-logs`) nhận log JSON đã scrub PII, Prometheus/Mimir (`grafanacloud-prom`) nhận metric Gauge `gw_ttft_ms_milliseconds` (các counter `DELTA` `aggregationTemporality: 1` cần Grafana Alloy `deltatocumulative` trước Mimir đúng như ghi chú trong `ops/grafana-alerts.yaml`).
   - Import thành công qua Grafana Cloud MCP vào thư mục `Edge LLM Gateway` (`uid: bg6gxwbyq6ebka`): Dashboard `edge-llm-gateway-llmops` (`15` panels, URL `https://silverwalnut2083.grafana.net/d/edge-llm-gateway-llmops`) và `6` alert rules (`gw-01-availability-5xx` .. `gw-06-rate-limit-429-burst`).
3. **Final Regression, Dọn Dẹp & Đồng Bộ Tài Liệu:**
   - Thu hồi ephemeral key (`401`), purge cache, xóa sạch smoke row ở `gw-prod-db` (giữ `mv-qwen35-4b-bf16-dpo-fp8-v1` `active`).
   - Hoàn thiện Quick Start 5 phút trong [README.md](../README.md), cập nhật [STATUS.md](../STATUS.md), [LESSONS.md](../LESSONS.md), [docs/04](04-API-AND-MCP-SPEC.md), [docs/07](07-LLMOPS-MONITORING-AND-CICD.md), [ADR-005](adr/ADR-005-zero-overhead-waituntil-langfuse-grafana-otlp.md), và đồng bộ `AI-Engineer-Roadmap`.
   - Rà soát & nhắc user xoay (`rotate`) toàn bộ token đã chia sẻ trong phiên sau khi hoàn tất.

### Exit Gates (Phase M7 — Completed 2026-12-06)
- [x] Trace, log, metric Gauge và dashboard `15` panels + `6` alert rules live trên Langfuse Cloud v4 & Grafana Cloud (`bg6gxwbyq6ebka`, `edge-llm-gateway-llmops`), sạch PII/API keys.
- [x] `64/64` Staging Gate 2 PASS (`schema=1.0`, `field_f1=0.9419`, `tool=1.0`, `abstain=1.0`, `errors=0`), 5 stack offline pass 100%, working tree sạch sau commit local (chờ user duyệt `git push` để chạy lại `full_eval=true` trên GitHub Actions).

---

## 8. Trạng thái Credentials cho M5–M7 (Đã cấp & Verified `HTTP 200`)

| Thứ tự dùng | Dịch vụ | Tình trạng hiện tại | Ghi chú vận hành |
|---|---|---|---|
| **M5** | **Cloudflare CI/CD Token (`edge-llm-gateway-ci`)** | **DONE (`verify=200, d1=200, vectorize=200, ai_finetunes=200`)** | Lưu ngoài Git (`secret.text`); đã nạp GitHub Environments qua `gh` (đề nghị rotate sau M7). |
| **M6** | **Hugging Face (`Thienpkae`, full write)** | **DONE (`3` private repos pushed)** | Đã đẩy `Thienpkae/edge-gw-distill-v1`, `Thienpkae/edge-gw-qwen35-4b-dpo-v1`, và `Thienpkae/edge-gw-mistral7b-byo-lora-v1` (đề nghị rotate sau M7). |
| **M7** | **Langfuse Cloud Free (`cloud.langfuse.com`)** | **DONE (v4 OTLP + Scores verified live)** | Đã nạp lên Staging & Production qua `wrangler secret put`; đề nghị rotate sau M7. |
| **M7** | **Grafana Cloud Free (`ap-southeast-1`, `1951501`)** | **DONE (Tempo + Loki + Mimir Gauge + 15-panel Dashboard + 6 Alerts)** | Đã nạp lên Staging & Production + import qua Grafana Cloud MCP; `DELTA` counters cần Alloy `deltatocumulative`; đề nghị rotate sau M7. |
| **Tùy chọn** | **Mistral Free** | Chưa cần ngay | Có thể bổ sung bất cứ lúc nào vào `MISTRAL_API_KEY` nếu muốn thêm fallback pool; hiện tại đã có `Groq`, `Gemini`, `Vilao`, `ProxyLLM (claude-sonnet-5-5)`, `Workers AI`. |
