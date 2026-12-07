# 06 — Distillation, QLoRA/DPO, Quantization & Student Serving

> **Mục tiêu:** Biến dữ liệu chạy thật qua gateway thành vòng lặp tự cải tiến (**Data Flywheel**): trích xuất dữ liệu sạch → fine-tune **QLoRA/BF16-LoRA SFT + DPO** → lượng tử hóa (**`NVFP4` / `Dynamic 2.0 GGUF` / `AWQ` / `FP8`**) có đo đạc đánh đổi → triển khai Student SLM lên **Cloudflare Workers AI BYO-LoRA (`0 ms` cold start)** và **Modal `vLLM V1 + XGrammar + GPU Snapshots`** ở chi phí **$0/tháng**.

---

## 1. Kiến trúc Data Flywheel & Chuẩn hóa Tập Eval

```text
Production Traffic (Teacher Pool)
   │
   ▼ [waitUntil + PII Scrubber]
D1 `flywheel_samples`
   │
   ▼ [Rust CLI: `gw-cli flywheel export`]
Lọc: schema_valid=1, judge_score >= 0.85, khử trùng lặp cosine/hash
   ├──► Tập Train SFT (`train_sft.jsonl`)
   ├──► Tập Preference DPO (`train_dpo.jsonl`: chosen vs rejected từ feedback/retries)
   └──► Tập Eval Đóng Băng (`eval/dev.jsonl` >= 60 mẫu, `eval/held_out.jsonl` >= 40 mẫu + SHA-256)
```

### Quy tắc bất biến về dữ liệu & Chấm điểm (`judge_score`)
1. **Ẩn danh hóa 2 lớp (PII Scrubbing):** Lớp Edge (`waitUntil`) chạy fast regex trước khi lưu `flywheel_samples`; lớp Rust `gw-cli flywheel export` chạy kiểm tra sâu lần hai (SĐT VN, email, CCCD/CMND, thẻ, token) trước khi xuất JSONL.
2. **Cách điền `judge_score` (Proposed Call):** Traffic thực mặc định ghi `schema_valid` (`1`/`0`) và để `judge_score = NULL` (trừ khi có `POST /admin/feedback`). Trước khi export SFT, chạy **`gw-cli flywheel score`** (chấm tự động bằng rule đầy đủ + Teacher LLM-as-judge ngoại tuyến) để điền `judge_score` `0.0..1.0` — hoặc dùng cờ `--allow-unscored` để lấy các mẫu `schema_valid = 1` khi bootstrapping vòng đầu.
3. **Đóng băng `eval/dev.jsonl` & `eval/held_out.jsonl`:** Ký `SHA256SUMS` ngay từ đầu; tuyệt đối không dùng dữ liệu từ `held_out` hay nguồn trùng lặp với `held_out` để train SFT/DPO.
   - **Schema JSONL chuẩn mỗi dòng:** `{ "id": "...", "task_type": "json_extract|tool_call", "messages": [...], "json_schema": {...}|null, "tools": [...]|null, "expected_json": {...}|null, "expected_tool_call": {...}|null, "should_abstain": false }`
   - Baseline của Teacher (`teacher_field_f1`, `p95_ttft_ms`) lưu tại `eval/baseline.json` để CI/CD và Promotion Gate đối chiếu.
4. **Cặp dữ liệu DPO thực tế:** Lấy chính các trường hợp Student hoặc Teacher lần 1 sinh JSON lỗi / sai dấu tiếng Việt (`rejected`) và mẫu sửa đúng đã xác nhận qua validator/feedback (`chosen`).

---

## 2. Pipeline Huấn luyện QLoRA / BF16-LoRA + DPO (`training/`)

Dựa trên kiểm chứng thực tế tháng 12/2026 ([09 — Model & Hardware Research](09-MODEL-AND-HARDWARE-RESEARCH.md)), pipeline chia **3 track rõ ràng** khớp đúng phần cứng local `RTX 5060 8 GB`, `Modal L4 24 GB` (`$30/mo` free), và `Cloudflare BYO-LoRA`:

### Track A — Local `RTX 5060 (8 GB Blackwell)` + `i7-10700 (23 GiB RAM)`
- **Student SFT nhanh:** **`Qwen/Qwen3.5-4B`** bằng **QLoRA 4-bit** (`~5–6 GB` peak VRAM, `max_seq_length <= 2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `r=16`, `lora_alpha=32`, **`adamw_8bit`** với `device_map={"": 0}`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, và `cut_cross_entropy` tùy chọn nhằm tránh thrash PCIe 3.0 x8 của `paged_adamw_8bit` trên RTX 5060 `8 GB`).
- **Private Zero-Quota Teachers (Sinh dữ liệu Flywheel miễn phí, không giới hạn RPD):**
  - **`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`** (`IQ3_S`, `3.50 bpw`, `10.50 GB` GPU + `0.93 GB` CPU BF16 embedding, `99.2%` base recovery) + `dspark` speculative decoding (`--spec-type draft-dspark --spec-draft-n-max 5`), chạy hybrid qua `llama-server b12611+` (`--n-cpu-moe 4 -fa on -ctk q4_0 -ctv q4_0 -t 8`).
  - **`Qwen/Qwen3.6-35B-A3B`** (`35B` MoE / `3B` active, đã đo `15–27 tok/s` với `--n-cpu-moe`).

### Track B — Modal Starter (`$30/tháng` free credit, GPU `L4 24 GB VRAM`) — Release Training
- **Vì sao train release trên Modal L4?** Unsloth khuyến cáo 4-bit QLoRA trên `Qwen3.5` có sai lệch lượng tử hóa khi backprop, còn **BF16 LoRA (`~10 GB` cho `4B`, `~22 GB` cho `9B`)** và **DPO/GRPO (`~12–18 GB`)** vượt `8 GB` của `RTX 5060`.
- **Thực thi (`M6` đã train & promote):** Train **`Qwen/Qwen3.5-4B`** với **BF16 LoRA SFT (94 steps) + DPO (47 steps, `beta=0.1`, `sft_lr=5e-5`, `--dpo-lr 2e-6`)** trên Modal L4 (`372` SFT + `372` DPO từ `Thienpkae/edge-gw-distill-v1`, `0` leak `eval/held_out.jsonl`), đạt `train_loss=0.3611`, `mean_token_accuracy=0.9414`, `rewards/accuracies=0.9808`, `rewards/margins=1.726`. Adapter (`84,968,408` B, SHA-256 `25e1d12cc21c4033a4976afb649d9b700300369ee71eb640cd08d6d21852a4e1`) lưu tại Modal Volume `gw-train-artifacts/qwen35-4b-bf16-dpo/final` và `hf://Thienpkae/edge-gw-qwen35-4b-dpo-v1`. Khi cần gắn HF token vào job Modal (`training/src/gw_train/train_modal_bf16_dpo.py:763-766`), đặt `MODAL_HF_SECRET_NAME` (mặc định rỗng → không gắn secret nào lên container Modal).

### Track C — Cloudflare Workers AI BYO-LoRA (`0 ms` Cold Start Edge Canary)
- **Base model:** **`mistralai/Mistral-7B-Instruct-v0.2`** (thuộc danh sách hỗ trợ chính thức `@cf/mistral/mistral-7b-instruct-v0.2-lora`; Cloudflare chưa hỗ trợ `Qwen3.5` hay `Gemma-4`).
- **`M6` thực thi & kiểm chứng:** Train BF16 LoRA trên `Modal L4` (do Kaggle T4 kernel `kymthin/edge-gw-mistral7b-byo-lora` ở trạng thái `QUEUED >99 min`, fallback `train_modal_bf16_dpo.py --track track_c --no-dpo` `62` steps trên `242` mẫu `json_extract`, `train_loss=1.039`, `mean_token_accuracy=0.8393`) → export adapter **unquantized** (`r=16`, `448` tensors, `171,354,415` B tổng < `300 MiB`, `"model_type": "mistral"`, `adapter_model.safetensors` `167,832,240` B SHA-256 `6312d22a9bf1f12ecb225cc7822a92780767df163ad740f68f49187e8f9b5700`, `hf://Thienpkae/edge-gw-mistral7b-byo-lora-v1`) → upload live lên CF Finetunes ID `6dbbf441-c2ac-476d-99e7-7ba0309bfaf7` (`gw-mistral7b-byo-lora-v1`). Direct inference đạt `30.48s` cold / `3.22s` warm JSON tiếng Việt NFC.

---

## 3. Lượng tử hóa & Ma trận Benchmark Thực Đo (`eval/held_out.jsonl`, `44` mẫu)

Mọi model sau khi hoàn tất SFT + DPO đều phải chạy **bảng đo đối chứng** trên cùng tập `eval/held_out.jsonl` (`SHA-256: 1113809fce022aa689179f8c9857136f07362e57877201b8be001e083790f462`, `--max_tokens 512`):

| Biến thể / Route | Định dạng | Mục tiêu triển khai | Schema Pass % | Field F1 | Delta F1 vs BF16 | Abstain / Tool Acc | P50 / P95 Latency | Thông lượng / VRAM |
|---|---|---|---:|---:|---:|---:|---|---|
| **Teacher Baseline (`eval/baseline.json`)** | Cloud API Reference | Promotion / Eval reference | `96.0%` (`0.9600`) | `0.9000` (`teacher_field_f1`) | `—` | `95.0%` (`0.9500`) / `—` | `P95 TTFT ref = 1200 ms` | `—` |
| **Student `Qwen3.5-4B` BF16 LoRA (`M6`)** | `BF16` (`quantization=none`) | Modal `L4` (`gw-modal-vllm-bf16`, stopped) | **`95.5%`** (`0.9545`) | **`0.8999`** | `0.0000` (baseline) | **`95.5%`** / **`100%`** | E2E `3123.5` / `4068.8 ms` | `15.5 tok/s`, `8.94 GiB` model / `11.24 GiB` KV |
| **Student `Qwen3.5-4B` FP8 (`M6` Active)** | **`FP8`** (`quantization=fp8`) | Modal `L4` (`gw-modal-vllm` direct `quant_benchmark.py`) | **`95.5%`** (`0.9545`) | **`0.8885`** | **`0.0114 <= 0.02` PASS** | **`95.5%`** / **`100%`** | E2E `2146.2` / `10200.8 ms` | `17.2 tok/s`, `5.43 GiB` model / `14.58 GiB` KV |
| **Student `Qwen3.5-4B` FP8 qua Prod Worker (`M8`, `--kv-cache-dtype auto`)** | `FP8` weights + `BF16` KV + XGrammar (`--stream`) | `https://edge-llm-gateway.khackho01125.workers.dev` | **`95.5%`** (`0.9545`) | **`0.8655`** (`96.2%` of `0.90`) | `—` (`>= 0.81` PASS) | **`95.5%`** / **`100%`** | TTFT `1825.9` / **`2197.3 ms`** (wall `2937.9`/`3501.7 ms`; uncalibrated `fp8` KV đạt `854.1`/`1549.7 ms` nhưng tụt schema `0.9318`) | `44/44` `modal-vllm`, `0` errors |
| **Student `Qwen3.5-4B` Merged Protected-GDN FP8 qua Prod Worker (`M9` Active)** | Offline merge + `llmcompressor` `FP8_DYNAMIC` (`linear_attn.*` giữ `BF16`) + `BF16` KV (`ENABLE_LORA=false`, `cpu=(4,8)`) | `https://edge-llm-gateway.khackho01125.workers.dev` (`/artifacts/qwen35-4b-dpo-fp8`) | **`95.5%`** (`0.9545`) | **`0.8657`** (`96.2%` of `0.90`) | `—` (`>= 0.81` PASS) | **`95.5%`** / **`100%`** | **TTFT `792.1` / `1542.8 ms`** (`-56.6%` p50 vs M8; **wall `2105.7` / `2848.9 ms`**) | `44/44` `modal-vllm`, `0` errors (`dev.jsonl` `20` mẫu đạt `1.0` schema / `0.9217` F1) |
| **Canary `Mistral-7B-v0.2` BYO-LoRA (`M6`, 5 mẫu)** | Unquantized LoRA (`r=16`) | `cf-byo-lora:@cf/mistral/mistral-7b-instruct-v0.2-lora` (`--stream`) | `0.0%` *(no XGrammar)* | `0.3451` | `—` | `100%` / `100%` (`5/5`) | TTFT `5054.3` / `6160.3 ms` | `5/5` `cf-byo-lora`, `0` errors |

> **Luật cứng chống suy giảm âm thầm:** Chỉ chấp nhận bản quantized (`NVFP4` / `Dynamic 2.0 Q4_K_M` / `AWQ` / `FP8`) nếu độ tụt `Field F1` so với `FP16`/`BF16` **không quá `2.0%`** (FP8 đạt `1.14%` = `0.0114`) và `JSON Schema Pass Rate >= 95.0%`. Ghi chú: ở `temperature=0` trên FP8 động, 1 mẫu abstention tiếng Việt có dao động biên (`41/44 = 93.2%` vs `42/44 = 95.5%`).

---

## 4. Triển khai Student Serving 0đ (Hai đường bổ trợ nhau)

Theo [ADR-004](adr/ADR-004-dual-student-serving-byo-lora-and-modal-vllm.md) và [ADR-006](adr/ADR-006-late-2026-standing-free-provider-pool-and-model-selection.md), hệ thống tách rõ **2 đường serving**:

### Đường 1 — Cloudflare Workers AI BYO-LoRA (`0 ms` Cold Start, ưu tiên Canary)
- **Điều kiện kỹ thuật bắt buộc (đã kiểm chứng 12/2026):**
  - Base model thuộc danh sách Cloudflare hỗ trợ `-lora`: `@cf/mistral/mistral-7b-instruct-v0.2-lora`, `@cf/google/gemma-2b-it-lora`, `@cf/google/gemma-7b-it-lora`, `@cf/meta-llama/llama-2-7b-chat-hf-lora`.
  - Adapter **KHÔNG được lượng tử hóa (unquantized)** — export đúng `adapter_model.safetensors` và `adapter_config.json` (bắt buộc có `"model_type": "mistral"` / `"gemma"` / `"llama"`).
  - Rank `r <= 32` (dùng `r=16`), dung lượng file `< 300 MB` (giới hạn tài khoản `100` adapters).
- **Lý do & hành vi thực tế:** Chạy bằng Punica multi-tenant LoRA kernel (`env.AI.run(model, { messages, lora: CF_BYO_LORA_ID })`) — **khuyên dùng `stream: true`** vì non-stream dễ vượt `TTFT_TIMEOUT_MS=8000` (~`30.48s` cold / `3.22–8s+` warm full completion), trong khi `auto:distilled` `json_extract` streaming đạt `1,120 ms` TTFT (`HTTP 200`).

### Đường 2 — Modal Serverless `vLLM V1 + XGrammar + GPU Snapshots` (`$30/tháng` free credit)
- Phục vụ **`Qwen/Qwen3.5-4B`** (`quantization=fp8`, mặc định `kv_cache_dtype="auto"` BF16 để giữ chuẩn `0.9545` schema / không dùng `--calculate-kv-scales` trên kiến trúc hybrid Gated DeltaNet; hỗ trợ opt-in `MODAL_VLLM_KV_CACHE_DTYPE=fp8`) trên image `nvidia/cuda:12.9.0-devel-ubuntu22.04` + `flashinfer-cubin` + `vllm>=0.17.0` (`0.34.0`), kèm LoRA (`--enable-lora --max-lora-rank 16 --lora-dtype bfloat16`), `--max-num-seqs 32`, `--max-num-batched-tokens 4096`, `--gpu-memory-utilization 0.85`, `--async-scheduling`, `--compilation-config` (`FULL_AND_PIECEWISE` sizes `[1,2,4,8,16]`), `orjson`/`uvloop`/`httptools` raw-byte pass-through proxy (`serving/modal_vllm.py`), và **`--structured-outputs-config.backend xgrammar`** trên GPU `L4`.
- **Biến cấu hình `serving/modal_vllm.py`:** `MODAL_VLLM_APP_NAME` (`gw-modal-vllm`), `MODAL_VLLM_MODEL`, `MODAL_VLLM_QUANTIZATION`, `MODAL_VLLM_KV_CACHE_DTYPE` (`auto` mặc định, `fp8` opt-in), `MODAL_VLLM_GPU`, `MODAL_VLLM_MAX_MODEL_LEN` (`4096`), `MODAL_VLLM_TOOL_CALL_PARSER` (`qwen3_coder`), `MODAL_VLLM_SECRET_NAME` (khi deploy phải truyền `gw-modal-vllm-auth`), `MODAL_VLLM_DEFAULT_LORA` (`qwen35-4b-bf16-dpo`), và `MODAL_VLLM_DISABLE_THINKING` (`true`).
- **Tối ưu Cold Start bằng Modal GPU Memory Snapshots (`~0.88 s` warm / snapshot resume):**
  - Bật `enable_memory_snapshot=True`, `experimental_options={"enable_gpu_snapshot": True}`, `scaledown_window=120`, `--enable-sleep-mode` trong `@modal.enter(snap=True)` + warmup base model lẫn LoRA+XGrammar + `POST /sleep?level=1`, persist `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` / `FLASHINFER_WORKSPACE_DIR` vào `gw-hf-cache`, và `@modal.enter()` gọi `POST /wake_up`.
  - Edge Worker dùng `MODAL_HEALTH_PREWARM_TIMEOUT_MS = 5000` (`MODAL_WARM_CACHE_TTL_MS = 90_000` + cột D1 `provider_health.warm_until` từ migration `0006`, probe `GET /health` không chặn trong `ctx.waitUntil` và đã xác minh `2/2` `auto:distilled` `tool_call` chạy vào `modal-vllm`).

---

## 5. Cổng Thăng hạng Tự động (Promotion Gate)

Student model chỉ được `gw-cli model promote` từ `candidate` → `canary` → `active` khi thỏa mãn **đồng thời 4 điều kiện** trên `eval/held_out.jsonl`:

1. `schema_pass_rate >= 0.95` (95% đầu ra hợp lệ tuyệt đối với JSON Schema; Student M6 đạt `0.9545`).
2. `field_f1 >= 0.90 * teacher_field_f1` (Student M6 đạt `0.863 >= 0.81`).
3. `abstention_accuracy >= 0.90` (Student M6 đạt `0.9545`).
4. `p95_ttft_ms <= PROMOTION_MAX_P95_TTFT_MS` (mặc định `1200` ms khi không set biến môi trường; `2500` ms trên Staging/Production để phản ánh cross-region `SIN ↔ Modal us-east`; Student M6 đạt **`2339 ms`** và đã promote lên **`active`** với ID `mv-qwen35-4b-bf16-dpo-fp8-v1`).
