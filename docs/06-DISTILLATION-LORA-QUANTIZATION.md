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
- **Student SFT nhanh:** **`Qwen/Qwen3.5-4B`** bằng **QLoRA 4-bit** (`~5–6 GB` peak VRAM, `max_seq_length <= 2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `r=16`, `lora_alpha=32`, `paged_adamw_8bit`).
- **Private Zero-Quota Teachers (Sinh dữ liệu Flywheel miễn phí, không giới hạn RPD):**
  - **`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`** (`IQ3_S`, `3.50 bpw`, `10.50 GB` GPU + `0.93 GB` CPU BF16 embedding, `99.2%` base recovery) + `dspark` speculative decoding (`--spec-type draft-dspark --spec-draft-n-max 5`), chạy hybrid qua `llama-server b12611+` (`--n-cpu-moe 4 -fa on -ctk q4_0 -ctv q4_0 -t 8`).
  - **`Qwen/Qwen3.6-35B-A3B`** (`35B` MoE / `3B` active, đã đo `15–27 tok/s` với `--n-cpu-moe`).

### Track B — Modal Starter (`$30/tháng` free credit, GPU `L4 24 GB VRAM`) — Release Training
- **Vì sao train release trên Modal L4?** Unsloth khuyến cáo 4-bit QLoRA trên `Qwen3.5` có sai lệch lượng tử hóa khi backprop, còn **BF16 LoRA (`~10 GB` cho `4B`, `~22 GB` cho `9B`)** và **DPO/GRPO (`~12–18 GB`)** vượt `8 GB` của `RTX 5060`.
- **Thực thi:** Train **`Qwen/Qwen3.5-4B`** hoặc **`Qwen/Qwen3.5-9B`** với **BF16 LoRA SFT + DPO (`beta=0.1`, `lr=5e-5`)** trên L4 (`max_containers=1`, cache weights trên `modal.Volume`).

### Track C — Cloudflare Workers AI BYO-LoRA (`0 ms` Cold Start Edge Canary)
- **Base model:** **`mistralai/Mistral-7B-Instruct-v0.2`** (thuộc danh sách hỗ trợ chính thức `@cf/mistral/mistral-7b-instruct-v0.2-lora`; Cloudflare chưa hỗ trợ `Qwen3.5` hay `Gemma-4`).
- Train BF16/QLoRA trên `Modal L4` → xuất adapter **unquantized** (`r=16`, `< 300 MB`, `"model_type": "mistral"`).

---

## 3. Lượng tử hóa & Ma trận Benchmark (Quantization Lab)

Mọi model sau khi hoàn tất SFT + DPO đều phải chạy **bảng đo đối chứng** trên cùng tập `eval/held_out.jsonl`:

| Biến thể | Định dạng | Mục tiêu triển khai | Các chỉ số bắt buộc đo & ghi vào `model_versions` |
|---|---|---|---|
| **Baseline Cloud Teacher** | Cloud API (`Gemini 3.5/3.8` / `Groq qwen3.8`) | Đường chuẩn cloud | Schema Pass %, Field F1, Tool Acc, Abstain Acc, P50/P95 TTFT |
| **Private MoE Teacher** | `Inkling-2-Mini-GSQ-RCO-IQ3_S` / `Qwen3.6-35B-A3B` | Đường chuẩn local/Modal free | Như trên + Peak VRAM/RAM, tok/s |
| **Zero-shot Base SLM** | `Qwen3.5-4B/9B` chưa fine-tune | Chứng minh mức tăng từ LoRA+DPO | Như trên + Peak VRAM (MB) |
| **Student Merged `FP16/BF16`** | `safetensors` | Mức chuẩn trước khi nén | Như trên + Disk size (GB) |
| **Student `Dynamic NVFP4` / `AWQ` / `FP8`** | `NVFP4` (`RTX 5060`), `FP8`/`AWQ` (`Modal vLLM`) | Inference tốc độ cao trên GPU | Delta F1 so với `FP16`, Peak VRAM, tok/s |
| **Student `Dynamic 2.0 GGUF` (`Q4_K_M` / `Q8_0`)** | `Unsloth Dynamic 2.0 GGUF` (`llama-server`) | Tối ưu 8 GB VRAM / CPU RAM | Delta F1 so với `FP16`, Peak VRAM, tok/s |

> **Luật cứng chống suy giảm âm thầm:** Chỉ chấp nhận bản quantized (`NVFP4` / `Dynamic 2.0 Q4_K_M` / `AWQ` / `FP8`) nếu độ tụt `Field F1` so với `FP16` **không quá `2.0%`** và `JSON Schema Pass Rate >= 95.0%`.

---

## 4. Triển khai Student Serving 0đ (Hai đường bổ trợ nhau)

Theo [ADR-004](adr/ADR-004-dual-student-serving-byo-lora-and-modal-vllm.md) và [ADR-006](adr/ADR-006-late-2026-standing-free-provider-pool-and-model-selection.md), hệ thống tách rõ **2 đường serving**:

### Đường 1 — Cloudflare Workers AI BYO-LoRA (`0 ms` Cold Start, ưu tiên Canary)
- **Điều kiện kỹ thuật bắt buộc (đã kiểm chứng 12/2026):**
  - Base model thuộc danh sách Cloudflare hỗ trợ `-lora`: `@cf/mistral/mistral-7b-instruct-v0.2-lora`, `@cf/google/gemma-2b-it-lora`, `@cf/google/gemma-7b-it-lora`, `@cf/meta-llama/llama-2-7b-chat-hf-lora`.
  - Adapter **KHÔNG được lượng tử hóa (unquantized)** — export đúng `adapter_model.safetensors` và `adapter_config.json` (bắt buộc có `"model_type": "mistral"` / `"gemma"` / `"llama"`).
  - Rank `r <= 32` (dùng `r=16`), dung lượng file `< 300 MB` (giới hạn tài khoản `100` adapters).
- **Lý do dùng cho Canary:** Chạy bằng Punica multi-tenant LoRA kernel trên hạ tầng Workers AI — **không cold start**, không tốn `$30` credit Modal, gọi trực tiếp qua `env.AI.run(model, { messages, lora: CF_BYO_LORA_ID })`.

### Đường 2 — Modal Serverless `vLLM V1 + XGrammar + GPU Snapshots` (`$30/tháng` free credit)
- Phục vụ **`Qwen/Qwen3.5-4B`** hoặc **`Qwen/Qwen3.5-9B`** (`FP8`/`AWQ`) kèm nhiều LoRA adapter động (`--enable-lora --max-loras 4`) và **`--guided-decoding-backend xgrammar`** (ép **100% đầu ra đúng JSON Schema** với chi phí `<5–10%` latency) trên GPU `L4`.
- **Tối ưu Cold Start bằng Modal GPU Memory Snapshots (~`12s` thay vì `~118s`):**
  - Bật `enable_memory_snapshot=True`, `experimental_options={"enable_gpu_snapshot": True}`, `scaledown_window=120`, `--enable-sleep-mode` trong `@modal.enter(snap=True)` + `POST /sleep`, và `@modal.enter()` gọi `POST /wake_up`.
  - Edge Worker vẫn gọi `GET /health` kiểm tra/đánh thức và **fallback ngay sang Teacher** nếu Modal đang restore snapshot (`~12s`) để người dùng không phải chờ.

---

## 5. Cổng Thăng hạng Tự động (Promotion Gate)

Student model chỉ được `gw-cli model promote` từ `candidate` → `canary` → `active` khi thỏa mãn **đồng thời 4 điều kiện** trên `eval/held_out.jsonl`:

1. `schema_pass_rate >= 0.95` (95% đầu ra hợp lệ tuyệt đối với JSON Schema).
2. `field_f1 >= 0.90 * teacher_field_f1` (đạt ít nhất 90% chất lượng Teacher).
3. `abstention_accuracy >= 0.90` (không bịa trường khi thiếu dữ liệu).
4. `p95_ttft_ms <= 1200` trên đường serving mục tiêu (`cf-byo-lora` hoặc warm `modal-vllm`).
