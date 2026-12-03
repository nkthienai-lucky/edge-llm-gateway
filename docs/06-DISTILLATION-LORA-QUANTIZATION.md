# 06 — Distillation, QLoRA/DPO, Quantization & Student Serving

> **Mục tiêu:** Biến dữ liệu chạy thật qua gateway thành vòng lặp tự cải tiến (**Data Flywheel**): trích xuất dữ liệu sạch → fine-tune **QLoRA SFT + DPO** → lượng tử hóa (**GGUF / AWQ**) có đo đạc đánh đổi → triển khai Student SLM lên **Cloudflare Workers AI BYO-LoRA (`0 ms` cold start)** và **Modal `vLLM`** ở chi phí **$0/tháng**.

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

## 2. Pipeline Huấn luyện QLoRA SFT + DPO (`training/`)

Để tương thích chặt chẽ với danh sách base model được **Cloudflare Workers AI BYO-LoRA** hỗ trợ (hiện hỗ trợ `Mistral-7B-v0.2`, `Gemma-1 2B/7B`, `Llama-2-7B`; chưa hỗ trợ `Qwen2.5` hay `Gemma-2`), pipeline chia **2 track rõ ràng và bổ trợ nhau**:

### Track A — GPU Local `NVIDIA RTX 5060` (`8,151 MiB` VRAM, CUDA `13.3`)
- **Mục tiêu:** Fine-tune tiếng Việt chất lượng cao & thực nghiệm Quantization `GGUF` (`FP16` vs `Q8_0` vs `Q4_K_M`) trên máy local (`Qwen/Qwen2.5-3B-Instruct`), đồng thời hỗ trợ train `google/gemma-2b-it` khi muốn test BYO-LoRA hoàn toàn offline/local không cần Modal.
- **Cấu hình QLoRA SFT an toàn `<6.5 GB` VRAM:**
  - `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.bfloat16`
  - `gradient_checkpointing=True`, `max_seq_length=1536`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`
  - LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`
  - Optimizer: `paged_adamw_8bit`, cosine LR `2e-4`, warmup `5%`.
- **Cấu hình DPO (TRL `DPOTrainer`):** chạy ngay trên adapter SFT với `beta=0.1`, `lr=5e-5`, `max_length=1536`, ưu tiên sửa lỗi schema JSON, sai kiểu dữ liệu và bịa trường khi văn bản thiếu thông tin.

### Track B — Modal Starter (`$30/tháng` credit free, GPU `L4 24 GB VRAM`) — Shared Cloud Base
- **Base model dùng chung cho cả 2 đường Cloud Serving:** **`mistralai/Mistral-7B-Instruct-v0.2`** (1 lần train QLoRA/DPO trên Modal L4 tạo ra **đồng thời** adapter unquantized `r=16` cho `@cf/mistral/mistral-7b-instruct-v0.2-lora` VÀ bản merged `AWQ 4-bit` + LoRA cho Modal `vLLM`).
- Bật `max_containers=1`, scale-to-zero, lưu Hugging Face cache trong `modal.Volume` để không tải lại weights nhiều lần.

---

## 3. Lượng tử hóa & Ma trận Benchmark (Quantization Lab)

Mọi model sau khi hoàn tất SFT + DPO đều phải chạy **bảng đo đối chứng 4 mức nén** trên cùng tập `eval/held_out.jsonl`:

| Biến thể | Định dạng | Mục tiêu triển khai | Các chỉ số bắt buộc đo & ghi vào `model_versions` |
|---|---|---|---|
| **Baseline Teacher** | Cloud API (`Gemini Flash` / `Cerebras`) | Đường chuẩn trần chất lượng | Schema Pass %, Field F1, Tool Acc, Abstain Acc, P50/P95 TTFT |
| **Zero-shot Base SLM** | `FP16` / `BF16` chưa fine-tune | Chứng minh mức tăng từ QLoRA+DPO | Như trên + Peak VRAM (MB) |
| **Student Merged `FP16`** | `safetensors` (`BF16/FP16`) | Mức chuẩn trước khi nén | Như trên + Disk size (GB) |
| **Student `Q8_0` / `AWQ 4-bit`** | `GGUF Q8_0` (local) & `AWQ` (Modal `vLLM`) | Cân bằng chất lượng / VRAM | Delta F1 so với `FP16`, Peak VRAM, tok/s |
| **Student `Q4_K_M`** | `GGUF Q4_K_M` (`llama.cpp` / Ollama) | Tối ưu CPU/RAM/8GB GPU | Delta F1 so với `FP16`, Peak VRAM, tok/s |

> **Luật cứng chống suy giảm âm thầm:** Chỉ chấp nhận bản quantized (`Q4_K_M` hoặc `AWQ`) nếu độ tụt `Field F1` so với `FP16` **không quá `2.0%`** và `JSON Schema Pass Rate >= 95.0%`.

---

## 4. Triển khai Student Serving 0đ (Hai đường bổ trợ nhau)

Theo [ADR-004](adr/ADR-004-dual-student-serving-byo-lora-and-modal-vllm.md), hệ thống tách rõ **2 artifact đầu ra** để tận dụng thế mạnh riêng của từng nền tảng free:

### Đường 1 — Cloudflare Workers AI BYO-LoRA (`0 ms` Cold Start, ưu tiên Canary)
- **Điều kiện kỹ thuật bắt buộc (đã kiểm chứng 2026):**
  - Base model thuộc danh sách Cloudflare hỗ trợ `-lora` (ví dụ `@cf/google/gemma-2b-it-lora`, `@cf/mistral/mistral-7b-instruct-v0.2-lora`, `@cf/meta-llama/llama-2-7b-chat-hf-lora`).
  - Adapter **KHÔNG được lượng tử hóa (unquantized)** — export đúng `adapter_model.safetensors` và `adapter_config.json` (bắt buộc có `"model_type": "gemma"` / `"mistral"` / `"llama"`).
  - Rank `r <= 32` (chúng ta dùng `r=16` nên đạt chuẩn dư dả), dung lượng file `< 300 MB` (giới hạn tài khoản `100` adapters).
- **Lý do dùng cho Canary:** Chạy bằng Punica multi-tenant LoRA kernel trên hạ tầng Workers AI — **không cold start**, không tốn `$30` credit Modal, gọi trực tiếp qua `env.AI.run(model, { messages, lora: CF_BYO_LORA_ID })`.

### Đường 2 — Modal Serverless `vLLM --enable-lora` (`$30/tháng` free credit)
- Phục vụ model **`mistralai/Mistral-7B-Instruct-v0.2`** **AWQ 4-bit** (hoặc `Qwen2.5-7B` nếu đánh giá riêng Track A+) kèm nhiều LoRA adapter động (`--enable-lora --max-loras 4`) trên GPU `L4`.
- Áp dụng đầy đủ bài học từ `vision-assistant/LESSONS.md`:
  - Bake hoặc cache Hugging Face weights vào `modal.Volume` + `CUDA_CACHE_PATH` để rút cold start.
  - Edge Worker **luôn gọi `GET /health` pre-warm** (hoặc kiểm tra warm flag) trước khi đẩy traffic; nếu container đang ngủ (`502/504`/timeout), Router **lập tức fallback** sang Teacher trong `0 ms` chờ đợi cho người dùng.

---

## 5. Cổng Thăng hạng Tự động (Promotion Gate)

Student model chỉ được `gw-cli model promote` từ `candidate` → `canary` → `active` khi thỏa mãn **đồng thời 4 điều kiện** trên `eval/held_out.jsonl`:

1. `schema_pass_rate >= 0.95` (95% đầu ra hợp lệ tuyệt đối với JSON Schema).
2. `field_f1 >= 0.90 * teacher_field_f1` (đạt ít nhất 90% chất lượng Teacher).
3. `abstention_accuracy >= 0.90` (không bịa trường khi thiếu dữ liệu).
4. `p95_ttft_ms <= 1200` trên đường serving mục tiêu (`cf-byo-lora` hoặc warm `modal-vllm`).
