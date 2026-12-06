# ADR-006: Cập nhật Pool Provider Free & Lựa chọn Model Chuẩn Cuối 2026 (12/2026)

- **Trạng thái:** Accepted (2026-12-03 — Supersedes danh sách provider/model bản nháp đầu trong `01`–`08`)
- **Liên quan:** [09 — Model & Hardware Research](../09-MODEL-AND-HARDWARE-RESEARCH.md), [ADR-004](ADR-004-dual-student-serving-byo-lora-and-modal-vllm.md)

## Context (Bối cảnh)
Trong quá trình kiểm chứng lại từng nhà cung cấp API free và danh mục Hugging Face vào **tháng 12/2026**, một số giả định phổ biến từ 2024–2025 đã lỗi thời hoặc không còn phù hợp:
1. **Cerebras** đã bỏ free tier vĩnh viễn, chuyển sang gói `$5` trial 30 ngày yêu cầu thẻ thanh toán.
2. **GitHub Models** đã đóng cửa vĩnh viễn từ **2026-07-30**.
3. **GroqCloud** đã ngừng `llama-3.3-70b-versatile` và `llama-3.1-8b-instant` trên free tier, thay bằng `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, và `openai/gpt-oss-safeguard-20b` (kèm chính sách không tính cached prompt prefix vào hạn mức `8,000 TPM`).
4. **Google Gemini** đã deprecate `gemini-2.5-flash` từ **2026-12-01**, chuyển sang `gemini-3.5-flash-lite`, `gemini-3.8-flash` (và giữ `gemini-2.5-flash-lite`).
5. **Open-Weights & Edge Embeddings:** `Qwen3.5-4B/9B`, `Qwen3.6-35B-A3B`, `Inkling-2-Mini-GSQ-RCO` (`26.07B` looped MoE), `Gemma-4-E4B`, và `@cf/qwen/qwen3-embedding-0.6b` (`1024d`, `~9.3M` token/ngày free trên Workers AI) vượt trội hoàn toàn thế hệ `Qwen2.5-3B` và `bge-m3`.

## Decision (Quyết định)
1. **Chốt Pool Cloud `$0/tháng` mặc định (không cần thẻ tín dụng):**
   - **Tốc độ & Chính:** `Groq` (`qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`) + `Google Gemini` (`gemini-3.5-flash-lite`, `gemini-3.8-flash`) + `Mistral AI` + `SambaNova` (`openai/gpt-oss-120b`, `gemma-4-31B-it`) + `OpenRouter :free` + `Workers AI`.
   - **NVIDIA NIM** chỉ bật khi `X-Commercial-Safe: false` (do giới hạn phi thương mại của gói Developer free).
   - **Cerebras** chuyển sang tùy chọn phụ (chỉ chạy nếu có `CEREBRAS_API_KEY`).
   - **Embeddings mặc định:** `@cf/qwen/qwen3-embedding-0.6b` (`1024d`), fallback `@cf/baai/bge-m3`.
2. **Chốt 3 Track Model Open-Weights Tối ưu:**
   - **Track A (Local `RTX 5060 8 GB`):** `Qwen/Qwen3.5-4B` (QLoRA SFT), `Qwen/Qwen3.5-9B` (`NVFP4` / `Dynamic 2.0 GGUF`), và Private MoE Teachers (`Inkling-2-Mini-GSQ-RCO-IQ3_S` + `dspark`, `Qwen/Qwen3.6-35B-A3B`) qua `llama-server b12611+`.
   - **Track B (`Modal L4 24 GB`, `$30/mo` free):** `Qwen/Qwen3.5-4B/9B` (BF16 LoRA + DPO/GRPO + `FP8`/`AWQ`) phục vụ qua `vLLM V1 --enable-lora --enable-sleep-mode --structured-outputs-config.backend xgrammar` + **Modal GPU Memory Snapshots** (mục tiêu `~12s`; M6 đo thực tế **`15.88s`** GPU snapshot wake trên `L4`).
   - **Track C (`Cloudflare BYO-LoRA`, `0 ms` cold start):** `mistralai/Mistral-7B-Instruct-v0.2` (unquantized LoRA `r=16`, `< 300 MB`, `"model_type": "mistral"`).
3. **Loại bỏ cứng tên model khỏi logic code:** Mọi ID model đều cấu hình qua biến môi trường (`GROQ_MODEL`, `GEMINI_MODEL`, `CF_EMBEDDING_MODEL`,...) để thay thế không cần sửa mã nguồn khi hãng xoay vòng model.

## Consequences (Hệ quả)
- **Tích cực:** Toàn bộ kiến trúc bám sát thực tế tháng 12/2026, không bị dead-on-arrival do model deprecated hay free tier đóng cửa; khai thác trọn vẹn Blackwell `NVFP4`, `GSQ-RCO`, `XGrammar` và `Modal GPU Memory Snapshots`.
- **Đánh đổi:** Cần truyền tham số `--n-cpu-moe` khi chạy MoE Teacher `26B–35B` trên `RTX 5060 8 GB`, và cần tách riêng luồng train `BF16 LoRA` trên Modal L4 cho `Qwen3.5` để tránh sai số quant 4-bit khi training.

## M6 Verification Notes (2026-12-06)
- Đã kiểm chứng live trên Production: Track B `Qwen/Qwen3.5-4B` (`FP8`, `--structured-outputs-config.backend xgrammar`, GPU snapshot wake **`15.88s`**) đạt `active` (`mv-qwen35-4b-bf16-dpo-fp8-v1`) và Track C `mistralai/Mistral-7B-Instruct-v0.2` (train bằng `--track track_c --no-dpo` trên Modal L4 do Kaggle queue `>99 min`) chạy live trên CF BYO-LoRA ID `6dbbf441-c2ac-476d-99e7-7ba0309bfaf7`.
