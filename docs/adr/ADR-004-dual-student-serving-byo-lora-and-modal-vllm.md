# ADR-004: Dual Student Serving — Kết hợp Cloudflare BYO-LoRA (`0 ms` Cold Start) và Modal `vLLM`

- **Trạng thái:** Accepted (2026-12-03)
- **Liên quan:** [06 — Distillation, LoRA & Quantization](../06-DISTILLATION-LORA-QUANTIZATION.md)

## Context (Bối cảnh)
Sau khi fine-tune Student SLM bằng QLoRA/BF16-LoRA + DPO, thách thức lớn nhất ở mức chi phí **$0/tháng** là đưa model lên chạy thật mà không làm người dùng treo chờ GPU khởi động nguội (`30–135 giây` cold start trên Modal GPU), đồng thời vẫn đáp ứng được cả hai nhu cầu kỹ thuật:
1. Chạy **BYO-LoRA** trên hạ tầng serverless miễn phí (`0 ms` cold start).
2. Chạy **Quantized Model (`FP8` / `AWQ` / `NVFP4` / `Dynamic 2.0 GGUF`)** với **`vLLM V1 + XGrammar + --enable-lora`** để đo đạc thực tế tốc độ và độ tụt chất lượng khi lượng tử hóa.

Đặc tả Cloudflare Workers AI BYO-LoRA (2026) yêu cầu adapter **unquantized**, `r <= 32`, `< 300 MB`, trên các base model được hỗ trợ (`gemma-2b-it-lora`, `mistral-7b-instruct-v0.2-lora`, `llama-2-7b-chat-hf-lora`). Trong khi đó, Modal Starter cho `$30/tháng` credit miễn phí chạy `vLLM` với `FP8`/`AWQ` + LoRA động trên GPU `L4 24 GB` và hỗ trợ GPU Memory Snapshots (`~12s` restore).

## Decision (Quyết định)
Áp dụng mô hình **Dual Student Serving** phối hợp với 3 Track model tối ưu cuối 2026:
1. **Primary Canary Endpoint (`0 ms` cold start — `Mistral-7B-Instruct-v0.2` trên CF BYO-LoRA):** Export **unquantized LoRA adapter** (`r=16`, `< 300 MB`, `"model_type": "mistral"`) lên **Cloudflare Workers AI `@cf/mistral/mistral-7b-instruct-v0.2-lora`** — chạy trong `10,000 Neurons/ngày` free, ưu tiên phục vụ traffic `auto:distilled` và Canary.
2. **High-Accuracy Student Endpoint (`$30/mo` credit — `Qwen/Qwen3.5-4B` / `9B` trên Modal `vLLM V1 + XGrammar`):** Train **BF16 LoRA + DPO/GRPO** trên Modal L4, serve bản **`FP8` / `AWQ` + `--enable-lora` + `--guided-decoding-backend xgrammar`** (đảm bảo 100% cú pháp JSON Schema), kết hợp **Modal GPU Memory Snapshots** (`--enable-sleep-mode`, rút cold start từ `~118s` xuống **`~12s`**). Edge Worker vẫn kiểm tra `/health` và fallback ngay sang Teacher nếu container đang restore.
3. **Local Blackwell Quantization & Teacher Lab (`RTX 5060 8 GB`):** Train thử nghiệm `Qwen/Qwen3.5-4B` QLoRA 4-bit, đo benchmark **`Dynamic NVFP4` / `Unsloth Dynamic 2.0 GGUF`**, và chạy Private MoE Teachers (`Inkling-2-Mini-GSQ-RCO-IQ3_S`, `Qwen3.6-35B-A3B`) qua `llama-server b12611+`.

## Alternatives Considered
- **Chỉ dùng Modal `vLLM`:** Dễ gặp cold start `> 30s` cho request đầu tiên hoặc cạn `$30` credit nếu giữ warm container.
- **Chỉ dùng Cloudflare BYO-LoRA:** Không thực hành và benchmark được **model quantization (`NVFP4` / `Dynamic 2.0 GGUF` / `AWQ` / `FP8`)** và **`vLLM + XGrammar`** ở tầng serving thật.

## Consequences
- **Tích cực:** Kết hợp được cả độ mượt `0 ms` cold start cho Canary lẫn trải nghiệm thực chiến với `vLLM V1 + XGrammar + GPU Snapshots` và `NVFP4`/`GGUF` ở tổng chi phí `$0/tháng`.
- **Đánh đổi:** Pipeline `training/` phải đóng gói 2 biến thể artifact cho mỗi lần release model mới (1 adapter unquantized, 1 bản merged/quantized).
