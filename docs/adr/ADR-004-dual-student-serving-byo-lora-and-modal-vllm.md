# ADR-004: Dual Student Serving — Kết hợp Cloudflare BYO-LoRA (`0 ms` Cold Start) và Modal `vLLM`

- **Trạng thái:** Accepted (2026-12-03)
- **Liên quan:** [06 — Distillation, LoRA & Quantization](../06-DISTILLATION-LORA-QUANTIZATION.md)

## Context (Bối cảnh)
Sau khi fine-tune Student SLM bằng QLoRA + DPO, thách thức lớn nhất ở mức chi phí **$0/tháng** là đưa model lên chạy thật mà không làm người dùng treo chờ GPU khởi động nguội (`30–135 giây` cold start trên Modal GPU), đồng thời vẫn đáp ứng được cả hai nhu cầu kỹ thuật:
1. Chạy **BYO-LoRA** trên hạ tầng serverless miễn phí (`0 ms` cold start).
2. Chạy **Quantized Model (AWQ 4-bit / GGUF)** với **`vLLM --enable-lora`** để đo đạc thực tế tốc độ và độ tụt chất lượng khi lượng tử hóa.

Đặc tả Cloudflare Workers AI BYO-LoRA (2026) yêu cầu adapter **unquantized**, `r <= 32`, `< 300 MB`, trên các base model được hỗ trợ (`gemma-2b-it-lora`, `mistral-7b-instruct-v0.2-lora`, `llama-2-7b-chat-hf-lora`). Trong khi đó, Modal Starter cho `$30/tháng` credit miễn phí chạy `vLLM` với `AWQ 4-bit` + LoRA động trên GPU `L4 24 GB`.

## Decision (Quyết định)
Áp dụng mô hình **Dual Student Serving** với cấu trúc 2 track rõ ràng:
1. **Shared Cloud Serving Track (`mistralai/Mistral-7B-Instruct-v0.2` trên Modal L4):** Từ **cùng 1 lần train QLoRA + DPO**, xuất song song:
   - **Primary Canary Endpoint (`0 ms` cold start):** Export **unquantized LoRA adapter** (`r=16`, có `"model_type": "mistral"` trong `adapter_config.json`) lên **Cloudflare Workers AI `@cf/mistral/mistral-7b-instruct-v0.2-lora`** — chạy trong `10,000 Neurons/ngày` free, ưu tiên phục vụ traffic `auto:distilled` và Canary.
   - **Quantized vLLM Endpoint (`$30/mo` credit):** Export bản **merged AWQ 4-bit / multi-LoRA** chạy trên **Modal `vLLM --enable-lora`** (`max_containers=1`, `modal.Volume` cache weights) để benchmark thực tế `AWQ` và `vLLM` serving; Edge Worker luôn dùng `/health` pre-warm và tự động fallback ngay sang Teacher nếu Modal đang ngủ.
2. **Local 8GB Quantization Track (`Qwen/Qwen2.5-3B-Instruct` trên `RTX 5060`):** Train QLoRA/DPO cục bộ và xuất `GGUF FP16 / Q8_0 / Q4_K_M` để đo hoàn chỉnh ma trận đánh đổi chất lượng–tốc độ–VRAM tiếng Việt (kèm tùy chọn `google/gemma-2b-it` nếu muốn test BYO-LoRA hoàn toàn từ máy local).

## Alternatives Considered
- **Chỉ dùng Modal `vLLM`:** Dễ gặp cold start `> 30s` cho request đầu tiên hoặc cạn `$30` credit nếu giữ warm container.
- **Chỉ dùng Cloudflare BYO-LoRA:** Không thực hành và benchmark được **model quantization (AWQ/GGUF)** và **`vLLM`** ở tầng serving thật.

## Consequences
- **Tích cực:** Kết hợp được cả độ mượt `0 ms` cold start cho Canary lẫn trải nghiệm thực chiến với `vLLM` + `AWQ 4-bit` + `GGUF` ở tổng chi phí `$0/tháng`.
- **Đánh đổi:** Pipeline `training/` phải đóng gói 2 biến thể artifact cho mỗi lần release model mới (1 adapter unquantized, 1 bản merged/quantized).
