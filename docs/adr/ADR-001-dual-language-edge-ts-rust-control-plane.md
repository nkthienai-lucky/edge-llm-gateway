# ADR-001: Dual-Language Architecture — TypeScript cho Edge Hot Path + Rust cho Control Plane & LLMOps

- **Trạng thái:** Accepted (2026-12-03)
- **Liên quan:** [02 — Architecture](../02-ARCHITECTURE.md), [AGENTS.md](../../../AGENTS.md)

## Context (Bối cảnh)
Quy ước workspace ưu tiên dùng **Rust** làm ngôn ngữ mặc định cho dự án mới, đồng thời yêu cầu sản phẩm này chạy ở chi phí **$0/tháng** trên **Cloudflare Workers Free** (giới hạn cứng **10 ms CPU time / request**).

Tuy nhiên, phép đo thực tế từ dự án tiền nhiệm (`knowledge-assistant/LESSONS.md`, 2026-12-02) trên chính Cloudflare Workers Free cho thấy:
- `workers-rs` (Rust biên dịch sang WASM): **20 ms median / 31 ms p90 CPU** (bản Rust tối ưu nhất vẫn tốn **17.5 ms**).
- TypeScript thuần: **5 ms median / 9 ms max CPU**.

Ngoài ra, môi trường WSL hiện tại không có `libssl-dev` và `sudo`, nên mọi crate Rust dùng `native-tls` (OpenSSL hệ thống) đều lỗi khi biên dịch.

## Decision (Quyết định)
Áp dụng kiến trúc tách đôi **Dual-Language**:
1. **TypeScript thuần** cho **Edge Hot Path (`worker/`)** trên Cloudflare Workers Free — giữ CPU median `< 5 ms`, không chạm trần `10 ms` gây `Error 1102`.
2. **Rust Workspace (`crates/` — `gw-core`, `gw-cli`, `gw-local`)** dùng thuần `rustls` (cấm `native-tls`) cho **Control Plane CLI, Local Native Axum Server, Eval Regression Gate, Burst Load Tester và Flywheel PII Scrubber/Exporter**.
3. **Python (`training/`)** chỉ dùng cho phần huấn luyện QLoRA/DPO, lượng tử hóa GGUF/AWQ và Modal `vLLM` (nơi hệ sinh thái PyTorch/PEFT/TRL/vLLM là tiêu chuẩn bắt buộc).

## Alternatives Considered (Các phương án đã xét)
- **Full Rust (`workers-rs` trên Edge + Rust CLI):** Vi phạm giới hạn `10 ms` CPU của Workers Free (20–31 ms), gần như chắc chắn gây `Error 1102` khi stream SSE + hash cache + telemetry.
- **Full TypeScript / Node.js cho cả CLI & Local Server:** Bỏ qua thế mạnh an toàn kiểu, tốc độ concurrency cao khi bắn burst load test và chia sẻ spec dữ liệu chặt chẽ của Rust; không tận dụng được toolchain Rust 1.100.0 đã có sẵn.

## Consequences (Hệ quả)
- **Tích cực:** Đạt `< 5 ms` CPU trên Cloudflare Free đồng thời giữ chất lượng kỹ thuật cao của Rust ở tầng eval, burst testing, PII scrubbing và local server.
- **Đánh đổi:** Cần giữ hợp đồng canonical cache key và schema JSON đồng bộ tuyệt đối giữa TypeScript (`worker/`) và Rust (`crates/gw-core`) bằng test vector dùng chung.
