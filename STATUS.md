# STATUS — edge-llm-gateway

Last updated: 2026-12-03 (Phase 0 — Documentation Suite Initialized)

## Current State: Phase 0 — Documentation & Late-2026 Model/Hardware Research Complete (No Application Code Written)

Repository `/home/ad1/Code/AI-Engineer-LLM/edge-llm-gateway` đã được khởi tạo độc lập với bộ tài liệu thiết kế chuẩn production (`01`–`09`, `ADR-001`–`006`), đã kiểm chứng cập nhật theo mặt bằng **tháng 12/2026** (Groq `qwen3.8-27b`/`gpt-oss-120b`, Gemini `3.5-flash-lite`/`3.8-flash`, Mistral, SambaNova, `@cf/qwen/qwen3-embedding-0.6b`, `Qwen3.5-4B/9B`, `Inkling-2-Mini-GSQ-RCO`, Blackwell `NVFP4`, `vLLM V1 + XGrammar`, và Modal GPU Memory Snapshots).

Chưa có mã nguồn ứng dụng (`worker/`, `crates/`, `ui/`, `training/`) được tạo nhằm tuân thủ quy trình chốt thiết kế trước khi lập kế hoạch triển khai M1.

## Verified Local Environment & Hardware (Checked 2026-12-03)

| Thành phần | Giá trị đo thực tế | Ghi chú cho triển khai |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, Blackwell `sm_120`, CUDA `13.3`) | QLoRA 4-bit `Qwen3.5-4B` (`~5–6 GB` VRAM), inference `NVFP4` / `Dynamic 2.0 GGUF`, hybrid `--n-cpu-moe` cho `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` |
| **CPU / RAM / Disk** | `Intel Core i7-10700` (`8C/16T`), `23 GiB` RAM (`12 GiB` available), `767 GB` trống | Đủ giữ MoE experts + `0.93 GB` BF16 embedding cho `llama-server b12611+` và chạy `gw-local` Axum |
| **Rust Toolchain** | `rustc 1.100.0`, `cargo 1.100.0`, target `wasm32-unknown-unknown`, `worker-build 0.9.0` | Không có `libssl-dev` / `sudo` trong WSL → bắt buộc dùng `rustls` |
| **Node / Python** | `node v22.23.5`, `npm 10.9.9`, `python3` | Đủ chạy Worker TS, React UI, Vitest, và training pipeline |

## Not Yet Built / Unverified

- Chưa có mã nguồn Worker (`worker/`), Rust workspace (`crates/`), UI (`ui/`), training scripts (`training/`), và GitHub Actions (`.github/workflows/`).
- Chưa tạo Cloudflare D1 database, Vectorize index, Workers AI BYO-LoRA upload, hay `wrangler secret` cho các provider bên ngoài.
- Chưa đo CPU time thực tế của `edge-llm-gateway` trên Cloudflare Workers Free, chưa chạy benchmark QLoRA/DPO/Quantization thực tế, và chưa kiểm thử tải (k6 / Rust burst).

## Ranked Next Steps

1. **Duyệt thiết kế Phase 0** và chốt bất kỳ câu hỏi mở nào (nếu có) trước khi sang bước lập kế hoạch chi tiết (`writing-plans`).
2. **M1 — Core Edge Gateway:** Dựng skeleton `worker/` (TypeScript) + `crates/gw-core` & `crates/gw-cli`, D1 migrations, Virtual Key auth, Atomic D1 Rate Limit, Multi-LLM Router (`auto:fastest`/`smart`/`quota`), Circuit Breaker, SSE pass-through, và burst test.
3. **M2 — 2-Tier Cache, Prompts, MCP & Local Axum:** Triển khai L1 Exact Cache + L2 Vectorize Semantic Cache, Prompt Registry + A/B split, Stateless `POST /mcp`, và `crates/gw-local`.
4. **M3 — Flywheel, QLoRA/DPO, Quantization, Serving & LLMOps:** Chạy benchmark domain JSON Extraction/Tool-Calling (RTX 5060 & Modal L4), triển khai BYO-LoRA / Modal `vLLM --enable-lora`, tích hợp Langfuse + Grafana OTLP + Admin UI.
5. **M4 — Production Hardening & CI/CD:** Kích hoạt GitHub Actions Eval Gate, chạy k6/Rust load test, diễn tập Runbooks và nghiệm thu live.
