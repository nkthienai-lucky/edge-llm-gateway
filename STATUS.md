# STATUS — edge-llm-gateway

Last updated: 2026-12-03 (Phase 0 — Documentation Suite Initialized)

## Current State: Phase 0 — Documentation & Architecture Specification Complete (No Application Code Written)

Repository `/home/ad1/Code/AI-Engineer-LLM/edge-llm-gateway` đã được khởi tạo độc lập với bộ tài liệu thiết kế chuẩn production (PRD, Architecture, Data Model, API & MCP Spec, Routing/Cache/Failover, Distillation/LoRA/Quantization, LLMOps/Monitoring/CI-CD, Runbooks, và ADR-001..005).

Chưa có mã nguồn ứng dụng (`worker/`, `crates/`, `ui/`, `training/`) được tạo nhằm tuân thủ quy trình chốt thiết kế trước khi lập kế hoạch triển khai M1.

## Verified Local Environment & Hardware (Checked 2026-12-03)

| Thành phần | Giá trị đo thực tế | Ghi chú cho triển khai |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 5060` (`8,151 MiB` VRAM, CUDA `13.3`) | Phù hợp QLoRA 2B–3B (NF4/bf16, `<6.5 GB` VRAM) và GGUF benchmark local |
| **RAM / Disk** | `23 GiB` RAM (`12 GiB` available), `767 GB` trống trên `/home/ad1` | Đủ chạy local Axum, Docker/vitest, và lưu checkpoints tạm |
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
