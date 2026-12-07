# 01 — Product Requirements Document (PRD) & Scope

> **Trạng thái:** **M1–M4 Implemented & Superseded through M7** — các mục tiêu lõi M1–M4 đã triển khai hoàn chỉnh và mở rộng đến M7 trên Production/Staging; xem số đo thực tế và trạng thái live tại [STATUS.md](../STATUS.md) và [10 — Production Completion Spec](10-PRODUCTION-COMPLETION-SPEC.md).  
> **Mục tiêu cốt lõi:** Xây dựng một nền tảng **Multi-LLM Gateway, Distillation Flywheel & LLMOps** chuẩn production với tổng chi phí vận hành **$0/tháng**, tối ưu tối đa độ trễ, thông lượng và chất lượng đầu ra.

---

## 1. Tầm nhìn & Giá trị sản phẩm

Trong hệ sinh thái AI 2026, bài toán thực tế không nằm ở việc gọi được 1 API LLM, mà ở 4 nút thắt khi đưa vào sản phẩm thật:

1. **Phụ thuộc một nhà cung cấp & đụng trần free tier (`429`)**: Các provider free cuối 2026 đều có nút thắt riêng (Groq trần `8,000 TPM` / `200k TPD`; Gemini Flash free dùng dữ liệu để cải thiện sản phẩm; SambaNova chỉ ~`20 RPD`; OpenRouter `:free` giới hạn `50 RPD`; NVIDIA NIM cấm dùng thương mại; Cerebras đã bỏ free thường trực).
2. **Độ trễ lặp lại & lãng phí token**: nhiều truy vấn giống nhau hoặc tương đương ngữ nghĩa vẫn gọi lại LLM tốn `500–2,000 ms` và đốt quota.
3. **Khoảng trống giữa "Fine-tune / Quantize trong lab" và "Production Serving"**: model QLoRA/DPO và bản lượng tử hóa (GGUF/AWQ) thường nằm chết trong notebook vì không có dữ liệu thật từ production, không có điểm chuẩn so sánh với model lớn (Teacher), và không có cổng triển khai Canary an toàn.
4. **Thiếu LLMOps & kiểm soát chất lượng**: sửa prompt hoặc đổi model thường làm tụt chất lượng âm thầm nếu không có tracing, A/B test và cổng chặn tự động (Eval Regression Gate) trong CI/CD.

**`edge-llm-gateway`** giải quyết trọn vẹn 4 nút thắt trên thành **1 hệ thống khép kín 0đ**: vừa đóng vai trò cổng AI dùng hàng ngày qua chuẩn OpenAI + MCP, vừa tự động thu thập dữ liệu để chưng cất (distill) thành Student SLM nhỏ gọn chạy ở chi phí gần như bằng 0, có sẵn nền tảng multi-tenant/quota để thương mại hóa về sau.

---

## 2. Đối tượng sử dụng (User Personas)

| Persona | Nhu cầu chính | Tương tác với hệ thống |
|---|---|---|
| **AI Application Developer** | Cần 1 endpoint chuẩn OpenAI ổn định, TTFT thấp, không bao giờ chết vì `429` | Gọi `/v1/chat/completions`, `/v1/embeddings` với `model="auto:fastest"` hoặc `"auto:smart"` |
| **IDE / Agentic User** | Dùng công cụ AI (Cursor, Claude Desktop, agent nội bộ) kết nối qua chuẩn MCP | Kết nối `POST /mcp` (Stateless Streamable HTTP) gọi tool extract JSON, kiểm tra health provider, đọc prompt |
| **AI / LLMOps Engineer (Owner)** | Quản lý prompt, theo dõi P95 TTFT/error rate, xuất dữ liệu flywheel, train QLoRA/DPO, benchmark quantization và promote model | Dùng Rust CLI (`gw-cli`), Langfuse Cloud, Grafana Cloud và Admin Console (`ui/`) |
| **Future SaaS Tenant (Phase thương mại sau này)** | Cần API key riêng, hạn mức RPM/RPD tách biệt, đảm bảo dữ liệu nhạy cảm không rò rỉ | Dùng Virtual API Key (`gw_live_...`), header `X-Data-Privacy: strict`, theo dõi usage/cost ledger |

---

## 3. Bài toán chuẩn để chứng minh giá trị (Domain Benchmark Task)

Để toàn bộ vòng lặp **Teacher → Flywheel → QLoRA/DPO → Quantize → Student Serving → Eval Gate** tạo ra số liệu thật (không phải khung rỗng), sản phẩm chọn bài toán chuẩn:

### **Vietnamese & Bilingual Structured JSON Extraction + Function Calling**
- **Đầu vào:** Văn bản tiếng Việt hoặc song ngữ Anh–Việt (email hỗ trợ khách hàng, đoạn mô tả đơn hàng/hóa đơn, yêu cầu thao tác hệ thống) kèm JSON Schema hoặc danh sách tool declarations.
- **Đầu ra:** JSON hợp lệ 100% theo schema cho trước (hoặc `tool_calls` chuẩn OpenAI) — từ chối rõ ràng (`abstain` / `missing_fields`) khi văn bản nguồn thiếu thông tin, không bịa số liệu.
- **Vì sao chọn bài toán này?**
  1. Model nhỏ (`2B–9B`) sau khi fine-tune **QLoRA/BF16-LoRA + DPO** trên dữ liệu sạch có thể đạt chất lượng ngang ngửa model lớn (`70B+`) trong tác vụ hẹp nhưng với TTFT thấp hơn và không phụ thuộc hạn mức API bên ngoài.
  2. Đo được **định lượng tuyệt đối**, không cảm tính:
     - **JSON Schema Pass Rate** (`%` output parse được và hợp lệ với JSON Schema).
     - **Field Exact Match & Normalized F1** (có bảo toàn dấu tiếng Việt NFC).
     - **Tool-Call Accuracy** (đúng tên hàm + đúng kiểu/giá trị tham số).
     - **Abstention Accuracy** (không bịa khi trường thông tin không tồn tại).
     - **End-to-End Latency (`TTFT`, `Total ms`)** & **Quantization Quality Delta** (`Δ` điểm số khi nén `FP16 → NVFP4 / Q8_0 / Q4_K_M / AWQ / FP8`).

---

## 4. Goals, Non-Goals & Anti-Goals

### Goals (Phải đạt)
- **G1 — Zero-Cost Production Stack:** Chạy hoàn toàn trên các gói Free Tier đã kiểm chứng (`$0/tháng`), kích hoạt tính năng nâng cao dần chỉ bằng cách thêm `wrangler secret`.
- **G2 — Ultra-Low Latency Hot Path:** Edge Worker TypeScript đạt CPU time trung vị `<5 ms` (nằm dưới trần cứng `10 ms` của Cloudflare Workers Free), cold start `0 ms`, SSE pass-through không buffer.
- **G3 — Resilient Multi-LLM Routing:** Định tuyến thông minh qua pool `$0/tháng` đứng sẵn cuối 2026 (`Groq`, `Gemini 3.5/3.8 Flash`, `Mistral`, `SambaNova`, `OpenRouter :free`, `Workers AI`, tùy chọn `NVIDIA NIM` phi thương mại), tự động failover khi gặp `429`/`5xx`/timeout nhờ Circuit Breaker + EWMA latency + privacy/commercial filters.
- **G4 — 2-Tier Caching:** Giảm độ trễ truy vấn lặp xuống `<50 ms` và tiết kiệm quota upstream bằng L1 Exact Cache + L2 Semantic Cache (Vectorize + `@cf/qwen/qwen3-embedding-0.6b`).
- **G5 — End-to-End Distillation & Quantization:** Có quy trình tự động xuất dữ liệu từ Data Flywheel (ẩn PII) + Private MoE Teachers (`Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B`), huấn luyện QLoRA/BF16-LoRA + DPO (`RTX 5060` & `Modal L4`), lượng tử hóa (`NVFP4`/`Dynamic 2.0 GGUF`/`AWQ`/`FP8`), chạy **BYO-LoRA** (`0 ms` cold start) / **Modal `vLLM + XGrammar + GPU Snapshots`** và đánh giá bằng **Rust Eval Gate**.
- **G6 — Full LLMOps & Observability (`0 ms` overhead):** Ghi metrics/logs/traces qua `ctx.waitUntil` tới D1, Langfuse Cloud và Grafana Cloud OTLP; CI/CD tự động chặn deploy nếu eval hoặc burst test trượt.
- **G7 — Commercial-Ready Data Model:** Sẵn sàng bảng `tenants`, `api_keys`, `rate_limit_windows`, `request_logs` (có `estimated_cost_usd` và quota ngày/phút).

### Non-Goals (Không làm trong giai đoạn này để giữ kỷ luật scope)
- **NG1:** Không tích hợp cổng thanh toán (Stripe/VNPay/SePay), xuất hóa đơn tự động hay giao diện tự đăng ký SaaS công khai.
- **NG2:** Không self-host Kubernetes, ClickHouse, Langfuse hay Prometheus trên VPS (không có Oracle VPS và không phù hợp bài toán 0đ).
- **NG3:** Không hỗ trợ audio/video streaming hay sinh ảnh/video (chỉ tập trung Text Chat, Structured JSON, Tool-Calling, Embeddings).
- **NG4:** Không xây framework agent đa tác tử phức tạp kiểu CrewAI/AutoGen ở tầng Edge (trần `10 ms` CPU không dành cho vòng lặp agent dài).

### Anti-Goals (Những thất bại phải chủ động phòng tránh)
- **AG1 — Vượt trần `10 ms` CPU gây Cloudflare `Error 1102`:** Không nhồi WASM nặng, parser lớn hay vòng lặp JSON lồng nhau nhiều lần vào hot path.
- **AG2 — Bảo mật "trên giấy":** Không dựa vào Cloudflare Rate Limiting binding (đã chứng minh lọt burst); không lưu API key thô hay PII nhạy cảm vào log/cache/flywheel.
- **AG3 — Suy giảm chất lượng âm thầm:** Không promote prompt mới hoặc LoRA/quantized model mới nếu chưa chạy so sánh định lượng trên tập `held_out` cố định.
- **AG4 — Cold start GPU làm treo user:** Không đẩy traffic mặc định vào Modal `vLLM` khi container đang ngủ; luôn pre-warm `/health` hoặc ưu tiên **Workers AI BYO-LoRA** (`0 ms` cold start) cho Canary.

---

## 5. Lộ trình 4 Milestones & Tiêu chí nghiệm thu (Exit Gates)

| Milestone | Phạm vi chính | Tiêu chí nghiệm thu định lượng |
|---|---|---|
| **M1 — Core Edge Gateway** | Worker TS (`asia-southeast1`), D1 schema cốt lõi, Virtual Key auth (HMAC-SHA256), Atomic D1 Rate Limit, Multi-LLM Router (`auto:fastest`/`smart`/`quota`), Circuit Breaker, SSE pass-through, Rust `gw-core` & `gw-cli` (burst tester) | • `POST /v1/chat/completions` streaming & non-streaming chạy thật qua >= 2 providers<br>• Rust burst test `25` req song song chứng minh giới hạn RPM chặn đúng `429`<br>• Mô phỏng `429`/`5xx` provider A → tự failover sang provider B trong `1` request<br>• Edge CPU median `< 5 ms` trên light routes (đo qua `wrangler tail`; `0` `exceededCpu` dưới tải hỗn hợp) |
| **M2 — 2-Tier Cache, Prompts, MCP & Local Axum** | L1 Exact Cache (D1 + optional Upstash), L2 Vectorize Semantic Cache (`@cf/qwen/qwen3-embedding-0.6b`, cosine `>= 0.96`), Prompt Registry + A/B split, Stateless `POST /mcp`, Rust `gw-local` (Axum) | • L1 Cache hit `< 50 ms`, `X-GW-Cache-Status: HIT-L1`<br>• L2 Semantic Cache hit cho câu hỏi diễn đạt khác nhưng cùng nghĩa<br>• `POST /mcp` pass `initialize`, `tools/list`, `tools/call`<br>• `gw-local` chạy độc lập offline qua `llama-server`/mock không cần tài khoản cloud |
| **M3 — Flywheel, QLoRA/DPO, Quantization & LLMOps** | Data Flywheel + Private MoE Teachers (`Inkling-2-Mini-GSQ-RCO`/`Qwen3.6`), QLoRA/BF16-LoRA + DPO (`Qwen3.5-4B/9B` trên `RTX 5060` & `Modal L4`, `Mistral-7B` cho CF BYO-LoRA), `NVFP4`/`Dynamic 2.0 GGUF`/`AWQ` benchmark, Modal `vLLM + XGrammar + GPU Snapshots`, Shadow/Canary, Langfuse + Grafana OTLP, React Admin Console | • Tập eval đóng băng (`dev` >= 60 mẫu, `held_out` >= 40 mẫu) có SHA-256<br>• Bảng đo thật trước/sau fine-tune và bảng delta quant (`FP16`/`NVFP4`/`GGUF`/`AWQ`)<br>• Student đạt Schema Pass `>= 95%` và giữ `>= 90%` điểm Teacher trước khi promote<br>• Trace xuất hiện trên Langfuse & Grafana OTLP với `0 ms` cộng thêm vào TTFT |
| **M4 — Production Hardening, CI/CD & Drills** | GitHub Actions pipeline (lint, offline tests, staging deploy, Rust Eval Gate, k6 load test, prod deploy), Runbook drills (RB-01..RB-06), cập nhật `STATUS.md` | • CI tự động chặn khi sửa prompt/model làm tụt ngưỡng eval<br>• k6 + Rust load test `0` lỗi `Error 1102` trên Cloudflare Workers Free<br>• Diễn tập tối thiểu 2 runbook (429 storm + rollback) và ghi log kết quả thật |
