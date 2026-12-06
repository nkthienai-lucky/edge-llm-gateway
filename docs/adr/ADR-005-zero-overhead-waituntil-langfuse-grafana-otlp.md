# ADR-005: Telemetry `0 ms` Overhead qua `ctx.waitUntil` tới D1 + Langfuse Cloud + Grafana OTLP

- **Trạng thái:** Accepted (2026-12-03)
- **Liên quan:** [07 — LLMOps, Monitoring & CI/CD](../07-LLMOPS-MONITORING-AND-CICD.md)

## Context (Bối cảnh)
Một hệ thống LLMOps chuẩn production cần đầy đủ cả 2 lớp quan sát:
- **LLM-specific Observability:** trace từng turn, prompt version, token usage, feedback/eval score (Langfuse).
- **Infra & SRE Observability:** latency histogram P50/P95/P99, tỷ lệ lỗi `429`/`5xx`, CPU time, alert rules, load testing (Grafana / Prometheus / Tempo / Loki / k6).

Việc self-host Langfuse v3 (yêu cầu ClickHouse + Redis + Postgres) hoặc Prometheus + Grafana trên free tier là bất khả thi khi không có VPS. Đồng thời, nếu gửi HTTP telemetry đồng bộ trong đường chính của request sẽ làm tăng độ trễ TTFT của người dùng và ngốn ngân sách `10 ms` CPU.

## Decision (Quyết định)
- Đẩy toàn bộ telemetry bất đồng bộ trong **`ctx.waitUntil(Promise.allSettled([...]))`** sau khi response đã stream xong (hoặc trả từ cache), đảm bảo **`0 ms` độ trễ cộng thêm cho người dùng**.
- Ghi song song 3 đích (kích hoạt lũy tiến bằng secret):
  1. **Cloudflare D1 (`request_logs` + `hourly_rollups`)** — luôn bật, phục vụ Admin Console tích hợp.
  2. **Langfuse Cloud Free** (`50k units/tháng`, Langfuse v4 `POST /api/public/otel/v1/traces` kèm `x-langfuse-ingestion-version: 4` và `POST /api/public/scores` cho feedback; được nâng cấp từ v3 `/api/public/ingestion` sau khi Langfuse Cloud ngưng v3 vào 2026-11-16) — mặc định chỉ gửi các request `MISS` / `BYPASS` / `experiment` để tiết kiệm quota `50k/tháng`.
  3. **Grafana Cloud Free** (OTLP/HTTP JSON tới Tempo + Prometheus + Loki, nằm trong `50 GB` logs/traces & `10k` series/tháng).

## Alternatives Considered
- **Chỉ ghi vào D1:** Thiếu hệ sinh thái Prompt Management, Trace Tree, Eval Score của Langfuse và thiếu Histogram/Alerting/OTLP chuẩn SRE của Grafana.
- **Dùng OpenTelemetry SDK đầy đủ trên Edge Worker:** Các gói OTel Node/JS chuẩn có bundle nặng và chi phí CPU cao, dễ vượt trần `10 ms` CPU; tự build OTLP/HTTP JSON payload gọn nhẹ tốn `< 0.5 ms` CPU.

## Consequences
- **Tích cực:** Đạt chuẩn LLMOps + SRE đầy đủ với `$0/tháng` và không làm chậm bất kỳ request nào của người dùng.
- **Đánh đổi:** Khi triển khai cần tự build payload OTLP/HTTP JSON gọn nhẹ tới cả Langfuse v4 (`/api/public/otel/v1/traces` + `/api/public/scores`) và Grafana Cloud (với giới hạn kích thước `< 3.5 MB` và fallback cắt bớt input/output) thay vì cài SDK OTel cồng kềnh.
