# ADR-003: Atomic Rate Limiting trên D1 (và tùy chọn Upstash) thay cho Cloudflare Rate Limiting Binding

- **Trạng thái:** Accepted (2026-12-03)
- **Liên quan:** [03 — Data Model](../03-DATA-MODEL.md), [07 — LLMOps & Monitoring](../07-LLMOPS-MONITORING-AND-CICD.md)

## Context (Bối cảnh)
Một cổng API thương mại-sẵn sàng cần chặn chính xác RPM/RPD theo từng Virtual Key để không bị lạm dụng đốt sạch hạn mức free của Cerebras/Groq/Gemini.

Kết quả đo đạc burst thực tế từ dự án `vision-assistant/LESSONS.md` (2026-12-01) cho thấy **Cloudflare Rate Limiting binding KHÔNG chặn được burst đồng thời**: khi bắn `12` request song song vào endpoint giới hạn `6/phút` và `300` request song song vào endpoint giới hạn `120/phút`, toàn bộ request đều lọt qua mà không nhận `429`.

## Decision (Quyết định)
- **Không sử dụng** Cloudflare native Rate Limiting binding làm cơ chế kiểm soát quota.
- Thực thi Rate Limit bằng **câu lệnh SQLite nguyên tử trên D1**:
  `INSERT INTO rate_limit_windows ... ON CONFLICT DO UPDATE SET count = count + 1 RETURNING count`
  (hoặc qua Upstash Redis `INCR` + `EXPIRE` nếu bật cờ Redis rate limit).
- Mọi thay đổi ở lớp auth/rate limit bắt buộc phải pass bài **`gw-cli burst-test`** bắn `25` request song song.

## Alternatives Considered
- **Cloudflare Rate Limiting Binding:** Bị chứng minh thất bại với burst đồng thời do độ trễ đồng bộ eventual consistency.
- **Durable Objects cho mỗi API key:** Đòi hỏi cấu hình phức tạp hơn và tốn quota/chi phí Durable Objects khi scale nhiều key.

## Consequences
- **Tích cực:** Chặn chính xác tới từng request trong cùng một burst song song, không có race condition.
- **Đánh đổi:** Tốn `1` lượt ghi D1 cho mỗi request đi qua auth (`100,000 writes/ngày` Free Tier đủ cho vài chục nghìn request mỗi ngày; khi cần cao hơn có thể bật Upstash hoặc nâng gói).
