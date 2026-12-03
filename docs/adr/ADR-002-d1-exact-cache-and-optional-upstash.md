# ADR-002: L1 Exact Cache dùng Cloudflare D1 (và tùy chọn Upstash Redis) thay cho `caches.default` / KV

- **Trạng thái:** Accepted (2026-12-03)
- **Liên quan:** [03 — Data Model](../03-DATA-MODEL.md), [05 — Routing, Cache & Failover](../05-ROUTING-CACHE-AND-FAILOVER.md)

## Context (Bối cảnh)
Gateway cần tầng L1 Exact Cache siêu nhanh cho các truy vấn lặp (`temperature=0`) để trả kết quả `< 50 ms` và tiết kiệm quota LLM free. Khi khảo sát 3 primitive cache phổ biến trên Cloudflare Free:
1. **`caches.default` (Cache API):** Hoạt động ngầm như **no-op** (luôn MISS) trên tên miền `*.workers.dev` nếu chưa gắn Custom Domain riêng (trừ khi dùng cấu hình Workers Cache mới theo HTTP `Cache-Control`, vốn khó kiểm soát với `POST` JSON body và invalidation theo `tenant_id`).
2. **Workers KV Free:** Cho phép `100,000 reads/ngày` nhưng chỉ **`1,000 writes/ngày`** — quá thấp cho một cache ghi liên tục khi traffic thực tế chạy qua gateway.
3. **Cloudflare D1 Free:** Cho phép **`5,000,000 reads/ngày`** và **`100,000 writes/ngày`** (`500 MB/DB`).
4. **Upstash Redis Free:** Cho phép **`500,000 commands/tháng`** (`~16,000 cmds/ngày`).

## Decision (Quyết định)
- Dùng bảng **D1 `exact_cache`** (khóa chính `cache_key` là SHA-256 canonical) làm **L1 Exact Cache mặc định** — hoạt động ngay cả trên `*.workers.dev`, không cần thêm tài khoản ngoài và chịu được tới `100k writes/ngày`.
- Hỗ trợ **Upstash Redis Free** như một **L1 Accelerator tùy chọn** (tự động bật khi có `UPSTASH_REDIS_REST_URL` + `UPSTASH_REDIS_REST_TOKEN`) để giảm độ trễ đọc xuống `~10–25 ms`.

## Alternatives Considered
- **Dựa vào `caches.default`:** Thất bại hoàn toàn trên `*.workers.dev` khi demo/staging chưa có domain riêng.
- **Dùng Workers KV làm L1 Cache:** Cạn quota `1,000 writes/ngày` chỉ sau vài giờ chạy eval hoặc traffic vừa phải.

## Consequences
- **Tích cực:** L1 Cache hoạt động ổn định 100% trên mọi môi trường (`local`, `*.workers.dev`, `custom domain`), hỗ trợ xóa theo `tenant_id` / `prompt_ref` dễ dàng bằng SQL.
- **Đánh đổi:** D1 latency cao hơn Redis vài mili-giây (`~15–40 ms`), và cần Cron `0 */6 * * *` dọn dòng hết hạn để giữ D1 dưới `500 MB`.
