# LESSONS — edge-llm-gateway

Append-only log. Format mỗi mục: ngày, phân loại (`SUCCESS` / `WARNING` / `FAILURE`), chuyện gì xảy ra, vì sao, lần sau làm gì.

---

## 2026-12-03 WARNING: Rust/WASM (`workers-rs`) vượt trần 10 ms CPU của Cloudflare Workers Free

- **What happened:** Tham chiếu phép đo thực tế từ dự án tiền nhiệm (`knowledge-assistant/LESSONS.md`) cho thấy request path viết bằng `workers-rs` tiêu tốn `20 ms` median / `31 ms` p90 CPU (ngay cả bản Rust tối ưu vẫn mất `17.5 ms`), trong khi TypeScript thuần chỉ mất `5 ms` median / `9 ms` max.
- **Why:** Chi phí khởi tạo WASM isolate và marshaling FFI giữa JS runtime và WASM ăn hết ngân sách `10 ms` CPU hard cap của gói Workers Free.
- **Next time:** Dùng **TypeScript thuần** cho toàn bộ Cloudflare Edge Hot Path (`worker/`) nhằm giữ CPU `<5 ms`; dùng **Rust (`crates/`)** cho Control Plane CLI, local native Axum server, Eval Regression Runner, Burst Load Tester và Flywheel Curator. (Xem [ADR-001](docs/adr/ADR-001-dual-language-edge-ts-rust-control-plane.md).)

## 2026-12-03 WARNING: `caches.default` là silent no-op trên `*.workers.dev` và KV Free bị nghẽn `1,000 writes/ngày`

- **What happened:** Khảo sát giới hạn Cloudflare Workers Free cho thấy `caches.default.match()`/`put()` âm thầm không lưu cache (luôn MISS) nếu Worker chỉ chạy trên subdomain `*.workers.dev` mà chưa gắn Custom Domain; đồng thời Workers KV Free giới hạn chỉ `1,000 writes/ngày`.
- **Why:** Cache API truyền thống gắn với Cloudflare Zone của Custom Domain, còn KV tối ưu read-heavy nên quota ghi miễn phí rất thấp.
- **Next time:** Dùng bảng **D1 `exact_cache`** (`100k writes/ngày`, `5M reads/ngày`) làm L1 Exact Cache mặc định (và tùy chọn **Upstash Redis Free** `500k cmds/tháng`), tuyệt đối không dựa vào `caches.default` trên `workers.dev`. (Xem [ADR-002](docs/adr/ADR-002-d1-exact-cache-and-optional-upstash.md).)

## 2026-12-03 WARNING: Cloudflare Rate Limiting binding không chặn được concurrent burst

- **What happened:** Kết quả kiểm thử burst thực tế từ dự án tiền nhiệm (`vision-assistant/LESSONS.md`) ghi nhận 12 request song song (giới hạn 6/phút) và 300 request song song (giới hạn 120/phút) đều lọt qua Rate Limiting binding mà không bị `429`.
- **Why:** Cơ chế đồng bộ bộ đếm phân tán của Rate Limiting binding có độ trễ nhất quán cuối cùng (eventual consistency), không khóa chặt được burst đồng thời trong cùng tích tắc.
- **Next time:** Triển khai rate limit bằng **atomic SQLite counter trên D1** (`INSERT ... ON CONFLICT DO UPDATE RETURNING count`) hoặc Upstash Redis atomic `INCR/EXPIRE`, và luôn kiểm chứng bằng bài **Rust concurrent burst test** thực tế. (Xem [ADR-003](docs/adr/ADR-003-atomic-d1-rate-limiting.md).)

## 2026-12-03 WARNING: Google Gemini API trả HTTP 400 từ Cloudflare Hong Kong colo

- **What happened:** Kinh nghiệm vận hành thực tế (`knowledge-assistant/worker/wrangler.jsonc`) cho thấy các request đi ra từ Cloudflare PoP Hong Kong tới Gemini API đều bị Google từ chối với HTTP 400, trong khi chạy tại Singapore hoạt động bình thường.
- **Why:** Ràng buộc vùng địa lý từ phía Google AI Studio đối với dải IP/PoP Hong Kong.
- **Next time:** Bắt buộc cấu hình `"placement": { "region": "gcp:asia-southeast1" }` trong mọi môi trường `staging` và `production` của `wrangler.jsonc`.

## 2026-12-03 WARNING: Cloudflare Workers AI BYO-LoRA bắt buộc unquantized weights và `model_type`

- **What happened:** Tra cứu đặc tả Workers AI BYO-LoRA (2026) cho thấy adapter phải ở dạng **không lượng tử hóa (unquantized)**, rank `r <= 32`, kích thước `<300 MB`, đúng tên file `adapter_model.safetensors` + `adapter_config.json` có trường `model_type` tường minh (`"gemma"`, `"mistral"`, `"llama"`).
- **Why:** Workers AI dùng kernel Punica tải nhiều LoRA lên cùng 1 base model unquantized dùng chung trên GPU của Cloudflare; file quantized hoặc thiếu `model_type` sẽ bị từ chối khi upload.
- **Next time:** Tách rõ **2 artifact đầu ra** từ pipeline QLoRA: (1) LoRA adapter unquantized `r<=32` cho Cloudflare Workers AI BYO-LoRA (`0 ms` cold start), và (2) bản merged quantized (`GGUF`/`AWQ`) cho RTX 5060 local và Modal `vLLM`. (Xem [ADR-004](docs/adr/ADR-004-dual-student-serving-byo-lora-and-modal-vllm.md).)

## 2026-12-03 WARNING: WSL thiếu `libssl-dev` và `sudo` — cấm dùng `native-tls` trong Rust

- **What happened:** Trong môi trường WSL hiện tại, `worker-build` từng lỗi biên dịch khi kéo theo phụ thuộc OpenSSL hệ thống (`native-tls`) vì không có `libssl-dev` và không có quyền `sudo`.
- **Why:** Các crate HTTP/TLS mặc định dùng `openssl-sys` sẽ fail khi không có header C của OpenSSL.
- **Next time:** Mọi crate Rust trong `crates/` (`reqwest`, `tokio-tungstenite`, `sqlx`, v.v.) bắt buộc bật feature `rustls-tls` / `rustls` và tắt `default-features` nếu có `native-tls`.

## 2026-12-03 WARNING: `ai` binding khiến `vitest-pool-workers` mở remote session khi chạy test

- **What happened:** Ghi nhận từ `knowledge-assistant/LESSONS.md`: nếu cấu hình Wrangler dùng cho test có `"ai": { "binding": "AI" }`, `vitest-pool-workers` sẽ cố kết nối `api.cloudflare.com` lúc khởi tạo và fail trong môi trường offline.
- **Why:** Workers AI binding luôn đòi remote preview session trong Miniflare/workerd.
- **Next time:** Duy trì file `worker/wrangler.test.jsonc` riêng không khai báo `ai` binding và inject mock/fake cho `AI`/`VEC` trong unit test; đồng thời ghim `compatibility_date` khớp phiên bản `workerd` đã cài.
