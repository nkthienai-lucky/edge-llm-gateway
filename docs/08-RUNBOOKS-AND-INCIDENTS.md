# 08 — Operational Runbooks & Incident Response

> Hướng dẫn xử lý từng bước (copy-paste lệnh được ngay) cho 6 sự cố vận hành thực tế nhất trên kiến trúc 0đ.

---

## RB-01: Bão `429 Too Many Requests` / Chạm `8,000 TPM` từ Groq / Gemini / Mistral

- **Triệu chứng:** Alert Grafana báo `GW-05 Provider Failover Spike > 30% (5m)` hoặc `/v1/chat/completions` trả `502 all_providers_failed`.
- **Kiểm tra nhanh:**
  ```bash
  curl -s -H "Authorization: Bearer $GATEWAY_ADMIN_TOKEN" "$GATEWAY_URL/admin/overview" | jq '.providers'
  ```
- **Xử lý:**
  1. Xác nhận Circuit Breaker đã chuyển provider bị bão sang `OPEN` qua `/admin/overview` (nếu cần né upstream đang lỗi, ép `DEFAULT_ROUTE_MODE=auto:quota` hoặc chuyển traffic qua `X-GW-Route`; lưu ý không có API mở circuit thủ công, `POST /admin/cache/purge` với `reset_circuit_breakers=true` chỉ đặt circuit về `CLOSED`).
  2. Nếu `Groq` chạm `8,000 TPM` liên tục → kiểm tra lại cấu trúc system prompt có đặt phần tĩnh ở đầu để tận dụng **Groq cached prompt prefix** (không tính vào TPM/TPD) hay đang chèn timestamp động làm cache miss.
  3. Kiểm tra xem một Virtual Key có đang spam không qua `GET /admin/logs` (`limit=100`) đối chiếu danh sách key ở `GET /admin/keys`; nếu có, cấp key thay thế với `rpm_limit`/`rpd_limit` thấp hơn rồi thu hồi key cũ qua `gw-cli key revoke <id>` (hoặc `DELETE /admin/keys/:id`).
  4. Bật mạnh cache (`ENABLE_SEMANTIC_CACHE=true`, giữ ngưỡng an toàn `0.96` và tăng L1 TTL).
- **Khôi phục:** Sau `60–300s`, Circuit Breaker tự thăm dò `HALF_OPEN` và đóng lại khi upstream hết `429`.

---

## RB-02: Cloudflare Workers Free chạm trần `10 ms` CPU (`Error 1102`)

- **Triệu chứng:** `wrangler tail --env production` xuất hiện outcome `"exceededCpu"`, người dùng nhận `500/1102` từ Cloudflare.
- **Kiểm tra nhanh:**
  ```bash
  npx wrangler tail --env production --format json | jq '{outcome, cpuTime, wallTime, url: .event.request.url}'
  ```
- **Xử lý:**
  1. Nếu `cpuTime` tăng đột biến do payload JSON quá lớn hoặc parse regex phức tạp → kiểm tra cấu hình `MAX_REQUEST_BYTES` (mặc định đã là `65536` / `64 KB` trong `wrangler.jsonc`, chỉ cần giữ nguyên hoặc siết thấp hơn nếu cần) và tắt semantic embedding cho prompt quá dài (`> 2,000` ký tự).
  2. Tắt tạm các sink telemetry phụ (`LANGFUSE` / `GRAFANA_OTLP`) bằng secret rỗng hoặc lấy mẫu `TELEMETRY_SAMPLE_RATE=0.2` để giảm CPU stringify trong `waitUntil`.
  3. Chạy lại `gw-cli load-test --mode health-models --vus 10 --requests 40` (và `ops/k6-load.js` nếu cần full mixed-traffic profile) trên staging cùng `wrangler tail` để xác nhận `0` `exceededCpu` (`1102`), `< 5 ms` CPU trên `/health` & light cache paths (trần `< 9 ms`; tải hỗn hợp `/v1/chat/completions` đã đo thực tế `12–14 ms` median với `0` `exceededCpu`) trước khi deploy lại production.

---

## RB-03: Nhiễm độc Cache (Cache Poisoning / Trả sai câu trả lời cũ)

- **Triệu chứng:** User phản hồi cùng 1 câu trả lời sai lặp lại với header `X-GW-Cache-Status: HIT-L1` hoặc `HIT-L2`.
- **Xử lý:**
  1. Kiểm tra `X-GW-Request-Id` để xác định `exact_cache_key` và `prompt_ref`.
  2. Gọi purge ngay qua `gw-cli` hoặc Admin API:
     ```bash
     gw-cli cache purge --vectorize
     # Hoặc gọi trực tiếp Admin API (chỉ truyền tenant_id / cache_key / reset_circuit_breakers khi cần thu hẹp phạm vi):
     curl -X POST -H "Authorization: Bearer $GATEWAY_ADMIN_TOKEN" \
       -H "Content-Type: application/json" \
       -d '{"purge_vectorize":true}' \
       "$GATEWAY_URL/admin/cache/purge"
     ```
  3. Nếu do 1 câu trả lời lỗi vượt qua validator → kiểm tra lại điều kiện `schema_valid === 1` trước khi ghi `exact_cache` trong Worker, bổ sung test hồi quy vào `eval/dev.jsonl`.

---

## RB-04: Tụt chất lượng sau khi đổi Prompt hoặc Promote Student LoRA (Rollback)

- **Triệu chứng:** Alert runtime `GW-04` (`gw_canary_attempts_total` availability `< 92%`), tỷ lệ `schema_pass_rate` đo offline qua `gw-cli eval` tụt `< 92%`, hoặc Langfuse xuất hiện loạt score `0` từ feedback.
- **Xử lý (Rollback trong < 30 giây):**
  1. Chuyển trạng thái experiment sang `rolled_back` (`traffic_pct=0`):
     ```bash
     gw-cli experiment rollback "$EXP_ID"
     ```
  2. Nếu là prompt version mới bị lỗi, ghim lại version ổn định trước đó (`is_active=1` cho `v_prev`, tắt `v_bad`):
     ```bash
     gw-cli prompt rollback <slug> --to v1
     ```
  3. Diễn tập định kỳ các runbook RB-01/RB-03/RB-04/RB-05 trên staging bằng:
     ```bash
     bash ops/runbook-drills.sh --target staging
     ```
  4. Xuất các mẫu fail (`schema_valid = 0`) làm mẫu `rejected` cho vòng DPO tiếp theo.

---

## RB-05: Rò rỉ Virtual API Key, `ADMIN_TOKEN` hoặc Provider Key

- **Triệu chứng:** Phát hiện key xuất hiện trong chat, log, PR hoặc có traffic bất thường từ IP lạ.
- **Xử lý ngay lập tức:**
  1. **Nếu lộ Virtual API Key (`gw_live_...`):** Thu hồi ngay `DELETE /admin/keys/:id` và cấp key mới.
  2. **Nếu lộ `ADMIN_TOKEN` hoặc `KEY_PEPPER`:** Xoay ngay bằng `npx wrangler secret put ADMIN_TOKEN --env production` (nếu xoay `KEY_PEPPER`, bắt buộc thu hồi và cấp lại toàn bộ Virtual Key đang dùng).
  3. **Nếu lộ Provider Key (`GROQ_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `SAMBANOVA_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_NIM_API_KEY`, `CUSTOM_OPENAI_API_KEY`, `PROXYLLM_API_KEY`, hoặc optional `CEREBRAS_API_KEY`):** Thu hồi tại dashboard của hãng đó, tạo key mới và cập nhật ngay lên cả `staging` và `production` qua `wrangler secret put`.
  4. Ghi nhận sự cố vào `LESSONS.md` (không bao giờ dán giá trị key mới vào file hay chat).

---

## RB-06: Chạm trần Free Tier (D1 `100k` writes/ngày, Workers AI `10k` Neurons/ngày, Langfuse `50k` units/tháng)

- **Triệu chứng:** Cảnh báo quota đạt `>= 85%` hoặc Workers AI trả lỗi vượt 10,000 Neurons/ngày.
- **Xử lý tự động / thủ công:**
  1. **Workers AI `10k` Neurons/ngày:** Tạm tắt tạo embedding mới cho L2 Semantic Cache (`ENABLE_SEMANTIC_CACHE=false`) để giữ nguyên phần Neurons cho `BYO-LoRA` hoặc fallback nhẹ; L1 Exact Cache trên D1 vẫn hoạt động bình thường.
  2. **D1 `100k` rows write/ngày:** Giảm tần suất ghi `request_logs` chi tiết bằng `DETAIL_LOG_SAMPLE_RATE=0.25` (chỉ ghi `hourly_rollups` và các request lỗi/flywheel).
  3. **Langfuse `50k` units/tháng:** Giữ `LANGFUSE_LOG_CACHE_HITS=false` (mặc định đã tắt log `HIT-L1`/`HIT-L2` để chỉ đẩy `MISS` và các phiên bản `experiment` đang đo đạc).
