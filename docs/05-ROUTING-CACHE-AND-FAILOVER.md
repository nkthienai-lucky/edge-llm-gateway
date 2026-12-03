# 05 — Routing, 2-Tier Cache, Circuit Breaker & Failover

> **Mục tiêu:** Giảm độ trễ trung vị xuống `<50 ms` khi hit cache, tối đa hóa tốc độ TTFT trên free tier và giữ tỷ lệ lỗi người dùng thấy ở mức gần `0%` ngay cả khi một nhà cung cấp free chạm `429` hoặc sập.

---

## 1. Chiến lược Định tuyến (Smart Routing Modes)

Router tự động lọc bỏ mọi provider chưa được cấu hình API key, đang ở trạng thái `OPEN`, hoặc vi phạm ràng buộc quyền riêng tư/context length.

| Route Mode | Ưu tiên lựa chọn & Thứ tự Fallback | Phù hợp cho |
|---|---|---|
| `auto:fastest` *(mặc định)* | `Cerebras` (~2,000 tok/s) → `Groq` → `CF BYO-LoRA` (nếu có) → `Gemini Flash` → `Workers AI` → `OpenRouter :free` | Chat realtime, autocomplete, tool-calling ngắn (`<= 8k` tokens) |
| `auto:smart` | Nếu `est_tokens > 4000` hoặc `json_schema` phức tạp: `Gemini Flash` → `Cerebras` (chỉ khi `<= 6500` est_tokens) → `OpenRouter :free` → `Workers AI`. Nếu ngắn (`<= 4000`): `Cerebras` → `Gemini Flash` → `Groq` → `OpenRouter :free` | Trích xuất JSON tiếng Việt/song ngữ, phân tích tài liệu vừa |
| `auto:quota` | Sắp xếp tăng dần theo `daily_requests / soft_daily_cap` (`cerebras: 1000`, `groq: 900`, `gemini: 1000`, `openrouter: 45`, `workers-ai: 500`, `cf-byo-lora: 300`, `modal-vllm: 200`) | Chạy batch eval, nạp flywheel, lưu lượng nền |
| `auto:distilled` | `CF BYO-LoRA` (`0 ms` cold start) → `Modal vLLM --enable-lora` (chỉ chọn khi đã warm hoặc pre-warm OK) → Fallback `Cerebras` / `Gemini Flash` | Production inference trên Student SLM sau khi đã qua Eval Gate |
| `explicit` | Đúng `<provider>:<model>` do client chỉ định (chỉ fallback nếu client không set `X-GW-No-Fallback: true`) | Benchmark cố định 1 model, A/B testing |

### Quy tắc lọc ứng viên & Adapter Upstream
1. **Privacy Lock:** Nếu `X-Data-Privacy: strict` hoặc `tenant.privacy_mode == 'strict'` → loại `gemini` (free tier) khỏi danh sách ứng viên.
2. **Context Window Guard:** Ước lượng token input `est_tokens = ceil(char_len / 3.2)` (an toàn cho tiếng Việt). Nếu `est_tokens > 6500` → loại `cerebras` free (vốn giới hạn context `~8,192`) và `groq` model có TPM thấp.
3. **Structured Output & Adapter Format:**
   - **Gemini API:** sử dụng trực tiếp OpenAI-compatible endpoint của Google (`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`) để không cần viết translator phức tạp ở Edge (`< 5 ms` CPU).
   - **Structured Output (`json_schema` / `tools`):** ưu tiên `gemini`, `cerebras`, `groq`, `cf-byo-lora`, `modal-vllm`; các model chat chung trên `workers-ai` đóng vai trò fallback cuối kèm chỉ dẫn JSON trong system prompt.

---

## 2. Hàm chấm điểm EWMA & Circuit Breaker

### 2.1 Scoring giữa các Candidate hợp lệ
Mỗi provider không ở trạng thái `OPEN` được chấm điểm theo công thức (điểm **thấp hơn** được ưu tiên trước):

$$\text{score}(p) = 0.65 \times \frac{\text{ewma\_ttft\_ms}_p}{1000} + 0.35 \times \text{quota\_pressure}_p$$

Trong đó:
- `ewma_ttft_ms`: cập nhật theo $\text{ewma}_{new} = 0.25 \times \text{ttft}_{observed} + 0.75 \times \text{ewma}_{old}$.
- `quota_pressure`: tỷ lệ tiêu thụ trong ngày UTC hiện tại (`daily_requests / soft_daily_cap`).

### 2.2 Máy trạng thái Circuit Breaker (`provider_health`)
```text
             [>= 3 lỗi 429/5xx/timeout liên tiếp trong 60s]
  ┌──────────┐ ─────────────────────────────────────────────► ┌──────────┐
  │  CLOSED  │                                                │   OPEN   │
  └──────────┘ ◄───────────────────────────────────────────── └──────────┘
       ▲           [Probe thành công]            [Hết cooldown]     │
       │                                           (60s / 120s)     ▼
       └───────────────────────────────────────────────────── ┌──────────┐
                [Probe lỗi -> quay lại OPEN 120s]             │ HALF_OPEN│
                                                              └──────────┘
```
- **Ngưỡng mở mạch (`CLOSED -> OPEN`):** `3` lỗi liên tiếp (`429`, `500..504`, hoặc TTFT timeout).
- **Thời gian hạ nhiệt (`cooldown`):** `60 giây` cho lần mở đầu (`429` có `Retry-After` thì lấy `max(60s, Retry-After)`), nhân đôi tối đa `300 giây` nếu `HALF_OPEN` probe tiếp tục thất bại.
- **Tối ưu CPU trên Edge:** Isolate cache `provider_health` trong RAM tối đa `15 giây` để tránh đọc D1 lặp lại mỗi request; khi có lỗi chuyển mạch mới ghi thẳng D1.

---

## 3. Ngân sách Timeout & Failover Streaming

Theo bài học thực tế về SSE (`knowledge-assistant/LESSONS.md`):

1. **Shared First-Byte Timer (`TTFT_TIMEOUT_MS = 8,000 ms` cho Teacher, `15,000 ms` cho Modal vLLM):**
   - Dùng **1 `AbortController` chung** từ lúc bắt đầu `fetch()` cho đến khi đọc được **token/chunk đầu tiên** (không reset timer giữa bước nhận HTTP header và bước đọc byte đầu tiên, tránh nhân đôi thời gian chờ).
   - Nếu vượt `TTFT_TIMEOUT_MS` hoặc upstream trả HTTP `429`/`5xx` **trước khi gửi byte nào về client** → hủy request cũ và **failover ngay lập tức** sang candidate #2 trong cùng request (tối đa `2` lần thử chuyển mạch để bảo toàn trần subrequest).
2. **Per-Chunk Idle Read Timer (`IDLE_CHUNK_TIMEOUT_MS = 10,000 ms`):**
   - Sau khi đã bắt đầu stream token về client, **chỉ bọc timer quanh mỗi lần `reader.read()`** và dọn timer ngay khi đọc xong chunk để tránh abort nhầm stream khỏe khi client đọc chậm.
   - Nếu đứt gãy giữa chừng sau khi đã gửi SSE về client → gửi sự kiện lỗi chuẩn và kết thúc `[DONE]` sạch sẽ, không rò raw stack trace.

---

## 4. Kiến trúc Cache 2 Tầng (L1 Exact + L2 Semantic)

### 4.1 Điều kiện được phép dùng Cache (Cacheability Rules)
Request chỉ đi qua L1/L2 Cache khi thỏa mãn **tất cả**:
- `temperature === 0` (hoặc `<= 0.05`) và `n === 1`.
- `X-GW-Cache !== "bypass"`.
- `X-Data-Privacy !== "strict"` và `tenant.privacy_mode !== "strict"`.
- **Không bypass cache khi chạy A/B hay Canary:** thay vì tắt cache, biến thể `experiment_variant` (`<exp_id>:<variant>` hoặc `"none"`) được đưa thẳng vào **Canonical Cache Key** và **Vectorize metadata** để giữ sạch số liệu giữa Control và Treatment mà vẫn tận dụng cache.
- **Streaming + `json_schema` (Proposed Call):** khi `stream: true`, Edge Worker tích lũy delta text tới tối đa `32 KB` (vượt `32 KB` thì bỏ qua bước lưu cache/flywheel để bảo vệ `128 MB` RAM và `10 ms` CPU); trước khi lưu cache phải pass `JSON.parse()` + kiểm tra các trường `required`.

### 4.2 L1 Exact Cache (D1 `exact_cache` / Optional Upstash Redis)
- **Canonical Key Contract (đồng bộ test vector giữa TS `worker/` và Rust `gw-core`):**
  1. Chuẩn hóa Unicode **NFC** toàn bộ chuỗi văn bản.
  2. Khóa object gồm đúng các trường (sắp xếp key tăng dần theo ASCII trước khi `JSON.stringify`):
     `{ experiment_variant, max_tokens, messages, model_group, prompt_ref, response_format, route_mode, temperature, tenant_scope, tool_choice, tools }`
     (trong đó `tenant_scope = tenant_id`; `model_group = route_mode` với `auto:*` hoặc `"explicit:<provider>:<model>"`; trường vắng mặt ghi `null`).
  3. Tính `SHA-256` hex chữ thường.
- **Chi phí:** `0` neuron, `0` token, latency `<50 ms` (`Upstash` ~`10–25 ms`, `D1` ~`15–40 ms`).
- **Xử lý khi client yêu cầu `stream: true` mà HIT cache:** Worker tổng hợp 1–2 SSE chunk chuẩn OpenAI từ `response_json` đã cache + `[DONE]`, giữ nguyên tính tương thích SDK 100%.

### 4.3 L2 Semantic Cache (Workers AI `bge-m3` + Vectorize `1024d`)
- **Giới hạn phạm vi (Single-Turn Only):** Chỉ kích hoạt khi `X-GW-Cache === "default"`, `ENABLE_SEMANTIC_CACHE === "true"`, **chỉ có đúng 1 `user` message** (kèm tối đa 1 `system` message), độ dài `>= 16` ký tự, và không có stateful `tools` — hội thoại nhiều lượt bỏ qua L2 để tránh nhầm ngữ cảnh.
- **Quy trình:**
  1. Gọi Workers AI `@cf/baai/bge-m3` tạo vector `1024` chiều cho text chuẩn hóa NFC.
  2. Query Vectorize `gw-semantic-cache` với bộ filter bắt buộc (đều đã đánh metadata index): `{ tenant_id, model_group, prompt_ref, schema_hash, experiment_variant }`, `topK: 1`.
  3. Nếu `match.score >= 0.96` và `expires_at > now` → đọc `exact_cache` theo `match.metadata.exact_cache_key` → trả về `X-GW-Cache-Status: HIT-L2`.
  4. Nếu MISS → sau khi upstream trả lời hợp lệ (`schema_valid !== 0`), ghi vào `exact_cache` (kèm `vector_id`) và `waitUntil(VEC.upsert(...))`.
- **Chống nhiễm độc cache (Cache Poisoning Prevention):**
  - Hai tenant, hai JSON Schema, hai prompt version, hoặc hai nhánh experiment khác nhau **tuyệt đối không dùng chung** semantic hit.
  - Mọi câu trả lời lỗi hoặc `schema_valid === 0` **không bao giờ** được lưu vào L1 hay L2.

---

## 5. Canary & Shadow Traffic Splitting

- **Shadow Mode (`experiments.kind = 'model_shadow'`):** Request vẫn trả kết quả từ Teacher cho client (không ảnh hưởng trải nghiệm), đồng thời `ctx.waitUntil` gửi bản sao sang Student (`cf-byo-lora` hoặc `modal-vllm`) để ghi kết quả so sánh (`schema_valid`, `field_f1`, `ttft_ms`) vào `flywheel_samples` và Langfuse.
- **Canary Mode (`experiments.kind = 'model_canary'`):** Phân phối deterministic theo `hash(request_id) % 100 < traffic_pct` (vd `10%`) sang Student thật; nếu Student fail JSON Schema hoặc lỗi HTTP → fallback ngay sang Teacher trong cùng request và ghi sự kiện rollback cảnh báo.
