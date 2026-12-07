# 05 — Routing, 2-Tier Cache, Circuit Breaker & Failover

> **Mục tiêu:** Giảm độ trễ trung vị xuống `<50 ms` khi hit cache, tối đa hóa tốc độ TTFT trên free tier và giữ tỷ lệ lỗi người dùng thấy ở mức gần `0%` ngay cả khi một nhà cung cấp free chạm `429` hoặc sập.

---

## 1. Chiến lược Định tuyến (Smart Routing Modes)

Router tự động lọc bỏ mọi provider chưa được cấu hình API key, đang ở trạng thái `OPEN`, hoặc vi phạm ràng buộc quyền riêng tư/context length.

| Route Mode | Ưu tiên lựa chọn & Thứ tự Fallback (12/2026 Standing Free) | Phù hợp cho |
|---|---|---|
| `auto:fastest` *(mặc định)* | `Groq` (`openai/gpt-oss-20b` / `qwen/qwen3.8-27b`) → `Cerebras Opt` *(nếu có)* → `CF BYO-LoRA` (`0 ms`, chỉ dùng cho plain chat khi không có `response_format`/`tools`) → `Mistral` → `Gemini 3.5 Flash-Lite` → fallback Tier-1 (`Custom OpenAI`, `ProxyLLM` `claude-sonnet-5-5`, `NVIDIA NIM` khi `X-Commercial-Safe != true`, `Workers AI`, `OpenRouter :free`) | Chat realtime, autocomplete, tool-calling ngắn (`<= 6k` tokens) |
| `auto:smart` | Nếu `est_tokens > 4000` hoặc `json_schema` phức tạp: `Gemini` → `Mistral` → `SambaNova` → fallback Tier-1 (`Custom OpenAI`, `ProxyLLM`, `NVIDIA NIM` non-commercial, `Groq`, `OpenRouter :free`, `Workers AI`). Nếu ngắn (`<= 4000`): `Groq qwen3.8-27b` → `Gemini` → `Mistral` → fallback Tier-1 (`Custom OpenAI`, `ProxyLLM`, `OpenRouter`, `SambaNova`, `NVIDIA NIM`, `Workers AI`) | Trích xuất JSON tiếng Việt/song ngữ, phân tích tài liệu |
| `auto:quota` | Sắp xếp tăng dần theo `daily_requests / soft_daily_cap` (`groq: 900`, `gemini: 800`, `mistral: 800`, `nvidia-nim: 500`, `cerebras-opt: 500`, `workers-ai: 150`, `cf-byo-lora: 300`, `modal-vllm: 200` *chỉ dùng nếu đã warm sẵn*, `openrouter: 45`, `sambanova: 18`; loại `custom-openai` và `proxyllm` để giữ làm Tier-1 fallback; **không** tự prewarm Modal GPU) | Chạy batch eval, nạp flywheel, lưu lượng nền |
| `auto:distilled` | `CF BYO-LoRA` (`0 ms` cold start, bỏ qua nếu có `tools`) → `Modal vLLM --enable-lora` (chọn model mặc định từ `MODAL_VLLM_LORA_NAME`; khi bật `MODAL_HEALTH_PREWARM="true"`, kiểm tra `modalWarmCache` `90s` trong isolate rồi fallback zero-latency sang D1 `provider_health.warm_until > nowSec` để chia sẻ trạng thái warm cross-POP, ngược lại fallback ngay trong lúc `ctx.waitUntil` prewarm) → Fallback `Groq` / `Gemini` / `Mistral` / `Custom OpenAI` / `ProxyLLM` / `Workers AI` / `OpenRouter` | Production inference trên Student SLM sau khi đã qua Eval Gate |
| `auto:decision` | Prefill đơn `gemini-decision-1` (`0` output tokens + L0/L1 cache) chấm 4 tiêu chí (`prompt_injection`, `complexity`, `requires_fresh_info`, `escalation_needed`) → ánh xạ động sang `auto:fastest` / `auto:smart` (`GEMINI_SMART_MODEL` hoặc JSON/tool) / `auto:quota`; tự tắt ghi chat cache khi `requires_fresh_info` hoặc bị gắn cờ injection; kèm **edge heuristic guardrail fallback** chặn/cờ jailbreak kể cả khi `gemini-decision-1` chạm `429`/`OPEN`, và fail-open lưu lượng bình thường về `auto:quota` / `auto:smart` | Định tuyến thông minh + guardrail + freshness trên production |
| `explicit` | Đúng `<provider>:<model>` do client chỉ định (chỉ fallback nếu client không set `X-GW-No-Fallback: true`) | Benchmark cố định 1 model, A/B testing |

> **Tier-2 `paid-overflow` Isolation:** Provider `paid-overflow` (Tier-2, điểm ưu tiên sau Tier-0 và Tier-1, hỗ trợ `PAID_OVERFLOW_DAILY_CAP`) chỉ được phép vào danh sách candidate, shadow experiment, hoặc `/v1/models` cho tenant gói `pro` hoặc `internal`; mọi tenant `free` đều bị chặn tuyệt đối.

### Quy tắc lọc ứng viên & Adapter Upstream
1. **Privacy Lock:** Nếu `X-Data-Privacy: strict` hoặc `tenant.privacy_mode == 'strict'` → loại `gemini` (free tier) khỏi danh sách ứng viên.
2. **Commercial-Safe Lock:** Nếu `X-Commercial-Safe: true` hoặc `tenant.plan == 'pro'` → loại `nvidia-nim` (chỉ cấp miễn phí cho thử nghiệm phi thương mại).
3. **Context Window & Groq TPM Guard:** Ước lượng token input `est_tokens = ceil(char_len / 3.2)` (an toàn cho tiếng Việt). Nếu `est_tokens > 6000` → loại `groq` model bị trần `8,000 TPM` để tránh đốt hết quota phút trong 1–2 request (ưu tiên `gemini` hoặc `mistral`). Với mọi prompt dùng lại trên `groq`, luôn đặt **system prompt tĩnh ở đầu** để ăn Groq cached prefix (không tính vào `8k TPM`).
4. **Structured Output & Adapter Format:**
   - **Gemini API:** sử dụng trực tiếp OpenAI-compatible endpoint của Google (`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`) để không cần viết translator phức tạp ở Edge (`< 5 ms` CPU).
   - **Structured Output (`json_schema` / `tools`):** ưu tiên `gemini`, `groq`, `mistral`, `custom-openai`, `proxyllm` (`claude-sonnet-5-5` pinned), `modal-vllm` (`XGrammar`), và `cf-byo-lora` *(riêng trên tuyến `auto:distilled` `json_extract` hoặc explicit `cf-byo-lora:<model>`, không dùng trên các tuyến teacher `auto:fastest`/`smart`/`quota` hay khi có `tools`)*. Khi `response_format` hoặc `tools` xuất hiện trên tuyến `auto:*`, router tự động **bỏ qua `workers-ai`** (và bỏ qua `cf-byo-lora` khi có `tools` hoặc khi có `response_format` trên route khác `auto:distilled`) vì `invokeWorkersAi` không truyền các tham số đó. Riêng `groq`, `sanitizeUpstreamBody` tự hạ `strict: false` trên `response_format.json_schema` và `tools[].function` nếu model Groq không nằm trong nhóm hỗ trợ `strict: true` (`openai/gpt-oss-*`, `moonshotai/kimi-k2*` — chẳng hạn `qwen/qwen3.8-27b`) hoặc khi schema abstention có field optional nullable nằm ngoài `required`, trong khi edge `schema-check.ts` vẫn hậu kiểm JSON trước khi ghi cache/flywheel.
5. **Modal Student Prewarm & Promotion Config (`M6` Verified):**
   - `MODAL_VLLM_LORA_NAME`: mặc định tên LoRA adapter gửi lên Modal `vLLM` trên tuyến `auto:*` (fallback `"default"` nếu bỏ trống).
   - `MODAL_HEALTH_PREWARM`: khi đặt `"true"` cùng `MODAL_VLLM_BASE_URL`, **riêng route `auto:distilled`** (khi `modal-vllm` chưa `OPEN` và chưa warm trên isolate) sẽ chạy probe `GET /health` không chặn trong `ctx.waitUntil` với `MODAL_HEALTH_PREWARM_TIMEOUT_MS = 5000` ms và lưu trạng thái warm trong `MODAL_WARM_CACHE_TTL_MS = 90000` ms (`modalWarmCache` theo URL đã chuẩn hóa). `auto:quota` và `auto:decision` không tự đánh thức Modal GPU trừ khi Modal đã warm sẵn từ trước.
   - **Lưu ý Smart Placement (per-isolate `modalWarmCache`):** Vì `modalWarmCache` lưu ở bộ nhớ module trong từng Cloudflare isolate, khi chạy dưới Smart Placement đa PoP (vd `SIN`/`HKG`), một isolate mới chưa giữ trạng thái warm sẽ tạm loại `modal-vllm` trên `auto:distilled` / `auto:quota` và fallback sang Teacher trong lúc tự prewarm nền; gọi tường minh `modal-vllm:<lora>` (explicit route) đi thẳng tới Modal L4 (`15.88s` measured GPU snapshot wake).
   - `GET /admin/models` trả kèm trường `promotion_max_p95_ttft_ms` phản ánh ngưỡng `PROMOTION_MAX_P95_TTFT_MS` đang áp dụng (`1200` ms mặc định, `2500` ms trên Staging/Production).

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
             [>= 3 lỗi 401/402/403/408/429/5xx/timeout liên tiếp]
  ┌──────────┐ ─────────────────────────────────────────────► ┌──────────┐
  │  CLOSED  │                                                │   OPEN   │
  └──────────┘ ◄───────────────────────────────────────────── └──────────┘
       ▲           [Probe thành công]            [Hết cooldown]     │
       │                                           (60s / 120s)     ▼
       └───────────────────────────────────────────────────── ┌──────────┐
                [Probe lỗi -> quay lại OPEN 120s]             │ HALF_OPEN│
                                                              └──────────┘
```
- **Ngưỡng mở mạch (`CLOSED -> OPEN`):** `3` lỗi liên tiếp (`401`, `402`, `403`, `408`, `429`, `>= 500`, hoặc TTFT timeout). Lỗi payload phía client (`400`/`422`) dừng ngay (`400 invalid_request`) và **không** phạt `provider_health`.
- **Thời gian hạ nhiệt (`cooldown`):** `60 giây` mặc định cho lỗi tạm thời (`429` có `Retry-After` lấy `max(60s, Retry-After)`), nhưng các lỗi billing/auth bền vững (`http_402`, `http_401`) nhảy thẳng **`300 giây`** (`MAX_COOLDOWN_SEC`) ngay khi mở mạch để tránh re-probe liên tục mỗi phút; nhân đôi tối đa `300 giây` nếu `HALF_OPEN` probe tiếp tục thất bại.
- **Tối ưu CPU & D1 Round-Trip trên Edge:**
  - Isolate cache `provider_health` trong RAM tối đa `15 giây` (kèm in-flight coalescing tránh cold stampede) và tải song song với `checkAndIncrementRateLimit` + `lookupExactCache` khi miss L0 (`Promise.allSettled`) để loại bỏ thêm `1` D1 RTT nối tiếp khi isolate mới khởi tạo; chỉ ghi thẳng D1 khi có lỗi chuyển mạch hoặc lỗi SSE giữa stream (`createSseResponseStream` `finalize(!ok)` ghi nhận `failedAttempts`), đồng thời khóa chỉ `1` probe `HALF_OPEN` mỗi isolate (`tryAcquireHalfOpenProbe`) để chặn bão `HALF_OPEN`.
  - **`verifyVirtualKeyAndConsumeRateLimit` (1-RTT Data-Plane Auth + Atomic Rate Limit, `auth.ts`, `index.ts`):** Mọi endpoint data-plane (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/decisions`, `/v1/live/token`, `/v1/embeddings`, `/mcp`) chuẩn hóa/kiểm tra payload trước rồi thực thi active/expiry/`strict`-privacy, `scopes` (`instr`), `allowed_routes`, TPM/daily-budget và **tăng nguyên tử RPM + RPD có điều kiện (`WHERE changes() > 0`)** gói gọn trong **1 `env.DB.batch([...])` duy nhất**, cắt thêm `1` D1 RTT trên mọi request hợp lệ mà vẫn bảo đảm lỗi `400`/`403`/`402`/`413` không đốt RPM và `429` RPD không đốt RPM.
  - **Adaptive Multi-Signal Scoring (`router.ts`, `circuit-breaker.ts`):** `scoreProvider` kết hợp `ewma_ttft_ms`, tỷ lệ sử dụng quota ngày (kèm phạt lồi mạnh khi vượt `75%` soft cap), `consecutive_failures`, và tín hiệu nội bộ isolate suy giảm theo hàm mũ (`60s` half-life `errorEma` & `jitterEmaMs`); giữ `"custom-openai"` cuối chuỗi Tier-1 sau `"proxyllm"`/`"workers-ai"`/`"nvidia-nim"`/`"openrouter"`.
  - **Chỉ số hiệu năng D1 (`0007_perf_indexes.sql`):** Thêm các composite/partial index cho `exact_cache(tenant_id, cache_key, vector_id)`, `flywheel_samples(request_id)`, `flywheel_samples(split, created_at, ...)`, `flywheel_samples(created_at, id, task_type) WHERE judge_score IS NULL`, và `experiments(status, created_at, id)`.

---

## 3. Ngân sách Timeout & Failover Streaming

Theo bài học thực tế về SSE (`knowledge-assistant/LESSONS.md`):

1. **Shared First-Byte Timer & Hedged Primary-Pair Racing (`TTFT_TIMEOUT_MS = 8,000 ms`, `HEDGE_DELAY_MS = 2,000 ms`):**
   - Dùng **1 `AbortController` chung** từ lúc bắt đầu `fetch()` cho đến khi đọc được **token/chunk đầu tiên**.
   - Nếu `HEDGE_DELAY_MS > 0` và lượt primary kéo dài vượt ngưỡng `2,000 ms` trước khi trả first-byte/JSON, `executeHedgedPrimaryPair` phóng thêm **1 request dự phòng song song** tới candidate kế tiếp (`modal-vllm` và `paid-overflow` bị loại trừ tuyệt đối khỏi speculative hedging qua `NO_HEDGE_PROVIDERS` để không đánh thức GPU/trả phí oan), lấy bên về nhất (`X-GW-Hedged: true`, `X-GW-Hedge-Winner`), hủy bên thua qua `AbortController`, và ghi metric `gw_hedged_wins_total` (cumulative OTLP `aggregationTemporality: 2` theo `service.instance.id` tới Mimir).
   - Nếu vượt `TTFT_TIMEOUT_MS` hoặc upstream trả HTTP lỗi tạm thời trước khi gửi byte nào về client → hủy và **failover ngay lập tức** (`MAX_ATTEMPTS = 4`).
2. **Per-Chunk Idle Read Timer (`IDLE_CHUNK_TIMEOUT_MS = 10,000 ms`):**
   - Sau khi đã bắt đầu stream token về client, **chỉ bọc timer quanh mỗi lần `reader.read()`** và dọn timer ngay khi đọc xong chunk để tránh abort nhầm stream khỏe khi client đọc chậm.
   - Nếu đứt gãy giữa chừng sau khi đã gửi SSE về client → gửi sự kiện lỗi chuẩn và kết thúc `[DONE]` sạch sẽ, không rò raw stack trace.

---

## 4. Kiến trúc Cache 2 Tầng (L1 Exact + L2 Semantic)

### 4.1 Điều kiện được phép dùng Cache (Cacheability Rules)
Request chỉ đi qua L1/L2 Cache khi thỏa mãn **tất cả**:
- `temperature === 0` (hoặc `<= 0.05`) và `n === 1`.
- `X-GW-Cache !== "bypass"`, header `Cache-Control` không chứa exact directive token `"no-store"` (tách theo `,`, trim, không phân biệt hoa/thường), và `body.cache !== "bypass"` (cả 3 cơ chế đều bypass cả đọc lẫn ghi L1/L2).
- `X-Data-Privacy !== "strict"` và `tenant.privacy_mode !== "strict"`.
- **Không bypass cache khi chạy A/B hay Canary:** thay vì tắt cache, biến thể `experiment_variant` (`<exp_id>:<variant>` hoặc `"none"`) được đưa thẳng vào **Canonical Cache Key** và **Vectorize metadata** để giữ sạch số liệu giữa Control và Treatment mà vẫn tận dụng cache.
- **Streaming + `json_schema` (Proposed Call):** khi `stream: true`, Edge Worker tích lũy delta text tới tối đa `32 KB` (vượt `32 KB` thì bỏ qua bước lưu cache/flywheel để bảo vệ `128 MB` RAM và `10 ms` CPU); trước khi lưu cache phải pass `JSON.parse()` + kiểm tra các trường `required`.

### 4.2 L0 In-Isolate, Singleflight Coalescing & L1 Exact Cache (D1 `exact_cache` / Optional Upstash Redis)
- **L0 Isolate RAM Cache (`cache.ts`):** LRU giới hạn `256` mục / `4 MiB` / TTL `60 giây` trong RAM isolate (`WeakMap<D1Database>`), lưu sẵn `jsonBytes`, `sseBytes` và `outputPreview` lazy để trả hit `HIT-L1` không tốn RTT D1 hay `JSON.parse` lặp lại, giữ `purgeEpoch` chống stale write hồi sinh sau purge, và tự động xóa khi gọi `/admin/cache/purge`.
- **Singleflight Request Coalescing (`acquireSingleflightSlot`):** Giới hạn `128` slot đồng thời / timeout `16 giây` (đợi theo thời gian TTL còn lại của slot, đủ phủ TTFT floor `15s` của `proxyllm`/`modal-vllm`) theo `(tenant_id, cache_key)` cho `/v1/chat/completions` (kể cả nhánh 90% `control` của `model_shadow`), `POST /v1/decisions` và `auto:decision`; leader gọi `prepareExactCacheWrite` + `setL0Cache` + `settle` **đồng bộ trước khi ghi D1/Upstash** trong `ctx.waitUntil` để follower thức dậy tức thì không kẹt sau I/O mạng.
- **Canonical Key Contract (đồng bộ test vector giữa TS `worker/` và Rust `gw-core`):**
  1. Chuẩn hóa Unicode **NFC** toàn bộ chuỗi văn bản.
  2. Khóa object gồm đúng các trường (sắp xếp key tăng dần theo ASCII trước khi `JSON.stringify`):
     `{ experiment_variant, max_tokens, messages, model_group, prompt_ref, response_format, route_mode, temperature, tenant_scope, tool_choice, tools }`
     (trong đó `tenant_scope = tenant_id`; `model_group = route_mode` với `auto:*` hoặc `"explicit:<provider>:<model>"`; trường vắng mặt ghi `null`).
  3. Tính `SHA-256` hex chữ thường.
- **Chi phí:** `0` neuron, `0` token, latency `<50 ms` (`Upstash` ~`10–25 ms`, `D1` ~`15–40 ms`).
- **Xử lý khi client yêu cầu `stream: true` mà HIT cache:** Worker tổng hợp 1–2 SSE chunk chuẩn OpenAI từ `response_json` đã cache + `[DONE]`, giữ nguyên tính tương thích SDK 100%.

### 4.3 L2 Semantic Cache (Workers AI `@cf/qwen/qwen3-embedding-0.6b` + Vectorize `1024d`)
- **Giới hạn phạm vi (Single-Turn Only):** Chỉ kích hoạt khi `X-GW-Cache === "default"`, `ENABLE_SEMANTIC_CACHE === "true"`, **chỉ có đúng 1 `user` message** (kèm tối đa 1 `system` message), độ dài `>= 16` ký tự, và không có stateful `tools` — hội thoại nhiều lượt bỏ qua L2 để tránh nhầm ngữ cảnh.
- **Quy trình:**
  1. Gọi Workers AI `@cf/qwen/qwen3-embedding-0.6b` tạo vector `1024` chiều cho text chuẩn hóa NFC (chỉ `1,075` Neurons / 1M tokens trong `10,000` Neurons/ngày; **không** trộn fallback model khác không gian vector vào Vectorize index).
  2. Query Vectorize `gw-semantic-cache` với bộ filter bắt buộc (đều đã đánh metadata index): `{ tenant_id, model_group, prompt_ref, schema_hash, experiment_variant }`, `topK: 5`.
  3. Nếu `match.score >= threshold` (mặc định **`0.91`** cho chat thường theo `SEMANTIC_CACHE_THRESHOLD`, và tự siết sàn tối thiểu **`0.95`** khi có `schemaHash` structured JSON) và `expires_at > now` → đọc batch `exact_cache` theo `match.metadata.exact_cache_key` → trả về `X-GW-Cache-Status: HIT-L2`.
  4. Nếu MISS → sau khi upstream trả lời hợp lệ (`schema_valid !== 0`), tái sử dụng ngay `queryVector` từ bước tra cứu (`-50%` lệnh `AI.run`), ghi `exact_cache` (kèm `vector_id`) và `waitUntil(VEC.upsert(...))`.
- **Chống nhiễm độc cache (Cache Poisoning Prevention):**
  - Hai tenant, hai JSON Schema, hai prompt version, hoặc hai nhánh experiment khác nhau **tuyệt đối không dùng chung** semantic hit.
  - Mọi câu trả lời lỗi hoặc `schema_valid === 0` **không bao giờ** được lưu vào L1 hay L2.

---

## 5. Canary & Shadow Traffic Splitting

- **Shadow Mode (`experiments.kind = 'model_shadow'`):** Request vẫn trả kết quả từ Teacher cho client (không ảnh hưởng trải nghiệm), đồng thời `ctx.waitUntil` gửi bản sao sang Student (`cf-byo-lora` hoặc `modal-vllm`) để ghi kết quả so sánh (`schema_valid`, `field_f1`, `ttft_ms`) vào `flywheel_samples` và Langfuse.
- **Canary Mode (`experiments.kind = 'model_canary'`):** Phân phối deterministic theo `hash(request_id) % 100 < traffic_pct` (vd `10%`) sang Student thật; nếu Student fail JSON Schema hoặc lỗi HTTP → fallback ngay sang Teacher trong cùng request và ghi sự kiện rollback cảnh báo.
