# 04 — API & Stateless MCP Specification

> Tài liệu hợp đồng API đầy đủ cho **Data Plane (`/v1/*`)**, **Stateless MCP (`/mcp`)** và **Admin Control Plane (`/admin/*`)**.

---

## 1. Quy ước chung & Headers

### 1.1 Authentication
- **Data Plane (`/v1/*`) & MCP (`/mcp`):** `Authorization: Bearer gw_live_<...>` (hoặc `X-Internal-Token: <INTERNAL_TOKEN>` khi gọi nội bộ qua Cloudflare Service Binding từ worker cùng hệ sinh thái). Virtual Key có `scopes` (`chat`, `embed`, `mcp`, `decisions`, `live`; key mặc định không truyền `scopes` được cấp đủ `["chat","embed","mcp","decisions","live"]`).
- **Admin Plane (`/admin/*`):** `Authorization: Bearer <ADMIN_TOKEN>`
- **Health (`/health`):** Công khai, không cần auth (chỉ trả trạng thái cơ bản, không lộ cấu hình).

### 1.2 Request Control Headers (`X-GW-*`) & Thứ tự ưu tiên Routing
| Header | Giá trị hợp lệ | Mặc định | Ý nghĩa |
|---|---|---|---|
| `X-GW-Route` | `auto:fastest` \| `auto:smart` \| `auto:quota` \| `auto:distilled` \| `auto:decision` \| `explicit` | *(suy ra theo bảng ưu tiên)* | Chiến lược chọn model (`auto:decision` dùng `gemini-decision-1` phân luồng + guardrail trước khi gọi LLM) |
| `X-GW-Guardrail` | `flag` \| `block` | `DECISION_GUARDRAIL_MODE` (`flag`) | Chỉ cho phép nâng cấp từ `flag` → `block` trên `auto:decision` (không cho phép client hạ cấp chính sách `block` của server) |
| `X-GW-No-Fallback` | `false` \| `true` | `false` | `true` = tắt failover tự động sang provider khác khi gọi `explicit` |
| `X-GW-Cache` | `default` \| `bypass` \| `exact-only` | `default` | Điều khiển L1/L2 cache |
| `Cache-Control` | `no-store` *(exact comma-separated directive token)* | *(none)* | Nếu chứa directive token `no-store` (tách bởi dấu `,`, trim, không phân biệt hoa/thường), bỏ qua cả đọc & ghi L1/L2 cache (`X-GW-Cache-Status: BYPASS`) |
| `X-GW-Prompt` | `<slug>` \| `<slug>@v<N>` | *(none)* | Nạp system prompt (+ schema nếu có) từ Prompt Registry; bỏ `@v<N>` sẽ áp dụng A/B experiment nếu đang bật |
| `X-GW-Prompt-Mode` | `prepend` \| `override` | `prepend` | Nếu caller đã gửi `system` message: chèn prompt registry lên trước hoặc ghi đè |
| `X-GW-Session` | string (`1–128` printable ASCII chars, no whitespace) | *(none)* | Nhóm các lượt gọi vào cùng trace session trên Langfuse |
| `X-Data-Privacy` | `standard` \| `strict` | `standard` | `strict` = bỏ qua Gemini free tier, tắt cache L1/L2, tắt lưu flywheel |
| `X-Commercial-Safe` | `false` \| `true` | `false` | `true` = loại bỏ NVIDIA NIM free tier (vốn chỉ cấp phép thử nghiệm phi thương mại) |

**Thứ tự ưu tiên Routing (Precedence):**
1. Nếu `X-GW-Route` được gửi tường minh → dùng chế độ đó (nếu là `explicit`, dùng `body.model`).
2. Nếu không có `X-GW-Route`:
   - `body.model` bắt đầu bằng `auto:` → dùng chế độ `auto:*` đó.
   - `body.model` có dạng `<provider>:<model>` (vd `groq:qwen/qwen3.8-27b`) → `explicit`.
   - `body.model` là alias chuẩn OpenAI (vd `gpt-4o`, `gpt-4o-mini`, `gpt-3.5-turbo`) → map qua bảng alias sang `auto:smart` hoặc `auto:fastest` để SDK OpenAI chạy mượt không cần sửa code.
3. Nếu không khớp mục 1–2 và request có dùng `X-GW-Prompt` → dùng `prompts.default_route`.
4. Mặc định cuối cùng → `DEFAULT_ROUTE_MODE` (`auto:fastest`).

**Tối ưu Groq Prompt Caching:** khi render `X-GW-Prompt`, luôn đặt `system_template` tĩnh ở message `system` đầu tiên (không chèn timestamp hay ID động vào đầu system prompt) để tái sử dụng cached prefix trên Groq — phần prefix cache không bị trừ vào hạn mức `8,000 TPM`.

**Quy tắc gộp `response_format` khi dùng `X-GW-Prompt`:** nếu caller gửi `response_format` trong body thì ưu tiên `response_format` của caller; nếu caller bỏ trống và prompt trong registry có `json_schema`, gateway tự gắn `response_format` từ prompt.

### 1.3 Response Diagnostic Headers
Mọi response thành công từ `/v1/chat/completions` đều trả kèm:
- `X-GW-Request-Id`: UUID v4 dùng đối chiếu trên Langfuse / Grafana / D1 `request_logs`
- `X-GW-Provider`: `groq` \| `gemini` \| `mistral` \| `sambanova` \| `nvidia-nim` \| `openrouter` \| `workers-ai` \| `cf-byo-lora` \| `modal-vllm` \| `cerebras-opt` \| `custom-openai` \| `proxyllm` \| `paid-overflow` \| `cache`
- `X-GW-Model-Used`: tên model thực tế đã phục vụ
- `X-GW-Cache-Status`: `HIT-L1` \| `HIT-L2` \| `MISS` \| `BYPASS`
- `X-GW-TTFT-Ms`: thời gian tới token đầu tiên (ms)
- `X-GW-Prompt-Version`: `<slug>@v<N>` (nếu có)
- `X-GW-Experiment`: `<exp_id>:<variant>` (nếu đi qua Canary/Shadow/A-B)
- Riêng tuyến `auto:decision` trả thêm: `X-GW-Decision-Route`, `X-GW-Decision-Complexity`, `X-GW-Decision-Fresh`, `X-GW-Decision-Escalation`, `X-GW-Decision-Cache`, và `X-GW-Decision-Risk: prompt_injection` (khi phát hiện injection ở chế độ `flag`).

---

## 2. OpenAI-Compatible Data Plane (`/v1/*`)

### 2.1 `POST /v1/chat/completions`
Tương thích OpenAI Chat Completions API (hỗ trợ `stream: true|false`, `response_format` JSON Schema, `tools` / `tool_choice`, `temperature`, `max_tokens`).

**Request Example:**
```json
{
  "model": "auto:smart",
  "messages": [
    { "role": "user", "content": "Trích xuất thông tin đơn hàng: Anh Minh đặt 2 hộp trà 350k giao tới Q1." }
  ],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "order_extract",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "customer_name": { "type": "string" },
          "quantity": { "type": "integer" },
          "total_vnd": { "type": "integer" }
        },
        "required": ["customer_name", "quantity", "total_vnd"]
      }
    }
  },
  "temperature": 0,
  "stream": true
}
```

**Streaming Response (`Content-Type: text/event-stream`):**
- Pass-through chuẩn OpenAI SSE: `data: {"id":"...","object":"chat.completion.chunk","choices":[...]}\n\n` và kết thúc bằng `data: [DONE]\n\n`.
- Chuẩn hóa các điểm khác biệt giữa Gemini / Workers AI / OpenRouter về đúng định dạng `chat.completion.chunk` của OpenAI trước khi đẩy xuống client.

### 2.2 `POST /v1/decisions`
- Calibrated 0-output-token Decisions API proxy (yêu cầu scope `decisions` hoặc `chat`; chặn `403 privacy_blocked` khi `strict` trừ khi `GEMINI_DECISION_COMMERCIAL_SAFE="true"`).
- Hỗ trợ 3 dạng câu hỏi chuẩn Gemini Decision 1 (`noul`, `choice`, `score`), tự động cache L0/L1 (tuân thủ `Cache-Control: no-store` / `X-GW-Cache: bypass`), và không cache payload rỗng hoặc bị `prompt_feedback.block_reason`.

### 2.3 `POST /v1/live/token`
- Ephemeral Auth Token broker qua Gemini `POST /v1beta/auth_tokens` (`bidiGenerateContentSetup`), giữ `0` CPU WebSocket audio trên Worker. Yêu cầu scope `live` hoặc `chat`.
- Hỗ trợ 4 chế độ (`live`, `live_thinking`, `live_translate`, `live_transcribe`), chốt trần TTL theo gói tenant (`free <= 300s`, `pro`/`internal <= 1800s`), khóa `X-GW-Prompt` phía server (`systemInstruction`), chỉ định duy nhất 1 `response_modalities` (`AUDIO` cho `live_translate`, `TEXT` mặc định cho `live_transcribe`), và trả `Cache-Control: no-store`.

### 2.4 `POST /v1/embeddings`
- OpenAI-compatible embeddings qua Workers AI `@cf/qwen/qwen3-embedding-0.6b` (`1024` dims, `32k` ctx) trên Workers AI, fallback `@cf/baai/bge-m3` (hoặc model chỉ định).
- Trả về đúng chuẩn `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[...]}],"model":"...","usage":{...}}`.

### 2.5 `GET /v1/models`
Trả danh sách cả **virtual route models** (`auto:fastest`, `auto:smart`, `auto:quota`, `auto:distilled`, `auto:decision`) lẫn các model upstream/student (bao gồm `gemini-decision-1` và 4 model Gemini Live khi `gemini` được cấu hình, không `OPEN`, và thỏa điều kiện privacy). `paid-overflow` chỉ hiển thị cho tenant `pro` hoặc `internal`.

### 2.6 `POST /v1/messages` (Anthropic Messages API)
Tương thích gốc Anthropic SDK (`claude-haiku-4-5`, `claude-sonnet-4-5`, ..., hỗ trợ cả `x-api-key` lẫn `Authorization: Bearer`) và tái sử dụng toàn bộ `executeChatPipeline` (L0/L1/L2 cache, `X-GW-Cache-Status`, failover/hedged racing, telemetry):
- Chuyển đổi `system` (string/blocks), `messages`, `tools` & `tool_use` / `tool_result` sang chuẩn nội bộ và ánh xạ ngược `finish_reason` -> `stop_reason` (`end_turn`, `tool_use`, `max_tokens`).
- Hỗ trợ `stream: true` chuẩn Anthropic SSE (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`) và `stream: false` JSON response.

### 2.7 `POST /v1/responses` (OpenAI Responses API)
Tương thích gốc OpenAI Responses SDK (`instructions`, `input` string hoặc items + `function_call_output`, `max_output_tokens`, `tools`, `text.format` hỗ trợ `json_object` và `json_schema`):
- Hỗ trợ cả non-stream (`status: "completed"`, `output` message/function_call items, `output_text`) và `stream: true` (`response.created`, `response.output_item.added`, `response.output_text.delta`, `response.output_text.done`, `response.completed`).

---

## 3. Stateless MCP Endpoint (`POST /mcp`)

Tuân thủ đặc tả **MCP Streamable HTTP (stateless JSON-RPC 2.0)** — không yêu cầu Durable Objects hay sticky session, mỗi request có thể chạy ở bất kỳ edge node nào với `<3 ms` CPU.

- **Route `POST /mcp`:** nhận JSON-RPC 2.0 request (`initialize`, `notifications/initialized`, `tools/list`, `tools/call`, `prompts/list`, `prompts/get`).
- **Route `/mcp` & `/sse` (legacy):** mọi method ngoài `POST` trên `/mcp` trả `405 Method Not Allowed`; `/sse` (mọi HTTP method) trả `410 Gone` hướng dẫn client dùng `POST /mcp` Streamable HTTP; `/mcp/` và `/sse/` (có dấu `/` cuối) trả `404 Not Found`.

### Danh sách MCP Tools cung cấp sẵn

| Tool Name | Input Schema chính | Hành vi thực thi |
|---|---|---|
| `gateway_complete` | `{ prompt: string, route?: string, system?: string, max_tokens?: number }` | Gọi nội bộ pipeline Router + 2-Tier Cache và trả văn bản kết quả + metadata provider/latency |
| `gateway_extract_json` | `{ text: string, json_schema: object, route?: string }` | Chạy extraction với `temperature=0`, ép kiểm tra JSON Schema; ưu tiên Student BYO-LoRA nếu `route="auto:distilled"` |
| `gateway_provider_status` | `{}` | Đọc `provider_health` từ D1 trả bảng `circuit_state`, `ewma_ttft_ms`, `daily_requests` |
| `gateway_eval_prompt` | `{ prompt_slug: string, sample_input: string, expected_schema?: object }` | Chạy thử prompt từ Prompt Registry trên input mẫu và trả kết quả kèm `schema_valid` |
| `gateway_decide` | `{ input: string \| object \| array, questions: object, model?: string }` | Chấm câu hỏi `noul`/`choice`/`score` 0-output-token qua `gemini-decision-1` (yêu cầu scope `decisions` hoặc `chat`, ghi telemetry & chi phí đầy đủ) |

**Ví dụ gọi `tools/call` qua `POST /mcp`:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "gateway_provider_status",
    "arguments": {}
  }
}
```

---

## 4. Admin Control Plane (`/admin/*`) & Health

| Method & Path | Mô tả |
|---|---|
| `GET /health` | Public liveness check: `{"status":"ok","region":"asia-southeast1"}` |
| `GET /admin/health/deep` | Diagnostics vận hành sâu (Bearer Admin Token): đo `d1_ping_ms`, trạng thái bindings (`d1`/`ai`/`vectorize`), cấu hình (`hedge_delay_ms`, `cron_auto_judge`), L0 cache hits/misses/singleflight coalesced, `hedged_wins_total`, và EWMA/jitter/error EMA + % quota từng provider |
| `GET /admin/overview` | Thống kê 24h: tổng request, cache hit rate L1/L2, p50/p95 TTFT, trạng thái circuit breaker từng provider |
| `GET /admin/logs` | Truy vấn `request_logs` gần nhất theo bộ lọc (`tenant_id`, `provider`, `status_code`, `limit <= 100`) |
| `POST /admin/keys` · `GET /admin/keys` · `DELETE /admin/keys/:id` | Tạo (trả raw key **đúng 1 lần duy nhất**), liệt kê theo prefix, thu hồi Virtual API Key |
| `POST /admin/prompts` · `GET /admin/prompts` · `PATCH /admin/prompts/:id` | Tạo version prompt mới (hỗ trợ GitOps sync từ `gw-cli`), liệt kê hoặc bật/tắt `is_active` |
| `POST /admin/experiments` · `GET /admin/experiments` · `PATCH /admin/experiments/:id` | Liệt kê, tạo hoặc đổi trạng thái (`active`, `paused`, `promoted`, `rolled_back`) cho A/B & Canary |
| `GET /admin/flywheel/samples` · `PATCH /admin/flywheel/samples/:id` · `POST /admin/flywheel/auto-judge` · `GET /admin/flywheel/export` | Duyệt/chỉnh điểm, tự chấm rubric bằng `gemini-decision-1` (`limit 1..50`, `task_type?`, `dry_run`, `only_unscored`; mẫu `schema_valid=0` không bao giờ vào `train`) hoặc xuất `flywheel_samples` (đã ẩn PII, có lọc `schema_valid=1` & `judge_score>=0.85`) dạng JSONL/NDJSON cho Rust CLI |
| `POST /admin/models` · `GET /admin/models` · `PATCH /admin/models/:id` | Liệt kê (trả kèm `promotion_max_p95_ttft_ms` đang cấu hình), đăng ký version Student model (CF BYO-LoRA / Modal `vLLM`) và cập nhật trạng thái promotion. Khi `PATCH` chuyển lên `canary` hoặc `active` (và khi `POST` đăng ký thẳng `canary`/`active`), Promotion Gate ép đủ 4 ngưỡng: `schema_pass_rate >= 0.95`, `field_f1 >= 0.90 * teacher_field_f1`, `abstention_accuracy >= 0.90`, và `p95_ttft_ms <= PROMOTION_MAX_P95_TTFT_MS` (mặc định `1200` ms; cấu hình `2500` ms trên Staging & Production — xem [06 — Distillation, LoRA & Quantization](06-DISTILLATION-LORA-QUANTIZATION.md#5-cổng-thăng-hạng-tự-động-promotion-gate)) |
| `POST /admin/cache/purge` | Xóa L1 (`exact_cache`) và gọi `VEC.deleteByIds` cho `vector_id` khi `purge_vectorize: true`; hoặc reset Circuit Breaker |
| `POST /admin/feedback` | Ghi nhận feedback (`score: 0.0..1.0` + tùy chọn `expected_json`) cho `request_id` → cập nhật/tạo mẫu `flywheel_samples` (chỉ tạo mới khi có `expected_json` hợp lệ) & đẩy score bất đồng bộ tới Langfuse v4 `POST /api/public/scores` (mapping `traceId` chuẩn 32-hex OTLP) |

---

## 5. Chuẩn Mã lỗi (Unified Error Envelope)

Mọi lỗi đều trả JSON nhất quán và **không bao giờ rò rỉ stack trace hay API key upstream**:

```json
{
  "error": {
    "code": "rate_limit_exceeded",
    "message": "Virtual key RPM limit exceeded. Retry after 18s.",
    "type": "gateway_error",
    "request_id": "6f2e8f6d-..."
  }
}
```

| HTTP | `error.code` | Khi nào xảy ra |
|---|---|---|
| `400` | `invalid_request` \| `guardrail_blocked` | Payload sai schema OpenAI, `json_schema`/live params không hợp lệ, custom URL vi phạm SSRF guard, hoặc `auto:decision` chặn prompt injection ở chế độ `block` |
| `401` | `unauthorized` | Thiếu hoặc sai Virtual Key / Admin Token |
| `403` | `route_forbidden` \| `scope_forbidden` \| `privacy_blocked` | Key không có scope/route được yêu cầu, hoặc request vi phạm ràng buộc `X-Data-Privacy: strict` |
| `402` | `budget_exceeded` | Tenant có `daily_budget_usd > 0` đã chạm trần chi phí shadow trong ngày |
| `429` | `rate_limit_exceeded` | Vượt ngưỡng RPM/RPD/TPM nguyên tử của Virtual Key |
| `502` | `all_providers_failed` | Toàn bộ chuỗi candidate fallback đều lỗi hoặc circuit đang `OPEN` |
| `503` | `service_misconfigured` | Thiếu secret bắt buộc (`KEY_PEPPER`, `ADMIN_TOKEN`) — fail closed |
| `504` | `upstream_timeout` | Upstream không trả first byte trong ngân sách TTFT timeout |
