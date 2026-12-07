# 07 — LLMOps, Observability, Monitoring & CI/CD

> **Nguyên tắc vàng:** Toàn bộ hoạt động ghi trace, metrics, logs và đẩy dữ liệu về Langfuse + Grafana Cloud chạy trong **`ctx.waitUntil()`** sau khi response đã bắt đầu/kết thúc trả về client → **`0 ms` độ trễ cộng thêm cho người dùng**.

---

## 1. SLIs, SLOs & Error Budgets

| Chỉ số (SLI) | Mục tiêu (SLO) | Ngưỡng cảnh báo (Alert) |
|---|---|---|
| **Gateway Availability** (`non-5xx / total`) | `>= 99.5%` (7 ngày) | Error rate `> 2%` trong 5 phút liên tiếp |
| **Edge CPU Time** (`wrangler tail cpuTime`) | `< 5 ms` trên light routes (`/health` = `1 ms`, `HIT-L1`/`HIT-L2` = `4–6 ms`); trần cảnh báo `< 9 ms` *(tải hỗn hợp `/v1/chat/completions` đo thực tế M8 **`8.0 ms` med / `14 ms` P90** → sau M9 đạt **`6.0 ms` med / `13.2 ms` P90 / `23.0 ms` max**, `0` `exceededCpu`)* | Xuất hiện `exceededCpu` (`1102`) hoặc P90 `>= 8 ms` trên light routes |
| **Cache Hit Latency** (`HIT-L1` / `HIT-L2`) | P95 `< 80 ms` | P95 `> 200 ms` |
| **Auto-Fastest TTFT** (`MISS`) | P50 `< 450 ms`, P95 `< 1,200 ms` | P95 `> 2,500 ms` trong 10 phút |
| **Student JSON Schema Pass Rate** | `>= 95.0%` | Tụt xuống `< 92.0%` → kích hoạt rollback Canary |
| **Free Quota Headroom** | `< 80%` trần ngày (Workers/D1/Langfuse/Groq) | Vượt `85%` quota ngày → tự chuyển route tiết kiệm (theo dõi quota & circuit breaker trong D1/Admin UI, không phát thành series Prometheus) |

---

## 2. Kiến trúc Telemetry 3 Đích (`ctx.waitUntil`)

```text
Request Done
   │
   ├──► 1. D1 `request_logs` (+ `hourly_rollups` khi `ENABLE_D1_HOURLY_ROLLUPS!="false"`; Staging/Prod tắt để giảm D1 write amplification) / tùy chọn Workers `ANALYTICS` dataset
   ├──► 2. Langfuse Cloud Free (`POST /api/public/otel/v1/traces` + `POST /api/public/scores`, tối đa 50k units/tháng)
   └──► 3. Grafana Cloud Free (OTLP/HTTP JSON: `${GRAFANA_OTLP_ENDPOINT}/v1/traces`, `/v1/metrics`, `/v1/logs`)
```

### 2.1 Langfuse Cloud Free (`50,000 units/tháng`, giữ `30 ngày`)
> **Lưu ý Cutover 2026-11-16:** Langfuse Cloud đã ngưng v3 `POST /api/public/ingestion` cho trace/observation (`HTTP 410 LANGFUSE_V3_API_REMOVED`). Gateway phát trực tiếp định dạng **Langfuse v4 OTLP** và đọc kiểm bằng `/api/public/v2/observations` & `/api/public/v3/scores`.

- **Endpoints:**
  - Traces & Generations: `POST ${LANGFUSE_BASE_URL}/api/public/otel/v1/traces` (mặc định `https://cloud.langfuse.com/api/public/otel/v1/traces`) kèm header **`x-langfuse-ingestion-version: 4`**.
  - Scores (`POST /admin/feedback`): `POST ${LANGFUSE_BASE_URL}/api/public/scores` (`traceId` là `requestId` đã chuẩn hóa 32-hex OTLP khớp span OTLP).
- **Auth:** `Authorization: Basic ${base64(LANGFUSE_PUBLIC_KEY + ":" + LANGFUSE_SECRET_KEY)}`
- **Cấu trúc OTLP Root Generation Span (giữ tổng payload `< 3.5 MB`):**
  - `resourceSpans[0].scopeSpans[0].spans[0]`: `traceId` (32-hex từ `requestId`), `spanId` (16-hex), `name: "<provider>:<model_used>"`, `status.code` (`1` ok / `2` error), kèm attributes:
    - `langfuse.observation.type="generation"`, `langfuse.trace.name="gateway.chat.completions"`, `langfuse.user.id=<tenant_id>`, `langfuse.environment=<ENVIRONMENT>`, `langfuse.session.id=<X-GW-Session nếu hợp lệ & không chứa PII>`
    - `langfuse.observation.model.name` & `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`
    - `langfuse.observation.input` / `langfuse.observation.output` (đã scrub PII/API keys, hoặc `[REDACTED_STRICT_PRIVACY]` ở strict mode, cắt `<= 4096` ký tự — tự co xuống `512` nếu payload vượt `3.5 MB`)
    - `langfuse.trace.metadata.{route,provider,cache,request_id,experiment}` & `langfuse.observation.metadata.{route,provider,cache,ttft_ms}`
- **Xử lý lỗi & Tiết kiệm quota 50k units:**
  - Request `HIT-L1`/`HIT-L2` mặc định chỉ gửi metric về Grafana + D1 (không đốt `unit` Langfuse trừ khi bật `LANGFUSE_LOG_CACHE_HITS=true`).
  - Lỗi HTTP non-2xx hoặc abort timeout `5s` chỉ log `[llmops] telemetry export failed: HTTP <status> on <pathname>`, tuyệt đối không làm sập request chính.

### 2.2 Grafana Cloud Free (OTLP/HTTP JSON — `14 ngày` retention)
- **Endpoints:**
  - Traces (Tempo): `POST ${GRAFANA_OTLP_ENDPOINT}/v1/traces` (`resourceSpans` theo đặc tả OTLP JSON)
  - Metrics (Prometheus): `POST ${GRAFANA_OTLP_ENDPOINT}/v1/metrics` (`gw_requests_total`, `gw_ttft_ms`, `gw_cache_hits_total`, `gw_canary_attempts_total`, `gw_provider_failovers_total`, `gw_rate_limit_429_total` — được phát bởi `worker/src/llmops.ts`; trong đó `gw_ttft_ms` mang `unit: "ms"` được Grafana Cloud Mimir chuẩn hóa thành **`gw_ttft_ms_milliseconds`** để truy vấn trong `ops/grafana-dashboard.json` và `ops/grafana-alerts.yaml`; còn Worker CPU time / `gw_worker_cpu_ms` được theo dõi qua Cloudflare Workers Observability, không phát từ `worker/src/llmops.ts`). Lưu ý: stateless Workers phát counter theo `DELTA` (`aggregationTemporality: 1`), nên khi đẩy vào Grafana Cloud Mimir cần đặt Grafana Alloy / OTel Collector với `otelcol.processor.deltatocumulative` ở trước.
  - Logs (Loki): `POST ${GRAFANA_OTLP_ENDPOINT}/v1/logs` (structured JSON logs **đã loại bỏ hoàn toàn API key & PII**)
- **Auth:** `Authorization: Basic ${base64(GRAFANA_INSTANCE_ID + ":" + GRAFANA_API_TOKEN)}`

### 2.3 Bộ Panel Grafana Dashboard (`ops/grafana-dashboard.json`)
1. **Throughput & Availability:** Req/s theo route (`auto:fastest`, `smart`, `distilled`), % `2xx` vs `429` vs `5xx`.
2. **Latency Breakdown:** P50 / P95 / P99 TTFT theo từng provider (`Groq` vs `Gemini 3.5/3.8` vs `Mistral` vs `SambaNova` vs `BYO-LoRA` vs `Modal vLLM`).
3. **Cache Efficiency:** Tỷ lệ `HIT-L1`, `HIT-L2`, `MISS`, ước tính số token tiết kiệm được (`* 512` token/hit trong Panel `302`; USD ước tính xem trong D1/Admin UI).
4. **Resilience & Quotas:** Số lần failover & tỷ lệ lỗi 429 trên Grafana (`gw_provider_failovers_total`, `gw_rate_limit_429_total`); trạng thái Circuit Breaker (`CLOSED`/`HALF_OPEN`/`OPEN`) và % tiêu thụ quota ngày trên Workers AI / Groq / D1 xem trong D1/Admin UI (`/admin/overview`).
5. **Canary / Quality:** Theo dõi runtime `gw_canary_attempts_total` (ok vs `schema_invalid` / lỗi theo provider canary) và log failover trên Loki; còn `schema_pass_rate`, `field_f1`, và `judge_score` đánh giá chi tiết lưu tại D1 (`/admin/flywheel/samples`, `gw-cli eval`).

---

## 3. Kiểm thử Tải & Chống Bão Request (k6 + Rust Burst Tester)

Theo bài học từ `vision-assistant/LESSONS.md`, **mọi giới hạn và circuit breaker đều phải được kiểm chứng bằng burst song song thật**:

1. **Rust Burst Rate-Limit Test (`gw-cli burst-test`):**
   - Bắn `25` request đồng thời (`tokio::join_all`) vào 1 Virtual Key có `rpm_limit = 10` → khẳng định **đúng `10` request `200 OK` và `15` request `429`** (không lọt burst).
2. **Failover Fault-Injection Test:**
   - Giả lập provider #1 trả `429`/`503` hoặc treo `> 8s` → khẳng định `100%` request tự chuyển sang provider #2 thành công và cập nhật `provider_health.circuit_state = 'OPEN'` sau `3` lỗi.
3. **k6 Cloud / Local Load Test (`ops/k6-load.js`, nằm trong `500 VUh/tháng` free của Grafana Cloud):**
   - Chạy kịch bản hỗn hợp (`40%` L1/L2 cache hit, `50%` streaming chat, `10%` structured JSON) với `20 VUs` trong `3 phút` → kiểm tra `wrangler tail` đảm bảo `0` sự kiện `exceededCpu` (`1102`) và CPU median `< 5 ms` trên light routes (`12–14 ms` trên tải hỗn hợp `/v1/chat/completions`).

---

## 4. Pipeline CI/CD với GitHub Actions (`.github/workflows/`)

```text
git push / PR
   ├──► Job 1: Rust Workspace (`cargo fmt --check`, `cargo clippy -D warnings`, `cargo test`)
   ├──► Job 2: Edge Worker Offline (`wrangler.test.jsonc`, `tsc --noEmit`, `vitest` — 0 network)
   ├──► Job 3: UI, Python, Eval & Ops Offline (`ui` `npm test && npm run build`, Wrangler `--dry-run` `3 MiB` gzip, `eval/SHA256SUMS`, `python3 -B -m unittest` `training/serving/ops`, `ops/*.sh` bash checks)
   │
   ▼ [Nhánh `main` — sau khi Job 1..3 xanh]
   ├──► Job 4: Deploy Staging (`wrangler d1 migrations apply --env staging` + `wrangler deploy --env staging`)
   ├──► Job 5: Eval Regression, Burst, MCP & Load Gates
   │      • Chạy `gw-cli eval --dataset eval/dev.jsonl --limit "$EVAL_LIMIT" --delay-ms "$EVAL_DELAY_MS" --max-retries "$EVAL_MAX_RETRIES" --route auto:fastest --baseline eval/baseline.json --max-p95-multiplier 5.0 --stream` (`EVAL_LIMIT=20, EVAL_DELAY_MS=500, EVAL_MAX_RETRIES=1` khi push; `64` mẫu, `EVAL_DELAY_MS=2500, EVAL_MAX_RETRIES=2` khi `workflow_dispatch` `full_eval=true` hoặc promote production)
   │      • Chạy `gw-cli burst-test`, `gw-cli mcp-smoke`, và `gw-cli load-test --mode health-models` (bắt buộc qua bằng `STAGING_ADMIN_TOKEN` tạo key tạm + cleanup `if: always()`)
   │      ↳ CHẶN DEPLOY nếu `errors > 0`, `schema_pass_rate < 0.95`, `abstention_accuracy < 0.90`, `field_f1 < 0.90 * teacher_field_f1`, `p95_ttft_ms > 5.0 * baseline` (`6,000 ms`, tính cả RTT từ GitHub runner US + reasoning preamble), hoặc burst/mcp/load-test fail!
   └──► Job 6: Promote Production (`wrangler deploy --env production`) + tag release
```
