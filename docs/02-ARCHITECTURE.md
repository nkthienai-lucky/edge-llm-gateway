# 02 — System Architecture

> **Nguyên tắc thiết kế chủ đạo:** Tách biệt tuyệt đối **Edge Hot Path (`<5 ms` CPU trên light routes / `0` `exceededCpu` dưới tải hỗn hợp, TypeScript)** khỏi **Control Plane / Eval / Load Test (Rust native)** và **Training / Quantization / Heavy GPU Serving (Python / RTX 5060 / Modal)**.

---

## 1. Kiến trúc tổng thể

```mermaid
flowchart TB
    subgraph Clients["Clients & Consumers"]
        SDK["OpenAI SDK / App"]
        IDE["MCP Client (Cursor / Claude)"]
        UI["Admin Console (React + Vite)"]
    end

    subgraph Edge["Cloudflare Workers Free — gcp:asia-southeast1 (<5 ms CPU light / 0 exceededCpu)"]
        Auth["Auth & Atomic Rate Limit\n(HMAC-SHA256 + D1 / Upstash)"]
        Cache["2-Tier Cache\nL1: D1 / Upstash · L2: Vectorize 1024d"]
        Prompt["Prompt Registry & A/B Splitter"]
        Router["Smart Router & Circuit Breaker\n(EWMA TTFT + Quota + Privacy)"]
        MCP["Stateless MCP Handler\n(POST /mcp JSON-RPC 2.0)"]
        Tel["Async Telemetry Fan-out\n(ctx.waitUntil — 0 ms latency)"]
    end

    subgraph Data["Cloudflare Free Persistence"]
        D1[("Cloudflare D1 SQLite\nKeys, Quota, Cache, Rollups, Flywheel")]
        VEC[("Cloudflare Vectorize\nSemantic Cache 1024d Cosine")]
        Cron["Cron Trigger (0 */6 * * *)\nRetention & Vectorize/D1 Cleanup"]
    end

    subgraph Upstreams["Inference Upstreams ($0/tháng — Standing 12/2026)"]
        T1["Groq LPU (qwen3.8-27b / gpt-oss)"]
        T2["Gemini 3.5/3.8 Flash (VN / Long Ctx)"]
        T3["Mistral / SambaNova / OpenRouter"]
        T4["Workers AI (qwen3-embed + LLM)"]
        T5["NVIDIA NIM (Non-commercial opt)"]
        S1["Student: CF BYO-LoRA\n(Mistral-7B, Punica 0 ms)"]
        S2["Student: Modal vLLM V1 + XGrammar\n(Qwen3.5, GPU Snapshots ~12s)"]
    end

    subgraph LLMOps["Observability & Control Plane ($0/tháng)"]
        LF["Langfuse Cloud Free\n(50k units/mo)"]
        GF["Grafana Cloud Free\n(OTLP Traces/Metrics/Logs)"]
        Rust["Rust Workspace (crates/)\ngw-core · gw-cli · gw-local"]
        Train["Training & Private Teachers\nRTX 5060 8GB / Modal L4\nQwen3.5 + Inkling-2-Mini + NVFP4/GGUF"]
        HF["Hugging Face Hub\n(Model & Adapter Registry)"]
    end

    SDK & IDE & UI --> Auth
    Auth --> Cache
    Auth --> MCP
    MCP --> Router
    Cache -->|"MISS"| Prompt --> Router
    Router --> T1 & T2 & T3 & T4 & T5 & S1 & S2
    Auth <--> D1
    Cache <--> D1 & VEC
    Cron --> D1
    Edge -.-> Tel
    Tel -.-> D1 & LF & GF
    Rust <-->|"Admin API / Eval / Burst"| Edge
    Rust -->|"Export & PII Scrub"| Train
    Train --> HF
    HF -->|"Upload Unquantized LoRA / Deploy"| S1 & S2
```

---

## 2. Luồng xử lý Request & Telemetry (Sequence Diagram)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client (OpenAI SDK)
    participant W as CF Worker (Edge TS)
    participant D1 as D1 / Upstash
    participant V as Workers AI + Vectorize
    participant U as Upstream Provider (Groq/Gemini/Mistral/...)
    participant O as Langfuse + Grafana OTLP

    C->>W: POST /v1/chat/completions (Bearer gw_live_..., X-GW-Route: auto:fastest)
    W->>D1: Verify HMAC key hash + Atomic rate limit (1 batch)
    alt Over RPM/RPD limit
        W-->>C: 429 Too Many Requests (Retry-After)
    else Allowed
        opt Cacheable (temp <= 0.05 & Cache != bypass & Privacy != strict)
            W->>D1: Lookup L1 exact_cache (SHA-256 canonical key)
            alt L1 HIT
                W-->>C: 200 OK (X-GW-Cache-Status: HIT-L1, <50 ms)
            else L1 MISS & Semantic Cache ON
                W->>V: Embed query (qwen3-embedding-0.6b) -> Vectorize topK=5
                alt Cosine >= 0.96
                    W-->>C: 200 OK (X-GW-Cache-Status: HIT-L2)
                end
            end
        end
        W->>W: Resolve Prompt@Version / A-B & Pick Candidate Chain
        W->>U: Stream fetch (shared TTFT timeout, redirect: error)
        alt Upstream 429/5xx or TTFT timeout
            W->>U: Immediate Failover to Candidate #2
        end
        U-->>W: SSE stream chunks
        W-->>C: Pass-through SSE chunks (0-buffer) + X-GW-* headers
        W-)D1: [waitUntil] Insert request_log + update provider_health EWMA + flywheel_sample
        W-)O: [waitUntil] Langfuse v4 OTLP & Scores API + Grafana OTLP HTTP/JSON
    end
```

---

## 3. Ranh giới 4 phân hệ (Subsystem Boundaries)

| Phân hệ | Công nghệ | Trách nhiệm duy nhất | Không được phép làm |
|---|---|---|---|
| **Edge Hot Path (`worker/`)** | TypeScript, Cloudflare Workers (`gcp:asia-southeast1`) | Auth, Atomic Rate Limit, L1/L2 Cache, Prompt lookup, Router + Circuit Breaker, SSE pass-through, Stateless MCP, async `waitUntil` telemetry | Không chạy Rust/WASM nặng; không chạy multi-step agent loop dài; không log secret/PII thô |
| **Control Plane & Eval CLI (`crates/`)** | Rust (`gw-core`, `gw-cli`, `gw-local` dùng `rustls` + `Axum`) | Canonical hashing & PII scrubbing dùng chung spec, Local Axum dev gateway (phản chiếu `/health`, `/v1/models`, `/v1/chat/completions`, `/mcp`, `/sse`, `/admin/keys*`, `/admin/overview`, `/admin/logs`, `/admin/prompts*`, `/admin/cache/purge` trên SQLite local với migration `0001..0005`, trỏ tới Ollama/`llama.cpp` hoặc `LOCAL_MOCK_UPSTREAM=true`), Rust Eval Regression Gate, Burst Load Tester, Flywheel JSONL Exporter, GitOps sync | Không biên dịch lên Workers Free hot path (`workers-rs` vượt 10 ms CPU); không dùng `native-tls` |
| **Distillation & Quantization (`training/`)** | Python (`transformers`, `peft`, `trl`, `bitsandbytes`, `unsloth`, `llama.cpp`, `modal`) | QLoRA & BF16 LoRA SFT, DPO/GRPO alignment, `NVFP4`/`GSQ-RCO`/`Dynamic 2.0 GGUF`/`AWQ`/`FP8` quantization, benchmark so sánh với Teacher, upload HF Hub & BYO-LoRA / Modal `vLLM V1 + XGrammar` | Không tự ý promote model lên production nếu chưa qua Rust Eval Gate |
| **Admin Console (`ui/`)** | React 19 + Vite + TypeScript (gắn qua Wrangler `[assets]` trên cùng Worker với `run_worker_first: ["/v1", "/v1/*", "/mcp", "/mcp/", "/sse", "/sse/", "/admin", "/admin/*", "/health", "/health/"]`, `not_found_handling: "single-page-application"`) | Playground so sánh model song song, xem metrics/TTFT/cache/circuit-breaker, quản lý Prompt & A/B, tạo/thu hồi Virtual API Key, duyệt mẫu Flywheel | Không chứa Admin secret cứng trong bundle; Admin action luôn đòi `ADMIN_TOKEN` nhập phiên |

---

## 4. Ngân sách CPU & Độ trễ (10 ms CPU Hard Cap Budget)

Cloudflare Workers Free giới hạn **10 ms CPU thực thi** cho mỗi request (thời gian chờ I/O mạng tới D1, Vectorize, Redis, LLM upstream **không** tính vào CPU time). Bảng phân bổ ngân sách cho 1 request chuẩn:

| Bước xử lý trên Edge Worker | Ngân sách CPU mục tiêu | Ghi chú tối ưu |
|---|---|---|
| Parse HTTP request + URL routing | `~0.2 ms` | Router thuần không dùng framework nặng |
| Verify HMAC-SHA256 Virtual Key (WebCrypto native) | `~0.3 ms` | WebCrypto chạy ở lớp C++/V8 native |
| Chuẩn hóa canonical request + SHA-256 L1 key | `~0.4 ms` | Không deep-clone payload lớn |
| Đọc `provider_health` cache in-isolate (TTL `15s`) + chọn route | `~0.3 ms` | Tránh query lại D1 liên tục trong cùng isolate |
| Proxy SSE chunks (pass-through parser nhẹ) | `~1.5 – 2.5 ms` | Chỉ trích token cuối (`usage`) khi stream kết thúc |
| Đóng gói payload D1 / Langfuse / OTLP trong `ctx.waitUntil` | `~0.8 ms` | JSON stringify gọn, cắt ngắn text > 8 KB |
| **Tổng CPU mục tiêu (light routes)** | **`~3.5 – 4.5 ms`** | **`/health` đo thực tế `1 ms`; tải hỗn hợp `/v1/chat/completions` (canonical JSON + D1 + PII scrub + L1/L2) đo thực tế `12–14 ms` median với `0` `exceededCpu` (`Error 1102`)** |

---

## 5. Kiến trúc Bảo mật & Quyền riêng tư (Security & Privacy by Design)

1. **Virtual API Key & Constant-Time Verification:**
   - Key phát hành có dạng `gw_live_<32_chars>`. Server **không bao giờ lưu key gốc** — chỉ lưu `HMAC-SHA256(KEY_PEPPER, raw_key)` kèm `key_prefix` (`12` ký tự đầu, gồm `"gw_live_"` + 4 ký tự ngẫu nhiên, vd `gw_live_a1b2`).
   - Mọi so sánh token (`ADMIN_TOKEN`, `gw_live_...`, `INTERNAL_TOKEN`) dùng constant-time comparison trên SHA-256 digest để chống timing side-channel.
   - Fail-closed: nếu `ADMIN_TOKEN` hoặc `KEY_PEPPER` rỗng/chưa cấu hình, toàn bộ route `/admin/*` và `/v1/*` trả `503 Service Misconfigured` thay vì cho qua.
2. **SSRF Guard cho Custom Endpoints & Redirect Lock:**
   - Mọi request đi ra upstream đều đặt `fetch(url, { redirect: "error" })` (cần `compatibility_flags: ["fetch_redirect_error"]` trong `wrangler.jsonc`) để ngăn rò rỉ API key qua HTTP 301/302 redirect.
   - Nếu Admin cấu hình custom upstream URL (như Modal `vLLM` hoặc OpenAI-compatible endpoint), validator bắt buộc: `https://` cổng `443`, chặn loopback/link-local/RFC1918/IPv6 ULA/NAT64.
3. **Zero Secret Logging:**
   - Error wrapper chỉ lưu mã lỗi chuẩn (`provider_rate_limited`, `upstream_auth_failed`, `stream_cut`) và HTTP status — **tuyệt đối không đính kèm header hay raw upstream response body chưa lọc** vào `request_logs` hoặc Grafana Loki.
4. **Data Privacy Mode (`X-Data-Privacy: strict`) & PII Redaction:**
   - Google AI Studio free tier có thể sử dụng prompt cho mục đích cải thiện sản phẩm của Google. Do đó khi request gắn `X-Data-Privacy: strict` (hoặc tenant có cờ `privacy_mode = 'strict'`):
     - Router **loại bỏ Gemini free tier** khỏi danh sách ứng viên.
     - Tắt ghi vào `exact_cache`, `gw-semantic-cache` và `flywheel_samples`.
   - **Commercial Safety Mode (`X-Commercial-Safe: true` hoặc `tenant.plan == 'pro'`):**
     - Router **loại bỏ NVIDIA NIM** (vốn chỉ cấp miễn phí cho thử nghiệm phi thương mại).
   - **PII Scrubber 2 lớp (bảo toàn trần `10 ms` CPU):**
     - *Lớp Edge (`ctx.waitUntil`, `< 0.5 ms` CPU):* chạy bộ regex gọn nhẹ trên text cắt ngắn `<= 8 KB` để ẩn ngay Bearer/API key (`gw_live_...`, `sk-...`), email, số điện thoại/CCCD 10–12 chữ số trước khi ghi vào D1 `flywheel_samples` hoặc đẩy tới Langfuse.
     - *Lớp Rust Offline (`gw-cli flywheel export`):* chạy lần kiểm tra sâu thứ hai trên toàn bộ mẫu trước khi ghi file JSONL huấn luyện.
5. **Placement Lock (`gcp:asia-southeast1`):**
   - Toàn bộ môi trường `staging` và `production` ghim `placement: { region: "gcp:asia-southeast1" }` để tối ưu độ trễ cho người dùng Đông Nam Á và tránh lỗi `HTTP 400` từ Google Gemini đối với Cloudflare PoP Hong Kong.
