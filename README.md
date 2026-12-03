# edge-llm-gateway

> **Self-Improving Multi-LLM AI Gateway, Distillation Flywheel & LLMOps Platform** — tối ưu toàn diện độ trễ, thông lượng, chất lượng và vận hành ở mức chi phí **$0/tháng**.

`edge-llm-gateway` là một cổng điều phối AI chuẩn OpenAI (`/v1/chat/completions`, `/v1/embeddings`, `/v1/models`) kèm **Stateless MCP** (`/mcp`) và vòng lặp **Data Flywheel → QLoRA/DPO → Quantization → Serving → LLMOps Gate**:

1. **Tận dụng tối đa nguồn LLM free mạnh nhất** (`Cerebras`, `Groq`, `Google Gemini Flash`, `OpenRouter :free`, `Cloudflare Workers AI`) qua Smart Router + Circuit Breaker + Failover tự động.
2. **Tối ưu tốc độ & quota bằng Cache 2 tầng**: L1 Exact Cache (D1 / Upstash Redis) + L2 Semantic Cache (Cloudflare Vectorize `1024` dims).
3. **Biến traffic thành dữ liệu huấn luyện (Data Flywheel)**: thu thập trace đạt chuẩn (ẩn PII), huấn luyện **QLoRA / DPO** và lượng tử hóa (**GGUF `FP16`/`Q8_0`/`Q4_K_M`** hoặc **AWQ 4-bit**) trên GPU local (`RTX 5060 8 GB`) hoặc **Modal Starter ($30/tháng free)**.
4. **Đưa Student SLM đã tinh chỉnh lên production 0đ**: qua **Cloudflare Workers AI BYO-LoRA** (`0 ms` cold start, `r <= 32`, unquantized) hoặc **Modal Serverless `vLLM --enable-lora`**, chạy Shadow/Canary A-B test và chỉ promote khi vượt qua **Rust Eval Regression Gate**.
5. **LLMOps & Monitoring chuẩn production (`0 ms` overhead lên người dùng)** qua `ctx.waitUntil`: đồng bộ về D1 rollups, **Langfuse Cloud Free** và **Grafana Cloud Free (OTLP)**.

---

## Vòng lặp khép kín (Closed-Loop Architecture)

```mermaid
flowchart LR
    Client["Client / IDE / App\n(OpenAI SDK & MCP)"] --> Edge["Cloudflare Worker\nTypeScript Edge (<5 ms CPU)"]
    Edge -->|"L1 Exact & L2 Semantic Hit"| FastResp["Trả ngay (<50 ms, 0 token)"]
    Edge -->|"Cache Miss + Smart Router\n(Circuit Breaker & Failover)"| Teachers["Teacher Pool Free\nCerebras · Groq · Gemini\nOpenRouter · Workers AI"]
    Edge -->|"Shadow / Canary Traffic"| Students["Distilled Student SLM\nCF BYO-LoRA (0 ms)\nModal vLLM + AWQ/LoRA"]
    Edge -.->|"ctx.waitUntil (0 ms latency)"| Obs["LLMOps & Telemetry\nD1 Rollups · Langfuse Cloud\nGrafana OTLP (Tempo/Loki/Prom)"]
    Obs -->|"Rust CLI Curator\n(Filter + PII Scrub)"| Train["Fine-tune & Quantize\nRTX 5060 8GB / Modal L4\nQLoRA + DPO + GGUF/AWQ"]
    Train -->|"HF Hub + Rust Eval Gate\n(Schema Pass + EM + TTFT)"| Students
```

---

## Nguồn lực Free Tier được khai thác (2026 — Tổng chi phí $0/tháng)

| Thành phần | Dịch vụ | Hạn mức Free Tier đã kiểm chứng | Vai trò trong hệ thống |
|---|---|---|---|
| **Edge Compute** | Cloudflare Workers Free | `100,000 req/ngày`, trần `10 ms CPU/req`, `128 MB` RAM, `50` subreq | Hot-path gateway, router, auth, SSE pass-through, MCP |
| **SQL & Atomic State** | Cloudflare D1 Free | `10 DB`, `500 MB/DB`, `5M` rows read/ngày, `100k` rows write/ngày | Virtual keys, atomic rate limit, L1 exact cache, rollups, flywheel |
| **Vector Cache** | Cloudflare Vectorize | `100` index, `5M` stored dims, `30M` queried dims/tháng | L2 Semantic Cache (cosine `>= 0.96`) |
| **Edge AI & BYO-LoRA** | Cloudflare Workers AI | `10,000 Neurons/ngày`, tối đa `100` BYO-LoRA (`r<=32`, `<300 MB`) | Embeddings `bge-m3` (`1024d`), fallback LLM, Student BYO-LoRA `0 ms` |
| **Teacher LLM Pool** | Cerebras / Groq / Gemini / OpenRouter | Cerebras ~`1M` TPD · Groq `30` RPM/`1k` RPD · Gemini Flash free · OR `50` RPD | Pool model lớn free với fallback đa tầng & privacy routing |
| **Cache/Rate Limit (Tuỳ chọn)** | Upstash Redis Free | `500,000` lệnh/tháng, `256 MB` | Tăng tốc L1 cache & sliding-window rate limit |
| **Serverless GPU** | Modal Starter + GPU Local | `$30/tháng` credit (L4 `24 GB`, scale-to-zero) + `RTX 5060 8 GB` local | QLoRA/DPO training, AWQ/GGUF quantize, `vLLM --enable-lora` |
| **LLMOps Tracing & Eval** | Langfuse Cloud Hobby | `50,000` units/tháng, lưu `30 ngày`, `1,000` req/phút | Trace, generation usage, prompt registry, feedback score |
| **Metrics/Logs/Traces** | Grafana Cloud Free | `10k` metric series, `50 GB` Loki, `50 GB` Tempo, `500 VUh` k6, `14 ngày` | OTLP observability, dashboard p50/p95 TTFT, alert rules |
| **Registry & CI/CD** | Hugging Face Hub + GitHub Actions | Free repo công khai/riêng tư + runner miễn phí | Lưu LoRA adapter/GGUF + Eval Regression Gate tự động |

---

## Cấu trúc Repository mục tiêu (Planned Layout cho M1–M4)

> **Lưu ý:** Repo đang ở **Phase 0 (Docs First)**. Các thư mục code bên dưới sẽ được khởi tạo theo kế hoạch M1–M4 sau khi thiết kế được duyệt.

```text
edge-llm-gateway/
├── README.md
├── STATUS.md
├── LESSONS.md
├── .env.example
├── .gitignore
├── docs/                                # Tài liệu chuẩn production (Phase 0 — ĐÃ CÓ)
│   ├── 01-PRD-AND-SCOPE.md
│   ├── 02-ARCHITECTURE.md
│   ├── 03-DATA-MODEL.md
│   ├── 04-API-AND-MCP-SPEC.md
│   ├── 05-ROUTING-CACHE-AND-FAILOVER.md
│   ├── 06-DISTILLATION-LORA-QUANTIZATION.md
│   ├── 07-LLMOPS-MONITORING-AND-CICD.md
│   ├── 08-RUNBOOKS-AND-INCIDENTS.md
│   └── adr/                             # Architecture Decision Records (ADR-001..005)
├── worker/                              # [M1] Edge Hot Path (TypeScript / Cloudflare Workers)
├── crates/                              # [M1-M3] Rust Workspace (rustls)
│   ├── gw-core/                         #   Schema, canonical hash, PII scrub, eval metrics
│   ├── gw-cli/                          #   Eval gate, burst load test, flywheel exporter, GitOps
│   └── gw-local/                        #   Local native Axum server để dev/test offline
├── ui/                                  # [M3] Admin Console (React + Vite + TypeScript)
├── training/                            # [M3] QLoRA/DPO + GGUF/AWQ Quantize + Modal vLLM scripts
├── eval/                                # [M2-M3] Frozen Vietnamese/bilingual JSON & Tool datasets
├── ops/                                 # [M3-M4] Grafana dashboard JSON, alerts, k6 scripts
└── .github/workflows/                   # [M4] CI/CD + Eval Regression Gate
```

---

## Danh mục tài liệu (Documentation Index)

| Tài liệu | Nội dung chính |
|---|---|
| [01 — PRD & Scope](docs/01-PRD-AND-SCOPE.md) | Tầm nhìn, bài toán benchmark JSON Extraction/Tool-Calling, non-goals, anti-goals, 4 milestones M1–M4 |
| [02 — Architecture](docs/02-ARCHITECTURE.md) | Kiến trúc tổng thể, ranh giới TS/Rust/Python, ngân sách `10 ms` CPU, bảo mật & privacy |
| [03 — Data Model](docs/03-DATA-MODEL.md) | DDL D1 SQLite đầy đủ, index Vectorize, keyspace Upstash Redis, Cron retention `6h` |
| [04 — API & MCP Spec](docs/04-API-AND-MCP-SPEC.md) | Hợp đồng `/v1/*`, header `X-GW-*`, Stateless MCP `POST /mcp`, `/admin/*`, mã lỗi chuẩn |
| [05 — Routing, Cache & Failover](docs/05-ROUTING-CACHE-AND-FAILOVER.md) | Chiến lược định tuyến, EWMA scoring, Circuit Breaker, timeout, L1/L2 Cache, Canary/Shadow |
| [06 — Distillation, LoRA & Quantization](docs/06-DISTILLATION-LORA-QUANTIZATION.md) | Data Flywheel, QLoRA/DPO (RTX 5060 & Modal L4), benchmark GGUF/AWQ, CF BYO-LoRA, Promotion Gate |
| [07 — LLMOps, Monitoring & CI/CD](docs/07-LLMOPS-MONITORING-AND-CICD.md) | SLIs/SLOs, `ctx.waitUntil` 0 ms, Langfuse Ingestion, Grafana OTLP, k6/Rust burst test, GitHub Actions |
| [08 — Runbooks & Incidents](docs/08-RUNBOOKS-AND-INCIDENTS.md) | Quy trình ứng cứu sự cố RB-01..RB-06 (bão 429, CPU 1102, cache poisoning, regression rollback) |
| [ADR-001: Dual-Language Edge TS + Rust](docs/adr/ADR-001-dual-language-edge-ts-rust-control-plane.md) | Vì sao hot path dùng TypeScript (`<5 ms`) còn Control Plane/CLI dùng Rust |
| [ADR-002: D1 Exact Cache + Optional Upstash](docs/adr/ADR-002-d1-exact-cache-and-optional-upstash.md) | Vì sao không dùng `caches.default` trên `workers.dev` hay KV cho L1 Cache |
| [ADR-003: Atomic D1 Rate Limiting](docs/adr/ADR-003-atomic-d1-rate-limiting.md) | Vì sao dùng bộ đếm SQLite/Redis nguyên tử thay cho Cloudflare Rate Limiting binding |
| [ADR-004: Dual Student Serving (BYO-LoRA + Modal vLLM)](docs/adr/ADR-004-dual-student-serving-byo-lora-and-modal-vllm.md) | Kết hợp BYO-LoRA `0 ms` cold start và Modal `vLLM --enable-lora` |
| [ADR-005: Zero-Overhead Telemetry](docs/adr/ADR-005-zero-overhead-waituntil-langfuse-grafana-otlp.md) | Gửi telemetry bất đồng bộ `ctx.waitUntil` tới D1 + Langfuse + Grafana OTLP |
| [STATUS.md](STATUS.md) & [LESSONS.md](LESSONS.md) | Trạng thái dự án theo mốc thời gian và nhật ký bài học kỹ thuật |

---

## Lộ trình triển khai (Milestones M1–M4)

| Milestone | Trọng tâm | Tiêu chí nghiệm thu chính |
|---|---|---|
| **M1 — Core Edge Gateway** | Worker TS (`asia-southeast1`), Virtual Key Auth, D1 Atomic Rate Limit, Router (`auto:fastest`/`smart`/`quota`), Circuit Breaker, SSE Pass-through | `POST /v1/chat/completions` stream mượt; Rust burst test chứng minh rate limit `429` & failover tự động; CPU median `<5 ms` |
| **M2 — 2-Tier Cache, Prompts, MCP & Rust Local** | L1 D1/Upstash Exact Cache, L2 Vectorize Semantic Cache, Prompt Registry + A/B split, Stateless `POST /mcp`, Rust `gw-local` & `gw-cli` | Cache hit `<50 ms`; JSON-RPC `/mcp` pass MCP inspector; offline `vitest` & `cargo test` xanh 100% |
| **M3 — Flywheel, QLoRA/DPO, Quantize & LLMOps** | Data Flywheel exporter, QLoRA/DPO trên RTX 5060 / Modal L4, benchmark `FP16`/`Q8_0`/`Q4_K_M`/`AWQ`, BYO-LoRA & Modal `vLLM` serving, Langfuse + Grafana OTLP + React UI | Bảng benchmark QLoRA/DPO + Quantization có số liệu thật trên held-out set; Student đạt ngưỡng JSON schema pass & promote qua Canary |
| **M4 — Production Hardening & CI/CD** | GitHub Actions Eval Regression Gate, k6 + Rust load test, Runbook drills, live verification trên Cloudflare | CI chặn tự động bản suy giảm chất lượng; `0` lỗi `Error 1102` dưới tải thử nghiệm; tài liệu & `STATUS.md` khớp thực tế |
