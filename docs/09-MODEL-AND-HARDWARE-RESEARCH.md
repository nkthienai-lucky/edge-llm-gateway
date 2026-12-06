# 09 — Late-2026 Model, Hardware & Free-Cloud Optimization Research

> **Mục tiêu:** Chốt danh sách **model tối ưu nhất cuối 2026 (tháng 12/2026)** cho từng phần cứng và tầng cloud `$0/tháng`, dựa trên kiểm chứng trực tiếp cấu hình máy local, catalog Hugging Face, đặc tả Modal/vLLM/Cloudflare và hạn mức API free hiện hành — loại bỏ hoàn toàn các giả định lỗi thời.

---

## 1. Kiểm kê Phần cứng & Hạ tầng Thực tế (Verified 2026-12-03)

| Tầng | Phần cứng / Nền tảng | Thông số đo thực tế | Vai trò tối ưu nhất |
|---|---|---|---|
| **Local GPU** | `NVIDIA GeForce RTX 5060` | `8,151 MiB` GDDR7 (~`448 GB/s`), kiến trúc **Blackwell (`sm_120`)**, có nhân **FP4 Tensor Cores (`NVFP4`)**, CUDA `13.3` | Train QLoRA SFT `Qwen3.5-4B` (`~5–6 GB` VRAM), benchmark `Dynamic NVFP4` / `Unsloth Dynamic 2.0 GGUF`, chạy hybrid MoE (`--n-cpu-moe`) |
| **Local CPU / RAM / Disk** | `Intel Core i7-10700` + RAM + SSD | `8` core vật lý / `16` luồng (`2.90 GHz`), `23 GiB` RAM (`12 GiB` trống), `767 GB` disk trống | Chạy `gw-local` (Axum), giữ CPU embeddings (`0.93 GB`) & MoE expert offload cho `Inkling-2-Mini-GSQ-RCO` / `Qwen3.6-35B-A3B` |
| **Serverless GPU Free** | Modal Starter Plan | **`$30/tháng` credit miễn phí** (`~$0.80/giờ` GPU `L4 24 GB VRAM` → **~`37.5` giờ L4/tháng**), scale-to-zero, GPU Memory Snapshots | Train **BF16 LoRA / DPO / GRPO** cho `Qwen3.5-4B/9B` & `Mistral-7B-v0.2`; serve `vLLM V1 + XGrammar + FP8/AWQ + LoRA` (`~12s` cold start) |
| **Edge Free** | Cloudflare Workers + D1 + Vectorize + Workers AI | `100k req/ngày`, trần `10 ms` CPU (`gcp:asia-southeast1`), `10,000 Neurons/ngày`, tối đa `100` BYO-LoRA | Gateway hot-path (`< 5 ms` CPU), Embeddings `@cf/qwen/qwen3-embedding-0.6b` (`1024d`), Canary `0 ms` BYO-LoRA |

---

## 2. Bản đồ Free-Tier Cloud LLM Pool (Cập nhật 12/2026)

Nhiều nguồn từng phổ biến ở 2024–2025 đã **ngừng free hoặc thay model** tính đến tháng 12/2026. Hệ thống tách rõ 3 nhóm:

| Nhà cung cấp | Trạng thái 12/2026 | Model tối ưu đang chạy | Hạn mức Free Tier | Quy tắc định tuyến & Bẫy cần tránh |
|---|---|---|---|---|
| **GroqCloud** | ✅ Standing Free (no CC) | `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `openai/gpt-oss-safeguard-20b` | `30 RPM`, `1,000 RPD`, `8,000 TPM`, `200,000 TPD` (`safeguard`: `3 RPM`, `2,000 TPM`) | **Đứng đầu tốc độ free thường trực.** Lưu ý: `llama-3.3-70b-versatile` & `llama-3.1-8b-instant` đã bị gỡ khỏi free tier. **Mẹo tối ưu:** token trong *cached prompt prefix* không tính vào TPM/TPD → luôn đặt system prompt tĩnh ở đầu! |
| **Google Gemini AI Studio** | ✅ Standing Free (no CC) | `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-2.5-flash-lite` | Dynamic theo project (thường `~5–15 RPM`, `~250–1,000 RPD`, `~250k TPM`) | **Mạnh nhất tiếng Việt & JSON dài.** Gọi qua `/v1beta/openai/chat/completions` + `gcp:asia-southeast1`. (`gemini-2.5-flash` đã deprecated từ `2026-12-01`). **Bẫy:** Google có thể dùng dữ liệu free tier để train → **bỏ qua** khi `X-Data-Privacy: strict`. |
| **Mistral AI (La Plateforme)** | ✅ Free Mode / Prototyping | `mistral-small-latest`, `ministral-*`, `codestral-*` | Trần an toàn `60 RPM` (`1 req/s`) + hạn mức ngày theo console | Bổ sung đa dạng model châu Âu, hỗ trợ JSON & function calling tốt. |
| **SambaNova Cloud** | ✅ Standing Free (no CC) | `openai/gpt-oss-120b`, `google/gemma-4-31B-it` | `~20 RPM`, `20 RPD`, `200,000 TPD` | RPD rất ít (`20/ngày`) → chỉ dành cho **khối suy luận khó / teacher kiểm chứng** khi `auto:smart` hoặc offline eval. |
| **NVIDIA NIM** (`build.nvidia.com`) | ⚠️ Free Prototyping Only (no CC) | Qwen, Mistral, Llama, Gemma catalog | Dynamic `~40 RPM` | **Điều khoản chỉ cho thử nghiệm phi thương mại.** Router **bắt buộc loại bỏ** khi `X-Commercial-Safe: true` hoặc `tenant.plan == 'pro'`. |
| **OpenRouter `:free`** | ✅ Standing Free (no CC) | Pool model `:free` luân phiên | `20 RPM`, `50 RPD` | Lớp fallback khẩn cấp khi các provider chính gặp sự cố. |
| **Cloudflare Workers AI** | ✅ Standing Free | `@cf/qwen/qwen3-embedding-0.6b`, `@cf/baai/bge-m3`, BYO-LoRA (`-lora`) | `10,000 Neurons/ngày` (`00:00 UTC` reset) | `qwen3-embedding-0.6b` (`1024d`, `32k` ctx) chỉ tốn `~1,075 Neurons / 1M input tokens` (**~9.3M token/ngày miễn phí**). |
| **Cerebras** | ❌ Hết free thường trực | `gpt-oss-120b`, `qwen-3.8-27b` | Chỉ còn **`$5` trial 30 ngày** (đòi thẻ, `~5 RPM`) | **Không đưa vào pool `$0` mặc định.** Chỉ kích hoạt như provider phụ trợ tùy chọn nếu user nạp `CEREBRAS_API_KEY`. |
| **GitHub Models** | ❌ Đã ngừng hoạt động | — | Đã đóng vĩnh viễn ngày **`2026-07-30`** | Loại bỏ hoàn toàn. |

---

## 3. Ma trận Chọn Model Open-Weights Tối ưu (12/2026)

| Vai trò trong `edge-llm-gateway` | Model tối ưu nhất | Lý do kỹ thuật & Số liệu kiểm chứng | Nơi chạy |
|---|---|---|---|
| **Student Flagship (Local & Modal)** | **`Qwen/Qwen3.5-4B`** (256K ctx, 200+ ngôn ngữ) | Mạnh vượt trội tiếng Việt + cấu trúc JSON/tool-calling ở cỡ 4B (`3.01M` HF downloads) | QLoRA SFT trên `RTX 5060`; BF16 LoRA + DPO/GRPO & `vLLM` trên `Modal L4` |
| **Student High-Accuracy / Local Fast Chat** | **`Qwen/Qwen3.5-9B`** | Đã đo trên `RTX 5060` (Q4): **`42 tok/s`, TTFT `0.17s`** (`5.35M` HF downloads); chạy `Dynamic NVFP4` nhanh tới ~2.5x trên Blackwell | Inference local (`RTX 5060`); Fine-tune QLoRA/BF16 LoRA trên `Modal L4` |
| **Edge Canary `0 ms` Cold Start** | **`mistralai/Mistral-7B-Instruct-v0.2`** | Được **Cloudflare Workers AI BYO-LoRA** hỗ trợ chính thức (`@cf/mistral/mistral-7b-instruct-v0.2-lora`), hỗ trợ tiếng Anh/Việt khá hơn `gemma-2b` rất nhiều | Train trên `Modal L4` → serve đồng thời ở `CF BYO-LoRA` + `Modal vLLM` |
| **Private Zero-Quota Teacher (MoE)** | **`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`** (`IQ3_S`) + `dspark` | 26.07B looped MoE (`thinkingmachines/Inkling-2-Mini`, Apache-2.0), mixed-precision GSQ-RCO **`3.50 bpw`** giữ **99.2%** điểm base (`AIME25 98.33`, `GPQA-D 86.20`, `LCB v6 79.05`). Riêng tư 100%, không giới hạn RPD | **Full GPU** trên `Modal L4` (`10.50 GB` GPU + `0.93 GB` RAM); hoặc **Hybrid MoE** trên `RTX 5060` (`--n-cpu-moe`) |
| **Private Dense/MoE Teacher #2** | **`Qwen/Qwen3.6-35B-A3B`** | 35B MoE / 3B active; đã đo trên `RTX 5060` đạt **`15–27 tok/s`** (prefill `203 tok/s`) nhờ `--n-cpu-moe` | Local `RTX 5060` (`llama.cpp`) hoặc `Modal L4` |
| **Multimodal / OCR Local Companion** | **`google/gemma-4-E4B-it-qat-q4_0-gguf`** | Bản QAT 4-bit chính chủ Google, Apache-2.0; đã đo trên `RTX 5060`: **`170 tok/s`**, OCR tiếng Việt WER `13.7%` | Local `RTX 5060` (mở rộng VLM về sau) |
| **Edge Vector Embedding** | **`@cf/qwen/qwen3-embedding-0.6b`** | `1024d` (khớp Vectorize), context tới `32k`, đầu bảng tiếng Việt/đa ngôn ngữ | Cloudflare Workers AI (`10k Neurons/ngày`) |
| **Async Safety Guardrail** | **`openai/gpt-oss-safeguard-20b`** | Kiểm tra prompt injection / dữ liệu độc hại bất đồng bộ ở `waitUntil` | Groq Free (`3 RPM`, `1,000 RPD`, `2,000 TPM`) |

---

## 4. Ngưỡng VRAM Fine-Tuning Thực tế (`RTX 5060 8 GB` vs `Modal L4 24 GB`)

Tham khảo thông số thực nghiệm từ Unsloth (2026):

| Model | Phương pháp | Peak VRAM ước tính | Chạy trên `RTX 5060 (8 GB)`? | Khuyến nghị thực thi |
|---|---|---:|---|---|
| `Qwen/Qwen3.5-4B` | **QLoRA 4-bit** (`seq <= 2048`, `batch=1`) | `~5 – 6 GB` | ✅ **Vừa đẹp** | Dùng để SFT nhanh trên máy local (`< 6.5 GB` VRAM) |
| `Qwen/Qwen3.5-4B` | **BF16 LoRA** (Unsloth) | `~10 GB` | ❌ OOM (cần `>= 12 GB`) | Chạy trên **Modal L4 (`24 GB`)** — tránh được sai số quant của Qwen3.5 4-bit khi train |
| `Qwen/Qwen3.5-4B` | **DPO / GRPO** | `~12 – 18 GB` | ❌ Rủi ro OOM cao | Chạy trên **Modal L4 (`24 GB`)** (vì DPO giữ cả policy + reference model) |
| `Qwen/Qwen3.5-9B` | **QLoRA 4-bit** | `~10 – 12 GB` | ❌ Thiếu VRAM | Chạy trên **Modal L4 (`24 GB`)** |
| `Qwen/Qwen3.5-9B` | **BF16 LoRA** | `~22 GB` | ❌ Không đủ | Chạy sát trần trên **Modal L4 (`24 GB`)** (với `seq <= 1536`, grad checkpointing) |
| `Mistral-7B-Instruct-v0.2` | **QLoRA / BF16 LoRA** (`r=16`) | `~10 – 18 GB` | ❌ Khó vừa `8 GB` | Chạy trên **Modal L4 (`24 GB`)** → xuất unquantized LoRA `<300 MB` cho **CF BYO-LoRA** |

> **Cảnh báo kỹ thuật quan trọng về `Qwen3.5`:** Tài liệu Unsloth khuyến cáo QLoRA 4-bit truyền thống trên kiến trúc hybrid attention của `Qwen3.5` có thể tạo sai lệch lượng tử hóa cao hơn bình thường. Vì vậy chiến lược tối ưu là: **thử nghiệm nhanh bằng 4-bit QLoRA trên `RTX 5060`**, còn **bản phát hành chính thức (`SFT + DPO/GRPO`) chạy `BF16 LoRA` trên `Modal L4 24 GB`**.

---

## 5. Kỹ thuật Lượng tử hóa & Serving Tối ưu Từng Miligiây

### 5.1 Quantization theo đúng phần cứng đích
1. **Blackwell `RTX 5060` (`sm_120`):** ưu tiên **`Dynamic NVFP4`** (W4A4 dùng nhân FP4 phần cứng của Blackwell, giữ lớp nhạy cảm ở FP8/BF16 → tăng tốc tới `~2.5x`) hoặc **`Unsloth Dynamic 2.0 GGUF`** (giữ attention/output head ở bit cao) cho `Qwen3.5-4B/9B`.
2. **Mixed-Precision `GSQ-RCO` (`Inkling-2-Mini-GSQ-RCO`):** `IQ3_S` (`3.50 bpw`) đạt `99.2%` điểm gốc với `10.50 GB` trọng số GPU + `0.93 GB` bảng `token_embd.weight` BF16 nằm ở RAM hệ thống.
3. **`Modal L4` (`vLLM V1`):** dùng **`AWQ 4-bit` hoặc `FP8`** kết hợp **`--enable-lora`** và **`--structured-outputs-config.backend xgrammar`**. **XGrammar** mask token logits ngay trong lúc decode để ép **100% đầu ra đúng cú pháp JSON Schema / Tool-Call** với độ trễ chỉ `< 5–10%` — kết hợp hoàn hảo với QLoRA+DPO (lo ngữ nghĩa tiếng Việt & abstention).

### 5.2 Lệnh `llama-server` (`>= b12611`) chuẩn cho `RTX 5060 8 GB + i7-10700 (8 cores)`
```bash
# Chạy Inkling-2-Mini-GSQ-RCO (IQ3_S) + Speculative Decoding (dspark) làm Teacher Local
llama-server \
  -m ~/.cache/llama.cpp/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -md ~/.cache/llama.cpp/dspark-Inkling-2-Mini-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 5 \
  -ngl 99 -ngld 99 \
  --n-cpu-moe 4 \
  -fa on \
  -ctk q4_0 -ctv q4_0 \
  -c 16384 -np 1 -t 8 \
  -b 512 -ub 256 \
  --jinja --host 127.0.0.1 --port 8080
```
> **Lưu ý flag:** `--n-cpu-moe 4` đẩy `4` lớp MoE expert sang `23 GiB` RAM hệ thống để trunk + attention + KV cache (`q4_0` + FlashAttention `-fa on`) nằm gọn trong `8,151 MiB` VRAM của RTX 5060; `-t 8` dùng đúng 8 nhân vật lý của i7-10700; `--spec-draft-n-max 5` đúng giới hạn clamp của DSpark.

### 5.3 Modal GPU Memory Snapshots (`vLLM V1`) — Rút Cold Start ~10x trong `$30/tháng` Free
Sử dụng cơ chế GPU Memory Snapshots chính thức của Modal để cắt cold start từ `~118s` xuống còn **`~12s`** (đã đo thực tế **`15.88s`** GPU snapshot wake trên Modal `L4` với `Qwen/Qwen3.5-4B` `FP8` ở Phase M6):
- Khai báo trên `@app.cls`: `enable_memory_snapshot=True`, `experimental_options={"enable_gpu_snapshot": True}`, `scaledown_window=120`, `volumes={"/root/.cache/huggingface": hf_cache_vol}`.
- Trong `@modal.enter(snap=True)`: chạy `vllm serve ... --enable-sleep-mode --enable-lora --structured-outputs-config.backend xgrammar`, chờ `/health` ready, chạy 1 warmup request để compile CUDA graph, rồi gọi `POST http://localhost:8000/sleep?level=1` trước khi đóng băng snapshot.
- Trong `@modal.enter()`: khi container phục hồi từ snapshot, gọi ngay `POST http://localhost:8000/wake_up` → phục vụ tức thì mà không phải tải lại weights hay build CUDA graph.
- **Kế toán `$30/tháng` credit:** với giá L4 `~$0.80/giờ` (~`$0.000222/giây`), nếu dùng `scaledown_window=120`, mỗi phiên burst 3 phút tốn `~$0.04` → `$30` đủ cho **~750 phiên burst/tháng** hoặc **~37.5 giờ chạy liên tục**.
