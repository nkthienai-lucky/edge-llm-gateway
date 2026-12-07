import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { ADMIN_TOKEN_STORAGE_KEY, adminFetch, evaluatePromotionGate } from "./api";

function jsonRes(body: unknown, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

describe("Edge LLM Gateway Admin Console", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    sessionStorage.clear();
    localStorage.clear();
  });

  it("stores runtime ADMIN_TOKEN in sessionStorage only and attaches Bearer header only on /admin/*", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/health") {
        return jsonRes({ status: "ok", region: "asia-southeast1" });
      }
      if (url === "/admin/overview") {
        const auth = new Headers(init?.headers).get("Authorization");
        expect(auth).toBe("Bearer runtime-secret-123");
        return jsonRes({
          window_hours: 24,
          total_requests: 42,
          error_count: 1,
          cache: { hit_l1: 10, hit_l2: 5, miss: 25, bypass: 2, hit_rate: 15 / 42 },
          latency_ms: { p50_ttft_ms: 210, p95_ttft_ms: 780 },
          providers: [
            {
              provider: "groq",
              circuit_state: "CLOSED",
              ewma_ttft_ms: 195,
              consecutive_failures: 0,
              cooldown_until: 0,
              daily_requests: 20,
              daily_tokens: 4000,
              quota_day: "2026-12-04",
              last_error_code: null,
              updated_at: 1700000000,
            },
          ],
        });
      }
      if (url === "/v1/chat/completions") {
        const auth = new Headers(init?.headers).get("Authorization");
        expect(auth).toBe("Bearer gw_live_playground_key");
        return jsonRes(
          {
            model: "groq:qwen/qwen3.8-27b",
            choices: [{ message: { content: "Hello <script>alert('xss')</script>" } }],
            usage: { prompt_tokens: 10, completion_tokens: 8, total_tokens: 18 },
          },
          200,
          {
            "X-GW-Request-Id": "req-pg-1",
            "X-GW-Provider": "groq",
            "X-GW-Model-Used": "qwen/qwen3.8-27b",
            "X-GW-Cache-Status": "MISS",
            "X-GW-TTFT-Ms": "180",
          },
        );
      }
      return jsonRes({ error: { code: "not_found", message: "Unexpected URL" } }, 404);
    });
    vi.stubGlobal("fetch", fetchMock);

    const { container } = render(<App />);

    // Initially prompts for ADMIN_TOKEN without calling /admin/overview
    expect(await screen.findByText(/ok · asia-southeast1/i)).toBeInTheDocument();
    expect(screen.getByText(/Admin session token not set/i)).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Save ADMIN_TOKEN in sessionStorage
    fireEvent.change(screen.getByLabelText(/^ADMIN_TOKEN/i), {
      target: { value: "runtime-secret-123" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Save Token/i }));

    expect(sessionStorage.getItem(ADMIN_TOKEN_STORAGE_KEY)).toBe("runtime-secret-123");
    expect(localStorage.getItem(ADMIN_TOKEN_STORAGE_KEY)).toBeNull();
    expect(await screen.findByText("42")).toBeInTheDocument();
    expect(screen.getByText("groq")).toBeInTheDocument();

    // Playground uses Virtual Key (never ADMIN_TOKEN) and escapes HTML/XSS cleanly
    fireEvent.change(screen.getByLabelText(/Virtual Key/i), {
      target: { value: "gw_live_playground_key" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Send Completion/i }));

    expect(
      await screen.findByText(/Hello <script>alert\('xss'\)<\/script>/i),
    ).toBeInTheDocument();
    expect(container.querySelectorAll("script")).toHaveLength(0);
  });

  it("switches across all 4 tabs and submits feedback + control plane operations", async () => {
    sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, "adm-test-tok");

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/health") {
        return jsonRes({ status: "ok", region: "asia-southeast1" });
      }
      if (url === "/admin/overview") {
        return jsonRes({
          window_hours: 24,
          total_requests: 1,
          error_count: 0,
          cache: { hit_l1: 0, hit_l2: 0, miss: 1, bypass: 0, hit_rate: 0 },
          latency_ms: { p50_ttft_ms: 120, p95_ttft_ms: 120 },
          providers: [],
        });
      }
      if (url.startsWith("/admin/logs")) {
        return jsonRes({
          logs: [
            {
              id: "req_xss_1",
              tenant_id: "ten_default",
              api_key_id: "key_1",
              route_mode: "auto:fastest",
              provider: "groq",
              model_used: "<img src=x onerror=alert(1)>",
              prompt_ref: null,
              experiment_ref: null,
              cache_status: "MISS",
              status_code: 200,
              error_code: null,
              ttft_ms: 110,
              total_ms: 230,
              prompt_tokens: 15,
              completion_tokens: 20,
              estimated_cost_usd: 0,
              created_at: 1700000000,
            },
          ],
          limit: 50,
        });
      }
      if (url === "/admin/feedback" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as { request_id: string; score: number };
        if (body.score === 1) {
          expect(body).toEqual({ request_id: "req_xss_1", score: 1 });
          return jsonRes({
            ok: true,
            request_id: "req_xss_1",
            flywheel_sample_id: "flw_123",
            judge_score: 1,
            langfuse_queued: false,
          });
        }
        return jsonRes({
          ok: true,
          request_id: "req_xss_1",
          flywheel_sample_id: null,
          judge_score: 0,
          langfuse_queued: true,
        });
      }
      if (url === "/admin/keys" && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as {
          scopes: string;
          allowed_routes: string;
        };
        expect(body.scopes).toContain("decisions");
        expect(body.scopes).toContain("live");
        expect(body.allowed_routes).toContain("auto:decision");
        return jsonRes(
          {
            id: "key_new",
            tenant_id: "ten_default",
            name: "ci-key",
            key_prefix: "gw_live_abcd",
            raw_key: "gw_live_abcd1234567890",
            scopes: ["chat", "embed", "mcp", "decisions", "live"],
            allowed_routes: [
              "auto:fastest",
              "auto:smart",
              "auto:quota",
              "auto:distilled",
              "auto:decision",
            ],
            rpm_limit: 20,
            rpd_limit: 500,
            tpm_limit: 40000,
            is_active: true,
            last_used_at: null,
            expires_at: null,
            created_at: 1700000000,
          },
          201,
        );
      }
      if (url === "/admin/keys") {
        return jsonRes({ keys: [] });
      }
      if (url.startsWith("/admin/prompts")) {
        return jsonRes({ prompts: [] });
      }
      if (url === "/admin/experiments") {
        return jsonRes({ experiments: [] });
      }
      if (url === "/admin/cache/purge" && init?.method === "POST") {
        const body = JSON.parse(String(init.body));
        expect(body.purge_vectorize).toBe(true);
        return jsonRes({
          purged_rows: 3,
          purged_vectors: 2,
          circuit_breakers_reset: false,
        });
      }
      if (url.startsWith("/admin/flywheel/samples")) {
        return jsonRes({ samples: [] });
      }
      if (url === "/admin/flywheel/auto-judge" && init?.method === "POST") {
        const hdrs = new Headers(init.headers);
        expect(hdrs.get("Authorization")).toBe("Bearer adm-test-tok");
        expect(JSON.parse(String(init.body))).toEqual({ limit: 20 });
        return jsonRes({
          ok: true,
          dry_run: false,
          judged_count: 3,
          failed_count: 0,
          split_counts: { train: 2, dpo_pref: 1, excluded: 0 },
          results: [],
        });
      }
      if (url === "/admin/models") {
        return jsonRes({ models: [] });
      }
      return jsonRes({ error: { code: "not_found", message: "Unexpected" } }, 404);
    });
    vi.stubGlobal("fetch", fetchMock);

    const { container } = render(<App />);

    // Logs & Feedback tab
    fireEvent.click(screen.getByRole("tab", { name: /Logs & Feedback/i }));
    expect(await screen.findByText("req_xss_1")).toBeInTheDocument();
    expect(screen.getByText("<img src=x onerror=alert(1)>")).toBeInTheDocument();
    expect(container.querySelectorAll("img")).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: /Thumbs up req_xss_1/i }));
    expect(await screen.findByText(/Saved 1\.0 \(flw_123\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Thumbs down req_xss_1/i }));
    expect(await screen.findByText(/Saved 0\.0 \(Langfuse\)/i)).toBeInTheDocument();

    // Control Plane tab
    fireEvent.click(screen.getByRole("tab", { name: /Control Plane/i }));
    fireEvent.change(await screen.findByLabelText(/Key Name/i), {
      target: { value: "ci-key" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Create Virtual Key/i }));
    expect(await screen.findByText("gw_live_abcd1234567890")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Purge Cache/i }));
    expect(
      await screen.findByText(/Purged 3 L1 rows · 2 L2 vectors/i),
    ).toBeInTheDocument();

    // Flywheel & Model Registry tab
    fireEvent.click(screen.getByRole("tab", { name: /Flywheel & Model Registry/i }));
    expect(
      await screen.findByRole("heading", { name: /Model Registry & Promotion Gate/i }),
    ).toBeInTheDocument();

    fireEvent.click(
      await screen.findByRole("button", { name: /Auto-Judge \(Decision-1\)/i }),
    );
    expect(
      await screen.findByText(/Decision-1 judged 3 sample\(s\): train=2, dpo_pref=1, excluded=0\./i),
    ).toBeInTheDocument();
  });

  it("disables Promote button with exact unmet gate breakdown when thresholds fail and enables when thresholds pass", async () => {
    sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, "adm-test-tok");

    let promotedCalled = false;
    const models = [
      {
        id: "mv_fail_gate",
        base_model: "Qwen/Qwen3.5-4B",
        method: "qlora_sft",
        quantization: "nvfp4",
        serving_target: "modal-vllm",
        artifact_uri: "hf://test/fail",
        artifact_sha256: "abc",
        eval_dataset_sha256: "def",
        schema_pass_rate: 0.91, // < 0.95
        field_f1: 0.75, // < 0.90 * 0.90 = 0.81
        abstention_accuracy: 0.92,
        teacher_field_f1: 0.9,
        p95_ttft_ms: 1450, // > 1200 ms
        status: "candidate",
        created_at: 1700000000,
      },
      {
        id: "mv_pass_gate",
        base_model: "Qwen/Qwen3.5-4B",
        method: "bf16_lora_sft",
        quantization: "fp8",
        serving_target: "modal-vllm",
        artifact_uri: "hf://test/pass",
        artifact_sha256: "ghi",
        eval_dataset_sha256: "jkl",
        schema_pass_rate: 0.97,
        field_f1: 0.88,
        abstention_accuracy: 0.94,
        teacher_field_f1: 0.92,
        p95_ttft_ms: 620,
        status: "candidate",
        created_at: 1700000010,
      },
    ];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/health") return jsonRes({ status: "ok", region: "asia-southeast1" });
      if (url === "/admin/overview") {
        return jsonRes({
          window_hours: 24,
          total_requests: 0,
          error_count: 0,
          cache: { hit_l1: 0, hit_l2: 0, miss: 0, bypass: 0, hit_rate: 0 },
          latency_ms: { p50_ttft_ms: null, p95_ttft_ms: null },
          providers: [],
        });
      }
      if (url.startsWith("/admin/flywheel/samples")) {
        return jsonRes({ samples: [] });
      }
      if (url === "/admin/models") {
        return jsonRes({ models });
      }
      if (url === "/admin/models/mv_pass_gate" && init?.method === "PATCH") {
        promotedCalled = true;
        expect(JSON.parse(String(init.body))).toEqual({ status: "canary" });
        models[1] = { ...models[1], status: "canary" };
        return jsonRes(models[1]);
      }
      return jsonRes({ error: { code: "not_found", message: "Unexpected" } }, 404);
    });
    vi.stubGlobal("fetch", fetchMock);

    // Pure gate helper check
    const failGate = evaluatePromotionGate({
      status: "candidate",
      schema_pass_rate: 0.91,
      field_f1: 0.75,
      abstention_accuracy: 0.92,
      teacher_field_f1: 0.9,
      p95_ttft_ms: 1450,
    });
    expect(failGate.eligible).toBe(false);
    expect(failGate.failures).toEqual([
      "Schema pass rate 91.0% < 95.0%",
      "Field F1 75.0% < 90% of Teacher (81.0%)",
      "P95 TTFT 1450 ms > 1200 ms",
    ]);

    render(<App />);
    fireEvent.click(screen.getByRole("tab", { name: /Flywheel & Model Registry/i }));

    const failCard = await screen.findByTestId("model-card-mv_fail_gate");
    const failPromoteBtn = failCard.querySelector("button.btn.primary") as HTMLButtonElement;
    expect(failPromoteBtn).toBeDisabled();
    expect(failCard).toHaveTextContent("Schema pass rate 91.0% < 95.0%");
    expect(failCard).toHaveTextContent("Field F1 75.0% < 90% of Teacher (81.0%)");
    expect(failCard).toHaveTextContent("P95 TTFT 1450 ms > 1200 ms");

    const passCard = screen.getByTestId("model-card-mv_pass_gate");
    const passPromoteBtn = passCard.querySelector("button.btn.primary") as HTMLButtonElement;
    expect(passPromoteBtn).toBeEnabled();
    fireEvent.click(passPromoteBtn);

    await waitFor(() => {
      expect(promotedCalled).toBe(true);
    });
  });

  it("validates ops/grafana-dashboard.json structure, 5 panel groups, and exact Worker OTLP metrics", () => {
    const dashboardPath = resolve(__dirname, "../../ops/grafana-dashboard.json");
    const raw = readFileSync(dashboardPath, "utf8");
    const dashboard = JSON.parse(raw) as {
      schemaVersion: number;
      panels: Array<{
        id?: number;
        title: string;
        type: string;
        fieldConfig?: {
          defaults?: { thresholds?: { steps?: Array<{ value: number | null }> } };
          overrides?: Array<{
            matcher?: { id?: string; options?: string };
            properties?: Array<{ id?: string; value?: unknown }>;
          }>;
        };
        targets?: Array<{ expr?: string }>;
      }>;
    };

    expect(dashboard.schemaVersion).toBe(39);

    const rowTitles = dashboard.panels
      .filter((p) => p.type === "row")
      .map((p) => p.title);
    expect(rowTitles).toEqual([
      "1. Throughput & Availability",
      "2. Latency Breakdown",
      "3. Cache Efficiency",
      "4. Resilience & Quotas",
      "5. Canary / Quality",
    ]);

    const allExprs = dashboard.panels
      .flatMap((p) => p.targets ?? [])
      .map((t) => t.expr ?? "")
      .join("\n");

    for (const metric of [
      "gw_requests_total",
      "gw_ttft_ms_milliseconds",
      "gw_cache_hits_total",
      "gw_provider_failovers_total",
      "gw_rate_limit_429_total",
    ]) {
      expect(allExprs).toContain(metric);
    }
    expect(allExprs).not.toContain("gw_worker_cpu_ms");
    expect(allExprs).toContain("failover_count > 0");

    const panel102 = dashboard.panels.find((p) => p.id === 102);
    expect(panel102?.fieldConfig?.defaults?.thresholds?.steps).toEqual([
      { color: "green", value: null },
    ]);
    expect(panel102?.fieldConfig?.overrides?.[0]?.matcher).toEqual({
      id: "byFrameRefID",
      options: "C",
    });

    const panel201 = dashboard.panels.find((p) => p.id === 201);
    expect(panel201?.targets?.every((t) => t.expr?.includes('MISS|BYPASS'))).toBe(true);

    const panel402 = dashboard.panels.find((p) => p.id === 402);
    expect(panel402?.fieldConfig?.defaults?.thresholds?.steps).toEqual([
      { color: "green", value: null },
      { color: "yellow", value: 5 },
      { color: "red", value: 20 },
    ]);

    const panel501 = dashboard.panels.find((p) => p.id === 501);
    expect(panel501?.targets?.[0]?.expr).toContain("or (0 * sum by (gw_provider)");

    const panel502 = dashboard.panels.find((p) => p.id === 502);
    expect(panel502?.targets?.[0]?.expr).toContain("failed_providers");
    expect(panel502?.targets?.[0]?.expr).toContain("error_code");
    expect(panel502?.targets?.[0]?.expr).toContain("cache_status");
  });

  it("verifies security headers (_headers + tightened index.html CSP), debounced status_code filtering, and strict model lifecycle buttons", async () => {
    const headersFile = readFileSync(
      resolve(__dirname, "../public/_headers"),
      "utf8",
    );
    expect(headersFile).toContain("X-Frame-Options: DENY");
    expect(headersFile).toContain("X-Content-Type-Options: nosniff");
    expect(headersFile).toContain("Referrer-Policy: no-referrer");
    expect(headersFile).toContain("Content-Security-Policy:");
    expect(headersFile).toContain("default-src 'self'");
    expect(headersFile).toContain("frame-ancestors 'none'");

    const indexHtml = readFileSync(resolve(__dirname, "../index.html"), "utf8");
    expect(indexHtml).toContain("base-uri 'self'");
    expect(indexHtml).toContain("form-action 'self'");
    expect(indexHtml).toContain("object-src 'none'");

    sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, "adm-test-tok");
    const requestedUrls: string[] = [];
    const models = [
      {
        id: "mv_canary_1",
        base_model: "Qwen/Qwen3.5-4B",
        method: "bf16_lora_sft",
        quantization: "fp8",
        serving_target: "modal-vllm",
        artifact_uri: "hf://test/canary",
        artifact_sha256: "a",
        eval_dataset_sha256: "b",
        schema_pass_rate: 0.97,
        field_f1: 0.88,
        abstention_accuracy: 0.94,
        teacher_field_f1: 0.92,
        p95_ttft_ms: 600,
        status: "canary",
        created_at: 1700000000,
      },
      {
        id: "mv_active_1",
        base_model: "Qwen/Qwen3.5-4B",
        method: "bf16_lora_sft",
        quantization: "fp8",
        serving_target: "modal-vllm",
        artifact_uri: "hf://test/active",
        artifact_sha256: "c",
        eval_dataset_sha256: "d",
        schema_pass_rate: 0.98,
        field_f1: 0.89,
        abstention_accuracy: 0.95,
        teacher_field_f1: 0.92,
        p95_ttft_ms: 550,
        status: "active",
        created_at: 1700000010,
      },
      {
        id: "mv_archived_1",
        base_model: "Qwen/Qwen3.5-4B",
        method: "bf16_lora_sft",
        quantization: "fp8",
        serving_target: "modal-vllm",
        artifact_uri: "hf://test/archived",
        artifact_sha256: "e",
        eval_dataset_sha256: "f",
        schema_pass_rate: 0.98,
        field_f1: 0.89,
        abstention_accuracy: 0.95,
        teacher_field_f1: 0.92,
        p95_ttft_ms: 550,
        status: "archived",
        created_at: 1700000020,
      },
    ];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = typeof input === "string" ? input : input.toString();
        requestedUrls.push(url);
        if (url === "/health") return jsonRes({ status: "ok", region: "asia-southeast1" });
        if (url === "/admin/overview") {
          return jsonRes({
            window_hours: 24,
            total_requests: 0,
            error_count: 0,
            cache: { hit_l1: 0, hit_l2: 0, miss: 0, bypass: 0, hit_rate: 0 },
            latency_ms: { p50_ttft_ms: null, p95_ttft_ms: null },
            providers: [],
          });
        }
        if (url.startsWith("/admin/logs")) {
          return jsonRes({ logs: [], limit: 50 });
        }
        if (url.startsWith("/admin/flywheel/samples")) {
          return jsonRes({ samples: [] });
        }
        if (url === "/admin/models") {
          return jsonRes({ models });
        }
        return jsonRes({ error: { code: "not_found", message: "Unexpected" } }, 404);
      }),
    );

    render(<App />);

    // Logs & Feedback: partial status_code ("2", "20") never fires /admin/logs?status_code=2 or 20
    fireEvent.click(screen.getByRole("tab", { name: /Logs & Feedback/i }));
    const statusInput = await screen.findByLabelText(/HTTP Status/i);
    fireEvent.change(statusInput, { target: { value: "2" } });
    fireEvent.change(statusInput, { target: { value: "20" } });
    expect(screen.getByText(/Enter 3-digit HTTP status/i)).toBeInTheDocument();
    fireEvent.change(statusInput, { target: { value: "200" } });

    await waitFor(() => {
      expect(requestedUrls).toContain("/admin/logs?status_code=200&limit=50");
    });
    expect(requestedUrls.some((u) => u.includes("status_code=2&") || u.includes("status_code=20&"))).toBe(false);

    // Flywheel & Model Registry: canary has Promote to Active; active/archived have no Promote button
    fireEvent.click(screen.getByRole("tab", { name: /Flywheel & Model Registry/i }));
    const canaryCard = await screen.findByTestId("model-card-mv_canary_1");
    expect(canaryCard).toHaveTextContent("Promote to Active");
    expect(canaryCard).toHaveTextContent("Archive");

    const activeCard = screen.getByTestId("model-card-mv_active_1");
    expect(activeCard).not.toHaveTextContent(/Promote/i);
    expect(activeCard).toHaveTextContent("Archive");

    const archivedCard = screen.getByTestId("model-card-mv_archived_1");
    expect(archivedCard).not.toHaveTextContent(/Promote/i);
    expect(archivedCard).not.toHaveTextContent("Archive");
  });

  it("blocks p95_ttft_ms 2339 when promotion_max_p95_ttft_ms is omitted/1200 and enables Promote with <= 2500 ms when configured to 2500", async () => {
    const candidate2339 = {
      id: "mv_candidate_2339",
      base_model: "Qwen/Qwen3.5-4B",
      method: "qlora_sft",
      quantization: "nvfp4",
      serving_target: "modal-vllm",
      artifact_uri: "hf://test/cand2339",
      artifact_sha256: "sha1",
      eval_dataset_sha256: "sha2",
      schema_pass_rate: 0.97,
      field_f1: 0.88,
      abstention_accuracy: 0.94,
      teacher_field_f1: 0.92,
      p95_ttft_ms: 2339,
      status: "candidate" as const,
      created_at: 1700000000,
    };

    const canary2339 = {
      ...candidate2339,
      id: "mv_canary_2339",
      status: "canary" as const,
      created_at: 1700000010,
    };

    // Pure helper verification
    const blockedAtDefault = evaluatePromotionGate(candidate2339);
    expect(blockedAtDefault.eligible).toBe(false);
    expect(blockedAtDefault.failures).toEqual(["P95 TTFT 2339 ms > 1200 ms"]);
    expect(blockedAtDefault.checks.find((c) => c.label === "P95 TTFT")).toEqual({
      label: "P95 TTFT",
      actual: "2339 ms",
      target: "<= 1200 ms",
      passed: false,
    });

    const allowedAt2500 = evaluatePromotionGate(candidate2339, 2500);
    expect(allowedAt2500.eligible).toBe(true);
    expect(allowedAt2500.failures).toEqual([]);
    expect(allowedAt2500.checks.find((c) => c.label === "P95 TTFT")).toEqual({
      label: "P95 TTFT",
      actual: "2339 ms",
      target: "<= 2500 ms",
      passed: true,
    });

    // 1) Omitted promotion_max_p95_ttft_ms -> falls back to 1200 ms and blocks 2339 ms
    sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, "adm-test-tok");
    let configuredLimit: number | undefined;
    let promotedId: string | null = null;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url === "/health") return jsonRes({ status: "ok", region: "asia-southeast1" });
        if (url === "/admin/overview") {
          return jsonRes({
            window_hours: 24,
            total_requests: 0,
            error_count: 0,
            cache: { hit_l1: 0, hit_l2: 0, miss: 0, bypass: 0, hit_rate: 0 },
            latency_ms: { p50_ttft_ms: null, p95_ttft_ms: null },
            providers: [],
          });
        }
        if (url.startsWith("/admin/flywheel/samples")) {
          return jsonRes({ samples: [] });
        }
        if (url === "/admin/models") {
          return jsonRes(
            configuredLimit === undefined
              ? { models: [candidate2339, canary2339] }
              : {
                  models: [candidate2339, canary2339],
                  promotion_max_p95_ttft_ms: configuredLimit,
                },
          );
        }
        if (url === "/admin/models/mv_candidate_2339" && init?.method === "PATCH") {
          promotedId = "mv_candidate_2339";
          return jsonRes({ ...candidate2339, status: "canary" });
        }
        return jsonRes({ error: { code: "not_found", message: "Unexpected" } }, 404);
      }),
    );

    render(<App />);
    fireEvent.click(screen.getByRole("tab", { name: /Flywheel & Model Registry/i }));

    const blockedCard = await screen.findByTestId("model-card-mv_candidate_2339");
    expect(blockedCard.querySelector("button.btn.primary")).toBeDisabled();
    expect(blockedCard).toHaveTextContent("P95 TTFT 2339 ms > 1200 ms");
    expect(blockedCard.querySelector(".gate-item.fail")).toHaveTextContent("<= 1200 ms");

    const blockedCanary = screen.getByTestId("model-card-mv_canary_2339");
    expect(blockedCanary.querySelector("button.btn.primary")).toBeDisabled();
    expect(screen.getByTestId("promotion-ttft-limit")).toHaveTextContent("P95 TTFT <= 1200 ms");

    // 2) Refresh when /admin/models returns promotion_max_p95_ttft_ms: 2500 -> unblocked + green <= 2500 ms
    configuredLimit = 2500;
    fireEvent.click(screen.getByRole("button", { name: /^Refresh$/i }));

    await waitFor(() => {
      const card = screen.getByTestId("model-card-mv_candidate_2339");
      expect(card.querySelector("button.btn.primary")).toBeEnabled();
    });

    expect(screen.getByTestId("promotion-ttft-limit")).toHaveTextContent("P95 TTFT <= 2500 ms");
    expect(screen.getByTestId("promotion-ttft-limit")).not.toHaveTextContent("1200 ms");

    const unblockedCandidate = screen.getByTestId("model-card-mv_candidate_2339");
    expect(unblockedCandidate).not.toHaveTextContent("1200 ms");
    expect(unblockedCandidate).not.toHaveTextContent("Gate blocked");
    const candidatePassChecks = Array.from(
      unblockedCandidate.querySelectorAll(".gate-item.pass"),
    ).map((el) => el.textContent ?? "");
    expect(candidatePassChecks.some((txt) => txt.includes("<= 2500 ms"))).toBe(true);

    const unblockedCanary = screen.getByTestId("model-card-mv_canary_2339");
    const canaryBtn = unblockedCanary.querySelector("button.btn.primary") as HTMLButtonElement;
    expect(canaryBtn).toBeEnabled();
    expect(canaryBtn).toHaveTextContent("Promote to Active");
    const canaryPassChecks = Array.from(
      unblockedCanary.querySelectorAll(".gate-item.pass"),
    ).map((el) => el.textContent ?? "");
    expect(canaryPassChecks.some((txt) => txt.includes("<= 2500 ms"))).toBe(true);

    fireEvent.click(unblockedCandidate.querySelector("button.btn.primary") as HTMLButtonElement);
    await waitFor(() => {
      expect(promotedId).toBe("mv_candidate_2339");
    });
  });

  it("rejects path traversal and non-/admin/ targets in adminFetch", async () => {
    sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, "adm-test-tok");
    const fetchSpy = vi.fn();
    vi.stubGlobal("fetch", fetchSpy);

    for (const badPath of [
      "/admin/../v1/chat/completions",
      "/admin/keys/../../health",
      "//evil.example/admin/overview",
      "/\\evil.example/admin/overview",
      "https://evil.example/admin/overview",
    ]) {
      await expect(adminFetch(badPath)).rejects.toMatchObject({
        status: 400,
        code: "invalid_path",
      });
    }
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("surfaces failed_count warnings and HTTP errors on Flywheel Auto-Judge without hiding failures", async () => {
    sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, "adm-test-tok");

    let mode: "partial_fail" | "server_500" = "partial_fail";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/health") return jsonRes({ status: "ok", region: "asia-southeast1" });
      if (url === "/admin/overview") {
        return jsonRes({
          window_hours: 24,
          total_requests: 0,
          error_count: 0,
          cache: { hit_l1: 0, hit_l2: 0, miss: 0, bypass: 0, hit_rate: 0 },
          latency_ms: { p50_ttft_ms: null, p95_ttft_ms: null },
          providers: [],
        });
      }
      if (url.startsWith("/admin/flywheel/samples")) {
        return jsonRes({ samples: [] });
      }
      if (url === "/admin/models") {
        return jsonRes({ models: [] });
      }
      if (url === "/admin/flywheel/auto-judge" && init?.method === "POST") {
        if (mode === "partial_fail") {
          return jsonRes({
            ok: true,
            dry_run: false,
            judged_count: 1,
            failed_count: 4,
            split_counts: { train: 1, dpo_pref: 0, excluded: 0 },
            results: [],
          });
        }
        return jsonRes(
          { error: { code: "upstream_error", message: "Decision-1 failed" } },
          500,
        );
      }
      return jsonRes({ error: { code: "not_found", message: "Unexpected" } }, 404);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    fireEvent.click(screen.getByRole("tab", { name: /Flywheel & Model Registry/i }));
    const btn = await screen.findByRole("button", { name: /Auto-Judge \(Decision-1\)/i });

    fireEvent.click(btn);
    const statusBanner = await screen.findByRole("status");
    expect(statusBanner).toHaveTextContent(/failed=4/i);
    expect(statusBanner.className).toContain("warn");

    mode = "server_500";
    fireEvent.click(btn);
    const alertBanner = await screen.findByRole("alert");
    expect(alertBanner).toHaveTextContent(/Decision-1 failed/i);
  });
});
