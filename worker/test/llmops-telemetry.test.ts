import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearHealthCacheForTest } from "../src/circuit-breaker";
import worker from "../src/index";
import {
  buildMessagesPreview,
  clearCumulativeCountersForTest,
  exportLangfuseScoreWaitUntil,
  exportLlmopsTelemetryWaitUntil,
  extractResponsePreview,
  postJsonExport,
  serializeLangfuseOtelWithinLimit,
} from "../src/llmops";
import { writeTelemetryNow } from "../src/telemetry";
import type { AuthContext, Env } from "../src/types";

const BASE_TEST_ENV: Partial<Env> = {
  GROQ_API_KEY: "gsk_SECRET_LEAK_groq_key",
  MISTRAL_API_KEY: "mis_SECRET_LEAK_mistral_key",
  DEFAULT_ROUTE_MODE: "auto:fastest",
  ENABLE_SEMANTIC_CACHE: "false",
  TTFT_TIMEOUT_MS: "500",
  IDLE_CHUNK_TIMEOUT_MS: "500",
};

const LANGFUSE_ENV: Partial<Env> = {
  LANGFUSE_PUBLIC_KEY: "pk_lf_test_public_123456",
  LANGFUSE_SECRET_KEY: "sk_lf_test_secret_123456",
  LANGFUSE_BASE_URL: "https://cloud.langfuse.com",
};

const GRAFANA_ENV: Partial<Env> = {
  GRAFANA_OTLP_ENDPOINT: "https://otlp-gateway-prod-ap-southeast-1.grafana.net/otlp",
  GRAFANA_INSTANCE_ID: "1234567",
  GRAFANA_API_TOKEN: "glc_SECRET_GRAFANA_TOKEN_999",
};

async function callWorker(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<{ res: Response; ctx: ExecutionContext }> {
  const ctx = createExecutionContext();
  const mergedEnv: Env = {
    ...(env as unknown as Env),
    ...BASE_TEST_ENV,
    ...overrideEnv,
  };
  const res = await worker.fetch(req, mergedEnv, ctx);
  await waitOnExecutionContext(ctx);
  return { res, ctx };
}

async function callWorkerStream(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<{ res: Response; text: string }> {
  const ctx = createExecutionContext();
  const mergedEnv: Env = {
    ...(env as unknown as Env),
    ...BASE_TEST_ENV,
    ...overrideEnv,
  };
  const res = await worker.fetch(req, mergedEnv, ctx);
  const text = await res.text();
  await waitOnExecutionContext(ctx);
  return { res, text };
}

async function createVirtualKey(opts: {
  name?: string;
  privacyMode?: "standard" | "strict";
  rpmLimit?: number;
} = {}): Promise<{ id: string; rawKey: string; tenantId: string }> {
  const tenantId = opts.privacyMode ? `ten_${crypto.randomUUID().slice(0, 8)}` : "ten_default";
  if (opts.privacyMode) {
    await env.DB.prepare(
      `INSERT INTO tenants (id, name, plan, privacy_mode, daily_budget_usd, is_active, created_at)
       VALUES (?1, ?2, 'free', ?3, 0, 1, ?4)`,
    )
      .bind(tenantId, `Tenant ${tenantId}`, opts.privacyMode, Math.floor(Date.now() / 1000))
      .run();
  }

  const { res } = await callWorker(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        tenant_id: tenantId,
        name: opts.name ?? "llmops-test-key",
        scopes: ["chat", "embed", "mcp"],
        allowed_routes: ["auto:fastest", "auto:smart", "auto:quota", "auto:distilled", "explicit"],
        rpm_limit: opts.rpmLimit ?? 100,
        rpd_limit: 1000,
        tpm_limit: 200000,
      }),
    }),
  );
  expect(res.status).toBe(201);
  const body = (await res.json()) as { id: string; raw_key: string };
  return { id: body.id, rawKey: body.raw_key, tenantId };
}

interface CapturedCall {
  url: string;
  method: string;
  headers: Record<string, string>;
  redirect?: RequestInit["redirect"];
  bodyText: string;
  bodyJson: unknown;
}

function makeChatResponse(content: string, promptTokens = 12, completionTokens = 8): Response {
  return new Response(
    JSON.stringify({
      id: "chatcmpl-test-1",
      object: "chat.completion",
      created: 1733270400,
      model: "openai/gpt-oss-20b",
      choices: [
        {
          index: 0,
          message: { role: "assistant", content },
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: promptTokens,
        completion_tokens: completionTokens,
        total_tokens: promptTokens + completionTokens,
      },
    }),
    { status: 200, headers: { "Content-Type": "application/json" } },
  );
}

describe("Task 2: Edge LLMOps 3-Target Telemetry (Langfuse Cloud + Grafana OTLP)", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    clearCumulativeCountersForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM flywheel_samples"),
      env.DB.prepare("DELETE FROM request_logs"),
      env.DB.prepare("DELETE FROM hourly_rollups"),
      env.DB.prepare("DELETE FROM exact_cache"),
      env.DB.prepare("DELETE FROM provider_health"),
      env.DB.prepare("DELETE FROM rate_limit_windows"),
      env.DB.prepare("DELETE FROM api_keys"),
      env.DB.prepare("DELETE FROM tenants WHERE id != 'ten_default'"),
    ]);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("0. is a complete no-op when Langfuse and Grafana credentials are unset", async () => {
    const { rawKey } = await createVirtualKey();
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      makeChatResponse("hello no-op"),
    );

    const { res } = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "hi" }],
        }),
      }),
    );
    expect(res.status).toBe(200);
    // Only the single upstream LLM call; zero telemetry fetches.
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it("1. sends Langfuse v4 OTLP span on MISS with Basic auth, v4 header, sessionId, usage, redirect: error, PII scrubbing, and <= 4096 char truncation", async () => {
    const { rawKey } = await createVirtualKey();
    const captured: CapturedCall[] = [];
    const longFiller = "A".repeat(5000);
    const inputPrompt = `Email alice@example.com phone +84901234567 key gsk_secret_token_999 ${longFiller}`;
    const outputText = `Reply to bob@corp.vn with Bearer topsecret_token_12345 ${"B".repeat(5000)}`;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("langfuse.com")) {
        const headers: Record<string, string> = {};
        new Headers(init?.headers).forEach((v, k) => {
          headers[k.toLowerCase()] = v;
        });
        const bodyText = typeof init?.body === "string" ? init.body : "";
        captured.push({
          url,
          method: init?.method ?? "GET",
          headers,
          redirect: init?.redirect,
          bodyText,
          bodyJson: bodyText ? JSON.parse(bodyText) : null,
        });
        return new Response("{}", { status: 200 });
      }
      return makeChatResponse(outputText, 42, 18);
    });

    const { res } = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Session": "sess_langfuse_01",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: inputPrompt }],
        }),
      }),
      LANGFUSE_ENV,
    );

    expect(res.status).toBe(200);
    const requestId = res.headers.get("X-GW-Request-Id");
    expect(requestId).toBeTruthy();

    expect(captured).toHaveLength(1);
    const call = captured[0];
    expect(call.url).toBe("https://cloud.langfuse.com/api/public/otel/v1/traces");
    expect(call.method).toBe("POST");
    expect(call.redirect).toBe("error");
    expect(call.headers["x-langfuse-ingestion-version"]).toBe("4");
    expect(call.headers.authorization).toBe(
      `Basic ${btoa(`${LANGFUSE_ENV.LANGFUSE_PUBLIC_KEY}:${LANGFUSE_ENV.LANGFUSE_SECRET_KEY}`)}`,
    );
    expect(new TextEncoder().encode(call.bodyText).byteLength).toBeLessThan(3_500_000);

    const payload = call.bodyJson as {
      resourceSpans: Array<{
        scopeSpans: Array<{
          spans: Array<{
            traceId: string;
            spanId: string;
            name: string;
            attributes: Array<{ key: string; value: { stringValue?: string; intValue?: string } }>;
          }>;
        }>;
      }>;
    };
    const span = payload.resourceSpans[0].scopeSpans[0].spans[0];
    expect(span.traceId).toBe(requestId!.replace(/-/g, ""));
    expect(span.name).toBe("groq:openai/gpt-oss-20b");

    const attrMap = new Map<string, string>();
    for (const a of span.attributes) {
      attrMap.set(a.key, a.value.stringValue ?? a.value.intValue ?? "");
    }
    expect(attrMap.get("langfuse.observation.type")).toBe("generation");
    expect(attrMap.get("langfuse.trace.name")).toBe("gateway.chat.completions");
    expect(attrMap.get("langfuse.user.id")).toBe("ten_default");
    expect(attrMap.get("langfuse.session.id")).toBe("sess_langfuse_01");
    expect(attrMap.get("langfuse.observation.model.name")).toBe("openai/gpt-oss-20b");
    expect(attrMap.get("gen_ai.request.model")).toBe("openai/gpt-oss-20b");
    expect(attrMap.get("gen_ai.usage.input_tokens")).toBe("42");
    expect(attrMap.get("gen_ai.usage.output_tokens")).toBe("18");
    expect(attrMap.get("langfuse.trace.metadata.route")).toBe("auto:fastest");
    expect(attrMap.get("langfuse.trace.metadata.cache")).toBe("MISS");
    expect(attrMap.get("langfuse.trace.metadata.provider")).toBe("groq");
    expect(attrMap.get("langfuse.trace.metadata.request_id")).toBe(requestId);

    const genInput = attrMap.get("langfuse.observation.input") ?? "";
    const genOutput = attrMap.get("langfuse.observation.output") ?? "";
    expect(genInput.length).toBeLessThanOrEqual(4096);
    expect(genOutput.length).toBeLessThanOrEqual(4096);
    expect(genInput).not.toContain("alice@example.com");
    expect(genInput).not.toContain("+84901234567");
    expect(genInput).not.toContain("gsk_secret_token_999");
    expect(genInput).toContain("[REDACTED_EMAIL]");
    expect(genInput).toContain("[REDACTED_PHONE]");
    expect(genInput).toContain("[REDACTED_KEY]");
    expect(genOutput).not.toContain("bob@corp.vn");
    expect(genOutput).not.toContain("topsecret_token_12345");
    expect(genOutput).toContain("[REDACTED_EMAIL]");
    expect(genOutput).toContain("Bearer [REDACTED]");
  });

  it("2. skips Langfuse on HIT-L1 by default, sends when LANGFUSE_LOG_CACHE_HITS='true', and handles HTTP 5xx telemetry errors safely", async () => {
    const { rawKey } = await createVirtualKey();
    const langfuseCalls: CapturedCall[] = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("langfuse.com")) {
        const bodyText = typeof init?.body === "string" ? init.body : "";
        langfuseCalls.push({
          url,
          method: init?.method ?? "GET",
          headers: {},
          redirect: init?.redirect,
          bodyText,
          bodyJson: JSON.parse(bodyText),
        });
        return new Response("upstream busy", { status: 503 });
      }
      return makeChatResponse("cached answer");
    });

    const reqBody = JSON.stringify({
      model: "auto:fastest",
      temperature: 0,
      messages: [{ role: "user", content: "cacheable prompt" }],
    });

    // 1. MISS -> sends 1 Langfuse OTLP trace (receives 503, does not throw)
    const missRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: reqBody,
      }),
      LANGFUSE_ENV,
    );
    expect(missRes.res.status).toBe(200);
    expect(missRes.res.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(langfuseCalls).toHaveLength(1);

    // 2. HIT-L1 with LANGFUSE_LOG_CACHE_HITS unset -> skipped (still 1 call)
    const hitSkipRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: reqBody,
      }),
      LANGFUSE_ENV,
    );
    expect(hitSkipRes.res.status).toBe(200);
    expect(hitSkipRes.res.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(langfuseCalls).toHaveLength(1);

    // 3. HIT-L1 with LANGFUSE_LOG_CACHE_HITS="true" -> sends OTLP trace
    const hitSendRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: reqBody,
      }),
      { ...LANGFUSE_ENV, LANGFUSE_LOG_CACHE_HITS: "true" },
    );
    expect(hitSendRes.res.status).toBe(200);
    expect(hitSendRes.res.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(langfuseCalls).toHaveLength(2);

    const hitPayload = langfuseCalls[1].bodyJson as {
      resourceSpans: Array<{
        scopeSpans: Array<{
          spans: Array<{
            attributes: Array<{ key: string; value: { stringValue?: string } }>;
          }>;
        }>;
      }>;
    };
    const cacheAttr = hitPayload.resourceSpans[0].scopeSpans[0].spans[0].attributes.find(
      (a) => a.key === "langfuse.trace.metadata.cache",
    );
    expect(cacheAttr?.value.stringValue).toBe("HIT-L1");
  });

  it("3. enforces strict privacy redaction ([REDACTED_STRICT_PRIVACY]) via header and tenant.privacy_mode, and blocks SSRF URLs safely", async () => {
    const standardKey = await createVirtualKey({ name: "std" });
    const strictTenantKey = await createVirtualKey({
      name: "strict-tenant",
      privacyMode: "strict",
    });

    const telemetryCalls: CapturedCall[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("langfuse.com") || url.includes("grafana.net") || url.includes("127.0.0.1") || url.includes("169.254.169.254") || url.includes("localhost")) {
        const bodyText = typeof init?.body === "string" ? init.body : "";
        telemetryCalls.push({
          url,
          method: init?.method ?? "GET",
          headers: {},
          redirect: init?.redirect,
          bodyText,
          bodyJson: bodyText ? JSON.parse(bodyText) : null,
        });
        return new Response("{}", { status: 200 });
      }
      return makeChatResponse("Super secret medical diagnosis XYZ-999");
    });

    // 3a. Header X-Data-Privacy: strict
    const headerRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${standardKey.rawKey}`,
          "Content-Type": "application/json",
          "X-Data-Privacy": "strict",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "My secret SSN and prompt content" }],
        }),
      }),
      { ...LANGFUSE_ENV, ...GRAFANA_ENV },
    );
    expect(headerRes.res.status).toBe(200);

    // 3b. Tenant privacy_mode === "strict"
    const tenantRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${strictTenantKey.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "Tenant strict confidential input" }],
        }),
      }),
      { ...LANGFUSE_ENV, ...GRAFANA_ENV },
    );
    expect(tenantRes.res.status).toBe(200);

    const langfuseCalls = telemetryCalls.filter((c) => c.url.includes("langfuse.com"));
    const grafanaLogCalls = telemetryCalls.filter((c) => c.url.endsWith("/v1/logs"));
    expect(langfuseCalls).toHaveLength(2);
    expect(grafanaLogCalls).toHaveLength(2);

    for (const lf of langfuseCalls) {
      expect(lf.bodyText).not.toContain("Super secret medical diagnosis");
      expect(lf.bodyText).not.toContain("My secret SSN");
      expect(lf.bodyText).not.toContain("Tenant strict confidential input");
      const spans = (
        lf.bodyJson as {
          resourceSpans: Array<{
            scopeSpans: Array<{
              spans: Array<{
                attributes: Array<{ key: string; value: { stringValue?: string } }>;
              }>;
            }>;
          }>;
        }
      ).resourceSpans[0].scopeSpans[0].spans;
      for (const span of spans) {
        const inAttr = span.attributes.find((a) => a.key === "langfuse.observation.input");
        const outAttr = span.attributes.find((a) => a.key === "langfuse.observation.output");
        expect(inAttr?.value.stringValue).toBe("[REDACTED_STRICT_PRIVACY]");
        expect(outAttr?.value.stringValue).toBe("[REDACTED_STRICT_PRIVACY]");
      }
    }

    for (const logCall of grafanaLogCalls) {
      expect(logCall.bodyText).not.toContain("Super secret medical diagnosis");
      expect(logCall.bodyText).not.toContain("My secret SSN");
      expect(logCall.bodyText).not.toContain("Tenant strict confidential input");
      expect(logCall.bodyText).toContain("[REDACTED_STRICT_PRIVACY]");
    }

    // 3c. SSRF blocked LANGFUSE_BASE_URL and GRAFANA_OTLP_ENDPOINT degrade safely with 0 telemetry fetches
    telemetryCalls.length = 0;
    const ssrfVariants: Array<Partial<Env>> = [
      {
        LANGFUSE_PUBLIC_KEY: "pk_test",
        LANGFUSE_SECRET_KEY: "sk_test",
        LANGFUSE_BASE_URL: "http://cloud.langfuse.com",
        GRAFANA_OTLP_ENDPOINT: "https://127.0.0.1/otlp",
        GRAFANA_INSTANCE_ID: "123",
        GRAFANA_API_TOKEN: "tok",
      },
      {
        LANGFUSE_PUBLIC_KEY: "pk_test",
        LANGFUSE_SECRET_KEY: "sk_test",
        LANGFUSE_BASE_URL: "https://169.254.169.254",
        GRAFANA_OTLP_ENDPOINT: "https://localhost:8443/otlp",
        GRAFANA_INSTANCE_ID: "123",
        GRAFANA_API_TOKEN: "tok",
      },
    ];

    for (const badEnv of ssrfVariants) {
      const res = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${standardKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "ssrf test" }],
          }),
        }),
        badEnv,
      );
      expect(res.res.status).toBe(200);
    }
    expect(telemetryCalls).toHaveLength(0);
  });

  it("4. exports Grafana OTLP /v1/traces, /v1/metrics (requests, ttft, cache hits, failovers, 429), and scrubbed /v1/logs", async () => {
    const { rawKey } = await createVirtualKey({ rpmLimit: 2 });
    const grafanaCalls: CapturedCall[] = [];
    let upstreamCount = 0;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("grafana.net")) {
        const headers: Record<string, string> = {};
        new Headers(init?.headers).forEach((v, k) => {
          headers[k.toLowerCase()] = v;
        });
        const bodyText = typeof init?.body === "string" ? init.body : "";
        grafanaCalls.push({
          url,
          method: init?.method ?? "GET",
          headers,
          redirect: init?.redirect,
          bodyText,
          bodyJson: JSON.parse(bodyText),
        });
        return new Response("{}", { status: 200 });
      }

      upstreamCount++;
      if (upstreamCount === 1) {
        return new Response("upstream 503", { status: 503 });
      }
      return makeChatResponse("Recovered response for alice@example.com");
    });

    // 4a. Failover MISS request (candidate 1 -> 503, candidate 2 -> 200)
    const failoverReqBody = JSON.stringify({
      model: "auto:fastest",
      temperature: 0,
      messages: [
        {
          role: "user",
          content: `Check token gsk_SECRET_LEAK_groq_key and user@example.com`,
        },
      ],
    });

    const failoverRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: failoverReqBody,
      }),
      GRAFANA_ENV,
    );
    expect(failoverRes.res.status).toBe(200);

    expect(grafanaCalls).toHaveLength(3);
    const traceCall = grafanaCalls.find((c) => c.url.endsWith("/v1/traces"))!;
    const metricCall = grafanaCalls.find((c) => c.url.endsWith("/v1/metrics"))!;
    const logCall = grafanaCalls.find((c) => c.url.endsWith("/v1/logs"))!;
    expect(traceCall).toBeDefined();
    expect(metricCall).toBeDefined();
    expect(logCall).toBeDefined();

    const expectedAuth = `Basic ${btoa(`${GRAFANA_ENV.GRAFANA_INSTANCE_ID}:${GRAFANA_ENV.GRAFANA_API_TOKEN}`)}`;
    for (const c of [traceCall, metricCall, logCall]) {
      expect(c.method).toBe("POST");
      expect(c.redirect).toBe("error");
      expect(c.headers.authorization).toBe(expectedAuth);
      expect(c.bodyText).not.toContain("gsk_SECRET_LEAK_groq_key");
      expect(c.bodyText).not.toContain("glc_SECRET_GRAFANA_TOKEN_999");
    }

    // Verify OTLP Traces structure
    const traceJson = traceCall.bodyJson as {
      resourceSpans: Array<{
        resource: { attributes: Array<{ key: string; value: { stringValue?: string } }> };
        scopeSpans: Array<{
          spans: Array<{
            traceId: string;
            spanId: string;
            attributes: Array<{ key: string; value: Record<string, unknown> }>;
          }>;
        }>;
      }>;
    };
    const svcAttr = traceJson.resourceSpans[0].resource.attributes.find(
      (a) => a.key === "service.name",
    );
    expect(svcAttr?.value.stringValue).toBe("edge-llm-gateway");
    const span = traceJson.resourceSpans[0].scopeSpans[0].spans[0];
    expect(span.traceId).toMatch(/^[0-9a-f]{32}$/);
    expect(span.spanId).toMatch(/^[0-9a-f]{16}$/);
    const spanKeys = span.attributes.map((a) => a.key);
    expect(spanKeys).toEqual(
      expect.arrayContaining([
        "gw.route",
        "gw.provider",
        "gw.cache_status",
        "gw.ttft_ms",
        "http.status_code",
      ]),
    );

    // Verify OTLP Metrics on failover: gw_provider_failovers_total is attributed to FAILING provider ('groq'), NOT winning fallback ('mistral')
    const extractMetricNames = (c: CapturedCall): string[] => {
      const j = c.bodyJson as {
        resourceMetrics: Array<{
          scopeMetrics: Array<{ metrics: Array<{ name: string }> }>;
        }>;
      };
      return j.resourceMetrics[0].scopeMetrics[0].metrics.map((m) => m.name);
    };
    expect(extractMetricNames(metricCall)).toEqual(
      expect.arrayContaining([
        "gw_requests_total",
        "gw_ttft_ms",
        "gw_provider_failovers_total",
      ]),
    );
    const metricsList = (
      metricCall.bodyJson as {
        resourceMetrics: Array<{
          scopeMetrics: Array<{
            metrics: Array<{
              name: string;
              sum?: {
                dataPoints: Array<{
                  attributes: Array<{ key: string; value: { stringValue?: string } }>;
                  asInt: string;
                }>;
              };
            }>;
          }>;
        }>;
      }
    ).resourceMetrics[0].scopeMetrics[0].metrics;
    const failoverMetric = metricsList.find(
      (m) => m.name === "gw_provider_failovers_total",
    );
    expect(failoverMetric?.sum?.dataPoints).toHaveLength(1);
    const failoverProviderAttr = failoverMetric?.sum?.dataPoints[0].attributes.find(
      (a) => a.key === "gw.provider",
    );
    expect(failoverProviderAttr?.value.stringValue).toBe("groq");
    expect(failoverMetric?.sum?.dataPoints[0].asInt).toBe("1");

    // Verify OTLP Logs scrubbing & failed_providers array
    expect(logCall.bodyText).not.toContain("user@example.com");
    expect(logCall.bodyText).not.toContain("alice@example.com");
    expect(logCall.bodyText).toContain("[REDACTED_EMAIL]");
    expect(logCall.bodyText).toContain("[REDACTED_KEY]");
    const parsedLogBody = JSON.parse(
      (
        logCall.bodyJson as {
          resourceLogs: Array<{
            scopeLogs: Array<{
              logRecords: Array<{ body: { stringValue: string } }>;
            }>;
          }>;
        }
      ).resourceLogs[0].scopeLogs[0].logRecords[0].body.stringValue,
    ) as { provider: string; failover_count: number; failed_providers: string[] };
    expect(parsedLogBody.provider).toBe("mistral");
    expect(parsedLogBody.failover_count).toBe(1);
    expect(parsedLogBody.failed_providers).toEqual(["groq"]);

    // 4b. Cache hit emits gw_cache_hits_total
    grafanaCalls.length = 0;
    const hitRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: failoverReqBody,
      }),
      GRAFANA_ENV,
    );
    expect(hitRes.res.status).toBe(200);
    expect(hitRes.res.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    const hitMetricCall = grafanaCalls.find((c) => c.url.endsWith("/v1/metrics"))!;
    expect(extractMetricNames(hitMetricCall)).toEqual(
      expect.arrayContaining(["gw_requests_total", "gw_ttft_ms", "gw_cache_hits_total"]),
    );

    // 4c. 3rd request hits rpmLimit=2 -> 429 and emits gw_rate_limit_429_total
    grafanaCalls.length = 0;
    const rateLimitedRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: failoverReqBody,
      }),
      GRAFANA_ENV,
    );
    expect(rateLimitedRes.res.status).toBe(429);
    const rlMetricCall = grafanaCalls.find((c) => c.url.endsWith("/v1/metrics"))!;
    expect(rlMetricCall).toBeDefined();
    expect(extractMetricNames(rlMetricCall)).toEqual(
      expect.arrayContaining(["gw_requests_total", "gw_rate_limit_429_total"]),
    );
  });

  it("5. POST /admin/feedback emits async score to Langfuse /api/public/scores via ctx.waitUntil with redacted comment <= 1000 chars", async () => {
    await env.DB.prepare(
      `INSERT INTO request_logs (
         id, tenant_id, api_key_id, route_mode, provider, model_used,
         prompt_ref, cache_status, status_code, total_ms, created_at
       ) VALUES ('req_fb_langfuse_1', 'ten_default', 'key_1', 'auto:smart', 'groq', 'qwen/qwen3.8-27b', 'invoice@1', 'MISS', 200, 140, ?1)`,
    )
      .bind(Math.floor(Date.now() / 1000))
      .run();

    const langfuseCalls: CapturedCall[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      const bodyText = typeof init?.body === "string" ? init.body : "";
      const headers: Record<string, string> = {};
      new Headers(init?.headers).forEach((v, k) => {
        headers[k.toLowerCase()] = v;
      });
      langfuseCalls.push({
        url,
        method: init?.method ?? "GET",
        headers,
        redirect: init?.redirect,
        bodyText,
        bodyJson: JSON.parse(bodyText),
      });
      return new Response("{}", { status: 201 });
    });

    const longComment = `Good JSON for jane@example.com with sk-secret12345678 ${"x".repeat(1200)}`;
    const { res } = await callWorker(
      new Request("http://gateway.local/admin/feedback", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          request_id: "req_fb_langfuse_1",
          score: 0.94,
          comment: longComment,
        }),
      }),
      LANGFUSE_ENV,
    );

    expect(res.status).toBe(200);
    expect(langfuseCalls).toHaveLength(1);
    const call = langfuseCalls[0];
    expect(call.url).toBe("https://cloud.langfuse.com/api/public/scores");
    expect(call.method).toBe("POST");
    expect(call.redirect).toBe("error");
    expect(call.headers.authorization).toBe(
      `Basic ${btoa(`${LANGFUSE_ENV.LANGFUSE_PUBLIC_KEY}:${LANGFUSE_ENV.LANGFUSE_SECRET_KEY}`)}`,
    );

    const scorePayload = call.bodyJson as Record<string, unknown>;
    expect(typeof scorePayload.traceId).toBe("string");
    expect(String(scorePayload.traceId)).toMatch(/^[0-9a-f]{32}$/);
    expect(scorePayload).toMatchObject({
      name: "admin_feedback",
      value: 0.94,
    });
    const sentComment = String(scorePayload.comment);
    expect(sentComment.length).toBeLessThanOrEqual(1000);
    expect(sentComment).not.toContain("jane@example.com");
    expect(sentComment).not.toContain("sk-secret12345678");
    expect(sentComment).toContain("[REDACTED_EMAIL]");
    expect(sentComment).toContain("[REDACTED_KEY]");
  });

  it("6. streaming SSE truncates outputPreview <= 4096 chars without buffering large streams", async () => {
    const { rawKey } = await createVirtualKey();
    const langfuseCalls: CapturedCall[] = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("langfuse.com")) {
        const bodyText = typeof init?.body === "string" ? init.body : "";
        langfuseCalls.push({
          url,
          method: init?.method ?? "GET",
          headers: {},
          redirect: init?.redirect,
          bodyText,
          bodyJson: JSON.parse(bodyText),
        });
        return new Response("{}", { status: 200 });
      }

      const encoder = new TextEncoder();
      const bigChunk = "Z".repeat(2500);
      const sseStream = new ReadableStream<Uint8Array>({
        start(controller) {
          for (let i = 0; i < 4; i++) {
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({
                  id: "chatcmpl-stream-1",
                  object: "chat.completion.chunk",
                  created: 1733270400,
                  model: "openai/gpt-oss-20b",
                  choices: [{ index: 0, delta: { content: bigChunk }, finish_reason: null }],
                })}\n\n`,
              ),
            );
          }
          controller.enqueue(
            encoder.encode(
              `data: ${JSON.stringify({
                id: "chatcmpl-stream-1",
                object: "chat.completion.chunk",
                created: 1733270400,
                model: "openai/gpt-oss-20b",
                choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
                usage: { prompt_tokens: 10, completion_tokens: 2500, total_tokens: 2510 },
              })}\n\ndata: [DONE]\n\n`,
            ),
          );
          controller.close();
        },
      });

      return new Response(sseStream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    });

    const { res, text } = await callWorkerStream(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "auto:fastest",
          stream: true,
          messages: [{ role: "user", content: "stream long output" }],
        }),
      }),
      LANGFUSE_ENV,
    );

    expect(res.status).toBe(200);
    expect(text).toContain("data: [DONE]");
    expect(langfuseCalls).toHaveLength(1);
    const payload = langfuseCalls[0].bodyJson as {
      resourceSpans: Array<{
        scopeSpans: Array<{
          spans: Array<{
            attributes: Array<{ key: string; value: { stringValue?: string } }>;
          }>;
        }>;
      }>;
    };
    const outAttr = payload.resourceSpans[0].scopeSpans[0].spans[0].attributes.find(
      (a) => a.key === "langfuse.observation.output",
    );
    expect(outAttr?.value.stringValue?.length).toBe(4096);
  });

  it("7. direct export helpers run cleanly under writeTelemetryNow Promise.allSettled without throwing on network errors", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("simulated network down"));

    const mergedEnv: Env = {
      ...(env as unknown as Env),
      ...LANGFUSE_ENV,
      ...GRAFANA_ENV,
    };
    const auth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };

    await expect(
      writeTelemetryNow(mergedEnv, auth, {
        requestId: "req_err_1",
        routeMode: "auto:fastest",
        provider: "groq",
        modelUsed: "openai/gpt-oss-20b",
        promptRef: null,
        experimentRef: null,
        sessionId: null,
        cacheStatus: "MISS",
        statusCode: 429,
        errorCode: "rate_limit_exceeded",
        ttftMs: null,
        totalMs: 12,
        promptTokens: 0,
        completionTokens: 0,
        estimatedCostUsd: 0,
        ok: false,
        createdAtSec: Math.floor(Date.now() / 1000),
        failedAttempts: [],
      }),
    ).resolves.toBeUndefined();

    await expect(
      exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
        requestId: "req_err_2",
        routeMode: "auto:fastest",
        provider: "none",
        modelUsed: "none",
        promptRef: null,
        experimentRef: null,
        cacheStatus: "BYPASS",
        statusCode: 500,
        errorCode: "internal_error",
        ttftMs: null,
        totalMs: 5,
        promptTokens: 0,
        completionTokens: 0,
        estimatedCostUsd: 0,
        ok: false,
        createdAtSec: Math.floor(Date.now() / 1000),
        failedAttempts: [],
      }),
    ).resolves.toBeUndefined();

    await expect(
      exportLangfuseScoreWaitUntil(mergedEnv, {
        requestId: "req_err_2",
        score: 0.5,
        comment: "ok",
      }),
    ).resolves.toBeUndefined();
  });

  it("8. redacts untrusted 429 route telemetry, encodes UTF-8 Basic Auth consistently, and guards NaN totalMs", async () => {
    const { rawKey } = await createVirtualKey({ rpmLimit: 1 });
    const captured: CapturedCall[] = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.includes("langfuse.com") || url.includes("grafana.net")) {
        const headers: Record<string, string> = {};
        new Headers(init?.headers).forEach((v, k) => {
          headers[k.toLowerCase()] = v;
        });
        const bodyText = typeof init?.body === "string" ? init.body : "";
        captured.push({
          url,
          method: init?.method ?? "GET",
          headers,
          redirect: init?.redirect,
          bodyText,
          bodyJson: bodyText ? JSON.parse(bodyText) : null,
        });
        return new Response("{}", { status: 200 });
      }
      return makeChatResponse("ok");
    });

    const utf8LangfuseEnv: Partial<Env> = {
      ...LANGFUSE_ENV,
      LANGFUSE_SECRET_KEY: "sk_việt_nam_🔑",
      ...GRAFANA_ENV,
    };

    // Consume the 1 RPM quota
    const first = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({ model: "auto:fastest", messages: [{ role: "user", content: "hi" }] }),
      }),
      utf8LangfuseEnv,
    );
    expect(first.res.status).toBe(200);

    // 2nd request hits 429 with untrusted X-GW-Route and PII in rawBody.model under strict privacy
    captured.length = 0;
    const rateLimited = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Route": "secret-tenant-route-alice@example.com",
          "X-Data-Privacy": "strict",
        },
        body: JSON.stringify({
          model: "secret-model-bob@corp.vn",
          messages: [{ role: "user", content: "blocked prompt" }],
        }),
      }),
      utf8LangfuseEnv,
    );
    expect(rateLimited.res.status).toBe(429);

    const lf429 = captured.find((c) => c.url.includes("langfuse.com"))!;
    expect(lf429).toBeDefined();
    expect(lf429.bodyText).not.toContain("secret-tenant-route");
    expect(lf429.bodyText).not.toContain("alice@example.com");
    expect(lf429.bodyText).not.toContain("bob@corp.vn");
    expect(lf429.bodyText).not.toContain("secret-model");

    // Verify UTF-8 Basic Auth matches TextEncoder UTF-8 bytes
    const rawUtf8Creds = `${utf8LangfuseEnv.LANGFUSE_PUBLIC_KEY}:${utf8LangfuseEnv.LANGFUSE_SECRET_KEY}`;
    const utf8Bytes = new TextEncoder().encode(rawUtf8Creds);
    let bin = "";
    for (const b of utf8Bytes) bin += String.fromCharCode(b);
    expect(lf429.headers.authorization).toBe(`Basic ${btoa(bin)}`);

    const grafanaLog429 = captured.find((c) => c.url.endsWith("/v1/logs"))!;
    expect(grafanaLog429.bodyText).not.toContain("secret-tenant-route");
    expect(grafanaLog429.bodyText).not.toContain("secret-model");

    // Direct helper check: NaN totalMs and untrusted routeMode in strict vs standard mode
    captured.length = 0;
    const auth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };
    const mergedEnv: Env = {
      ...(env as unknown as Env),
      ...LANGFUSE_ENV,
      ...GRAFANA_ENV,
    };
    await expect(
      exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
        requestId: "req_nan_total",
        routeMode: "untrusted:route_pii",
        provider: "none",
        modelUsed: "none",
        promptRef: null,
        experimentRef: null,
        cacheStatus: "BYPASS",
        statusCode: 429,
        errorCode: "rate_limit_exceeded",
        ttftMs: null,
        totalMs: Number.NaN,
        promptTokens: 0,
        completionTokens: 0,
        estimatedCostUsd: 0,
        ok: false,
        createdAtSec: 1733270400,
        failedAttempts: [],
        privacyStrict: true,
      }),
    ).resolves.toBeUndefined();

    const strictLf = captured.find((c) => c.url.includes("langfuse.com"))!;
    expect(strictLf.bodyText).not.toContain("untrusted:route_pii");
    expect(strictLf.bodyText).toContain('"key":"langfuse.trace.metadata.route","value":{"stringValue":"redacted"}');

    const nanMetrics = captured.find((c) => c.url.endsWith("/v1/metrics"))!;
    expect(nanMetrics).toBeDefined();
    expect(nanMetrics.bodyText).not.toContain("untrusted:route_pii");
    expect(nanMetrics.bodyText).toContain('"stringValue":"redacted"');
  });

  it("9. parity-tests redactSecrets/redactPiiText/redactPiiJsonValue, masks PII in sessionId/modelUsed, and emits 429 OTLP for /v1/embeddings and /v1/models", async () => {
    const { redactSecrets, redactPiiText, redactPiiJsonValue } = await import("../src/redact");

    // Bearer ~ and trailing } / >, plus Langfuse pk-lf- / sk-lf- and ProxyLLM pxy_
    const secretSample =
      '{"auth":"Bearer tok~abc123}","hdr":"<Bearer tok~xyz789>","lf":"pk-lf-pub123456 sk-lf-sec123456","pxy":"pxy_secretToken9876"}';
    const scrubbedSecrets = redactSecrets(secretSample);
    expect(scrubbedSecrets).not.toContain("tok~abc123");
    expect(scrubbedSecrets).not.toContain("tok~xyz789");
    expect(scrubbedSecrets).not.toContain("pk-lf-pub123456");
    expect(scrubbedSecrets).not.toContain("sk-lf-sec123456");
    expect(scrubbedSecrets).not.toContain("pxy_secretToken9876");
    expect(scrubbedSecrets).toContain("Bearer [REDACTED]}");
    expect(scrubbedSecrets).toContain("Bearer [REDACTED]>");

    // Formatted VN mobile, VN landlines, and formatted 16-digit cards
    const piiSample =
      "Mobile +84 90 123 4567 or (+84) 912.345.678 or 091-234-5678; Landline 024-3825-1234, 028 3825 1234, +842438251234; Card 1234-5678-9012-3456 and 1234 5678 9012 3456";
    const scrubbedPii = redactPiiText(piiSample);
    expect(scrubbedPii).not.toContain("90 123 4567");
    expect(scrubbedPii).not.toContain("912.345.678");
    expect(scrubbedPii).not.toContain("091-234-5678");
    expect(scrubbedPii).not.toContain("024-3825-1234");
    expect(scrubbedPii).not.toContain("028 3825 1234");
    expect(scrubbedPii).not.toContain("+842438251234");
    expect(scrubbedPii).not.toContain("1234-5678-9012-3456");
    expect(scrubbedPii).not.toContain("1234 5678 9012 3456");
    expect(scrubbedPii).toContain("[REDACTED_PHONE]");
    expect(scrubbedPii).toContain("[REDACTED_CARD]");

    // redactPiiJsonValue preserves numeric JSON primitives cleanly
    const jsonWithNumber = {
      total_vnd: 150000000,
      customer_phone: "0912.345.678",
      nested: [1234567890, { email: "lan@example.com" }],
    };
    expect(redactPiiJsonValue(jsonWithNumber)).toEqual({
      total_vnd: 150000000,
      customer_phone: "[REDACTED_PHONE]",
      nested: [1234567890, { email: "[REDACTED_EMAIL]" }],
    });

    // Sanitizes PII in sessionId & modelUsed across Langfuse, Tempo, and Loki
    const captured: CapturedCall[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      const bodyText = typeof init?.body === "string" ? init.body : "";
      captured.push({
        url,
        method: init?.method ?? "GET",
        headers: {},
        redirect: init?.redirect,
        bodyText,
        bodyJson: bodyText ? JSON.parse(bodyText) : null,
      });
      return new Response("{}", { status: 200 });
    });

    const mergedEnv: Env = {
      ...(env as unknown as Env),
      ...LANGFUSE_ENV,
      ...GRAFANA_ENV,
    };
    const auth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat", "embed"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 1,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };

    await exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
      requestId: "req_pii_ids",
      routeMode: "auto:fastest",
      provider: "groq",
      modelUsed: "custom:sk-secretkey1234",
      promptRef: null,
      experimentRef: null,
      sessionId: "sess_alice@example.com",
      cacheStatus: "MISS",
      statusCode: 200,
      errorCode: null,
      ttftMs: 50,
      totalMs: 100,
      promptTokens: 5,
      completionTokens: 5,
      estimatedCostUsd: 0,
      ok: true,
      createdAtSec: 1733270400,
      failedAttempts: [],
    });

    for (const c of captured) {
      expect(c.bodyText).not.toContain("sk-secretkey1234");
      expect(c.bodyText).not.toContain("alice@example.com");
      expect(c.bodyText).not.toContain("sess_");
    }
    const lfCall = captured.find((c) => c.url.includes("langfuse.com"))!;
    expect(lfCall.bodyText).toContain('"key":"langfuse.session.id","value":{"stringValue":"redacted"}');
    expect(lfCall.bodyText).toContain('"key":"langfuse.observation.model.name","value":{"stringValue":"redacted"}');
    const traceCall = captured.find((c) => c.url.includes("grafana.net") && c.url.endsWith("/v1/traces"))!;
    expect(traceCall.bodyText).toContain('"stringValue":"redacted"');

    // Emits gw_rate_limit_429_total on 429 in /v1/embeddings and /v1/models
    const { rawKey } = await createVirtualKey({ rpmLimit: 1 });
    captured.length = 0;

    // 1st call via /v1/models consumes the 1 RPM quota
    const modelsOk = await callWorker(
      new Request("http://gateway.local/v1/models", {
        method: "GET",
        headers: { Authorization: `Bearer ${rawKey}` },
      }),
      GRAFANA_ENV,
    );
    expect(modelsOk.res.status).toBe(200);

    // 2nd call via /v1/models -> 429 + OTLP gw_rate_limit_429_total
    const models429 = await callWorker(
      new Request("http://gateway.local/v1/models", {
        method: "GET",
        headers: { Authorization: `Bearer ${rawKey}` },
      }),
      GRAFANA_ENV,
    );
    expect(models429.res.status).toBe(429);
    expect(
      captured.some(
        (c) =>
          c.url.endsWith("/v1/metrics") &&
          c.bodyText.includes("gw_rate_limit_429_total"),
      ),
    ).toBe(true);

    // 3rd call via /v1/embeddings -> 429 + OTLP gw_rate_limit_429_total
    captured.length = 0;
    const embed429 = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ input: "rate limited embedding" }),
      }),
      { ...GRAFANA_ENV, AI: { run: vi.fn() } as unknown as Ai },
    );
    expect(embed429.res.status).toBe(429);
    expect(
      captured.some(
        (c) =>
          c.url.endsWith("/v1/metrics") &&
          c.bodyText.includes("gw_rate_limit_429_total"),
      ),
    ).toBe(true);

    // 4th call via MCP gateway_provider_status -> JSON-RPC isError + OTLP gw_rate_limit_429_total
    captured.length = 0;
    const mcp429 = await callWorker(
      new Request("http://gateway.local/mcp", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 99,
          method: "tools/call",
          params: { name: "gateway_provider_status", arguments: {} },
        }),
      }),
      GRAFANA_ENV,
    );
    expect(mcp429.res.status).toBe(200);
    const mcpJson = (await mcp429.res.json()) as {
      result?: { isError?: boolean };
    };
    expect(mcpJson.result?.isError).toBe(true);
    expect(
      captured.some(
        (c) =>
          c.url.endsWith("/v1/metrics") &&
          c.bodyText.includes("gw_rate_limit_429_total"),
      ),
    ).toBe(true);
  });

  it("10. logs sanitized console.warn on HTTP 400 telemetry export without throwing or leaking secrets", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
      return new Response("SECRET_RESPONSE_BODY_LEAK", { status: 400 });
    });

    const mergedEnv: Env = {
      ...(env as unknown as Env),
      ...GRAFANA_ENV,
    };
    const auth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };

    await expect(
      exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
        requestId: "req_http_400_warn",
        routeMode: "auto:fastest",
        provider: "groq",
        modelUsed: "openai/gpt-oss-20b",
        promptRef: null,
        experimentRef: null,
        cacheStatus: "MISS",
        statusCode: 200,
        errorCode: null,
        ttftMs: 25,
        totalMs: 60,
        promptTokens: 5,
        completionTokens: 5,
        estimatedCostUsd: 0,
        ok: true,
        createdAtSec: 1733270400,
        failedAttempts: [],
      }),
    ).resolves.toBeUndefined();

    expect(warnSpy).toHaveBeenCalled();
    const warnings = warnSpy.mock.calls.map((args) => args.map(String).join(" "));
    expect(warnings.some((w) => w.includes("HTTP 400") && w.includes("/otlp/v1/"))).toBe(true);
    for (const w of warnings) {
      expect(w).not.toContain("glc_SECRET_GRAFANA_TOKEN_999");
      expect(w).not.toContain("Basic ");
      expect(w).not.toContain("SECRET_RESPONSE_BODY_LEAK");
    }
  });

  it("11. emits gw_canary_attempts_total for canary schema_invalid fallback, cf-byo-lora ok, and omits on 429", async () => {
    const metricsPayloads: Array<{
      resourceMetrics: Array<{
        scopeMetrics: Array<{
          metrics: Array<{
            name: string;
            sum?: {
              aggregationTemporality: number;
              isMonotonic: boolean;
              dataPoints: Array<{
                attributes: Array<{ key: string; value: { stringValue?: string } }>;
                asInt: string;
              }>;
            };
          }>;
        }>;
      }>;
    }> = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.endsWith("/v1/metrics") && typeof init?.body === "string") {
        metricsPayloads.push(JSON.parse(init.body));
      }
      return new Response("{}", { status: 200 });
    });

    const mergedEnv: Env = {
      ...(env as unknown as Env),
      ...GRAFANA_ENV,
    };
    const auth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat"],
      allowedRoutes: ["auto:smart", "auto:distilled"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };

    const getAttr = (
      attrs: Array<{ key: string; value: { stringValue?: string } }>,
      key: string,
    ): string | undefined => attrs.find((a) => a.key === key)?.value.stringValue;

    // 11a. Failed cf-byo-lora schema_invalid with fallback to groq (200)
    await exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
      requestId: "req_canary_fallback_1",
      routeMode: "auto:smart",
      provider: "groq",
      modelUsed: "openai/gpt-oss-20b",
      promptRef: null,
      experimentRef: "exp_canary_v1",
      cacheStatus: "MISS",
      statusCode: 200,
      errorCode: null,
      ttftMs: 80,
      totalMs: 140,
      promptTokens: 10,
      completionTokens: 10,
      estimatedCostUsd: 0,
      ok: true,
      createdAtSec: 1733270400,
      failedAttempts: [
        { provider: "cf-byo-lora", errorCode: "canary_schema_invalid", retryAfterSec: null },
      ],
    });

    const fallbackCanary = metricsPayloads[0].resourceMetrics[0].scopeMetrics[0].metrics.find(
      (m) => m.name === "gw_canary_attempts_total",
    );
    expect(fallbackCanary).toBeDefined();
    expect(fallbackCanary!.sum!.aggregationTemporality).toBe(2);
    expect(fallbackCanary!.sum!.isMonotonic).toBe(true);
    expect(fallbackCanary!.sum!.dataPoints).toHaveLength(1);
    expect(getAttr(fallbackCanary!.sum!.dataPoints[0].attributes, "gw.provider")).toBe("cf-byo-lora");
    expect(getAttr(fallbackCanary!.sum!.dataPoints[0].attributes, "gw.outcome")).toBe("schema_invalid");
    expect(getAttr(fallbackCanary!.sum!.dataPoints[0].attributes, "gw.route")).toBe("auto:smart");
    expect(fallbackCanary!.sum!.dataPoints[0].asInt).toBe("1");

    // 11b. Direct cf-byo-lora success (200)
    metricsPayloads.length = 0;
    await exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
      requestId: "req_canary_ok_1",
      routeMode: "auto:distilled",
      provider: "cf-byo-lora",
      modelUsed: "@cf/lora/student-v1",
      promptRef: null,
      experimentRef: "exp_canary_v1",
      cacheStatus: "MISS",
      statusCode: 200,
      errorCode: null,
      ttftMs: 65,
      totalMs: 110,
      promptTokens: 10,
      completionTokens: 10,
      estimatedCostUsd: 0,
      ok: true,
      createdAtSec: 1733270400,
      failedAttempts: [],
    });

    const okCanary = metricsPayloads[0].resourceMetrics[0].scopeMetrics[0].metrics.find(
      (m) => m.name === "gw_canary_attempts_total",
    );
    expect(okCanary).toBeDefined();
    expect(okCanary!.sum!.dataPoints).toHaveLength(1);
    expect(getAttr(okCanary!.sum!.dataPoints[0].attributes, "gw.provider")).toBe("cf-byo-lora");
    expect(getAttr(okCanary!.sum!.dataPoints[0].attributes, "gw.outcome")).toBe("ok");
    expect(getAttr(okCanary!.sum!.dataPoints[0].attributes, "gw.route")).toBe("auto:distilled");
    expect(okCanary!.sum!.dataPoints[0].asInt).toBe("1");

    // 11c. 429 rate-limit record (provider="none") never emits gw_canary_attempts_total
    metricsPayloads.length = 0;
    await exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
      requestId: "req_canary_429_1",
      routeMode: "auto:distilled",
      provider: "none",
      modelUsed: "none",
      promptRef: null,
      experimentRef: null,
      cacheStatus: "BYPASS",
      statusCode: 429,
      errorCode: "rate_limit_exceeded",
      ttftMs: null,
      totalMs: 3,
      promptTokens: 0,
      completionTokens: 0,
      estimatedCostUsd: 0,
      ok: false,
      createdAtSec: 1733270400,
      failedAttempts: [],
    });

    const rlMetrics = metricsPayloads[0].resourceMetrics[0].scopeMetrics[0].metrics;
    expect(rlMetrics.some((m) => m.name === "gw_rate_limit_429_total")).toBe(true);
    expect(rlMetrics.some((m) => m.name === "gw_canary_attempts_total")).toBe(false);
  });

  it("12. adds deterministic microsecond jitter so concurrent requests with identical createdAtSec and totalMs emit distinct gw_ttft_ms timeUnixNano", async () => {
    const ttftTimestamps: string[] = [];
    const reqRanges: Array<{ start: string; end: string }> = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.endsWith("/v1/metrics") && typeof init?.body === "string") {
        const payload = JSON.parse(init.body) as {
          resourceMetrics: Array<{
            scopeMetrics: Array<{
              metrics: Array<{
                name: string;
                gauge?: { dataPoints: Array<{ timeUnixNano: string }> };
                sum?: { dataPoints: Array<{ startTimeUnixNano: string; timeUnixNano: string }> };
              }>;
            }>;
          }>;
        };
        const list = payload.resourceMetrics[0].scopeMetrics[0].metrics;
        const ttft = list.find((m) => m.name === "gw_ttft_ms");
        const reqs = list.find((m) => m.name === "gw_requests_total");
        if (ttft?.gauge?.dataPoints[0]) {
          ttftTimestamps.push(ttft.gauge.dataPoints[0].timeUnixNano);
        }
        if (reqs?.sum?.dataPoints[0]) {
          reqRanges.push({
            start: reqs.sum.dataPoints[0].startTimeUnixNano,
            end: reqs.sum.dataPoints[0].timeUnixNano,
          });
        }
      }
      return new Response("{}", { status: 200 });
    });

    const mergedEnv: Env = {
      ...(env as unknown as Env),
      ...GRAFANA_ENV,
    };
    const auth: AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };

    for (const requestId of [
      "00010000000000000000000000000001",
      "00020000000000000000000000000002",
    ]) {
      await exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
        requestId,
        routeMode: "auto:fastest",
        provider: "groq",
        modelUsed: "openai/gpt-oss-20b",
        promptRef: null,
        experimentRef: null,
        cacheStatus: "MISS",
        statusCode: 200,
        errorCode: null,
        ttftMs: 40,
        totalMs: 120,
        promptTokens: 5,
        completionTokens: 5,
        estimatedCostUsd: 0,
        ok: true,
        createdAtSec: 1733270400,
        failedAttempts: [],
      });
    }

    expect(ttftTimestamps).toHaveLength(2);
    expect(ttftTimestamps[0]).not.toBe(ttftTimestamps[1]);
    for (const r of reqRanges) {
      expect(BigInt(r.start) <= BigInt(r.end)).toBe(true);
    }
  });

  it("13. [C-1 & I-3..I-6 & embeddings strict] hardens Bearer/JWT JSON redaction, postJsonExport headers, Langfuse 3.5MB cap, int/score guards, non-UUID traceId collision resistance, URL query/fragment rejection, and embeddings X-Data-Privacy: strict", async () => {
    const { redactSecrets } = await import("../src/redact");

    // [C-1] Backslash-terminated Bearer in JSON.stringify & raw eyJ JWT
    const doubleStringified = JSON.stringify({
      msg: JSON.stringify({
        auth: "Bearer secret_tok_987654",
        jwt: "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig12345678",
      }),
    });
    const scrubbedDouble = redactSecrets(doubleStringified);
    expect(scrubbedDouble).not.toContain("secret_tok_987654");
    expect(scrubbedDouble).not.toContain("eyJhbGciOiJIUzI1NiJ9");
    expect(scrubbedDouble).toContain("Bearer [REDACTED]\\\"");
    expect(scrubbedDouble).toContain("[REDACTED_JWT]");

    // [C-1] buildMessagesPreview & extractResponsePreview(tool_calls) scrub BEFORE JSON.stringify
    const msgPreview = buildMessagesPreview([
      {
        role: "assistant",
        content: null,
        tool_calls: [
          {
            id: "call_1",
            type: "function",
            function: {
              name: "auth_call",
              arguments: JSON.stringify({
                header: "Bearer inner_tok_123456",
                email: "alice@example.com",
              }),
            },
          },
        ],
      },
    ]);
    expect(msgPreview).not.toContain("inner_tok_123456");
    expect(msgPreview).not.toContain("alice@example.com");
    expect(msgPreview).toContain("Bearer [REDACTED]");
    expect(msgPreview).toContain("[REDACTED_EMAIL]");

    const respPreview = extractResponsePreview({
      choices: [
        {
          message: {
            content: null,
            tool_calls: [
              {
                id: "call_2",
                type: "function",
                function: {
                  name: "send",
                  arguments: JSON.stringify({
                    token: "Bearer resp_tok_654321",
                    key: "gsk_leak_12345678",
                  }),
                },
              },
            ],
          },
        },
      ],
    });
    expect(respPreview).not.toContain("resp_tok_654321");
    expect(respPreview).not.toContain("gsk_leak_12345678");
    expect(respPreview).toContain("Bearer [REDACTED]");
    expect(respPreview).toContain("[REDACTED_KEY]");

    // [I-3] postJsonExport enforces Authorization and Content-Type case-insensitively
    let seenHeaders: Headers | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementationOnce(async (_url, init) => {
      seenHeaders = new Headers(init?.headers);
      return new Response("{}", { status: 200 });
    });
    await postJsonExport(
      "https://cloud.langfuse.com/api/public/scores",
      "Basic canonical_auth",
      "{}",
      {
        authorization: "Bearer attacker_override",
        "content-type": "text/plain",
        "x-langfuse-ingestion-version": "4",
      },
    );
    expect(seenHeaders).not.toBeNull();
    expect(seenHeaders!.get("authorization")).toBe("Basic canonical_auth");
    expect(seenHeaders!.get("content-type")).toBe("application/json");
    expect(seenHeaders!.get("x-langfuse-ingestion-version")).toBe("4");

    // [I-4] serializeLangfuseOtelWithinLimit shrinks input/output to 512 chars when > 3.5 MB,
    // and drops input/output completely if still > 3.5 MB
    const bigPreview = "X".repeat(3_600_000);
    const shrunkJson = serializeLangfuseOtelWithinLimit(
      { traceId: "0".repeat(31) + "1", spanId: "0".repeat(15) + "1", name: "test" },
      [
        { key: "langfuse.observation.input", value: { stringValue: bigPreview } },
        { key: "langfuse.observation.output", value: { stringValue: bigPreview } },
      ],
    );
    expect(new TextEncoder().encode(shrunkJson).byteLength).toBeLessThanOrEqual(3_500_000);
    const shrunkParsed = JSON.parse(shrunkJson) as {
      resourceSpans: Array<{
        scopeSpans: Array<{
          spans: Array<{
            attributes: Array<{ key: string; value: { stringValue?: string } }>;
          }>;
        }>;
      }>;
    };
    const shrunkAttrs = shrunkParsed.resourceSpans[0].scopeSpans[0].spans[0].attributes;
    expect(
      shrunkAttrs.find((a) => a.key === "langfuse.observation.input")?.value
        .stringValue?.length,
    ).toBe(512);
    expect(
      shrunkAttrs.find((a) => a.key === "langfuse.observation.output")?.value
        .stringValue?.length,
    ).toBe(512);

    const droppedJson = serializeLangfuseOtelWithinLimit(
      { traceId: "0".repeat(31) + "1", spanId: "0".repeat(15) + "1", name: "test" },
      [
        { key: "custom.bloated", value: { stringValue: "B".repeat(3_550_000) } },
        { key: "langfuse.observation.input", value: { stringValue: "hello" } },
        { key: "langfuse.observation.output", value: { stringValue: "world" } },
      ],
    );
    const droppedParsed = JSON.parse(droppedJson) as typeof shrunkParsed;
    const droppedKeys =
      droppedParsed.resourceSpans[0].scopeSpans[0].spans[0].attributes.map(
        (a) => a.key,
      );
    expect(droppedKeys).not.toContain("langfuse.observation.input");
    expect(droppedKeys).not.toContain("langfuse.observation.output");

    // [I-5] & [I-6]: non-finite/negative ints, NaN score early return, attribute redaction + 256 cap,
    // query/fragment URL rejection, and non-UUID traceId parity + collision resistance
    const captured: CapturedCall[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      const bodyText = typeof init?.body === "string" ? init.body : "";
      captured.push({
        url,
        method: init?.method ?? "GET",
        headers: {},
        redirect: init?.redirect,
        bodyText,
        bodyJson: bodyText ? JSON.parse(bodyText) : null,
      });
      return new Response("{}", { status: 200 });
    });

    const mergedEnv: Env = {
      ...(env as unknown as Env),
      ...LANGFUSE_ENV,
      ...GRAFANA_ENV,
      ENVIRONMENT: "prod_" + "e".repeat(300),
    };
    const auth: AuthContext = {
      tenantId: "ten Bearer tok_tenant_secret_123 " + "t".repeat(300),
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_1",
      scopes: ["chat", "embed"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };

    // NaN score -> 0 fetches
    await exportLangfuseScoreWaitUntil(mergedEnv, {
      requestId: "prod_0123456789abcdef0123456789abcdef",
      score: Number.NaN,
    });
    expect(captured).toHaveLength(0);

    // Query/fragment in URLs -> 0 fetches
    await exportLlmopsTelemetryWaitUntil(
      {
        ...mergedEnv,
        LANGFUSE_BASE_URL: "https://cloud.langfuse.com?leak=1",
        GRAFANA_OTLP_ENDPOINT: "https://otlp-gateway-prod-ap-southeast-1.grafana.net/otlp#frag",
      },
      auth,
      {
        requestId: "req_bad_url",
        routeMode: "auto:fastest",
        provider: "groq",
        modelUsed: "openai/gpt-oss-20b",
        promptRef: null,
        experimentRef: null,
        cacheStatus: "MISS",
        statusCode: 200,
        errorCode: null,
        ttftMs: 10,
        totalMs: 20,
        promptTokens: 5,
        completionTokens: 5,
        estimatedCostUsd: 0,
        ok: true,
        createdAtSec: 1733270400,
        failedAttempts: [],
      },
    );
    expect(captured).toHaveLength(0);

    // NaN/negative counts + secret scrubbing + 256 char cap + non-UUID collision resistance
    await exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
      requestId: "prod_0123456789abcdef0123456789abcdef",
      routeMode: "auto:fastest",
      provider: "groq",
      modelUsed: "openai/gpt-oss-20b",
      promptRef: null,
      experimentRef: "exp:gsk_secret_exp_999:" + "x".repeat(300),
      cacheStatus: "MISS",
      statusCode: Number.NaN,
      errorCode: null,
      ttftMs: 10,
      totalMs: 20,
      promptTokens: -42,
      completionTokens: Number.POSITIVE_INFINITY,
      estimatedCostUsd: 0,
      ok: true,
      createdAtSec: 1733270400,
      failedAttempts: [],
    });

    await exportLlmopsTelemetryWaitUntil(mergedEnv, auth, {
      requestId: "stg_0123456789abcdef0123456789abcdef",
      routeMode: "auto:fastest",
      provider: "groq",
      modelUsed: "openai/gpt-oss-20b",
      promptRef: null,
      experimentRef: "exp_strict_secret",
      cacheStatus: "MISS",
      statusCode: 200,
      errorCode: null,
      ttftMs: 10,
      totalMs: 20,
      promptTokens: 1,
      completionTokens: 2,
      estimatedCostUsd: 0,
      ok: true,
      createdAtSec: 1733270400,
      failedAttempts: [],
      privacyStrict: true,
    });

    await exportLangfuseScoreWaitUntil(mergedEnv, {
      requestId: "prod_0123456789abcdef0123456789abcdef",
      score: 1,
    });

    const lfTraces = captured.filter((c) => c.url.endsWith("/otel/v1/traces"));
    const lfScore = captured.find((c) => c.url.endsWith("/scores"))!;
    const grafanaTraces = captured.filter((c) => c.url.endsWith("/otlp/v1/traces"));
    expect(lfTraces).toHaveLength(2);
    expect(grafanaTraces).toHaveLength(2);

    type SpanShape = {
      resourceSpans: Array<{
        scopeSpans: Array<{
          spans: Array<{
            traceId: string;
            spanId: string;
            attributes: Array<{ key: string; value: { stringValue?: string; intValue?: string } }>;
          }>;
        }>;
      }>;
    };
    const spanProd = (lfTraces[0].bodyJson as SpanShape).resourceSpans[0].scopeSpans[0].spans[0];
    const spanStg = (lfTraces[1].bodyJson as SpanShape).resourceSpans[0].scopeSpans[0].spans[0];

    // Distinct traceId & spanId for prod_ vs stg_ with identical 32-hex suffix
    expect(spanProd.traceId).not.toBe(spanStg.traceId);
    expect(spanProd.spanId).not.toBe(spanStg.spanId);
    // Trace/score parity on non-UUID requestId
    expect((lfScore.bodyJson as { traceId: string }).traceId).toBe(spanProd.traceId);

    const prodAttrs = new Map(
      spanProd.attributes.map((a) => [a.key, a.value.stringValue ?? a.value.intValue ?? ""]),
    );
    expect(prodAttrs.get("gen_ai.usage.input_tokens")).toBe("0");
    expect(prodAttrs.get("gen_ai.usage.output_tokens")).toBe("0");
    expect(prodAttrs.get("langfuse.user.id")).not.toContain("tok_tenant_secret_123");
    expect(prodAttrs.get("langfuse.user.id")!.length).toBeLessThanOrEqual(256);
    expect(prodAttrs.get("langfuse.environment")!.length).toBeLessThanOrEqual(256);
    expect(prodAttrs.get("langfuse.trace.metadata.experiment")).not.toContain("gsk_secret_exp_999");
    expect(prodAttrs.get("langfuse.trace.metadata.experiment")!.length).toBeLessThanOrEqual(256);

    const stgAttrs = new Map(
      spanStg.attributes.map((a) => [a.key, a.value.stringValue ?? a.value.intValue ?? ""]),
    );
    expect(stgAttrs.get("langfuse.trace.metadata.experiment")).toBe("[REDACTED_STRICT_PRIVACY]");

    const tempoProdAttrs = new Map(
      (grafanaTraces[0].bodyJson as SpanShape).resourceSpans[0].scopeSpans[0].spans[0].attributes.map(
        (a) => [a.key, a.value.stringValue ?? a.value.intValue ?? ""],
      ),
    );
    expect(tempoProdAttrs.get("http.status_code")).toBe("0");

    // Minor: POST /v1/embeddings with X-Data-Privacy: strict masks telemetry identifiers
    const { rawKey } = await createVirtualKey({ name: "embed-strict" });
    captured.length = 0;
    const aiRun = vi.fn().mockResolvedValue({ data: [[0.1, 0.2]] });
    const embedRes = await callWorker(
      new Request("http://gateway.local/v1/embeddings", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-Data-Privacy": "strict",
          "X-GW-Session": "sess_embed_confidential",
        },
        body: JSON.stringify({ input: "secret clinical vector text" }),
      }),
      {
        ...LANGFUSE_ENV,
        ...GRAFANA_ENV,
        AI: { run: aiRun } as unknown as Ai,
      },
    );
    expect(embedRes.res.status).toBe(200);
    const embedLf = captured.find((c) => c.url.endsWith("/otel/v1/traces"))!;
    expect(embedLf).toBeDefined();
    expect(embedLf.bodyText).not.toContain("sess_embed_confidential");
    expect(embedLf.bodyText).not.toContain("@cf/qwen/qwen3-embedding-0.6b");
    expect(embedLf.bodyText).toContain("[REDACTED_STRICT_PRIVACY]");
  });
});
