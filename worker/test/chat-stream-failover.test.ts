import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearHealthCacheForTest } from "../src/circuit-breaker";
import { GatewayError } from "../src/errors";
import worker from "../src/index";
import {
  buildUpstreamRequest,
  invokeWorkersAi,
  isStrictJsonSchemaCompatible,
  validateOutboundUrl,
} from "../src/providers";
import { MAX_SSE_BUFFER_BYTES, executeWithFailover } from "../src/stream";
import type { ChatCompletionRequest, Env, ProviderCandidate } from "../src/types";

const TEST_ENV_OVERRIDES: Partial<Env> = {
  GROQ_API_KEY: "gsk_SECRET_LEAK_groq",
  GEMINI_API_KEY: "gem_SECRET_LEAK_gemini",
  MISTRAL_API_KEY: "mis_SECRET_LEAK_mistral",
  SAMBANOVA_API_KEY: "sn_SECRET_LEAK_samba",
  DEFAULT_ROUTE_MODE: "auto:fastest",
  TTFT_TIMEOUT_MS: "500",
  IDLE_CHUNK_TIMEOUT_MS: "500",
};

async function createTestVirtualKey(options: {
  scopes?: string[];
  allowed_routes?: string[];
  rpm_limit?: number;
  rpd_limit?: number;
  tpm_limit?: number;
} = {}): Promise<{ id: string; rawKey: string }> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: "task5-test-key",
        scopes: options.scopes ?? ["chat", "embed", "mcp"],
        allowed_routes: options.allowed_routes ?? [
          "auto:fastest",
          "auto:smart",
          "auto:quota",
          "auto:distilled",
          "explicit",
        ],
        rpm_limit: options.rpm_limit ?? 100,
        rpd_limit: options.rpd_limit ?? 1000,
        tpm_limit: options.tpm_limit ?? 200000,
      }),
    }),
    { ...env, ...TEST_ENV_OVERRIDES },
    ctx,
  );
  await waitOnExecutionContext(ctx);
  expect(res.status).toBe(201);
  const body = (await res.json()) as { id: string; raw_key: string };
  return { id: body.id, rawKey: body.raw_key };
}

async function callWorker(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<Response> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(
    req,
    { ...env, ...TEST_ENV_OVERRIDES, ...overrideEnv },
    ctx,
  );
  await waitOnExecutionContext(ctx);
  return res;
}

async function callWorkerStream(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<{ res: Response; text: string }> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(
    req,
    { ...env, ...TEST_ENV_OVERRIDES, ...overrideEnv },
    ctx,
  );
  const text = await res.text();
  await waitOnExecutionContext(ctx);
  return { res, text };
}

describe("Task 5: Upstream Adapters, SSE Pass-Through, Failover, /v1/chat/completions, /v1/models & /admin/overview|logs", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM request_logs"),
      env.DB.prepare("DELETE FROM hourly_rollups"),
      env.DB.prepare("DELETE FROM provider_health"),
      env.DB.prepare("DELETE FROM rate_limit_windows"),
      env.DB.prepare("DELETE FROM api_keys"),
    ]);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  describe("1. SSRF URL guard & buildUpstreamRequest", () => {
    it("allows valid HTTPS :443 URLs and blocks private/loopback/link-local/ULA/NAT64/non-443/credentials", () => {
      expect(
        validateOutboundUrl("https://api.groq.com/openai/v1/chat/completions")
          .hostname,
      ).toBe("api.groq.com");
      expect(
        validateOutboundUrl("https://api.example.com:443/v1/chat/completions")
          .protocol,
      ).toBe("https:");

      const blockedUrls = [
        "http://api.groq.com/openai/v1/chat/completions",
        "https://api.groq.com:8443/openai/v1/chat/completions",
        "https://user:pass@api.groq.com/openai/v1/chat/completions",
        "https://localhost/v1/chat/completions",
        "https://worker.local/v1/chat/completions",
        "https://metadata.internal/v1/chat/completions",
        "https://127.0.0.1/v1/chat/completions",
        "https://10.1.2.3/v1/chat/completions",
        "https://172.16.0.1/v1/chat/completions",
        "https://192.168.1.50/v1/chat/completions",
        "https://169.254.169.254/latest/meta-data",
        "https://0.0.0.0/v1/chat/completions",
        "https://100.64.0.1/v1/chat/completions",
        "https://[::1]/v1/chat/completions",
        "https://[fc00::1]/v1/chat/completions",
        "https://[fd12:3456::1]/v1/chat/completions",
        "https://[fe80::1]/v1/chat/completions",
        "https://[::ffff:127.0.0.1]/v1/chat/completions",
        "https://[64:ff9b::127.0.0.1]/v1/chat/completions",
      ];

      for (const bad of blockedUrls) {
        expect(() => validateOutboundUrl(bad)).toThrow(GatewayError);
        try {
          validateOutboundUrl(bad);
        } catch (err) {
          expect(err).toMatchObject({ status: 400, code: "invalid_request" });
        }
      }
    });

    it("buildUpstreamRequest sets redirect:'error', overrides model, and strips gateway-only fields", () => {
      const candidate: ProviderCandidate = {
        provider: "groq",
        model: "openai/gpt-oss-20b",
        score: 0.3,
      };
      const reqBody: ChatCompletionRequest = {
        model: "auto:fastest",
        messages: [{ role: "user", content: "hi" }],
        temperature: 0.2,
        route: "auto:fastest",
        cache: "bypass",
        prompt_ref: "json-extract@v1",
        x_gw_session: "sess-1",
      };

      const { url, init } = buildUpstreamRequest(candidate, reqBody, {
        ...env,
        ...TEST_ENV_OVERRIDES,
      });
      expect(url).toBe("https://api.groq.com/openai/v1/chat/completions");
      expect(init.redirect).toBe("error");
      expect(init.method).toBe("POST");
      const headers = new Headers(init.headers);
      expect(headers.get("authorization")).toBe("Bearer gsk_SECRET_LEAK_groq");

      const sent = JSON.parse(String(init.body)) as Record<string, unknown>;
      expect(sent.model).toBe("openai/gpt-oss-20b");
      expect(sent.temperature).toBe(0.2);
      expect(sent.route).toBeUndefined();
      expect(sent.cache).toBeUndefined();
      expect(sent.prompt_ref).toBeUndefined();
      expect(sent.x_gw_session).toBeUndefined();
    });

    it("buildUpstreamRequest resolves custom-openai endpoint, Bearer key, and model", () => {
      const candidate: ProviderCandidate = {
        provider: "custom-openai",
        model: "jpt/gpt-5.6-luna",
        score: 0.3,
      };
      const reqBody: ChatCompletionRequest = {
        model: "auto:fastest",
        messages: [{ role: "user", content: "hi" }],
      };

      const { url, init } = buildUpstreamRequest(candidate, reqBody, {
        ...env,
        ...TEST_ENV_OVERRIDES,
        CUSTOM_OPENAI_BASE_URL: "https://api.vilao.ai/v1/",
        CUSTOM_OPENAI_API_KEY: "sk-custom-test-secret",
        CUSTOM_OPENAI_MODEL: "jpt/gpt-5.6-luna",
      });

      expect(url).toBe("https://api.vilao.ai/v1/chat/completions");
      expect(init.redirect).toBe("error");
      const headers = new Headers(init.headers);
      expect(headers.get("authorization")).toBe("Bearer sk-custom-test-secret");
      const sent = JSON.parse(String(init.body)) as Record<string, unknown>;
      expect(sent.model).toBe("jpt/gpt-5.6-luna");
    });

    it("buildUpstreamRequest resolves proxyllm endpoint, Bearer key, and pinned claude-sonnet-5-5 model", () => {
      const candidate: ProviderCandidate = {
        provider: "proxyllm",
        model: "claude-sonnet-5-5",
        score: 0.4,
      };
      const reqBody: ChatCompletionRequest = {
        model: "proxyllm:claude-sonnet-5-5",
        messages: [{ role: "user", content: "hi" }],
      };

      const { url, init } = buildUpstreamRequest(candidate, reqBody, {
        ...env,
        ...TEST_ENV_OVERRIDES,
        PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1/",
        PROXYLLM_API_KEY: "pxy-test-secret",
        PROXYLLM_MODEL: "claude-sonnet-5-5",
      });

      expect(url).toBe("https://api.proxyllm.eu/v1/chat/completions");
      expect(init.redirect).toBe("error");
      const headers = new Headers(init.headers);
      expect(headers.get("authorization")).toBe("Bearer pxy-test-secret");
      const sent = JSON.parse(String(init.body)) as Record<string, unknown>;
      expect(sent.model).toBe("claude-sonnet-5-5");
    });

    it("downgrades Groq response_format.json_schema.strict to false when optional properties are omitted from required, without mutating caller body or non-Groq requests", () => {
      const abstentionBody: ChatCompletionRequest = {
        model: "auto:fastest",
        messages: [{ role: "user", content: "extract invoice" }],
        response_format: {
          type: "json_schema",
          json_schema: {
            name: "extract",
            strict: true,
            schema: {
              type: "object",
              properties: {
                order_id: { type: ["string", "null"] },
                total_vnd: { type: ["integer", "null"] },
                abstain: { type: "boolean" },
                missing_fields: { type: "array", items: { type: "string" } },
              },
              required: ["abstain", "missing_fields"],
              additionalProperties: false,
            },
          },
        },
      };

      const groqReq = buildUpstreamRequest(
        { provider: "groq", model: "openai/gpt-oss-20b", score: 0.3 },
        abstentionBody,
        { ...env, ...TEST_ENV_OVERRIDES },
      );
      const groqSent = JSON.parse(String(groqReq.init.body)) as {
        response_format: { json_schema: { strict: boolean } };
      };
      expect(groqSent.response_format.json_schema.strict).toBe(false);
      // Caller input remains unmutated
      expect(
        (abstentionBody.response_format as { json_schema: { strict: boolean } })
          .json_schema.strict,
      ).toBe(true);

      // Non-Groq keeps strict: true untouched
      const geminiReq = buildUpstreamRequest(
        { provider: "gemini", model: "gemini-2.5-flash", score: 0.4 },
        abstentionBody,
        { ...env, ...TEST_ENV_OVERRIDES },
      );
      const geminiSent = JSON.parse(String(geminiReq.init.body)) as {
        response_format: { json_schema: { strict: boolean } };
      };
      expect(geminiSent.response_format.json_schema.strict).toBe(true);

      // Groq keeps strict: true when all properties are in required and additionalProperties: false
      const fullyStrictBody: ChatCompletionRequest = {
        model: "auto:fastest",
        messages: [{ role: "user", content: "extract" }],
        response_format: {
          type: "json_schema",
          json_schema: {
            name: "extract",
            strict: true,
            schema: {
              type: "object",
              properties: {
                abstain: { type: "boolean" },
              },
              required: ["abstain"],
              additionalProperties: false,
            },
          },
        },
      };
      const groqStrictReq = buildUpstreamRequest(
        { provider: "groq", model: "openai/gpt-oss-20b", score: 0.3 },
        fullyStrictBody,
        { ...env, ...TEST_ENV_OVERRIDES },
      );
      const groqStrictSent = JSON.parse(String(groqStrictReq.init.body)) as {
        response_format: { json_schema: { strict: boolean } };
      };
      expect(groqStrictSent.response_format.json_schema.strict).toBe(true);

      // Non-gpt-oss Groq models (e.g. qwen/qwen3.8-27b) downgrade strict: true -> false even on strict-compatible schemas
      const groqQwenReq = buildUpstreamRequest(
        { provider: "groq", model: "qwen/qwen3.8-27b", score: 0.3 },
        {
          ...fullyStrictBody,
          tools: [
            {
              type: "function",
              function: {
                name: "extract_fn",
                strict: true,
                parameters: {
                  type: "object",
                  properties: { abstain: { type: "boolean" } },
                  required: ["abstain"],
                  additionalProperties: false,
                },
              },
            },
          ],
        },
        { ...env, ...TEST_ENV_OVERRIDES },
      );
      const groqQwenSent = JSON.parse(String(groqQwenReq.init.body)) as {
        response_format: { json_schema: { strict: boolean } };
        tools: Array<{ function: { strict: boolean } }>;
      };
      expect(groqQwenSent.response_format.json_schema.strict).toBe(false);
      expect(groqQwenSent.tools[0].function.strict).toBe(false);
    });

    it("[I-1] hardens isStrictJsonSchemaCompatible against boolean subschemas, bad object/required shapes, and unsupported keywords, and downgrades Groq tools[].function.strict without mutating body.tools", () => {
      // Incompatible schemas rejected
      expect(isStrictJsonSchemaCompatible(true)).toBe(false);
      expect(isStrictJsonSchemaCompatible(false)).toBe(false);
      expect(isStrictJsonSchemaCompatible(null)).toBe(false);
      expect(isStrictJsonSchemaCompatible({ type: "array", items: false })).toBe(false);
      expect(
        isStrictJsonSchemaCompatible({
          type: "object",
          properties: { x: true },
          required: ["x"],
          additionalProperties: false,
        }),
      ).toBe(false);
      expect(isStrictJsonSchemaCompatible({ type: "object" })).toBe(false);
      expect(
        isStrictJsonSchemaCompatible({
          type: "object",
          properties: { a: { type: "string" } },
          required: ["a"],
          additionalProperties: { type: "string" },
        }),
      ).toBe(false);
      expect(
        isStrictJsonSchemaCompatible({
          type: "object",
          properties: "not-an-object",
          additionalProperties: false,
        }),
      ).toBe(false);
      expect(
        isStrictJsonSchemaCompatible({
          type: "object",
          properties: { a: { type: "string" } },
          required: ["a", "missing_in_props"],
          additionalProperties: false,
        }),
      ).toBe(false);
      expect(
        isStrictJsonSchemaCompatible({
          type: "object",
          properties: { a: { type: "string" } },
          required: [123],
          additionalProperties: false,
        }),
      ).toBe(false);
      expect(
        isStrictJsonSchemaCompatible({
          type: "object",
          properties: { a: { type: "string" } },
          required: ["a"],
          additionalProperties: false,
          patternProperties: { "^x-": { type: "string" } },
        }),
      ).toBe(false);
      expect(
        isStrictJsonSchemaCompatible({
          type: "object",
          properties: { a: { type: "string" } },
          required: ["a"],
          additionalProperties: false,
          unevaluatedProperties: false,
        }),
      ).toBe(false);
      expect(
        isStrictJsonSchemaCompatible({
          type: "object",
          properties: { a: { type: "string" } },
          required: ["a"],
          additionalProperties: false,
          $defs: {
            Sub: {
              type: "object",
              properties: { b: { type: "number" } },
            },
          },
        }),
      ).toBe(false);

      // Cyclic valid schema terminates cleanly via seen Set
      const cyclic: Record<string, unknown> = {
        type: "object",
        additionalProperties: false,
        required: ["next"],
      };
      cyclic.properties = { next: cyclic };
      expect(isStrictJsonSchemaCompatible(cyclic)).toBe(true);

      // Groq tools[].function.strict downgrade without mutating caller body.tools
      const toolsBody: ChatCompletionRequest = {
        model: "auto:fastest",
        messages: [{ role: "user", content: "call tools" }],
        tools: [
          {
            type: "function",
            function: {
              name: "search_orders",
              strict: true,
              parameters: {
                type: "object",
                properties: {
                  query: { type: "string" },
                  limit: { type: "integer" },
                },
                required: ["query"],
                additionalProperties: false,
              },
            },
          },
          {
            type: "function",
            function: {
              name: "ping_health",
              strict: true,
              parameters: {
                type: "object",
                properties: {
                  target: { type: "string" },
                },
                required: ["target"],
                additionalProperties: false,
              },
            },
          },
        ],
      };

      const groqToolReq = buildUpstreamRequest(
        { provider: "groq", model: "openai/gpt-oss-20b", score: 0.3 },
        toolsBody,
        { ...env, ...TEST_ENV_OVERRIDES },
      );
      const groqToolSent = JSON.parse(String(groqToolReq.init.body)) as {
        tools: Array<{ function: { name: string; strict: boolean } }>;
      };
      expect(groqToolSent.tools[0].function.strict).toBe(false);
      expect(groqToolSent.tools[1].function.strict).toBe(true);
      // Caller input remains unmutated
      expect(
        (toolsBody.tools![0] as { function: { strict: boolean } }).function
          .strict,
      ).toBe(true);

      // Non-Groq keeps tools[].function.strict: true untouched
      const geminiToolReq = buildUpstreamRequest(
        { provider: "gemini", model: "gemini-2.5-flash", score: 0.4 },
        toolsBody,
        { ...env, ...TEST_ENV_OVERRIDES },
      );
      const geminiToolSent = JSON.parse(String(geminiToolReq.init.body)) as {
        tools: Array<{ function: { strict: boolean } }>;
      };
      expect(geminiToolSent.tools[0].function.strict).toBe(true);
    });
  });

  describe("2. Non-streaming /v1/chat/completions, diagnostics, scopes & telemetry", () => {
    it("enforces 'chat' scope (403 route_forbidden) and returns diagnostics + waitUntil D1 telemetry on success", async () => {
      const embedOnly = await createTestVirtualKey({ scopes: ["embed"] });
      const forbiddenRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${embedOnly.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Hello" }],
          }),
        }),
      );
      expect(forbiddenRes.status).toBe(403);
      const forbiddenBody = (await forbiddenRes.json()) as {
        error: { code: string };
      };
      expect(forbiddenBody.error.code).toBe("route_forbidden");

      const chatKey = await createTestVirtualKey();
      const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        expect(String(input)).toBe(
          "https://api.groq.com/openai/v1/chat/completions",
        );
        expect(init?.redirect).toBe("error");
        return new Response(
          JSON.stringify({
            id: "chatcmpl-test-1",
            object: "chat.completion",
            created: 1796300000,
            model: "openai/gpt-oss-20b",
            choices: [
              {
                index: 0,
                message: { role: "assistant", content: "Xin chào!" },
                finish_reason: "stop",
              },
            ],
            usage: {
              prompt_tokens: 12,
              completion_tokens: 8,
              total_tokens: 20,
            },
          }),
          {
            status: 200,
            headers: { "Content-Type": "application/json" },
          },
        );
      });
      vi.stubGlobal("fetch", fetchMock);

      const res = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Hello" }],
            stream: false,
          }),
        }),
      );

      expect(res.status).toBe(200);
      expect(res.headers.get("x-gw-request-id")).toBeTruthy();
      expect(res.headers.get("x-gw-provider")).toBe("groq");
      expect(res.headers.get("x-gw-model-used")).toBe("openai/gpt-oss-20b");
      expect(res.headers.get("x-gw-cache-status")).toBe("MISS");
      const ttft = Number(res.headers.get("x-gw-ttft-ms"));
      expect(Number.isFinite(ttft) && ttft >= 0).toBe(true);

      const payload = (await res.json()) as {
        choices: Array<{ message: { content: string } }>;
        usage: { total_tokens: number };
      };
      expect(payload.choices[0].message.content).toBe("Xin chào!");
      expect(payload.usage.total_tokens).toBe(20);

      const logRow = await env.DB.prepare(
        "SELECT id, tenant_id, api_key_id, provider, model_used, cache_status, status_code, prompt_tokens, completion_tokens FROM request_logs WHERE id = ?1",
      )
        .bind(res.headers.get("x-gw-request-id"))
        .first<{
          id: string;
          tenant_id: string;
          api_key_id: string;
          provider: string;
          model_used: string;
          cache_status: string;
          status_code: number;
          prompt_tokens: number;
          completion_tokens: number;
        }>();
      expect(logRow).toEqual({
        id: res.headers.get("x-gw-request-id"),
        tenant_id: "ten_default",
        api_key_id: chatKey.id,
        provider: "groq",
        model_used: "openai/gpt-oss-20b",
        cache_status: "MISS",
        status_code: 200,
        prompt_tokens: 12,
        completion_tokens: 8,
      });

      const rollup = await env.DB.prepare(
        "SELECT provider, cache_status, req_count, error_count, sum_tokens FROM hourly_rollups LIMIT 1",
      ).first<{
        provider: string;
        cache_status: string;
        req_count: number;
        error_count: number;
        sum_tokens: number;
      }>();
      expect(rollup).toEqual({
        provider: "groq",
        cache_status: "MISS",
        req_count: 1,
        error_count: 0,
        sum_tokens: 20,
      });
    });

    it("supports Workers AI env.AI.run adapter for explicit workers-ai route", async () => {
      const chatKey = await createTestVirtualKey();
      const aiRun = vi.fn(async () => ({
        response: "Workers AI reply",
        usage: { prompt_tokens: 5, completion_tokens: 4, total_tokens: 9 },
      }));

      const res = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-No-Fallback": "true",
          },
          body: JSON.stringify({
            model: "workers-ai:@cf/meta/llama-3.1-8b-instruct",
            messages: [{ role: "user", content: "Hi" }],
          }),
        }),
        {
          CF_WORKERS_AI_CHAT_MODEL: "@cf/meta/llama-3.1-8b-instruct",
          AI: { run: aiRun } as unknown as Ai,
        },
      );

      expect(res.status).toBe(200);
      expect(res.headers.get("x-gw-provider")).toBe("workers-ai");
      expect(aiRun).toHaveBeenCalledTimes(1);
      const body = (await res.json()) as {
        object: string;
        choices: Array<{ message: { content: string } }>;
      };
      expect(body.object).toBe("chat.completion");
      expect(body.choices[0].message.content).toBe("Workers AI reply");
    });
  });

  describe("3. SSE UTF-8 & CRLF chunk boundaries + shared TTFT & per-chunk idle timers", () => {
    it("preserves split multi-byte UTF-8 Vietnamese text and split CRLF delimiters across chunks", async () => {
      const chatKey = await createTestVirtualKey();
      const encoder = new TextEncoder();
      const part1Bytes = encoder.encode(
        'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Xin chào "}}]}\r\n\r\n' +
          'data: {"id":"c2","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Việt Nam"}}]}\r\n\r\n' +
          "data: [DONE]\r\n\r\n",
      );

      // Slice right inside multi-byte UTF-8 ("à" in chào, "ệ" in Việt) AND inside \r\n\r\n
      const chàoIdx = part1Bytes.indexOf(0xc3); // first byte of 'à'
      const crlfIdx = part1Bytes.indexOf(0x0d); // first \r in \r\n\r\n
      const cutPoints = [
        chàoIdx + 1, // split mid-UTF8 'à'
        crlfIdx + 1, // split after \r before \n\r\n
        crlfIdx + 3, // split after \r\n\r before \n
        part1Bytes.length - 5,
      ].sort((a, b) => a - b);

      const slices: Uint8Array[] = [];
      let prev = 0;
      for (const pt of cutPoints) {
        slices.push(part1Bytes.slice(prev, pt));
        prev = pt;
      }
      slices.push(part1Bytes.slice(prev));

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              for (const slice of slices) {
                controller.enqueue(slice);
              }
              controller.close();
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      const { res, text } = await callWorkerStream(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Greet" }],
            stream: true,
          }),
        }),
      );

      expect(res.status).toBe(200);
      expect(res.headers.get("content-type")).toContain("text/event-stream");
      expect(text).not.toContain("\uFFFD");
      expect(text).toContain("Xin chào ");
      expect(text).toContain("Việt Nam");
      expect(text).toContain("data: [DONE]");
    });

    it("uses ONE shared TTFT timer across headers + first byte and fails over on post-header stall", async () => {
      const chatKey = await createTestVirtualKey();
      let attempt = 0;
      const startMs = Date.now();

      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
          attempt++;
          if (attempt === 1) {
            expect(String(input)).toContain("api.groq.com");
            // Headers arrive after 130ms (within ttftTimeoutMs=220ms), then body stalls forever
            await new Promise((r) => setTimeout(r, 130));
            const stallingStream = new ReadableStream<Uint8Array>({
              start(controller) {
                init?.signal?.addEventListener("abort", () => {
                  try {
                    controller.error(new Error("aborted"));
                  } catch {
                    // ignore
                  }
                });
              },
            });
            return new Response(stallingStream, {
              status: 200,
              headers: { "Content-Type": "text/event-stream" },
            });
          }

          // Candidate #2 succeeds immediately
          const encoder = new TextEncoder();
          const okStream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(
                encoder.encode(
                  'data: {"id":"ok","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Recovered"}}]}\n\ndata: [DONE]\n\n',
                ),
              );
              controller.close();
            },
          });
          return new Response(okStream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      const { res, text } = await callWorkerStream(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Stream failover" }],
            stream: true,
          }),
        }),
        { TTFT_TIMEOUT_MS: "220", IDLE_CHUNK_TIMEOUT_MS: "400" },
      );

      const elapsedMs = Date.now() - startMs;
      expect(res.status).toBe(200);
      expect(attempt).toBe(2);
      expect(res.headers.get("x-gw-provider")).toBe("mistral");
      expect(text).toContain("Recovered");
      expect(text).toContain("data: [DONE]");
      // Shared timer should fire at ~220ms total, NOT 130ms + 220ms = 350ms+
      expect(elapsedMs).toBeLessThan(335);

      const groqHealth = await env.DB.prepare(
        "SELECT consecutive_failures, last_error_code FROM provider_health WHERE provider = 'groq'",
      ).first<{ consecutive_failures: number; last_error_code: string | null }>();
      expect(groqHealth).toEqual({
        consecutive_failures: 1,
        last_error_code: "upstream_timeout",
      });
    });

    it("does NOT abort a healthy stream whose total duration exceeds ttftTimeoutMs when each chunk gap < idleChunkTimeoutMs", async () => {
      const encoder = new TextEncoder();
      const candidates: ProviderCandidate[] = [
        { provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 },
      ];

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            async start(controller) {
              // First chunk at 40ms (< 150ms TTFT)
              await new Promise((r) => setTimeout(r, 40));
              controller.enqueue(
                encoder.encode(
                  'data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"A"}}]}\n\n',
                ),
              );
              // Two more chunks each spaced 95ms apart: total ~230ms > 150ms TTFT,
              // but every chunk pause (95ms) < 250ms idleChunkTimeoutMs!
              await new Promise((r) => setTimeout(r, 95));
              controller.enqueue(
                encoder.encode(
                  'data: {"id":"2","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"B"}}]}\n\n',
                ),
              );
              await new Promise((r) => setTimeout(r, 95));
              controller.enqueue(
                encoder.encode(
                  'data: {"id":"3","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"C"}}]}\n\ndata: [DONE]\n\n',
                ),
              );
              controller.close();
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      let completedOk = false;
      const res = await executeWithFailover(
        candidates,
        {
          model: "auto:fastest",
          messages: [{ role: "user", content: "slow steady" }],
          stream: true,
        },
        { ...env, ...TEST_ENV_OVERRIDES },
        {
          ttftTimeoutMs: 150,
          idleChunkTimeoutMs: 250,
          onComplete: (meta) => {
            completedOk = meta.ok;
          },
        },
      );

      const text = await res.text();
      expect(res.status).toBe(200);
      expect(text).toContain('"content":"A"');
      expect(text).toContain('"content":"B"');
      expect(text).toContain('"content":"C"');
      expect(text).toContain("data: [DONE]");
      expect(completedOk).toBe(true);
    });
  });

  describe("4. Failover & Secret Redaction", () => {
    it("fails over on 429/502 and succeeds on Candidate #2 without leaking secrets", async () => {
      const chatKey = await createTestVirtualKey();
      let calls = 0;

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          calls++;
          if (calls === 1) {
            return new Response("upstream error Bearer gsk_SECRET_LEAK", {
              status: 429,
              headers: { "Retry-After": "90" },
            });
          }
          return new Response(
            JSON.stringify({
              id: "chatcmpl-failover",
              object: "chat.completion",
              created: 1796300000,
              model: "mistral-small-latest",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Fallback worked" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 4, completion_tokens: 3, total_tokens: 7 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      const res = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Test failover" }],
          }),
        }),
      );

      expect(res.status).toBe(200);
      expect(calls).toBe(2);
      expect(res.headers.get("x-gw-provider")).toBe("mistral");
      const data = (await res.json()) as {
        choices: Array<{ message: { content: string } }>;
      };
      expect(data.choices[0].message.content).toBe("Fallback worked");
    });

    it("returns 502 all_providers_failed (max 4 attempts) and never leaks gsk_SECRET_LEAK in response or request_logs", async () => {
      const chatKey = await createTestVirtualKey();
      let calls = 0;

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          calls++;
          return new Response(
            `upstream failed with Bearer gsk_SECRET_LEAK attempt=${calls}`,
            { status: 502 },
          );
        }),
      );

      const res = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:smart",
            messages: [{ role: "user", content: "All fail" }],
          }),
        }),
      );

      expect(res.status).toBe(502);
      expect(calls).toBe(4); // initial + max 3 failovers
      const rawText = await res.text();
      expect(rawText).not.toContain("gsk_SECRET_LEAK");
      const parsed = JSON.parse(rawText) as {
        error: { code: string; request_id: string };
      };
      expect(parsed.error.code).toBe("all_providers_failed");

      const logRows = await env.DB.prepare(
        "SELECT id, status_code, error_code FROM request_logs",
      ).all<{ id: string; status_code: number; error_code: string | null }>();
      expect(logRows.results.length).toBe(1);
      expect(logRows.results[0].status_code).toBe(502);
      expect(logRows.results[0].error_code).toBe("all_providers_failed");
      expect(JSON.stringify(logRows.results)).not.toContain("gsk_SECRET_LEAK");
    });
  });

  describe("5. Control Plane: GET /v1/models, GET /admin/overview & GET /admin/logs", () => {
    it("GET /v1/models returns virtual routes + active CLOSED/HALF_OPEN providers", async () => {
      const chatKey = await createTestVirtualKey();
      // Mark mistral OPEN in the future so it is omitted from active provider models
      const futureSec = Math.floor(Date.now() / 1000) + 300;
      await env.DB.prepare(
        `INSERT INTO provider_health (
           provider, circuit_state, ewma_ttft_ms, consecutive_failures,
           cooldown_until, daily_requests, daily_tokens, quota_day, last_error_code, updated_at
         ) VALUES ('mistral', 'OPEN', 500, 3, ?1, 0, 0, '2026-12-03', 'http_502', ?2)`,
      )
        .bind(futureSec, futureSec - 300)
        .run();

      const res = await callWorker(
        new Request("http://gateway.local/v1/models", {
          method: "GET",
          headers: { Authorization: `Bearer ${chatKey.rawKey}` },
        }),
      );
      expect(res.status).toBe(200);
      const body = (await res.json()) as {
        object: string;
        data: Array<{ id: string; owned_by: string }>;
      };
      expect(body.object).toBe("list");
      const ids = body.data.map((m) => m.id);
      expect(ids).toContain("auto:fastest");
      expect(ids).toContain("auto:smart");
      expect(ids).toContain("auto:quota");
      expect(ids).toContain("auto:distilled");
      expect(ids.some((id) => id.startsWith("groq:"))).toBe(true);
      expect(ids.some((id) => id.startsWith("mistral:"))).toBe(false);
    });

    it("GET /v1/models enforces atomic RPM rate limits", async () => {
      const fixedNowMs = Date.parse("2026-12-03T12:00:10.000Z");
      const nowSpy = vi.spyOn(Date, "now").mockReturnValue(fixedNowMs);
      try {
        const burstKey = await createTestVirtualKey({ rpm_limit: 2, rpd_limit: 100 });
        const reqFactory = () =>
          callWorker(
            new Request("http://gateway.local/v1/models", {
              method: "GET",
              headers: { Authorization: `Bearer ${burstKey.rawKey}` },
            }),
          );

        const responses = await Promise.all([reqFactory(), reqFactory(), reqFactory(), reqFactory()]);
        const statuses = responses.map((r) => r.status);
        expect(statuses.filter((s) => s === 200)).toHaveLength(2);
        expect(statuses.filter((s) => s === 429)).toHaveLength(2);
      } finally {
        nowSpy.mockRestore();
      }
    });

    it("GET /admin/overview & GET /admin/logs return 24h rollups, p50/p95 TTFT, provider health, and filtered logs", async () => {
      const nowSec = Math.floor(Date.now() / 1000);
      await env.DB.batch([
        env.DB.prepare(
          `INSERT INTO request_logs (
             id, tenant_id, api_key_id, route_mode, provider, model_used,
             cache_status, status_code, error_code, ttft_ms, total_ms,
             prompt_tokens, completion_tokens, estimated_cost_usd, created_at
           ) VALUES
             ('req-1', 'ten_default', 'key_1', 'auto:fastest', 'groq', 'openai/gpt-oss-20b', 'MISS', 200, NULL, 100, 150, 10, 5, 0.0, ?1),
             ('req-2', 'ten_default', 'key_1', 'auto:fastest', 'groq', 'openai/gpt-oss-20b', 'HIT-L1', 200, NULL, 20, 25, 10, 5, 0.0, ?2),
             ('req-3', 'ten_other', 'key_2', 'auto:smart', 'gemini', 'gemini-3.5-flash-lite', 'MISS', 502, 'all_providers_failed', NULL, 200, 0, 0, 0.0, ?3)`,
        ).bind(nowSec - 120, nowSec - 60, nowSec - 30),
        env.DB.prepare(
          `INSERT INTO provider_health (
             provider, circuit_state, ewma_ttft_ms, consecutive_failures,
             cooldown_until, daily_requests, daily_tokens, quota_day, last_error_code, updated_at
           ) VALUES ('groq', 'CLOSED', 180.5, 0, 0, 2, 30, ?1, NULL, ?2)`,
        ).bind(new Date(nowSec * 1000).toISOString().slice(0, 10), nowSec),
      ]);

      const overviewRes = await callWorker(
        new Request("http://gateway.local/admin/overview", {
          method: "GET",
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        }),
      );
      expect(overviewRes.status).toBe(200);
      const overview = (await overviewRes.json()) as {
        total_requests: number;
        error_count: number;
        cache: { hit_l1: number; hit_l2: number; miss: number; hit_rate: number };
        latency_ms: { p50_ttft_ms: number; p95_ttft_ms: number };
        providers: Array<{ provider: string; circuit_state: string }>;
      };
      expect(overview.total_requests).toBe(3);
      expect(overview.error_count).toBe(1);
      expect(overview.cache.hit_l1).toBe(1);
      expect(overview.cache.miss).toBe(2);
      expect(overview.cache.hit_rate).toBeCloseTo(1 / 3, 5);
      expect(overview.latency_ms.p50_ttft_ms).toBe(20);
      expect(overview.latency_ms.p95_ttft_ms).toBe(100);
      expect(overview.providers.find((p) => p.provider === "groq")?.circuit_state).toBe(
        "CLOSED",
      );

      const logsRes = await callWorker(
        new Request(
          "http://gateway.local/admin/logs?tenant_id=ten_default&provider=groq&status_code=200&limit=10",
          {
            method: "GET",
            headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
          },
        ),
      );
      expect(logsRes.status).toBe(200);
      const logsBody = (await logsRes.json()) as {
        logs: Array<{ id: string; tenant_id: string; provider: string }>;
      };
      expect(logsBody.logs.length).toBe(2);
      expect(logsBody.logs[0].id).toBe("req-2");
      expect(logsBody.logs[1].id).toBe("req-1");

      const cappedRes = await callWorker(
        new Request("http://gateway.local/admin/logs?limit=250", {
          method: "GET",
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        }),
      );
      expect(cappedRes.status).toBe(200);
      const cappedBody = (await cappedRes.json()) as { limit: number };
      expect(cappedBody.limit).toBe(100);

      const badStatusRes = await callWorker(
        new Request("http://gateway.local/admin/logs?status_code=abc", {
          method: "GET",
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        }),
      );
      expect(badStatusRes.status).toBe(400);
    });
  });

  describe("6. Mid-stream idle timeout, non-429 4xx guard & Workers AI streaming", () => {
    it("emits clean error SSE + [DONE] on mid-stream idle timeout without leaking secrets", async () => {
      const encoder = new TextEncoder();
      const candidates: ProviderCandidate[] = [
        { provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 },
      ];

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(
                encoder.encode(
                  'data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Part1"}}]}\n\n',
                ),
              );
              // Never sends second chunk or closes -> triggers idleChunkTimeoutMs
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      let recordedErrorCode: string | null = null;
      let recordedOk = true;
      const res = await executeWithFailover(
        candidates,
        {
          model: "auto:fastest",
          messages: [{ role: "user", content: "mid stream stall" }],
          stream: true,
        },
        { ...env, ...TEST_ENV_OVERRIDES },
        {
          ttftTimeoutMs: 100,
          idleChunkTimeoutMs: 60,
          onComplete: (meta) => {
            recordedOk = meta.ok;
            recordedErrorCode = meta.errorCode;
          },
        },
      );

      const text = await res.text();
      expect(res.status).toBe(200);
      expect(text).toContain('"content":"Part1"');
      expect(text).toContain('"code":"upstream_timeout"');
      expect(text).toContain("data: [DONE]");
      expect(text).not.toContain("gsk_SECRET_LEAK");
      expect(recordedOk).toBe(false);
      expect(recordedErrorCode).toBe("upstream_timeout");
    });

    it("does not failover on non-429 4xx and returns 504 upstream_timeout on single-candidate TTFT timeout", async () => {
      const chatKey = await createTestVirtualKey();
      let calls = 0;

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          calls++;
          return new Response("bad payload Bearer gsk_SECRET_LEAK", {
            status: 400,
          });
        }),
      );

      const badReqRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "400 test" }],
          }),
        }),
      );
      expect(badReqRes.status).toBe(400);
      expect(calls).toBe(1);
      expect(await badReqRes.text()).not.toContain("gsk_SECRET_LEAK");

      vi.stubGlobal(
        "fetch",
        vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
          return new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () =>
              reject(new Error("ttft_timeout")),
            );
          });
        }),
      );

      const timeoutRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-No-Fallback": "true",
          },
          body: JSON.stringify({
            model: "groq:openai/gpt-oss-20b",
            messages: [{ role: "user", content: "single timeout" }],
          }),
        }),
        { TTFT_TIMEOUT_MS: "50" },
      );
      expect(timeoutRes.status).toBe(504);
      const timeoutBody = (await timeoutRes.json()) as {
        error: { code: string };
      };
      expect(timeoutBody.error.code).toBe("upstream_timeout");
    });

    it("applies 15s TTFT floor per attempt for proxyllm when ttftTimeoutMs >= 1000 without affecting fast unit-test budgets", async () => {
      const delays: number[] = [];
      const realSetTimeout = globalThis.setTimeout;
      const setTimeoutSpy = vi.spyOn(globalThis, "setTimeout").mockImplementation(((
        cb: (...args: unknown[]) => void,
        delay?: number,
        ...args: unknown[]
      ) => {
        if (typeof delay === "number") {
          delays.push(delay);
        }
        return realSetTimeout(cb, delay, ...args);
      }) as typeof setTimeout);

      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url.includes("api.groq.com")) {
            return new Response("rate limited", { status: 429 });
          }
          return new Response(
            JSON.stringify({
              id: "chatcmpl-proxyllm-ok",
              object: "chat.completion",
              created: 1796300010,
              model: "claude-sonnet-5-5",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "proxyllm-ok" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      const testEnv: Env = {
        ...env,
        ...TEST_ENV_OVERRIDES,
        PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1",
        PROXYLLM_API_KEY: "pxy-test-secret",
        PROXYLLM_MODEL: "claude-sonnet-5-5",
      };
      const candidates: ProviderCandidate[] = [
        { provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 },
        { provider: "proxyllm", model: "claude-sonnet-5-5", score: 1.5 },
      ];
      const reqBody: ChatCompletionRequest = {
        model: "auto:fastest",
        messages: [{ role: "user", content: "proxyllm timeout floor check" }],
        stream: false,
      };

      try {
        const prodRes = await executeWithFailover(
          candidates,
          reqBody,
          testEnv,
          {
            ttftTimeoutMs: 8000,
            idleChunkTimeoutMs: 10000,
            requestId: "req-proxy-floor-1",
            routeMode: "auto:fastest",
            cacheStatus: "MISS",
            onComplete: () => {},
          },
        );
        expect(prodRes.status).toBe(200);
        expect(prodRes.headers.get("x-gw-provider")).toBe("proxyllm");
        expect(delays).toContain(8000);
        expect(delays).toContain(15000);

        delays.length = 0;
        const fastRes = await executeWithFailover(
          [{ provider: "proxyllm", model: "claude-sonnet-5-5", score: 1.5 }],
          reqBody,
          testEnv,
          {
            ttftTimeoutMs: 500,
            idleChunkTimeoutMs: 500,
            requestId: "req-proxy-floor-2",
            routeMode: "explicit",
            cacheStatus: "BYPASS",
            onComplete: () => {},
          },
        );
        expect(fastRes.status).toBe(200);
        expect(delays).toContain(500);
        expect(delays).not.toContain(15000);
      } finally {
        setTimeoutSpy.mockRestore();
      }
    });

    it("normalizes Workers AI streaming chunks into OpenAI chat.completion.chunk SSE", async () => {
      const chatKey = await createTestVirtualKey();
      const encoder = new TextEncoder();
      const aiRun = vi.fn(async () => {
        return new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(encoder.encode('data: {"response":"Xin "}\n\n'));
            controller.enqueue(encoder.encode('data: {"response":"chào"}\n\n'));
            controller.close();
          },
        });
      });

      const { res, text } = await callWorkerStream(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-No-Fallback": "true",
          },
          body: JSON.stringify({
            model: "workers-ai:@cf/meta/llama-3.1-8b-instruct",
            messages: [{ role: "user", content: "Stream Workers AI" }],
            stream: true,
          }),
        }),
        {
          CF_WORKERS_AI_CHAT_MODEL: "@cf/meta/llama-3.1-8b-instruct",
          AI: { run: aiRun } as unknown as Ai,
        },
      );

      expect(res.status).toBe(200);
      expect(res.headers.get("x-gw-provider")).toBe("workers-ai");
      expect(text).toContain('"object":"chat.completion.chunk"');
      expect(text).toContain('"content":"Xin "');
      expect(text).toContain('"content":"chào"');
      expect(text).toContain("data: [DONE]");
    });

    it("does not trip global provider circuit breaker on 3 consecutive 400/422 client rejections while still writing 400 audit logs", async () => {
      const chatKey = await createTestVirtualKey();
      let reqIdx = 0;

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          reqIdx++;
          const status = reqIdx === 2 ? 422 : 400;
          return new Response(JSON.stringify({ error: "bad payload" }), {
            status,
            headers: { "Content-Type": "application/json" },
          });
        }),
      );

      for (let i = 0; i < 3; i++) {
        const res = await callWorker(
          new Request("http://gateway.local/v1/chat/completions", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${chatKey.rawKey}`,
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              model: "auto:fastest",
              messages: [{ role: "user", content: `bad client req ${i}` }],
            }),
          }),
        );
        expect(res.status).toBe(400);
        const errBody = (await res.json()) as { error: { code: string } };
        expect(errBody.error.code).toBe("invalid_request");
      }

      // provider_health must remain healthy (no row or CLOSED with consecutive_failures=0)
      const groqHealth = await env.DB.prepare(
        "SELECT circuit_state, consecutive_failures FROM provider_health WHERE provider = 'groq'",
      ).first<{ circuit_state: string; consecutive_failures: number }>();
      expect(groqHealth?.circuit_state ?? "CLOSED").toBe("CLOSED");
      expect(groqHealth?.consecutive_failures ?? 0).toBe(0);

      // Audit logs and hourly_rollups must still record the 3 client 400 failures
      const logCount = await env.DB.prepare(
        "SELECT COUNT(*) AS cnt FROM request_logs WHERE provider = 'groq' AND status_code = 400 AND error_code = 'invalid_request'",
      ).first<{ cnt: number }>();
      expect(logCount?.cnt).toBe(3);

      const rollup = await env.DB.prepare(
        "SELECT req_count, error_count FROM hourly_rollups WHERE provider = 'groq' AND cache_status = 'MISS'",
      ).first<{ req_count: number; error_count: number }>();
      expect(rollup).toEqual({ req_count: 3, error_count: 3 });
    });

    it("non-streaming mid-body idle timeout cancels upstream reader and returns 504 upstream_timeout on single candidate", async () => {
      const chatKey = await createTestVirtualKey();
      let upstreamReaderCancelled = false;

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(new TextEncoder().encode('{"id":"partial"'));
              // Never sends remaining JSON bytes -> triggers idle_chunk_timeout
            },
            cancel() {
              upstreamReaderCancelled = true;
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }),
      );

      const res = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-No-Fallback": "true",
          },
          body: JSON.stringify({
            model: "groq:openai/gpt-oss-20b",
            messages: [{ role: "user", content: "non-stream mid-body timeout" }],
            stream: false,
          }),
        }),
        { TTFT_TIMEOUT_MS: "200", IDLE_CHUNK_TIMEOUT_MS: "50" },
      );

      expect(res.status).toBe(504);
      const body = (await res.json()) as { error: { code: string } };
      expect(body.error.code).toBe("upstream_timeout");
      expect(upstreamReaderCancelled).toBe(true);
    });

    it("client cancelling an active SSE stream closes cleanly without error telemetry or TypeError", async () => {
      const encoder = new TextEncoder();
      const candidates: ProviderCandidate[] = [
        { provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 },
      ];
      let upstreamCancelled = false;

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(
                encoder.encode(
                  'data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n',
                ),
              );
              // Keep stream open waiting for more chunks
            },
            cancel() {
              upstreamCancelled = true;
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      const telemetryCalls: Array<{ ok: boolean; errorCode: string | null }> = [];
      const res = await executeWithFailover(
        candidates,
        {
          model: "auto:fastest",
          messages: [{ role: "user", content: "client cancel" }],
          stream: true,
        },
        { ...env, ...TEST_ENV_OVERRIDES },
        {
          ttftTimeoutMs: 200,
          idleChunkTimeoutMs: 500,
          onComplete: (meta) => {
            telemetryCalls.push({ ok: meta.ok, errorCode: meta.errorCode });
          },
        },
      );

      expect(res.status).toBe(200);
      const reader = res.body!.getReader();
      const firstRead = await reader.read();
      expect(firstRead.done).toBe(false);

      // Client cancels mid-stream while downstream reader is awaiting next chunk
      await reader.cancel("client aborted");
      await new Promise((r) => setTimeout(r, 50));

      expect(upstreamCancelled).toBe(true);
      expect(telemetryCalls).toEqual([{ ok: true, errorCode: null }]);
    });

    it("unifies live Workers AI hybrid SSE chunks and trailing usage-only frame into strict OpenAI chunks", async () => {
      const encoder = new TextEncoder();
      const candidates: ProviderCandidate[] = [
        {
          provider: "workers-ai",
          model: "@cf/meta/llama-3.1-8b-instruct-fast",
          score: 0.3,
        },
      ];

      const aiStream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode(
              'data: {"id":"chatcmpl-upstream-id","object":"chat.completion.chunk","created":1796311155,"model":"@cf/meta/llama-3.1-8b-fast-v2","choices":[{"index":0,"delta":{"content":"2+2"},"finish_reason":null}],"response":"2+2","p":"abc123"}\n\n',
            ),
          );
          controller.enqueue(
            encoder.encode(
              'data: {"id":"chatcmpl-upstream-id","object":"chat.completion.chunk","created":1796311155,"model":"@cf/meta/llama-3.1-8b-fast-v2","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
            ),
          );
          controller.enqueue(
            encoder.encode(
              'data: {"response":"","p":"tail","usage":{"prompt_tokens":54,"completion_tokens":8,"total_tokens":62}}\n\n',
            ),
          );
          controller.enqueue(encoder.encode("data: [DONE]\n\n"));
          controller.close();
        },
      });

      const recordedTelemetry: Array<{
        ok: boolean;
        promptTokens: number;
        completionTokens: number;
      }> = [];
      const res = await executeWithFailover(
        candidates,
        {
          model: "workers-ai:@cf/meta/llama-3.1-8b-instruct-fast",
          messages: [{ role: "user", content: "2+2" }],
          stream: true,
        },
        {
          ...env,
          ...TEST_ENV_OVERRIDES,
          AI: {
            run: vi.fn(async () => aiStream),
          } as unknown as Ai,
        },
        {
          requestId: "req-wai-hybrid-1",
          ttftTimeoutMs: 500,
          idleChunkTimeoutMs: 500,
          onComplete: (meta) => recordedTelemetry.push(meta),
        },
      );

      expect(res.status).toBe(200);
      const rawText = await res.text();
      const dataPayloads = rawText
        .split("\n\n")
        .map((line) => line.trim())
        .filter((line) => line.startsWith("data:") && line !== "data: [DONE]")
        .map((line) => JSON.parse(line.slice(5).trim()) as Record<string, unknown>);

      expect(dataPayloads).toHaveLength(3);
      for (const frame of dataPayloads) {
        expect(frame.id).toBe("chatcmpl-req-wai-hybrid-1");
        expect(frame.model).toBe("@cf/meta/llama-3.1-8b-instruct-fast");
        expect(frame).not.toHaveProperty("response");
        expect(frame).not.toHaveProperty("p");
      }
      expect(dataPayloads[1].choices).toEqual([
        { index: 0, delta: {}, finish_reason: "stop" },
      ]);
      // Trailing usage chunk must have empty choices instead of emitting finish_reason: null after stop
      expect(dataPayloads[2].choices).toEqual([]);
      expect(dataPayloads[2].usage).toEqual({
        prompt_tokens: 54,
        completion_tokens: 8,
        total_tokens: 62,
      });
      expect(rawText.endsWith("data: [DONE]\n\n")).toBe(true);
      expect(recordedTelemetry[0]).toMatchObject({
        ok: true,
        promptTokens: 54,
        completionTokens: 8,
      });
    });
  });

  describe("7. Hardening regressions (I-1, I-2, I-4, I-5, I-8, I-9) & provider/SSE coverage", () => {
    it("I-1 & 413 & 402 E2E: /v1/chat/completions enforces recursion depth (400), max payload bytes (413), and unsampled budget (402)", async () => {
      const chatKey = await createTestVirtualKey();

      // 413 payload_too_large E2E
      const tooLargeRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "x".repeat(500) }],
          }),
        }),
        { MAX_REQUEST_BYTES: "128" },
      );
      expect(tooLargeRes.status).toBe(413);
      expect(((await tooLargeRes.json()) as { error: { code: string } }).error.code).toBe(
        "payload_too_large",
      );

      // I-1 E2E: > 32 nested payload in messages returns 400 invalid_request (never 500)
      let deepObj: unknown = "leaf";
      for (let i = 0; i < 35; i++) {
        deepObj = { nested: deepObj };
      }
      const deepRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: deepObj }],
          }),
        }),
      );
      expect(deepRes.status).toBe(400);
      expect(((await deepRes.json()) as { error: { code: string } }).error.code).toBe(
        "invalid_request",
      );

      // I-5 E2E: DETAIL_LOG_SAMPLE_RATE=0 still enforces daily_budget_usd via rate_limit_windows 'cost'
      await env.DB.prepare(
        `INSERT OR REPLACE INTO tenants (id, name, plan, privacy_mode, daily_budget_usd, is_active, created_at)
         VALUES ('ten_budget_e2e', 'Budget E2E', 'free', 'standard', 0.00001, 1, 0)`,
      ).run();
      const budgetKeyRes = await callWorker(
        new Request("http://gateway.local/admin/keys", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            name: "budget-e2e-key",
            tenant_id: "ten_budget_e2e",
            scopes: ["chat"],
            allowed_routes: ["auto:fastest"],
            rpm_limit: 50,
            rpd_limit: 500,
          }),
        }),
      );
      expect(budgetKeyRes.status).toBe(201);
      const budgetKey = (await budgetKeyRes.json()) as { raw_key: string };

      vi.stubGlobal(
        "fetch",
        vi.fn(async () =>
          new Response(
            JSON.stringify({
              id: "chatcmpl-cost-1",
              object: "chat.completion",
              created: 1796300000,
              model: "openai/gpt-oss-20b",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Cost recorded!" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 100, completion_tokens: 100, total_tokens: 200 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        ),
      );

      const firstOk = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${budgetKey.raw_key}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Charge shadow budget" }],
          }),
        }),
        { DETAIL_LOG_SAMPLE_RATE: "0" },
      );
      expect(firstOk.status).toBe(200);

      // Verify request_logs has 0 rows for ten_budget_e2e while cost window blocked 2nd request with 402
      const logCount = await env.DB.prepare(
        "SELECT COUNT(*) AS cnt FROM request_logs WHERE tenant_id = 'ten_budget_e2e'",
      ).first<{ cnt: number }>();
      expect(logCount?.cnt).toBe(0);

      const secondBlocked = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${budgetKey.raw_key}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Should hit 402" }],
          }),
        }),
        { DETAIL_LOG_SAMPLE_RATE: "0" },
      );
      expect(secondBlocked.status).toBe(402);
      expect(((await secondBlocked.json()) as { error: { code: string } }).error.code).toBe(
        "budget_exceeded",
      );
    });

    it("I-2: aborts SSE stream exceeding MAX_SSE_BUFFER_BYTES (1 MiB) cleanly with upstream_stream_error", async () => {
      const encoder = new TextEncoder();
      const candidates: ProviderCandidate[] = [
        { provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 },
      ];
      let upstreamCancelled = false;

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              // Single huge unframed chunk (> 1 MiB without \n\n)
              controller.enqueue(encoder.encode("data: " + "a".repeat(MAX_SSE_BUFFER_BYTES + 64)));
            },
            cancel() {
              upstreamCancelled = true;
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      let telemetryMeta: { ok: boolean; errorCode: string | null; statusCode: number } | null = null;
      const res = await executeWithFailover(
        candidates,
        {
          model: "auto:fastest",
          messages: [{ role: "user", content: "overflow sse" }],
          stream: true,
        },
        { ...env, ...TEST_ENV_OVERRIDES },
        {
          ttftTimeoutMs: 500,
          idleChunkTimeoutMs: 500,
          onComplete: (meta) => {
            telemetryMeta = {
              ok: meta.ok,
              errorCode: meta.errorCode,
              statusCode: meta.statusCode,
            };
          },
        },
      );

      const text = await res.text();
      expect(res.status).toBe(200);
      expect(upstreamCancelled).toBe(true);
      expect(text).toContain('"code":"upstream_stream_error"');
      expect(text).toContain("data: [DONE]");
      expect(telemetryMeta).toEqual({
        ok: false,
        errorCode: "upstream_stream_error",
        statusCode: 502,
      });
    });

    it("I-4: prevents streaming TPM bypass (including >32KB stream & early cancel) and injects stream_options.include_usage", async () => {
      const chatKey = await createTestVirtualKey({ tpm_limit: 5000 });
      const encoder = new TextEncoder();
      let seenOutboundBody: Record<string, unknown> = {};

      // > 32 KB SSE stream with NO upstream usage frame -> must still record prompt + completion TPM tokens
      const bigDelta = "x".repeat(20000);
      vi.stubGlobal(
        "fetch",
        vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
          seenOutboundBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(
                encoder.encode(
                  `data: {"id":"s1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":${JSON.stringify(bigDelta)}}}]}\n\n`,
                ),
              );
              controller.enqueue(
                encoder.encode(
                  `data: {"id":"s2","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":${JSON.stringify(bigDelta)}}}]}\n\ndata: [DONE]\n\n`,
                ),
              );
              controller.close();
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      const { res } = await callWorkerStream(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Stream 40k chars without usage" }],
            stream: true,
          }),
        }),
      );
      expect(res.status).toBe(200);
      expect(seenOutboundBody.stream_options).toEqual({ include_usage: true });

      const tpmRow = await env.DB.prepare(
        "SELECT count FROM rate_limit_windows WHERE scope_key LIKE ?1 AND window_type = 'tpm'",
      )
        .bind(`tpm:${chatKey.id}:%`)
        .first<{ count: number }>();
      // 40000 chars / 4 = 10000 completion tokens + prompt tokens -> > 5000 tpm_limit
      expect(tpmRow?.count).toBeGreaterThan(5000);

      // Next request must be rejected with 429 TPM exceeded
      const blockedRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Blocked by streaming TPM" }],
          }),
        }),
      );
      expect(blockedRes.status).toBe(429);

      // Early client cancel without usage also records fallback tokens
      const cancelTelemetry: Array<{ ok: boolean; promptTokens: number; completionTokens: number }> = [];
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(
                encoder.encode(
                  'data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Partial output"}}]}\n\n',
                ),
              );
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );
      const cancelRes = await executeWithFailover(
        [{ provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 }],
        {
          model: "auto:fastest",
          messages: [{ role: "user", content: "Cancel early test" }],
          stream: true,
        },
        { ...env, ...TEST_ENV_OVERRIDES },
        {
          ttftTimeoutMs: 200,
          idleChunkTimeoutMs: 500,
          onComplete: (m) =>
            cancelTelemetry.push({
              ok: m.ok,
              promptTokens: m.promptTokens,
              completionTokens: m.completionTokens,
            }),
        },
      );
      const reader = cancelRes.body!.getReader();
      await reader.read();
      await reader.cancel();
      await new Promise((r) => setTimeout(r, 50));
      expect(cancelTelemetry[0]?.ok).toBe(true);
      expect(cancelTelemetry[0]?.promptTokens).toBeGreaterThan(0);
      expect(cancelTelemetry[0]?.completionTokens).toBeGreaterThan(0);
    });

    it("I-8 & I-9: rejects non-printable/whitespace explicit models, guards diagnosticHeaders before onComplete/stream, and fails over on HTTP 200 error/non-object JSON", async () => {
      const chatKey = await createTestVirtualKey();
      for (const badModel of ["groq:bad\nmodel", "groq:bad model", "groq:môdel"]) {
        const res = await callWorker(
          new Request("http://gateway.local/v1/chat/completions", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${chatKey.rawKey}`,
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              model: badModel,
              messages: [{ role: "user", content: "hi" }],
            }),
          }),
        );
        expect(res.status).toBe(400);
        expect(((await res.json()) as { error: { code: string } }).error.code).toBe(
          "invalid_request",
        );
      }

      // I-8: invalid ByteString model passed directly to executeWithFailover throws before calling onComplete or leaking reader
      let streamReaderCancelled = false;
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(new TextEncoder().encode('data: {"choices":[]}\n\n'));
            },
            cancel() {
              streamReaderCancelled = true;
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );
      const onCompleteSpy = vi.fn();
      await expect(
        executeWithFailover(
          [{ provider: "groq", model: "bad\nmodel", score: 0.1 }],
          {
            model: "auto:fastest",
            messages: [{ role: "user", content: "hi" }],
            stream: true,
          },
          { ...env, ...TEST_ENV_OVERRIDES },
          {
            ttftTimeoutMs: 200,
            idleChunkTimeoutMs: 200,
            onComplete: onCompleteSpy,
          },
        ),
      ).rejects.toThrow();
      expect(onCompleteSpy).not.toHaveBeenCalled();
      expect(streamReaderCancelled).toBe(true);

      // I-9: HTTP 200 with { error: ... } or non-object [] or missing choices fails over cleanly
      let callCount = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          callCount++;
          if (callCount === 1) {
            return new Response(JSON.stringify({ error: { message: "soft 200 error" } }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            });
          }
          if (callCount === 2) {
            return new Response(JSON.stringify(["not-an-object"]), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            });
          }
          return new Response(
            JSON.stringify({
              id: "chatcmpl-ok-3",
              object: "chat.completion",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Recovered on #3" },
                  finish_reason: "stop",
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      const failoverRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-Cache": "bypass",
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "Failover on HTTP 200 error" }],
          }),
        }),
      );
      expect(failoverRes.status).toBe(200);
      expect(callCount).toBe(3);
      expect(failoverRes.headers.get("x-gw-provider")).toBe("gemini");
    });

    it("covers cf-byo-lora (inputs.lora), modal-vllm (buildUpstreamRequest + 15s TTFT default), and SSE multi-line/keepalive/EOF without [DONE]", async () => {
      // cf-byo-lora passes inputs.lora
      const aiRun = vi.fn(async () => ({ response: "LoRA ok" }));
      await invokeWorkersAi(
        {
          provider: "cf-byo-lora",
          model: "@cf/mistral/mistral-7b-instruct-v0.2-lora",
          score: 0.1,
        },
        { messages: [{ role: "user", content: "hi" }], temperature: 0.1, max_tokens: 32 },
        {
          ...(env as unknown as Env),
          AI: { run: aiRun } as unknown as Ai,
          CF_BYO_LORA_ID: "lora_adapter_vn_v1",
        },
      );
      expect(aiRun).toHaveBeenCalledWith("@cf/mistral/mistral-7b-instruct-v0.2-lora", {
        messages: [{ role: "user", content: "hi" }],
        stream: false,
        temperature: 0.1,
        max_tokens: 32,
        lora: "lora_adapter_vn_v1",
      });

      // modal-vllm works without auth token and appends /v1/chat/completions
      const modalReq = buildUpstreamRequest(
        { provider: "modal-vllm", model: "default", score: 0.1 },
        { messages: [{ role: "user", content: "hi" }] },
        {
          ...(env as unknown as Env),
          MODAL_VLLM_BASE_URL: "https://my-app--vllm.modal.run",
        },
      );
      expect(modalReq.url).toBe("https://my-app--vllm.modal.run/v1/chat/completions");
      expect(new Headers(modalReq.init.headers).get("authorization")).toBeNull();

      // Verify modal-vllm uses 15s default TTFT timeout when TTFT_TIMEOUT_MS is unset
      const setTimeoutSpy = vi.spyOn(globalThis, "setTimeout");
      vi.stubGlobal(
        "fetch",
        vi.fn(async () =>
          new Response(
            JSON.stringify({
              id: "modal-1",
              object: "chat.completion",
              choices: [
                { index: 0, message: { role: "assistant", content: "Modal ok" }, finish_reason: "stop" },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        ),
      );
      const modalKey = await createTestVirtualKey();
      const modalRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${modalKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-No-Fallback": "true",
          },
          body: JSON.stringify({
            model: "modal-vllm:default",
            messages: [{ role: "user", content: "Modal TTFT check" }],
          }),
        }),
        {
          TTFT_TIMEOUT_MS: undefined,
          MODAL_VLLM_BASE_URL: "https://my-app--vllm.modal.run",
        },
      );
      expect(modalRes.status).toBe(200);
      expect(setTimeoutSpy.mock.calls.some((call) => call[1] === 15000)).toBe(true);
      setTimeoutSpy.mockClear();

      // Verify modal-vllm still uses at least 15000ms even when TTFT_TIMEOUT_MS is "8000" (wrangler.jsonc)
      const modal8sRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${modalKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-No-Fallback": "true",
          },
          body: JSON.stringify({
            model: "modal-vllm:default",
            messages: [{ role: "user", content: "Modal 8s floor check" }],
          }),
        }),
        {
          TTFT_TIMEOUT_MS: "8000",
          MODAL_VLLM_BASE_URL: "https://my-app--vllm.modal.run",
        },
      );
      expect(modal8sRes.status).toBe(200);
      expect(setTimeoutSpy.mock.calls.some((call) => call[1] === 15000)).toBe(true);
      expect(setTimeoutSpy.mock.calls.some((call) => call[1] === 8000)).toBe(false);
      setTimeoutSpy.mockRestore();

      // SSE multi-line data:, :keepalive comment frame, and clean EOF without [DONE]
      const encoder = new TextEncoder();
      const multiLinePayload = JSON.stringify({
        id: "ml-1",
        object: "chat.completion.chunk",
        choices: [{ index: 0, delta: { content: "Multi-line ok" }, finish_reason: "stop" }],
      });
      const half1 = multiLinePayload.slice(0, 30);
      const half2 = multiLinePayload.slice(30);
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          const stream = new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(encoder.encode(": keepalive\n\n"));
              controller.enqueue(encoder.encode(`data: ${half1}\ndata: ${half2}\n\n`));
              controller.close(); // EOF without [DONE]
            },
          });
          return new Response(stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      const sseRes = await executeWithFailover(
        [{ provider: "groq", model: "openai/gpt-oss-20b", score: 0.2 }],
        {
          model: "auto:fastest",
          messages: [{ role: "user", content: "multi-line sse" }],
          stream: true,
        },
        { ...env, ...TEST_ENV_OVERRIDES },
        {
          ttftTimeoutMs: 200,
          idleChunkTimeoutMs: 200,
          onComplete: () => {},
        },
      );
      const sseText = await sseRes.text();
      expect(sseText).toContain(": keepalive\n\n");
      expect(sseText).toContain("Multi-line ok");
      expect(sseText.endsWith("data: [DONE]\n\n")).toBe(true);
    });

    it("supports explicit proxyllm:claude-sonnet-5-5 routing, /v1/models advertisement, auto:smart failover, and TTFT/upstream circuit-breaker accounting", async () => {
      const chatKey = await createTestVirtualKey();
      const proxyEnv: Partial<Env> = {
        PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1",
        PROXYLLM_API_KEY: "pxy_SECRET_LEAK_token",
        PROXYLLM_MODEL: "claude-sonnet-5-5",
      };

      // 1. /v1/models omits proxyllm when unconfigured, advertises proxyllm:claude-sonnet-5-5 when configured
      const unconfiguredModelsRes = await callWorker(
        new Request("http://gateway.local/v1/models", {
          method: "GET",
          headers: { Authorization: `Bearer ${chatKey.rawKey}` },
        }),
        { PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1", PROXYLLM_API_KEY: "" },
      );
      expect(unconfiguredModelsRes.status).toBe(200);
      const unconfiguredModels = (await unconfiguredModelsRes.json()) as {
        data: Array<{ id: string }>;
      };
      expect(
        unconfiguredModels.data.some((m) => m.id.startsWith("proxyllm:")),
      ).toBe(false);

      const configuredModelsRes = await callWorker(
        new Request("http://gateway.local/v1/models", {
          method: "GET",
          headers: { Authorization: `Bearer ${chatKey.rawKey}` },
        }),
        proxyEnv,
      );
      expect(configuredModelsRes.status).toBe(200);
      const configuredModels = (await configuredModelsRes.json()) as {
        data: Array<{ id: string; owned_by: string }>;
      };
      expect(configuredModels.data).toContainEqual({
        id: "proxyllm:claude-sonnet-5-5",
        object: "model",
        created: 0,
        owned_by: "proxyllm",
      });

      // 2. Explicit proxyllm:claude-sonnet-5-5 sends clean Bearer auth to PROXYLLM_BASE_URL/chat/completions
      const explicitFetch = vi.fn(
        async (input: RequestInfo | URL, init?: RequestInit) => {
          expect(String(input)).toBe(
            "https://api.proxyllm.eu/v1/chat/completions",
          );
          expect(init?.redirect).toBe("error");
          const headers = new Headers(init?.headers);
          expect(headers.get("authorization")).toBe(
            "Bearer pxy_SECRET_LEAK_token",
          );
          const sent = JSON.parse(String(init?.body)) as Record<string, unknown>;
          expect(sent.model).toBe("claude-sonnet-5-5");
          return new Response(
            JSON.stringify({
              id: "chatcmpl-proxy-1",
              object: "chat.completion",
              created: 1796300000,
              model: "claude-sonnet-5-5",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "ProxyLLM explicit ok" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 10, completion_tokens: 6, total_tokens: 16 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        },
      );
      vi.stubGlobal("fetch", explicitFetch);

      const explicitRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-No-Fallback": "true",
          },
          body: JSON.stringify({
            model: "proxyllm:claude-sonnet-5-5",
            messages: [{ role: "user", content: "Explicit proxyllm test" }],
            stream: false,
          }),
        }),
        proxyEnv,
      );
      expect(explicitRes.status).toBe(200);
      expect(explicitRes.headers.get("x-gw-provider")).toBe("proxyllm");
      expect(explicitRes.headers.get("x-gw-model-used")).toBe(
        "claude-sonnet-5-5",
      );
      expect(explicitFetch).toHaveBeenCalledTimes(1);

      // 3. auto:smart failover to proxyllm when groq and gemini fail
      clearHealthCacheForTest();
      const smartCalls: string[] = [];
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          smartCalls.push(url);
          if (url.includes("api.groq.com") || url.includes("googleapis.com")) {
            return new Response("upstream down", { status: 502 });
          }
          expect(url).toBe("https://api.proxyllm.eu/v1/chat/completions");
          return new Response(
            JSON.stringify({
              id: "chatcmpl-proxy-smart",
              object: "chat.completion",
              created: 1796300000,
              model: "claude-sonnet-5-5",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Smart failover ok" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      const smartRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: "auto:smart",
            messages: [{ role: "user", content: "Failover to proxyllm" }],
            stream: false,
          }),
        }),
        {
          ...proxyEnv,
          MISTRAL_API_KEY: "",
          SAMBANOVA_API_KEY: "",
        },
      );
      expect(smartRes.status).toBe(200);
      expect(smartRes.headers.get("x-gw-provider")).toBe("proxyllm");
      expect(smartRes.headers.get("x-gw-model-used")).toBe(
        "claude-sonnet-5-5",
      );
      expect(smartCalls).toEqual([
        "https://api.groq.com/openai/v1/chat/completions",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "https://api.proxyllm.eu/v1/chat/completions",
      ]);

      // 4. Failover away from proxyllm + Circuit Breaker accounting on TTFT timeout and 502 failures
      clearHealthCacheForTest();
      await env.DB.prepare("DELETE FROM provider_health").run();

      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
          const url = String(input);
          if (url.includes("api.proxyllm.eu")) {
            return await new Promise<Response>((_resolve, reject) => {
              init?.signal?.addEventListener("abort", () => {
                reject(new DOMException("The operation was aborted.", "AbortError"));
              });
            });
          }
          expect(url).toBe("https://api.groq.com/openai/v1/chat/completions");
          return new Response(
            JSON.stringify({
              id: "chatcmpl-groq-recover",
              object: "chat.completion",
              created: 1796300000,
              model: "openai/gpt-oss-20b",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Groq fallback ok" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 8, completion_tokens: 4, total_tokens: 12 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      const ttftFailoverRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-Cache": "bypass",
          },
          body: JSON.stringify({
            model: "proxyllm:claude-sonnet-5-5",
            messages: [{ role: "user", content: "TTFT timeout failover" }],
            stream: false,
          }),
        }),
        {
          ...proxyEnv,
          TTFT_TIMEOUT_MS: "80",
          IDLE_CHUNK_TIMEOUT_MS: "200",
        },
      );
      expect(ttftFailoverRes.status).toBe(200);
      expect(ttftFailoverRes.headers.get("x-gw-provider")).toBe("groq");

      const afterTimeout = await env.DB.prepare(
        "SELECT circuit_state, consecutive_failures, last_error_code FROM provider_health WHERE provider = 'proxyllm'",
      ).first<{
        circuit_state: string;
        consecutive_failures: number;
        last_error_code: string | null;
      }>();
      expect(afterTimeout).toEqual({
        circuit_state: "CLOSED",
        consecutive_failures: 1,
        last_error_code: "upstream_timeout",
      });

      // Two more 502 failures reach FAILURE_THRESHOLD (3) and trip proxyllm circuit to OPEN
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url.includes("api.proxyllm.eu")) {
            return new Response("bad gateway", { status: 502 });
          }
          return new Response(
            JSON.stringify({
              id: "chatcmpl-groq-recover-2",
              object: "chat.completion",
              created: 1796300000,
              model: "openai/gpt-oss-20b",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "Groq fallback ok 2" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 8, completion_tokens: 4, total_tokens: 12 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      for (let i = 0; i < 2; i++) {
        const res = await callWorker(
          new Request("http://gateway.local/v1/chat/completions", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${chatKey.rawKey}`,
              "Content-Type": "application/json",
              "X-GW-Cache": "bypass",
            },
            body: JSON.stringify({
              model: "proxyllm:claude-sonnet-5-5",
              messages: [{ role: "user", content: `Upstream 502 #${i}` }],
              stream: false,
            }),
          }),
          proxyEnv,
        );
        expect(res.status).toBe(200);
        expect(res.headers.get("x-gw-provider")).toBe("groq");
      }

      const afterThreshold = await env.DB.prepare(
        "SELECT circuit_state, consecutive_failures, last_error_code FROM provider_health WHERE provider = 'proxyllm'",
      ).first<{
        circuit_state: string;
        consecutive_failures: number;
        last_error_code: string | null;
      }>();
      expect(afterThreshold).toEqual({
        circuit_state: "OPEN",
        consecutive_failures: 3,
        last_error_code: "http_502",
      });
    });

    it("fails over on upstream 402/401/403 (streaming + non-streaming), trips circuit after 3x 402, and keeps 400/422 fail-fast", async () => {
      const chatKey = await createTestVirtualKey();
      const customEnv: Partial<Env> = {
        ...TEST_ENV_OVERRIDES,
        CUSTOM_OPENAI_BASE_URL: "https://api.vilao.ai/v1",
        CUSTOM_OPENAI_API_KEY: "sk-custom-billing-secret",
        CUSTOM_OPENAI_MODEL: "jpt/gpt-5.6-luna",
      };

      // 1) Non-streaming 402 on custom-openai -> fails over to gemini 200 OK
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url.includes("api.vilao.ai")) {
            return new Response(
              "insufficient balance sk-custom-billing-secret",
              { status: 402 },
            );
          }
          return new Response(
            JSON.stringify({
              id: "chatcmpl-fallback-402",
              object: "chat.completion",
              created: 1796300000,
              model: "gemini-2.5-flash",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "fallback-nonstream-ok" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 6, completion_tokens: 4, total_tokens: 10 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      // Route explicitly to custom-openai (now Tier-1 fallback on auto:*) with fallback enabled
      const nonStreamRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-Cache": "bypass",
          },
          body: JSON.stringify({
            model: "custom-openai:jpt/gpt-5.6-luna",
            messages: [{ role: "user", content: "non-stream 402" }],
            stream: false,
          }),
        }),
        customEnv,
      );
      expect(nonStreamRes.status).toBe(200);
      expect(nonStreamRes.headers.get("x-gw-provider")).not.toBe("custom-openai");
      const nonStreamText = await nonStreamRes.text();
      expect(nonStreamText).toContain("fallback-nonstream-ok");
      expect(nonStreamText).not.toContain("sk-custom-billing-secret");

      // 2) Streaming 402 + 403 -> fails over to healthy SSE stream; 3rd failure opens custom-openai circuit
      const encoder = new TextEncoder();
      const buildSse = (content: string) =>
        new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({
                  id: "chatcmpl-sse-ok",
                  object: "chat.completion.chunk",
                  created: 1796300001,
                  model: "openai/gpt-oss-20b",
                  choices: [{ index: 0, delta: { content }, finish_reason: null }],
                })}\n\n`,
              ),
            );
            controller.enqueue(
              encoder.encode(
                `data: ${JSON.stringify({
                  id: "chatcmpl-sse-ok",
                  object: "chat.completion.chunk",
                  created: 1796300001,
                  model: "openai/gpt-oss-20b",
                  choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
                })}\n\n`,
              ),
            );
            controller.enqueue(encoder.encode("data: [DONE]\n\n"));
            controller.close();
          },
        });

      let groqCalls = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url.includes("api.vilao.ai")) {
            return new Response("billing exhausted", { status: 402 });
          }
          if (url.includes("api.groq.com") && groqCalls === 0) {
            groqCalls++;
            return new Response("revoked key", { status: 401 });
          }
          return new Response(buildSse("sse-recovered-402"), {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }),
      );

      for (let i = 0; i < 2; i++) {
        const { res: streamRes, text: streamText } = await callWorkerStream(
          new Request("http://gateway.local/v1/chat/completions", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${chatKey.rawKey}`,
              "Content-Type": "application/json",
              "X-GW-Cache": "bypass",
            },
            body: JSON.stringify({
              model: "custom-openai:jpt/gpt-5.6-luna",
              messages: [{ role: "user", content: `stream 402 #${i}` }],
              stream: true,
            }),
          }),
          customEnv,
        );
        expect(streamRes.status).toBe(200);
        expect(streamText).toContain("sse-recovered-402");
        expect(streamText).not.toContain("sk-custom-billing-secret");
      }

      const customHealth = await env.DB.prepare(
        "SELECT circuit_state, consecutive_failures, last_error_code FROM provider_health WHERE provider = 'custom-openai'",
      ).first<{
        circuit_state: string;
        consecutive_failures: number;
        last_error_code: string | null;
      }>();
      expect(customHealth).toEqual({
        circuit_state: "OPEN",
        consecutive_failures: 3,
        last_error_code: "http_402",
      });

      // 3) 403 failover test
      let geminiForbiddenCalls = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url.includes("generativelanguage.googleapis.com") && geminiForbiddenCalls === 0) {
            geminiForbiddenCalls++;
            return new Response("forbidden project", { status: 403 });
          }
          return new Response(
            JSON.stringify({
              id: "chatcmpl-403-failover",
              object: "chat.completion",
              created: 1796300002,
              model: "mistral-small-latest",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "after-403-ok" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      const forbiddenFailoverRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-Cache": "bypass",
          },
          body: JSON.stringify({
            model: "gemini:gemini-2.5-flash",
            messages: [{ role: "user", content: "403 failover" }],
            stream: false,
          }),
        }),
        customEnv,
      );
      expect(forbiddenFailoverRes.status).toBe(200);
      expect(await forbiddenFailoverRes.text()).toContain("after-403-ok");

      // 4) Client payload 422 stops immediately and does not trip provider_health
      await env.DB.prepare("DELETE FROM provider_health WHERE provider = 'mistral'").run();
      let mistralCalls = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => {
          mistralCalls++;
          return new Response("unprocessable payload Bearer mis_SECRET_LEAK_mistral", {
            status: 422,
          });
        }),
      );

      const res422 = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-Cache": "bypass",
          },
          body: JSON.stringify({
            model: "mistral:mistral-small-latest",
            messages: [{ role: "user", content: "422 test" }],
            stream: false,
          }),
        }),
        customEnv,
      );
      expect(res422.status).toBe(400);
      expect(mistralCalls).toBe(1);
      expect(await res422.text()).not.toContain("mis_SECRET_LEAK_mistral");

      const mistralHealth = await env.DB.prepare(
        "SELECT circuit_state, consecutive_failures FROM provider_health WHERE provider = 'mistral'",
      ).first();
      expect(mistralHealth).toBeNull();

      // 5) buildUpstreamRequest rejects non-pinned proxyllm models (defense-in-depth)
      expect(() =>
        buildUpstreamRequest(
          { provider: "proxyllm", model: "gpt-5", score: 0.4 },
          { model: "proxyllm:gpt-5", messages: [{ role: "user", content: "hi" }] },
          {
            ...env,
            ...TEST_ENV_OVERRIDES,
            PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1",
            PROXYLLM_API_KEY: "pxy-test-secret",
            PROXYLLM_MODEL: "claude-sonnet-5-5",
          },
        ),
      ).toThrowError(GatewayError);

      // 6) Upstream HTTP 408 Request Timeout fails over on multi-candidate and returns 504 on single-candidate
      let groq408Calls = 0;
      vi.stubGlobal(
        "fetch",
        vi.fn(async (input: RequestInfo | URL) => {
          const url = String(input);
          if (url.includes("api.groq.com") && groq408Calls === 0) {
            groq408Calls++;
            return new Response("request timeout", { status: 408 });
          }
          return new Response(
            JSON.stringify({
              id: "chatcmpl-after-408",
              object: "chat.completion",
              created: 1796300003,
              model: "gemini-2.5-flash",
              choices: [
                {
                  index: 0,
                  message: { role: "assistant", content: "recovered-from-408" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 4, completion_tokens: 3, total_tokens: 7 },
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }),
      );

      const multi408Res = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-Cache": "bypass",
          },
          body: JSON.stringify({
            model: "groq:openai/gpt-oss-20b",
            messages: [{ role: "user", content: "408 multi failover" }],
            stream: false,
          }),
        }),
      );
      expect(multi408Res.status).toBe(200);
      expect(await multi408Res.text()).toContain("recovered-from-408");

      vi.stubGlobal(
        "fetch",
        vi.fn(async () => new Response("request timeout", { status: 408 })),
      );

      const single408Res = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${chatKey.rawKey}`,
            "Content-Type": "application/json",
            "X-GW-No-Fallback": "true",
            "X-GW-Cache": "bypass",
          },
          body: JSON.stringify({
            model: "gemini:gemini-2.5-flash",
            messages: [{ role: "user", content: "408 single 504" }],
            stream: false,
          }),
        }),
      );
      expect(single408Res.status).toBe(504);
      const single408Body = (await single408Res.json()) as { error: { code: string } };
      expect(single408Body.error.code).toBe("upstream_timeout");
    });

    it("fails over when Workers AI non-streaming returns { error } or {} instead of returning empty 200 OK", async () => {
      const chatKey = await createTestVirtualKey({ scopes: ["chat"] });

      for (const badPayload of [
        { error: { message: "failed" } },
        {},
      ] as const) {
        await env.DB.prepare("DELETE FROM provider_health").run();
        const aiRunSpy = vi.fn(async () => badPayload);
        vi.stubGlobal(
          "fetch",
          vi.fn(async () =>
            new Response(
              JSON.stringify({
                id: "chatcmpl-workersai-failover",
                object: "chat.completion",
                created: 1796300004,
                model: "openai/gpt-oss-20b",
                choices: [
                  {
                    index: 0,
                    message: {
                      role: "assistant",
                      content: "recovered-from-workers-ai",
                    },
                    finish_reason: "stop",
                  },
                ],
                usage: {
                  prompt_tokens: 4,
                  completion_tokens: 3,
                  total_tokens: 7,
                },
              }),
              { status: 200, headers: { "Content-Type": "application/json" } },
            ),
          ),
        );

        const res = await callWorker(
          new Request("http://gateway.local/v1/chat/completions", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${chatKey.rawKey}`,
              "Content-Type": "application/json",
              "X-GW-Cache": "bypass",
            },
            body: JSON.stringify({
              model: "workers-ai:@cf/meta/llama-3.1-8b-instruct",
              messages: [{ role: "user", content: "workers ai error parity" }],
              stream: false,
            }),
          }),
          {
            AI: { run: aiRunSpy } as unknown as Ai,
            CF_WORKERS_AI_CHAT_MODEL: "@cf/meta/llama-3.1-8b-instruct",
          },
        );

        expect(res.status).toBe(200);
        expect(aiRunSpy).toHaveBeenCalledTimes(1);
        expect(res.headers.get("X-GW-Provider")).toBe("groq");
        const bodyText = await res.text();
        expect(bodyText).toContain("recovered-from-workers-ai");

        const waiHealth = await env.DB.prepare(
          "SELECT consecutive_failures, last_error_code FROM provider_health WHERE provider = 'workers-ai'",
        ).first<{ consecutive_failures: number; last_error_code: string | null }>();
        expect(waiHealth).toEqual({
          consecutive_failures: 1,
          last_error_code:
            "error" in badPayload
              ? "upstream_error"
              : "invalid_upstream_response",
        });
      }
    });
  });
});
