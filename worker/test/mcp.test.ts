import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearHealthCacheForTest } from "../src/circuit-breaker";
import { clearExperimentsCacheForTest } from "../src/experiments";
import worker from "../src/index";
import { clearPromptCacheForTest } from "../src/prompts";
import type { Env } from "../src/types";

const BASE_TEST_ENV: Partial<Env> = {
  GROQ_API_KEY: "gsk_super_secret_mcp_token_999",
  GEMINI_API_KEY: "gem_super_secret_mcp_token_888",
  MISTRAL_API_KEY: "mis_super_secret_mcp_token_777",
  DEFAULT_ROUTE_MODE: "auto:fastest",
  ENABLE_SEMANTIC_CACHE: "false",
};

async function callWorker(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<Response> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(
    req,
    { ...(env as unknown as Env), ...BASE_TEST_ENV, ...overrideEnv },
    ctx,
  );
  await waitOnExecutionContext(ctx);
  return res;
}

async function createVirtualKey(opts: {
  name: string;
  scopes?: string[];
  rpm_limit?: number;
  rpd_limit?: number;
  privacy_mode?: "standard" | "strict";
}): Promise<{ id: string; rawKey: string }> {
  const tenantId = opts.privacy_mode === "strict" ? "ten_mcp_strict" : "ten_default";
  if (opts.privacy_mode === "strict") {
    await env.DB.prepare(
      `INSERT OR REPLACE INTO tenants (id, name, plan, privacy_mode, daily_budget_usd, is_active, created_at)
       VALUES (?1, 'MCP Strict Tenant', 'free', 'strict', 0, 1, ?2)`,
    )
      .bind(tenantId, Math.floor(Date.now() / 1000))
      .run();
  }

  const res = await callWorker(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: opts.name,
        tenant_id: tenantId,
        scopes: opts.scopes ?? ["chat", "embed", "mcp"],
        allowed_routes: [
          "auto:fastest",
          "auto:smart",
          "auto:quota",
          "auto:distilled",
          "explicit",
        ],
        rpm_limit: opts.rpm_limit ?? 100,
        rpd_limit: opts.rpd_limit ?? 1000,
        tpm_limit: 500000,
      }),
    }),
  );
  expect(res.status).toBe(201);
  const body = (await res.json()) as { id: string; raw_key: string };
  return { id: body.id, rawKey: body.raw_key };
}

function mcpPostRequest(
  rawKey: string,
  payload: unknown,
  extraHeaders: Record<string, string> = {},
): Request {
  const body =
    typeof payload === "string" ? payload : JSON.stringify(payload);
  return new Request("http://gateway.local/mcp", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${rawKey}`,
      "Content-Type": "application/json",
      ...extraHeaders,
    },
    body,
  });
}

function makeChatCompletionResponse(
  content: string,
  model = "llama-3.1-8b-instant",
): Response {
  return new Response(
    JSON.stringify({
      id: "chatcmpl-mcp-1",
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model,
      choices: [
        {
          index: 0,
          message: { role: "assistant", content },
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: 18,
        completion_tokens: 12,
        total_tokens: 30,
      },
    }),
    {
      status: 200,
      headers: { "Content-Type": "application/json" },
    },
  );
}

describe("Task 5: Stateless MCP Streamable HTTP Endpoint (POST /mcp)", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    clearExperimentsCacheForTest();
    clearPromptCacheForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM exact_cache"),
      env.DB.prepare("DELETE FROM provider_health"),
      env.DB.prepare("DELETE FROM prompts"),
      env.DB.prepare("DELETE FROM experiments"),
      env.DB.prepare("DELETE FROM rate_limit_windows"),
      env.DB.prepare("DELETE FROM request_logs"),
    ]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("1. enforces 503 misconfigured, 401 before 405/410, 403 missing mcp scope, 405 GET /mcp, 410 GET /sse, and 413 payload limit", async () => {
    // 503 fail-closed when secrets are blank on /mcp and /sse
    const misconfigMcp = await callWorker(
      new Request("http://gateway.local/mcp", { method: "POST", body: "{}" }),
      { ADMIN_TOKEN: "   " },
    );
    expect(misconfigMcp.status).toBe(503);

    const misconfigSse = await callWorker(
      new Request("http://gateway.local/sse", { method: "GET" }),
      { KEY_PEPPER: "" },
    );
    expect(misconfigSse.status).toBe(503);

    // 401 before 405 / 410 when unauthenticated
    const unauthMcpGet = await callWorker(
      new Request("http://gateway.local/mcp", { method: "GET" }),
    );
    expect(unauthMcpGet.status).toBe(401);

    const unauthSseGet = await callWorker(
      new Request("http://gateway.local/sse", { method: "GET" }),
    );
    expect(unauthSseGet.status).toBe(401);

    // 403 when valid key lacks 'mcp' scope
    const chatOnlyKey = await createVirtualKey({
      name: "chat-only",
      scopes: ["chat"],
    });
    const forbiddenMcp = await callWorker(
      mcpPostRequest(chatOnlyKey.rawKey, {
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
      }),
    );
    expect(forbiddenMcp.status).toBe(403);
    const forbiddenJson = (await forbiddenMcp.json()) as {
      error: { code: string };
    };
    expect(forbiddenJson.error.code).toBe("route_forbidden");

    // Authenticated GET /mcp -> 405, GET /sse -> 410
    const mcpKey = await createVirtualKey({
      name: "mcp-full",
      scopes: ["chat", "mcp"],
    });
    const authedMcpGet = await callWorker(
      new Request("http://gateway.local/mcp", {
        method: "GET",
        headers: { Authorization: `Bearer ${mcpKey.rawKey}` },
      }),
    );
    expect(authedMcpGet.status).toBe(405);
    expect(authedMcpGet.headers.get("x-gw-request-id")).toBeTruthy();
    const getMcpBody = (await authedMcpGet.json()) as {
      error: { code: string };
    };
    expect(getMcpBody.error.code).toBe("method_not_allowed");

    const authedSseGet = await callWorker(
      new Request("http://gateway.local/sse", {
        method: "GET",
        headers: { Authorization: `Bearer ${mcpKey.rawKey}` },
      }),
    );
    expect(authedSseGet.status).toBe(410);
    expect(authedSseGet.headers.get("x-gw-request-id")).toBeTruthy();
    const getSseBody = (await authedSseGet.json()) as {
      error: { code: string };
    };
    expect(getSseBody.error.code).toBe("gone");

    // 413 payload_too_large when exceeding MAX_REQUEST_BYTES
    const oversized = await callWorker(
      mcpPostRequest(mcpKey.rawKey, {
        jsonrpc: "2.0",
        id: 2,
        method: "initialize",
        params: { pad: "x".repeat(70000) },
      }),
    );
    expect(oversized.status).toBe(413);
    const oversizedBody = (await oversized.json()) as {
      error: { code: string };
    };
    expect(oversizedBody.error.code).toBe("payload_too_large");
  });

  it("2. handles JSON-RPC 2.0 initialize, 202 notifications/initialized, -32700/-32600/-32601, tools/list, prompts/list, and prompts/get", async () => {
    const { rawKey } = await createVirtualKey({
      name: "mcp-proto",
      scopes: ["chat", "mcp"],
    });

    // Seed two prompts in registry via /admin/prompts
    const prompt1Res = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "order-extract",
          system_template: "Extract customer_name and total_vnd as JSON.",
          default_route: "auto:smart",
          json_schema: {
            type: "object",
            additionalProperties: false,
            required: ["customer_name", "total_vnd"],
            properties: {
              customer_name: { type: "string" },
              total_vnd: { type: "integer" },
            },
          },
        }),
      }),
    );
    expect(prompt1Res.status).toBe(201);

    // Malformed JSON -> -32700 Parse error
    const parseErrRes = await callWorker(
      mcpPostRequest(rawKey, "{broken-json"),
    );
    expect(parseErrRes.status).toBe(200);
    const parseErrBody = (await parseErrRes.json()) as {
      jsonrpc: string;
      id: null;
      error: { code: number; message: string };
    };
    expect(parseErrBody.jsonrpc).toBe("2.0");
    expect(parseErrBody.id).toBeNull();
    expect(parseErrBody.error.code).toBe(-32700);

    // Invalid JSON-RPC envelope -> -32600 Invalid Request
    const invalidEnvelopeRes = await callWorker(
      mcpPostRequest(rawKey, { jsonrpc: "1.0", id: 9, method: "initialize" }),
    );
    expect(invalidEnvelopeRes.status).toBe(200);
    const invalidEnvelopeBody = (await invalidEnvelopeRes.json()) as {
      id: number;
      error: { code: number };
    };
    expect(invalidEnvelopeBody.id).toBe(9);
    expect(invalidEnvelopeBody.error.code).toBe(-32600);

    // initialize
    const initRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: { protocolVersion: "2025-03-26" },
      }),
    );
    expect(initRes.status).toBe(200);
    expect(initRes.headers.get("x-gw-request-id")).toBeTruthy();
    const initBody = (await initRes.json()) as {
      jsonrpc: string;
      id: number;
      result: {
        protocolVersion: string;
        capabilities: { tools: object; prompts: object };
        serverInfo: { name: string; version: string };
      };
    };
    expect(initBody.id).toBe(1);
    expect(initBody.result.protocolVersion).toBe("2025-03-26");
    expect(initBody.result.capabilities).toEqual({ tools: {}, prompts: {} });
    expect(initBody.result.serverInfo).toEqual({
      name: "edge-llm-gateway",
      version: "0.2.0",
    });

    // notifications/initialized -> 202 empty body
    const notifRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        method: "notifications/initialized",
      }),
    );
    expect(notifRes.status).toBe(202);
    expect(await notifRes.text()).toBe("");

    // Unknown method -> -32601
    const unknownMethodRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: "req-404",
        method: "resources/list",
      }),
    );
    expect(unknownMethodRes.status).toBe(200);
    const unknownMethodBody = (await unknownMethodRes.json()) as {
      id: string;
      error: { code: number };
    };
    expect(unknownMethodBody.id).toBe("req-404");
    expect(unknownMethodBody.error.code).toBe(-32601);

    // tools/list -> 4 tools
    const toolsListRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 2,
        method: "tools/list",
      }),
    );
    expect(toolsListRes.status).toBe(200);
    const toolsListBody = (await toolsListRes.json()) as {
      result: {
        tools: Array<{
          name: string;
          inputSchema: { required: string[]; properties: Record<string, unknown> };
        }>;
      };
    };
    expect(toolsListBody.result.tools.map((t) => t.name)).toEqual([
      "gateway_complete",
      "gateway_extract_json",
      "gateway_provider_status",
      "gateway_eval_prompt",
      "gateway_decide",
    ]);

    // prompts/list
    const promptsListRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 3,
        method: "prompts/list",
      }),
    );
    expect(promptsListRes.status).toBe(200);
    const promptsListBody = (await promptsListRes.json()) as {
      result: {
        prompts: Array<{
          name: string;
          title: string;
          description: string;
          _meta: { version: number; default_route: string; has_schema: boolean };
        }>;
      };
    };
    expect(promptsListBody.result.prompts).toEqual([
      {
        name: "order-extract",
        title: "order-extract@v1",
        description: "Default route: auto:smart",
        _meta: {
          version: 1,
          default_route: "auto:smart",
          has_schema: true,
        },
      },
    ]);

    // prompts/get existing
    const promptGetRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 4,
        method: "prompts/get",
        params: { name: "order-extract@v1" },
      }),
    );
    expect(promptGetRes.status).toBe(200);
    const promptGetBody = (await promptGetRes.json()) as {
      result: {
        description: string;
        messages: Array<{ role: string; content: { type: string; text: string } }>;
        _meta: { version: number; default_route: string; json_schema: object | null };
      };
    };
    expect(promptGetBody.result.description).toBe("order-extract@v1");
    expect(promptGetBody.result.messages[0]).toEqual({
      role: "user",
      content: {
        type: "text",
        text: "Extract customer_name and total_vnd as JSON.",
      },
    });
    expect(promptGetBody.result._meta.default_route).toBe("auto:smart");

    // prompts/get missing -> JSON-RPC error without 500
    const promptMissingRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 5,
        method: "prompts/get",
        params: { name: "does-not-exist" },
      }),
    );
    expect(promptMissingRes.status).toBe(200);
    const promptMissingBody = (await promptMissingRes.json()) as {
      error: { code: number; message: string };
    };
    expect([-32602, -32004]).toContain(promptMissingBody.error.code);
  });

  it("3. executes all 4 MCP tools, shares rate limits, handles missing chat scope, and redacts upstream secrets", async () => {
    const { rawKey } = await createVirtualKey({
      name: "mcp-tools",
      scopes: ["chat", "mcp"],
      rpm_limit: 20,
    });

    // Seed prompt for gateway_eval_prompt
    await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "vn-order",
          system_template: "Extract order details in Vietnamese.",
          default_route: "auto:fastest",
          json_schema: {
            type: "object",
            additionalProperties: false,
            required: ["customer_name", "quantity"],
            properties: {
              customer_name: { type: "string" },
              quantity: { type: "integer" },
            },
          },
        }),
      }),
    );

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = typeof input === "string" ? input : input.toString();
        const bodyObj =
          typeof init?.body === "string"
            ? (JSON.parse(init.body) as {
                messages?: Array<{ role: string; content: string }>;
                temperature?: number;
                response_format?: { type?: string };
              })
            : {};

        if (url.includes("generativelanguage.googleapis.com")) {
          // Ensure X-Data-Privacy: strict did NOT call Gemini when tested below
          return makeChatCompletionResponse(
            "gemini-should-not-be-called-on-strict",
            "gemini-2.5-flash",
          );
        }

        const userMsg =
          bodyObj.messages?.find((m) => m.role === "user")?.content ?? "";

        if (userMsg.startsWith("invalid-extract:")) {
          return makeChatCompletionResponse(
            JSON.stringify({ customer_name: "Anh Minh", quantity: "two" }),
          );
        }
        if (userMsg.startsWith("nonjson-extract:")) {
          return makeChatCompletionResponse("not valid json at all");
        }
        if (userMsg.startsWith("valid-extract:")) {
          expect(bodyObj.temperature).toBe(0);
          expect(bodyObj.response_format?.type).toBe("json_schema");
          return makeChatCompletionResponse(
            JSON.stringify({ customer_name: "Anh Minh", quantity: 2 }),
          );
        }
        if (userMsg.startsWith("eval-override:")) {
          return makeChatCompletionResponse(
            JSON.stringify({ ok: true }),
          );
        }
        if (userMsg.includes("eval-sample")) {
          return makeChatCompletionResponse(
            JSON.stringify({ customer_name: "Chi Lan", quantity: 3 }),
          );
        }
        return makeChatCompletionResponse("Xin chao from MCP gateway_complete!");
      });

    // 3a. gateway_complete (cache MISS then HIT-L1)
    const completeRes = await callWorker(
      mcpPostRequest(
        rawKey,
        {
          jsonrpc: "2.0",
          id: 10,
          method: "tools/call",
          params: {
            name: "gateway_complete",
            arguments: {
              prompt: "Hello MCP",
              route: "auto:fastest",
              system: "Be concise.",
              max_tokens: 64,
            },
          },
        },
        { "X-Data-Privacy": "standard" },
      ),
    );
    expect(completeRes.status).toBe(200);
    const completeBody = (await completeRes.json()) as {
      result: {
        isError?: boolean;
        content: Array<{ type: string; text: string }>;
        structuredContent: {
          text: string;
          provider: string;
          model: string;
          cache_status: string;
          ttft_ms: number;
        };
      };
    };
    expect(completeBody.result.isError).toBeUndefined();
    expect(completeBody.result.structuredContent.text).toBe(
      "Xin chao from MCP gateway_complete!",
    );
    expect(completeBody.result.structuredContent.provider).toBe("groq");
    expect(completeBody.result.structuredContent.cache_status).toBe("MISS");

    // Repeat identical gateway_complete hits L1 cache
    const completeHitRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 11,
        method: "tools/call",
        params: {
          name: "gateway_complete",
          arguments: {
            prompt: "Hello MCP",
            route: "auto:fastest",
            system: "Be concise.",
            max_tokens: 64,
          },
        },
      }),
    );
    const completeHitBody = (await completeHitRes.json()) as {
      result: {
        structuredContent: { cache_status: string; provider: string };
      };
    };
    expect(completeHitBody.result.structuredContent.cache_status).toBe("HIT-L1");
    expect(completeHitBody.result.structuredContent.provider).toBe("cache");
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // 3b. gateway_extract_json (valid + invalid schema)
    const extractValidRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 12,
        method: "tools/call",
        params: {
          name: "gateway_extract_json",
          arguments: {
            text: "valid-extract: Anh Minh 2 boxes",
            json_schema: {
              type: "object",
              additionalProperties: false,
              required: ["customer_name", "quantity"],
              properties: {
                customer_name: { type: "string" },
                quantity: { type: "integer" },
              },
            },
          },
        },
      }),
    );
    const extractValidBody = (await extractValidRes.json()) as {
      result: {
        isError: boolean;
        structuredContent: {
          valid: boolean;
          data: { customer_name: string; quantity: number };
          schema_error: string | null;
        };
      };
    };
    expect(extractValidBody.result.isError).toBe(false);
    expect(extractValidBody.result.structuredContent.valid).toBe(true);
    expect(extractValidBody.result.structuredContent.data).toEqual({
      customer_name: "Anh Minh",
      quantity: 2,
    });
    expect(extractValidBody.result.structuredContent.schema_error).toBeNull();

    const extractInvalidRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 13,
        method: "tools/call",
        params: {
          name: "gateway_extract_json",
          arguments: {
            text: "invalid-extract: Anh Minh two boxes",
            json_schema: {
              type: "object",
              required: ["customer_name", "quantity"],
              properties: {
                customer_name: { type: "string" },
                quantity: { type: "integer" },
              },
            },
          },
        },
      }),
    );
    const extractInvalidBody = (await extractInvalidRes.json()) as {
      result: {
        isError: boolean;
        structuredContent: {
          valid: boolean;
          schema_error: string;
        };
      };
    };
    expect(extractInvalidBody.result.isError).toBe(true);
    expect(extractInvalidBody.result.structuredContent.valid).toBe(false);
    expect(extractInvalidBody.result.structuredContent.schema_error).toBeTruthy();

    // gateway_extract_json when upstream returns non-JSON text
    const extractNonJsonRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 131,
        method: "tools/call",
        params: {
          name: "gateway_extract_json",
          arguments: {
            text: "nonjson-extract: broken",
            json_schema: {
              type: "object",
              required: ["customer_name"],
              properties: { customer_name: { type: "string" } },
            },
          },
        },
      }),
    );
    const extractNonJsonBody = (await extractNonJsonRes.json()) as {
      result: {
        isError: boolean;
        structuredContent: {
          valid: boolean;
          data: unknown;
          raw: string;
          schema_error: string;
        };
      };
    };
    expect(extractNonJsonBody.result.isError).toBe(true);
    expect(extractNonJsonBody.result.structuredContent.valid).toBe(false);
    expect(extractNonJsonBody.result.structuredContent.data).toBeNull();
    expect(extractNonJsonBody.result.structuredContent.raw).toBe(
      "not valid json at all",
    );
    expect(extractNonJsonBody.result.structuredContent.schema_error).toBe(
      "Response content is not valid JSON.",
    );

    // X-Data-Privacy: strict inherited on gateway_complete bypasses cache
    const strictCompleteRes = await callWorker(
      mcpPostRequest(
        rawKey,
        {
          jsonrpc: "2.0",
          id: 132,
          method: "tools/call",
          params: {
            name: "gateway_complete",
            arguments: {
              prompt: "Hello MCP",
              route: "auto:fastest",
              system: "Be concise.",
              max_tokens: 64,
            },
          },
        },
        { "X-Data-Privacy": "strict" },
      ),
    );
    const strictCompleteBody = (await strictCompleteRes.json()) as {
      result: {
        structuredContent: { cache_status: string; provider: string };
      };
    };
    expect(strictCompleteBody.result.structuredContent.cache_status).toBe(
      "BYPASS",
    );
    expect(strictCompleteBody.result.structuredContent.provider).toBe("groq");

    // 3c. gateway_provider_status reads D1 provider_health
    const nowSec = Math.floor(Date.now() / 1000);
    clearHealthCacheForTest();
    await env.DB.prepare(
      `INSERT OR REPLACE INTO provider_health (
         provider, circuit_state, ewma_ttft_ms, consecutive_failures,
         cooldown_until, daily_requests, daily_tokens, quota_day, updated_at
       ) VALUES ('groq', 'CLOSED', 180, 0, 0, 12, 4200, ?1, ?2)`,
    )
      .bind(new Date(nowSec * 1000).toISOString().slice(0, 10), nowSec)
      .run();

    const statusRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 14,
        method: "tools/call",
        params: {
          name: "gateway_provider_status",
          arguments: {},
        },
      }),
    );
    expect(statusRes.status).toBe(200);
    const statusBody = (await statusRes.json()) as {
      result: {
        structuredContent: {
          providers: Array<{
            provider: string;
            circuit_state: string;
            ewma_ttft_ms: number;
            daily_requests: number;
          }>;
        };
      };
    };
    const groqRow = statusBody.result.structuredContent.providers.find(
      (p) => p.provider === "groq",
    );
    expect(groqRow).toMatchObject({
      provider: "groq",
      circuit_state: "CLOSED",
      ewma_ttft_ms: 180,
      daily_requests: 12,
    });
    expect(statusBody.result.structuredContent.providers).toHaveLength(13);
    expect(
      statusBody.result.structuredContent.providers.some(
        (p) => p.provider === "proxyllm",
      ),
    ).toBe(true);

    // 3d. gateway_eval_prompt (success + missing prompt)
    const evalRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 15,
        method: "tools/call",
        params: {
          name: "gateway_eval_prompt",
          arguments: {
            prompt_slug: "vn-order",
            sample_input: "eval-sample: Chi Lan dat 3 hop",
          },
        },
      }),
    );
    expect(evalRes.status).toBe(200);
    const evalBody = (await evalRes.json()) as {
      result: {
        isError: boolean;
        structuredContent: {
          prompt_ref: string;
          schema_valid: boolean;
          data: { customer_name: string; quantity: number };
        };
      };
    };
    expect(evalBody.result.isError).toBe(false);
    expect(evalBody.result.structuredContent.prompt_ref).toBe("vn-order@v1");
    expect(evalBody.result.structuredContent.schema_valid).toBe(true);
    expect(evalBody.result.structuredContent.data).toEqual({
      customer_name: "Chi Lan",
      quantity: 3,
    });

    // gateway_eval_prompt with expected_schema override
    const evalOverrideRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 151,
        method: "tools/call",
        params: {
          name: "gateway_eval_prompt",
          arguments: {
            prompt_slug: "vn-order@v1",
            sample_input: "eval-override: check custom schema",
            expected_schema: {
              type: "object",
              additionalProperties: false,
              required: ["ok"],
              properties: { ok: { type: "boolean" } },
            },
          },
        },
      }),
    );
    const evalOverrideBody = (await evalOverrideRes.json()) as {
      result: {
        isError: boolean;
        structuredContent: {
          prompt_ref: string;
          schema_valid: boolean;
          data: { ok: boolean };
        };
      };
    };
    expect(evalOverrideBody.result.isError).toBe(false);
    expect(evalOverrideBody.result.structuredContent.prompt_ref).toBe(
      "vn-order@v1",
    );
    expect(evalOverrideBody.result.structuredContent.schema_valid).toBe(true);
    expect(evalOverrideBody.result.structuredContent.data).toEqual({ ok: true });

    const evalMissingPromptRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 16,
        method: "tools/call",
        params: {
          name: "gateway_eval_prompt",
          arguments: {
            prompt_slug: "nonexistent-prompt",
            sample_input: "hello",
          },
        },
      }),
    );
    expect(evalMissingPromptRes.status).toBe(200);
    const evalMissingBody = (await evalMissingPromptRes.json()) as {
      error?: { code: number };
      result?: { isError?: boolean };
    };
    expect(
      evalMissingBody.error?.code === -32602 || evalMissingBody.result?.isError === true,
    ).toBe(true);

    // Unknown tool -> -32602
    const unknownToolRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 17,
        method: "tools/call",
        params: { name: "nonexistent_tool", arguments: {} },
      }),
    );
    const unknownToolBody = (await unknownToolRes.json()) as {
      error: { code: number };
    };
    expect(unknownToolBody.error.code).toBe(-32602);

    // Missing 'chat' scope on gateway_complete returns clean tool error
    const mcpOnlyKey = await createVirtualKey({
      name: "mcp-no-chat",
      scopes: ["mcp"],
    });
    const noChatRes = await callWorker(
      mcpPostRequest(mcpOnlyKey.rawKey, {
        jsonrpc: "2.0",
        id: 18,
        method: "tools/call",
        params: {
          name: "gateway_complete",
          arguments: { prompt: "Should fail without chat scope" },
        },
      }),
    );
    const noChatBody = (await noChatRes.json()) as {
      result: { isError: boolean; content: Array<{ text: string }> };
    };
    expect(noChatBody.result.isError).toBe(true);
    expect(noChatBody.result.content[0].text).toContain("chat");

    // Upstream failure redacts secrets cleanly inside tools/call result
    fetchSpy.mockRejectedValue(
      new Error(
        "Upstream failed: Authorization: Bearer gsk_super_secret_mcp_token_999",
      ),
    );
    const errRedactedRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 19,
        method: "tools/call",
        params: {
          name: "gateway_complete",
          arguments: { prompt: "Trigger upstream failure with secret" },
        },
      }),
    );
    expect(errRedactedRes.status).toBe(200);
    const errRedactedText = await errRedactedRes.text();
    expect(errRedactedText).not.toContain("gsk_super_secret_mcp_token_999");
    expect(errRedactedText).not.toContain("gem_super_secret_mcp_token_888");
    const errRedactedBody = JSON.parse(errRedactedText) as {
      result: { isError: boolean; content: Array<{ text: string }> };
    };
    expect(errRedactedBody.result.isError).toBe(true);
    expect(errRedactedBody.result.content[0].text.length).toBeGreaterThan(0);

    // Rate limit enforcement on gateway_provider_status (frozen clock prevents minute boundary flake)
    const rlNowSpy = vi
      .spyOn(Date, "now")
      .mockReturnValue(Date.parse("2026-12-03T12:00:10.000Z"));
    try {
      const tightKey = await createVirtualKey({
        name: "mcp-tight-rpm",
        scopes: ["mcp"],
        rpm_limit: 1,
      });
      const firstStatus = await callWorker(
        mcpPostRequest(tightKey.rawKey, {
          jsonrpc: "2.0",
          id: 20,
          method: "tools/call",
          params: { name: "gateway_provider_status", arguments: {} },
        }),
      );
      const firstStatusBody = (await firstStatus.json()) as {
        result: { isError?: boolean };
      };
      expect(firstStatusBody.result.isError).toBeUndefined();

      const secondStatus = await callWorker(
        mcpPostRequest(tightKey.rawKey, {
          jsonrpc: "2.0",
          id: 21,
          method: "tools/call",
          params: { name: "gateway_provider_status", arguments: {} },
        }),
      );
      const secondStatusBody = (await secondStatus.json()) as {
        result: { isError: boolean; content: Array<{ text: string }> };
      };
      expect(secondStatusBody.result.isError).toBe(true);
      expect(secondStatusBody.result.content[0].text).toContain("RPM");
    } finally {
      rlNowSpy.mockRestore();
    }
  });

  it("4. gateway_eval_prompt evaluates unversioned prompt_ab control and treatment against each selected variant's json_schema", async () => {
    const { rawKey } = await createVirtualKey({
      name: "mcp-prompt-ab-eval",
      scopes: ["chat", "mcp"],
      rpm_limit: 50,
    });

    const seedPrompt = async (body: Record<string, unknown>) => {
      const res = await callWorker(
        new Request("http://gateway.local/admin/prompts", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify(body),
        }),
      );
      expect(res.status).toBe(201);
    };

    // v1 (control) and v2 (treatment) have distinct json_schemas
    await seedPrompt({
      slug: "ab-eval-schema",
      system_template: "Prompt V1 control",
      default_route: "auto:fastest",
      json_schema: {
        type: "object",
        additionalProperties: false,
        required: ["legacy_code"],
        properties: { legacy_code: { type: "string" } },
      },
    });
    await seedPrompt({
      slug: "ab-eval-schema",
      system_template: "Prompt V2 treatment",
      default_route: "auto:fastest",
      json_schema: {
        type: "object",
        additionalProperties: false,
        required: ["customer_name", "total_vnd"],
        properties: {
          customer_name: { type: "string" },
          total_vnd: { type: "integer" },
        },
      },
    });

    // Activate prompt_ab with 0% traffic -> selects control (v1) even though latest is v2
    const createAbRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "MCP Eval Prompt AB",
          kind: "prompt_ab",
          control_ref: "ab-eval-schema@v1",
          treatment_ref: "ab-eval-schema@v2",
          traffic_pct: 0,
          status: "active",
        }),
      }),
    );
    expect(createAbRes.status).toBe(201);
    const abExp = (await createAbRes.json()) as { id: string };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (_input, init) => {
      const bodyObj =
        typeof init?.body === "string"
          ? (JSON.parse(init.body) as {
              messages?: Array<{ role: string; content: string }>;
            })
          : {};
      const sysMsg =
        bodyObj.messages?.find((m) => m.role === "system")?.content ?? "";
      if (sysMsg.includes("Prompt V1 control")) {
        return makeChatCompletionResponse(
          JSON.stringify({ legacy_code: "ORD-101" }),
        );
      }
      return makeChatCompletionResponse(
        JSON.stringify({ customer_name: "Minh", total_vnd: 50000 }),
      );
    });

    // Control (v1) must validate against v1's json_schema, NOT v2's
    const controlRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 401,
        method: "tools/call",
        params: {
          name: "gateway_eval_prompt",
          arguments: {
            prompt_slug: "ab-eval-schema",
            sample_input: "sample control input",
          },
        },
      }),
    );
    expect(controlRes.status).toBe(200);
    const controlBody = (await controlRes.json()) as {
      result: {
        isError: boolean;
        structuredContent: {
          prompt_ref: string;
          schema_valid: boolean;
          data: { legacy_code: string };
          schema_error: string | null;
        };
      };
    };
    expect(controlBody.result.isError).toBe(false);
    expect(controlBody.result.structuredContent.prompt_ref).toBe(
      "ab-eval-schema@v1",
    );
    expect(controlBody.result.structuredContent.schema_valid).toBe(true);
    expect(controlBody.result.structuredContent.schema_error).toBeNull();
    expect(controlBody.result.structuredContent.data).toEqual({
      legacy_code: "ORD-101",
    });

    // Flip traffic_pct to 100 -> treatment (v2) must validate against v2's json_schema
    const patchRes = await callWorker(
      new Request(`http://gateway.local/admin/experiments/${abExp.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ traffic_pct: 100 }),
      }),
    );
    expect(patchRes.status).toBe(200);

    const treatmentRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 402,
        method: "tools/call",
        params: {
          name: "gateway_eval_prompt",
          arguments: {
            prompt_slug: "ab-eval-schema",
            sample_input: "sample treatment input",
          },
        },
      }),
    );
    expect(treatmentRes.status).toBe(200);
    const treatmentBody = (await treatmentRes.json()) as {
      result: {
        isError: boolean;
        structuredContent: {
          prompt_ref: string;
          schema_valid: boolean;
          data: { customer_name: string; total_vnd: number };
          schema_error: string | null;
        };
      };
    };
    expect(treatmentBody.result.isError).toBe(false);
    expect(treatmentBody.result.structuredContent.prompt_ref).toBe(
      "ab-eval-schema@v2",
    );
    expect(treatmentBody.result.structuredContent.schema_valid).toBe(true);
    expect(treatmentBody.result.structuredContent.schema_error).toBeNull();
    expect(treatmentBody.result.structuredContent.data).toEqual({
      customer_name: "Minh",
      total_vnd: 50000,
    });
  });

  it("5. I-6/I-8 & MCP edge coverage: strict -32004 prompts/get, invalid tools/call args, invalid route -32602, notifications/* 202, and multi-prefix redaction", async () => {
    const { rawKey } = await createVirtualKey({
      name: "mcp-edge-cov",
      scopes: ["chat", "mcp"],
      rpm_limit: 50,
    });

    // Strict -32004 when prompts/get target does not exist
    const missingPromptRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 50,
        method: "prompts/get",
        params: { name: "no-such-prompt" },
      }),
    );
    expect(missingPromptRes.status).toBe(200);
    const missingPromptJson = (await missingPromptRes.json()) as {
      error: { code: number; message: string };
    };
    expect(missingPromptJson.error.code).toBe(-32004);

    // notifications/* (arbitrary notification without id) -> 202 empty body
    const customNotifRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        method: "notifications/cancelled",
      }),
    );
    expect(customNotifRes.status).toBe(202);
    expect(await customNotifRes.text()).toBe("");

    // Invalid tools/call arguments -> -32602
    const invalidArgCases = [
      { name: "gateway_complete", arguments: "not-an-object" },
      { name: "gateway_complete", arguments: { prompt: 123 } },
      { name: "gateway_complete", arguments: { prompt: "hi", max_tokens: -1 } },
      { name: "gateway_complete", arguments: { prompt: "hi", route: "groq:bad\nmodel" } },
      { name: "gateway_extract_json", arguments: { text: "hi", json_schema: "bad" } },
      { name: "gateway_extract_json", arguments: { text: "hi", json_schema: {}, route: "groq:bad model" } },
      { name: "gateway_eval_prompt", arguments: { prompt_slug: "x", sample_input: "y", expected_schema: [] } },
    ];
    for (let i = 0; i < invalidArgCases.length; i++) {
      const res = await callWorker(
        mcpPostRequest(rawKey, {
          jsonrpc: "2.0",
          id: 100 + i,
          method: "tools/call",
          params: invalidArgCases[i],
        }),
      );
      expect(res.status).toBe(200);
      const body = (await res.json()) as { error: { code: number } };
      expect(body.error.code).toBe(-32602);
    }

    // Multi-prefix secret redaction in MCP GatewayError messages (e.g. nvapi-, hf_, AQ., csk-)
    const { GatewayError } = await import("../src/errors");
    const { loadPromptBySpec } = await import("../src/prompts");
    void loadPromptBySpec;
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(
      new Error(
        "upstream failed nvapi-secret123456 hf_secret123456 AQ.secret12345678 csk-secret123456",
      ),
    );
    const errRes = await callWorker(
      mcpPostRequest(rawKey, {
        jsonrpc: "2.0",
        id: 200,
        method: "tools/call",
        params: {
          name: "gateway_complete",
          arguments: { prompt: "trigger error", route: "groq:openai/gpt-oss-20b" },
        },
      }),
    );
    expect(errRes.status).toBe(200);
    const errBody = (await errRes.json()) as { result: { isError: boolean } };
    expect(errBody.result.isError).toBe(true);

    // Direct redactSecrets verification on nvapi-, hf_, AQ., csk-, AIza, Bearer +/=:-
    const { redactSecrets } = await import("../src/redact");
    const redacted = redactSecrets(
      "Authorization: Bearer abc+/=:-123 nvapi-secret123456 hf_secret123456 AQ.secret12345678 csk-secret123456 AIzaSySecret12345",
    );
    expect(redacted).not.toContain("abc+/=:-123");
    expect(redacted).not.toContain("nvapi-secret123456");
    expect(redacted).not.toContain("hf_secret123456");
    expect(redacted).not.toContain("AQ.secret12345678");
    expect(redacted).not.toContain("csk-secret123456");
    expect(redacted).not.toContain("AIzaSySecret12345");
    void GatewayError;
  });
});
