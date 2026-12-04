import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearHealthCacheForTest } from "../src/circuit-breaker";
import { deterministicBucket } from "../src/experiments";
import worker from "../src/index";
import { applyPromptToBody, loadPromptBySpec } from "../src/prompts";
import type { ChatCompletionRequest, Env, ResolvedPrompt } from "../src/types";

const BASE_TEST_ENV: Partial<Env> = {
  GROQ_API_KEY: "gsk_test_prompt_exp",
  GEMINI_API_KEY: "gem_test_prompt_exp",
  MISTRAL_API_KEY: "mis_test_prompt_exp",
  CF_BYO_LORA_ID: "lora_test_id",
  CF_BYO_LORA_MODEL: "@cf/mistral/mistral-7b-instruct-v0.2-lora",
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
  name?: string;
  tenant_id?: string;
  privacy_mode?: "standard" | "strict";
} = {}): Promise<{ id: string; rawKey: string }> {
  const tenantId = opts.tenant_id ?? "ten_default";
  if (opts.privacy_mode === "strict") {
    await env.DB.prepare(
      `INSERT OR REPLACE INTO tenants (id, name, plan, privacy_mode, daily_budget_usd, is_active, created_at)
       VALUES (?1, ?2, 'free', 'strict', 0, 1, ?3)`,
    )
      .bind(tenantId, `Tenant ${tenantId}`, Math.floor(Date.now() / 1000))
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
        name: opts.name ?? "prompt-exp-test-key",
        tenant_id: tenantId,
        scopes: ["chat", "embed", "mcp"],
        allowed_routes: [
          "auto:fastest",
          "auto:smart",
          "auto:quota",
          "auto:distilled",
          "explicit",
        ],
        rpm_limit: 200,
        rpd_limit: 2000,
        tpm_limit: 500000,
      }),
    }),
  );
  expect(res.status).toBe(201);
  const body = (await res.json()) as { id: string; raw_key: string };
  return { id: body.id, rawKey: body.raw_key };
}

function makeOrderSchema(extraRequired: string[] = []) {
  return {
    type: "object",
    additionalProperties: false,
    required: ["customer_name", "total_vnd", ...extraRequired],
    properties: {
      customer_name: { type: "string" },
      total_vnd: { type: "integer" },
      ...(extraRequired.includes("city") ? { city: { type: "string" } } : {}),
    },
  };
}

function makeOpenAiJsonResponse(
  content: string,
  model = "qwen/qwen3.8-27b",
): Response {
  return new Response(
    JSON.stringify({
      id: "chatcmpl-prompt-1",
      object: "chat.completion",
      created: 1733270400,
      model,
      choices: [
        {
          index: 0,
          message: { role: "assistant", content },
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: 24,
        completion_tokens: 12,
        total_tokens: 36,
      },
    }),
    {
      status: 200,
      headers: { "Content-Type": "application/json" },
    },
  );
}

describe("Task 4: Prompt Registry, A/B & Canary Experiments & Runtime Resolution", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM flywheel_samples"),
      env.DB.prepare("DELETE FROM experiments"),
      env.DB.prepare("DELETE FROM prompts"),
      env.DB.prepare("DELETE FROM exact_cache"),
      env.DB.prepare("DELETE FROM request_logs"),
      env.DB.prepare("DELETE FROM hourly_rollups"),
      env.DB.prepare("DELETE FROM provider_health"),
      env.DB.prepare("DELETE FROM rate_limit_windows"),
      env.DB.prepare("DELETE FROM api_keys"),
      env.DB.prepare("DELETE FROM tenants WHERE id != 'ten_default'"),
    ]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("1. /admin/prompts creates auto-incremented & explicit versions, lists active prompts, and rejects invalid methods (405)", async () => {
    const createV1 = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "json-extract",
          system_template: "Extract order JSON v1.",
          json_schema: makeOrderSchema(),
          default_route: "auto:smart",
        }),
      }),
    );
    expect(createV1.status).toBe(201);
    const v1Body = (await createV1.json()) as {
      id: string;
      slug: string;
      version: number;
      prompt_ref: string;
      default_route: string;
      is_active: boolean;
      json_schema: Record<string, unknown> | null;
    };
    expect(v1Body.slug).toBe("json-extract");
    expect(v1Body.version).toBe(1);
    expect(v1Body.prompt_ref).toBe("json-extract@v1");
    expect(v1Body.default_route).toBe("auto:smart");
    expect(v1Body.is_active).toBe(true);
    expect(v1Body.json_schema).toEqual(makeOrderSchema());

    const createV2 = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "json-extract",
          system_template: "Extract order JSON v2 with city.",
          json_schema: JSON.stringify(makeOrderSchema(["city"])),
          default_route: "auto:distilled",
        }),
      }),
    );
    expect(createV2.status).toBe(201);
    const v2Body = (await createV2.json()) as { version: number; prompt_ref: string };
    expect(v2Body.version).toBe(2);
    expect(v2Body.prompt_ref).toBe("json-extract@v2");

    // Inactive v3 should be hidden from active_only=true (default)
    const createV3Inactive = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "json-extract",
          version: 3,
          system_template: "Inactive v3.",
          is_active: false,
        }),
      }),
    );
    expect(createV3Inactive.status).toBe(201);

    const listActive = await callWorker(
      new Request("http://gateway.local/admin/prompts?slug=json-extract", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(listActive.status).toBe(200);
    const activeData = (await listActive.json()) as {
      prompts: Array<{ version: number; is_active: boolean }>;
    };
    expect(activeData.prompts.map((p) => p.version)).toEqual([2, 1]);

    const listAll = await callWorker(
      new Request(
        "http://gateway.local/admin/prompts?slug=json-extract&active_only=false",
        {
          method: "GET",
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        },
      ),
    );
    expect(listAll.status).toBe(200);
    const allData = (await listAll.json()) as {
      prompts: Array<{ version: number; is_active: boolean }>;
    };
    expect(allData.prompts.map((p) => p.version)).toEqual([3, 2, 1]);

    // Unsupported method -> 405
    const badMethod = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "DELETE",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(badMethod.status).toBe(405);
  });

  it("2. X-GW-Prompt resolves exact @vN or latest active version, and missing prompt/version returns 404 not_found", async () => {
    const { rawKey } = await createVirtualKey();

    await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "order-tag",
          system_template: "System template v1",
          default_route: "auto:fastest",
        }),
      }),
    );
    await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "order-tag",
          system_template: "System template v2",
          default_route: "auto:fastest",
        }),
      }),
    );

    const exactLoaded = await loadPromptBySpec(env.DB, "order-tag@v1");
    expect(exactLoaded.version).toBe(1);
    expect(exactLoaded.promptRef).toBe("order-tag@v1");

    const latestLoaded = await loadPromptBySpec(env.DB, "order-tag");
    expect(latestLoaded.version).toBe(2);
    expect(latestLoaded.promptRef).toBe("order-tag@v2");

    await expect(loadPromptBySpec(env.DB, "order-tag@v0")).rejects.toMatchObject({
      status: 400,
      code: "invalid_request",
    });

    const missingSlugRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "nonexistent-slug",
        },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Hello" }],
        }),
      }),
    );
    expect(missingSlugRes.status).toBe(404);
    const missingSlugErr = (await missingSlugRes.json()) as {
      error: { code: string };
    };
    expect(missingSlugErr.error.code).toBe("not_found");

    const missingVersionRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "order-tag@v99",
        },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Hello" }],
        }),
      }),
    );
    expect(missingVersionRes.status).toBe(404);
    const missingVerErr = (await missingVersionRes.json()) as {
      error: { code: string };
    };
    expect(missingVerErr.error.code).toBe("not_found");
  });

  it("3. applyPromptToBody prepend/override, non-mutation, invalid X-GW-Prompt-Mode 400, and response_format merge", async () => {
    const prompt: ResolvedPrompt = {
      id: "prm_test_v1",
      slug: "json-extract",
      version: 1,
      promptRef: "json-extract@v1",
      systemTemplate: "Static cached prefix.",
      jsonSchema: makeOrderSchema(),
      defaultRoute: "auto:smart",
    };

    const originalBody: ChatCompletionRequest = {
      messages: [
        { role: "system", content: "Caller system msg" },
        { role: "user", content: "Extract: An 50k" },
      ],
      temperature: 0,
    };
    const originalSnapshot = structuredClone(originalBody);

    // Default (null / "") -> prepend at index 0 ahead of caller system message
    const prepended = applyPromptToBody(originalBody, prompt, null);
    expect(originalBody).toEqual(originalSnapshot);
    expect(prepended.messages).toEqual([
      { role: "system", content: "Static cached prefix." },
      { role: "system", content: "Caller system msg" },
      { role: "user", content: "Extract: An 50k" },
    ]);
    expect(prepended.response_format).toEqual({
      type: "json_schema",
      json_schema: {
        name: "json-extract",
        strict: true,
        schema: makeOrderSchema(),
      },
    });

    // override drops caller system messages and keeps caller response_format when provided
    const callerFmt = { type: "json_object" };
    const overridden = applyPromptToBody(
      { ...originalBody, response_format: callerFmt },
      prompt,
      "override",
    );
    expect(overridden.messages).toEqual([
      { role: "system", content: "Static cached prefix." },
      { role: "user", content: "Extract: An 50k" },
    ]);
    expect(overridden.response_format).toEqual(callerFmt);

    // Invalid X-GW-Prompt-Mode -> 400
    expect(() =>
      applyPromptToBody(originalBody, prompt, "append"),
    ).toThrowError(/invalid/i);

    const { rawKey } = await createVirtualKey();
    await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "mode-check",
          system_template: "Mode check template",
        }),
      }),
    );
    const badModeRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "mode-check",
          "X-GW-Prompt-Mode": "append",
        },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Hello" }],
        }),
      }),
    );
    expect(badModeRes.status).toBe(400);
    const badModeErr = (await badModeRes.json()) as {
      error: { code: string };
    };
    expect(badModeErr.error.code).toBe("invalid_request");
  });

  it("4. prompts.default_route takes precedence over env.DEFAULT_ROUTE_MODE when X-GW-Route and body.model do not specify a route", async () => {
    const { rawKey } = await createVirtualKey();
    await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "smart-prompt",
          system_template: "Be smart.",
          default_route: "auto:smart",
        }),
      }),
    );

    const seenModels: string[] = [];
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_input, init) => {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as {
          model?: string;
        };
        seenModels.push(parsed.model ?? "");
        return makeOpenAiJsonResponse("ok", parsed.model);
      });

    // Without X-GW-Route and without body.model -> uses prompt.default_route ("auto:smart" -> groq smart model qwen/qwen3.8-27b)
    // instead of DEFAULT_ROUTE_MODE ("auto:fastest" -> groq fast model openai/gpt-oss-20b).
    const res1 = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "smart-prompt",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Use prompt default route" }],
        }),
      }),
    );
    expect(res1.status).toBe(200);
    expect(res1.headers.get("X-GW-Model-Used")).toBe("qwen/qwen3.8-27b");
    expect(res1.headers.get("X-GW-Prompt-Version")).toBe("smart-prompt@v1");
    expect(seenModels[0]).toBe("qwen/qwen3.8-27b");

    // Explicit X-GW-Route overrides prompt.default_route
    const res2 = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "smart-prompt",
          "X-GW-Route": "auto:fastest",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Override with fastest" }],
        }),
      }),
    );
    expect(res2.status).toBe(200);
    expect(res2.headers.get("X-GW-Model-Used")).toBe("openai/gpt-oss-20b");
    expect(fetchSpy).toHaveBeenCalledTimes(2);
  });

  it("5. /admin/experiments manages prompt_ab, model_canary (fallback + cache isolation + diagnostic headers), and model_shadow (flywheel_samples + strict privacy skip)", async () => {
    const { rawKey } = await createVirtualKey();

    // Seed prompts v1 & v2 for prompt_ab
    await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "ab-extract",
          system_template: "Prompt V1 control",
          default_route: "auto:fastest",
        }),
      }),
    );
    await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "ab-extract",
          system_template: "Prompt V2 treatment",
          default_route: "auto:fastest",
        }),
      }),
    );

    // Verify deterministicBucket is pure and bounded 0..99
    const b1 = deterministicBucket("seed-alpha");
    expect(b1).toBe(deterministicBucket("seed-alpha"));
    expect(Number.isInteger(b1) && b1 >= 0 && b1 < 100).toBe(true);

    // Create prompt_ab experiment with 100% traffic -> always treatment
    const createAbRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "AB Extract v1 vs v2",
          kind: "prompt_ab",
          control_ref: "ab-extract@v1",
          treatment_ref: "ab-extract@v2",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(createAbRes.status).toBe(201);
    const abExp = (await createAbRes.json()) as { id: string; status: string };

    // Missing experiment PATCH -> 404, unsupported method -> 405
    const missingPatch = await callWorker(
      new Request("http://gateway.local/admin/experiments/exp_missing", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "paused" }),
      }),
    );
    expect(missingPatch.status).toBe(404);

    const badExpMethod = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "DELETE",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(badExpMethod.status).toBe(405);

    const sentSystems: string[] = [];
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_input, init) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          messages?: Array<{ role: string; content: string }>;
          model?: string;
        };
        sentSystems.push(body.messages?.[0]?.content ?? "");
        return makeOpenAiJsonResponse('{"ok":true}', body.model);
      });

    // Call 1 (100% treatment) -> MISS, gets v2 + X-GW-Experiment: <id>:treatment
    const abTreatRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "ab-extract",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Same message for AB cache isolation" }],
        }),
      }),
    );
    expect(abTreatRes.status).toBe(200);
    expect(abTreatRes.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(abTreatRes.headers.get("X-GW-Prompt-Version")).toBe("ab-extract@v2");
    expect(abTreatRes.headers.get("X-GW-Experiment")).toBe(`${abExp.id}:treatment`);
    expect(sentSystems[0]).toBe("Prompt V2 treatment");

    // Call 2 (identical body & header) -> HIT-L1, preserves diagnostic headers
    const abCacheHitRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "ab-extract",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Same message for AB cache isolation" }],
        }),
      }),
    );
    expect(abCacheHitRes.status).toBe(200);
    expect(abCacheHitRes.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(abCacheHitRes.headers.get("X-GW-Prompt-Version")).toBe("ab-extract@v2");
    expect(abCacheHitRes.headers.get("X-GW-Experiment")).toBe(`${abExp.id}:treatment`);
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // Flip prompt_ab to 0% traffic -> control (v1) MUST NOT cross-hit treatment's L1 entry
    const patchControl = await callWorker(
      new Request(`http://gateway.local/admin/experiments/${abExp.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ traffic_pct: 0 }),
      }),
    );
    expect(patchControl.status).toBe(200);

    const abCtrlRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "ab-extract",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Same message for AB cache isolation" }],
        }),
      }),
    );
    expect(abCtrlRes.status).toBe(200);
    expect(abCtrlRes.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(abCtrlRes.headers.get("X-GW-Prompt-Version")).toBe("ab-extract@v1");
    expect(abCtrlRes.headers.get("X-GW-Experiment")).toBe(`${abExp.id}:control`);
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Pause prompt_ab, then test model_canary with fallback when canary fails
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${abExp.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "paused" }),
      }),
    );

    const createCanaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Mistral canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "mistral:mistral-small-latest",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(createCanaryRes.status).toBe(201);
    const canaryExp = (await createCanaryRes.json()) as { id: string };

    fetchSpy.mockReset();
    // Attempt 1 (canary mistral) returns 503, Attempt 2 (teacher fallback groq) succeeds
    fetchSpy
      .mockResolvedValueOnce(new Response("canary down", { status: 503 }))
      .mockResolvedValueOnce(
        makeOpenAiJsonResponse("fallback ok", "openai/gpt-oss-20b"),
      );

    const canaryFallbackRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Canary failover check" }],
        }),
      }),
    );
    expect(canaryFallbackRes.status).toBe(200);
    expect(canaryFallbackRes.headers.get("X-GW-Provider")).toBe("groq");
    expect(canaryFallbackRes.headers.get("X-GW-Experiment")).toBe(
      `${canaryExp.id}:treatment`,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Roll back canary and activate model_shadow -> writes redacted flywheel_samples
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${canaryExp.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "rolled_back" }),
      }),
    );

    const createShadowRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Shadow Mistral",
          kind: "model_shadow",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "mistral:mistral-small-latest",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(createShadowRes.status).toBe(201);
    const shadowExp = (await createShadowRes.json()) as { id: string };

    const listExpsRes = await callWorker(
      new Request("http://gateway.local/admin/experiments?status=active", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(listExpsRes.status).toBe(200);
    const listExpsData = (await listExpsRes.json()) as {
      experiments: Array<{ id: string }>;
    };
    expect(listExpsData.experiments.map((e) => e.id)).toEqual([shadowExp.id]);

    fetchSpy.mockReset();
    fetchSpy
      .mockResolvedValueOnce(
        makeOpenAiJsonResponse('{"customer_name":"Lan","total_vnd":150000}'),
      )
      .mockResolvedValueOnce(
        makeOpenAiJsonResponse(
          '{"customer_name":"Lan","total_vnd":150000}',
          "mistral-small-latest",
        ),
      );

    const shadowCallRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          response_format: {
            type: "json_schema",
            json_schema: {
              name: "order",
              strict: true,
              schema: makeOrderSchema(),
            },
          },
          messages: [
            {
              role: "user",
              content:
                "Order for lan@example.com phone 0912345678 key gw_live_secret123456789",
            },
          ],
        }),
      }),
    );
    expect(shadowCallRes.status).toBe(200);
    expect(shadowCallRes.headers.get("X-GW-Provider")).toBe("groq");
    expect(shadowCallRes.headers.get("X-GW-Experiment")).toBe(
      `${shadowExp.id}:treatment`,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    const flywheelRow = await env.DB.prepare(
      `SELECT teacher_provider, teacher_model, input_redacted_json, output_json, schema_valid
       FROM flywheel_samples
       LIMIT 1`,
    ).first<{
      teacher_provider: string;
      teacher_model: string;
      input_redacted_json: string;
      output_json: string;
      schema_valid: number | null;
    }>();
    expect(flywheelRow).toBeTruthy();
    expect(flywheelRow?.teacher_provider).toBe("mistral");
    expect(flywheelRow?.teacher_model).toBe("mistral-small-latest");
    expect(flywheelRow?.schema_valid).toBe(1);
    expect(flywheelRow?.input_redacted_json).not.toContain("lan@example.com");
    expect(flywheelRow?.input_redacted_json).not.toContain("0912345678");
    expect(flywheelRow?.input_redacted_json).not.toContain("gw_live_secret123456789");

    // Strict privacy mode skips shadow experiment completely
    fetchSpy.mockReset();
    fetchSpy.mockResolvedValueOnce(
      makeOpenAiJsonResponse('{"customer_name":"Minh","total_vnd":90000}'),
    );
    const strictRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-Data-Privacy": "strict",
        },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Strict privacy no shadow" }],
        }),
      }),
    );
    expect(strictRes.status).toBe(200);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });
});
