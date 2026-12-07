import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearHealthCacheForTest } from "../src/circuit-breaker";
import {
  clearExperimentsCacheForTest,
  deterministicBucket,
  runShadowExperimentWaitUntil,
} from "../src/experiments";
import worker from "../src/index";
import {
  applyPromptToBody,
  clearPromptCacheForTest,
  loadPromptBySpec,
} from "../src/prompts";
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
    clearExperimentsCacheForTest();
    clearPromptCacheForTest();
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

  it("6. registers slugs differing only by punctuation ('json-extract' vs 'json.extract') without ID collision", async () => {
    const resHyphen = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "json-extract",
          system_template: "Hyphen prompt v1",
        }),
      }),
    );
    expect(resHyphen.status).toBe(201);
    const hyphenBody = (await resHyphen.json()) as {
      id: string;
      slug: string;
      version: number;
      prompt_ref: string;
    };
    expect(hyphenBody.slug).toBe("json-extract");
    expect(hyphenBody.version).toBe(1);
    expect(hyphenBody.prompt_ref).toBe("json-extract@v1");

    const resDot = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "json.extract",
          system_template: "Dot prompt v1",
        }),
      }),
    );
    expect(resDot.status).toBe(201);
    const dotBody = (await resDot.json()) as {
      id: string;
      slug: string;
      version: number;
      prompt_ref: string;
    };
    expect(dotBody.slug).toBe("json.extract");
    expect(dotBody.version).toBe(1);
    expect(dotBody.prompt_ref).toBe("json.extract@v1");
    expect(dotBody.id).not.toBe(hyphenBody.id);
  });

  it("7. X-Commercial-Safe: true skips model_shadow targeting nvidia-nim and strips stream_options from shadow payloads", async () => {
    const { rawKey } = await createVirtualKey();

    const createShadowRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Shadow NVIDIA NIM",
          kind: "model_shadow",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "nvidia-nim:qwen/qwen3.5-9b",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(createShadowRes.status).toBe(201);
    const shadowExp = (await createShadowRes.json()) as { id: string };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_input, init) => {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as {
          model?: string;
        };
        return makeOpenAiJsonResponse("ok", parsed.model);
      });

    // Commercial-safe request must skip nvidia-nim shadow dispatch and header
    const safeRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-Commercial-Safe": "true",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          messages: [{ role: "user", content: "Commercial safe request" }],
        }),
      }),
      { NVIDIA_NIM_API_KEY: "nv_test_key" },
    );
    expect(safeRes.status).toBe(200);
    expect(safeRes.headers.get("X-GW-Provider")).toBe("groq");
    expect(safeRes.headers.get("X-GW-Experiment")).toBeNull();
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    const sampleCountAfterSafe = await env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM flywheel_samples",
    ).first<{ cnt: number }>();
    expect(Number(sampleCountAfterSafe?.cnt ?? 0)).toBe(0);

    // Without X-Commercial-Safe, shadow dispatches to nvidia-nim without stream_options
    fetchSpy.mockClear();
    const unsafeRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          stream_options: { include_usage: true },
          messages: [{ role: "user", content: "Non commercial safe request" }],
        }),
      }),
      { NVIDIA_NIM_API_KEY: "nv_test_key" },
    );
    expect(unsafeRes.status).toBe(200);
    expect(unsafeRes.headers.get("X-GW-Experiment")).toBe(
      `${shadowExp.id}:treatment`,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    const shadowFetchCall = fetchSpy.mock.calls[1];
    expect(String(shadowFetchCall[0])).toContain("integrate.api.nvidia.com");
    const shadowPayload = JSON.parse(
      String(shadowFetchCall[1]?.body ?? "{}"),
    ) as Record<string, unknown>;
    expect(shadowPayload.stream).toBe(false);
    expect(shadowPayload.stream_options).toBeUndefined();
  });

  it("8. ineligible model_canary (strict privacy on gemini or OPEN circuit) neither activates canary nor leaks :treatment into X-GW-Experiment or L1 cache", async () => {
    const { rawKey } = await createVirtualKey();

    // Case A: gemini canary + X-Data-Privacy: strict
    const geminiCanaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Gemini Canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "gemini:gemini-3.5-flash-lite",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(geminiCanaryRes.status).toBe(201);
    const geminiCanary = (await geminiCanaryRes.json()) as { id: string };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_input, init) => {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as {
          model?: string;
        };
        return makeOpenAiJsonResponse(
          `from:${parsed.model ?? "unknown"}`,
          parsed.model,
        );
      });

    // Standard request hits gemini canary and caches under <canary>:treatment
    const standardRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Canary eligibility isolation" }],
        }),
      }),
    );
    expect(standardRes.status).toBe(200);
    expect(standardRes.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(standardRes.headers.get("X-GW-Provider")).toBe("gemini");
    expect(standardRes.headers.get("X-GW-Experiment")).toBe(
      `${geminiCanary.id}:treatment`,
    );

    // Strict privacy request bypasses cache, MUST NOT activate gemini canary, and MUST NOT leak :treatment header
    const strictRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-Data-Privacy": "strict",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Canary eligibility isolation" }],
        }),
      }),
    );
    expect(strictRes.status).toBe(200);
    expect(strictRes.headers.get("X-GW-Cache-Status")).toBe("BYPASS");
    expect(strictRes.headers.get("X-GW-Provider")).toBe("groq");
    expect(strictRes.headers.get("X-GW-Experiment")).toBeNull();
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Case A2: X-Commercial-Safe: true with nvidia-nim canary must NOT hit treatment L1 cache or leak :treatment
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${geminiCanary.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "rolled_back" }),
      }),
    );
    const nimCanaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "NVIDIA NIM Canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "nvidia-nim:qwen/qwen3.5-9b",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(nimCanaryRes.status).toBe(201);
    const nimCanary = (await nimCanaryRes.json()) as { id: string };

    fetchSpy.mockClear();
    const nimStandardRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Commercial-safe canary L1 check" }],
        }),
      }),
      { NVIDIA_NIM_API_KEY: "nv_test_key", GEMINI_API_KEY: "" },
    );
    expect(nimStandardRes.status).toBe(200);
    expect(nimStandardRes.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(nimStandardRes.headers.get("X-GW-Provider")).toBe("nvidia-nim");
    expect(nimStandardRes.headers.get("X-GW-Experiment")).toBe(
      `${nimCanary.id}:treatment`,
    );

    const nimCommercialSafeRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-Commercial-Safe": "true",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Commercial-safe canary L1 check" }],
        }),
      }),
      { NVIDIA_NIM_API_KEY: "nv_test_key", GEMINI_API_KEY: "" },
    );
    expect(nimCommercialSafeRes.status).toBe(200);
    expect(nimCommercialSafeRes.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(nimCommercialSafeRes.headers.get("X-GW-Provider")).toBe("groq");
    expect(nimCommercialSafeRes.headers.get("X-GW-Experiment")).toBeNull();
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Second commercial-safe request hits its own "none" cache entry cleanly
    const nimCommercialSafeHitRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-Commercial-Safe": "true",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Commercial-safe canary L1 check" }],
        }),
      }),
      { NVIDIA_NIM_API_KEY: "nv_test_key", GEMINI_API_KEY: "" },
    );
    expect(nimCommercialSafeHitRes.status).toBe(200);
    expect(nimCommercialSafeHitRes.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(nimCommercialSafeHitRes.headers.get("X-GW-Provider")).toBe("cache");
    expect(nimCommercialSafeHitRes.headers.get("X-GW-Model-Used")).toBe(
      "openai/gpt-oss-20b",
    );
    expect(nimCommercialSafeHitRes.headers.get("X-GW-Experiment")).toBeNull();
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Case B: OPEN circuit breaker on mistral canary drops canary + header + treatment cache key
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${nimCanary.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "rolled_back" }),
      }),
    );

    const mistralCanaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Mistral Open Circuit Canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "mistral:mistral-small-latest",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(mistralCanaryRes.status).toBe(201);
    const mistralCanary = (await mistralCanaryRes.json()) as { id: string };

    const nowSec = Math.floor(Date.now() / 1000);
    await env.DB.prepare(
      `INSERT OR REPLACE INTO provider_health (
         provider, circuit_state, ewma_ttft_ms, consecutive_failures,
         cooldown_until, daily_requests, daily_tokens, quota_day, last_error_code, updated_at
       ) VALUES ('mistral', 'OPEN', 500, 3, ?1, 0, 0, '2026-12-04', 'upstream_503', ?2)`,
    )
      .bind(nowSec + 300, nowSec)
      .run();
    clearHealthCacheForTest();

    fetchSpy.mockClear();
    const openCircuitRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Open circuit canary isolation" }],
        }),
      }),
      { GEMINI_API_KEY: "" },
    );
    expect(openCircuitRes.status).toBe(200);
    expect(openCircuitRes.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(openCircuitRes.headers.get("X-GW-Provider")).toBe("groq");
    expect(openCircuitRes.headers.get("X-GW-Experiment")).toBeNull();
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // Once circuit closes, treatment request must MISS instead of reading the OPEN-circuit fallback cache
    await env.DB.prepare(
      "UPDATE provider_health SET circuit_state = 'CLOSED', cooldown_until = 0 WHERE provider = 'mistral'",
    ).run();
    clearHealthCacheForTest();

    const closedCircuitRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Open circuit canary isolation" }],
        }),
      }),
      { GEMINI_API_KEY: "" },
    );
    expect(closedCircuitRes.status).toBe(200);
    expect(closedCircuitRes.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(closedCircuitRes.headers.get("X-GW-Provider")).toBe("mistral");
    expect(closedCircuitRes.headers.get("X-GW-Experiment")).toBe(
      `${mistralCanary.id}:treatment`,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(2);
  });

  it("9. concurrent prompt_ab + model_canary (+ model_shadow) compose cleanly in cache keys and X-GW-Experiment without collision", async () => {
    const { rawKey } = await createVirtualKey();

    await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "combo-prompt",
          system_template: "Combo V1",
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
          slug: "combo-prompt",
          system_template: "Combo V2",
          default_route: "auto:fastest",
        }),
      }),
    );

    const abRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Combo Prompt AB",
          kind: "prompt_ab",
          control_ref: "combo-prompt@v1",
          treatment_ref: "combo-prompt@v2",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(abRes.status).toBe(201);
    const abExp = (await abRes.json()) as { id: string };

    const canaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Combo Canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "nvidia-nim:qwen/qwen3.5-9b",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(canaryRes.status).toBe(201);
    const canaryExp = (await canaryRes.json()) as { id: string };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_input, init) => {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as {
          model?: string;
        };
        return makeOpenAiJsonResponse("combo-ok", parsed.model);
      });

    // Both active: prompt_ab treatment + model_canary treatment
    const resBothTreat = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "combo-prompt",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Concurrent experiment check" }],
        }),
      }),
      { NVIDIA_NIM_API_KEY: "nv_test_key" },
    );
    expect(resBothTreat.status).toBe(200);
    expect(resBothTreat.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(resBothTreat.headers.get("X-GW-Provider")).toBe("nvidia-nim");
    expect(resBothTreat.headers.get("X-GW-Prompt-Version")).toBe(
      "combo-prompt@v2",
    );
    expect(resBothTreat.headers.get("X-GW-Experiment")).toBe(
      `${abExp.id}:treatment,${canaryExp.id}:treatment`,
    );

    // Repeat -> HIT-L1 with identical composed header
    const resBothHit = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "combo-prompt",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Concurrent experiment check" }],
        }),
      }),
      { NVIDIA_NIM_API_KEY: "nv_test_key" },
    );
    expect(resBothHit.status).toBe(200);
    expect(resBothHit.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(resBothHit.headers.get("X-GW-Experiment")).toBe(
      `${abExp.id}:treatment,${canaryExp.id}:treatment`,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // Switch canary to 0% (control) while prompt_ab stays 100% -> MUST MISS (no cache collision!)
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${canaryExp.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ traffic_pct: 0 }),
      }),
    );

    const resAbTreatCanaryCtrl = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "combo-prompt",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Concurrent experiment check" }],
        }),
      }),
    );
    expect(resAbTreatCanaryCtrl.status).toBe(200);
    expect(resAbTreatCanaryCtrl.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(resAbTreatCanaryCtrl.headers.get("X-GW-Provider")).toBe("groq");
    expect(resAbTreatCanaryCtrl.headers.get("X-GW-Experiment")).toBe(
      `${abExp.id}:treatment,${canaryExp.id}:control`,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Pause canary and activate model_shadow -> shadow is excluded from cache key (HIT-L1 on prompt_ab-only entry after warm)
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${canaryExp.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "paused" }),
      }),
    );

    const resPromptOnlyWarm = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "combo-prompt",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Concurrent experiment check" }],
        }),
      }),
    );
    expect(resPromptOnlyWarm.status).toBe(200);
    expect(resPromptOnlyWarm.headers.get("X-GW-Cache-Status")).toBe("MISS");
    expect(resPromptOnlyWarm.headers.get("X-GW-Experiment")).toBe(
      `${abExp.id}:treatment`,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(3);

    const shadowRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Combo Shadow",
          kind: "model_shadow",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "mistral:mistral-small-latest",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(shadowRes.status).toBe(201);
    const shadowExp = (await shadowRes.json()) as { id: string };

    // Because model_shadow does not alter client responses, it hits the prompt_ab L1 cache
    // while reporting both prompt_ab and model_shadow in X-GW-Experiment.
    const resAbPlusShadowHit = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Prompt": "combo-prompt",
        },
        body: JSON.stringify({
          temperature: 0,
          messages: [{ role: "user", content: "Concurrent experiment check" }],
        }),
      }),
    );
    expect(resAbPlusShadowHit.status).toBe(200);
    expect(resAbPlusShadowHit.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(resAbPlusShadowHit.headers.get("X-GW-Experiment")).toBe(
      `${abExp.id}:treatment,${shadowExp.id}:treatment`,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(3);
  });

  it("10. Spec Imp #1 & I-1/I-6: model_canary falls back to Teacher on JSON schema failure without caching, and shadow flywheel caps redaction depth + secrets", async () => {
    const { rawKey } = await createVirtualKey();

    // Activate model_canary targeting mistral (HTTP Student) with 100% traffic
    const canaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Schema Canary Fallback",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "mistral:mistral-small-latest",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(canaryRes.status).toBe(201);
    const canaryExp = (await canaryRes.json()) as { id: string };

    // Student (mistral) returns HTTP 200 with invalid JSON against json_schema -> fails over to Teacher (groq)
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("api.mistral.ai")) {
          return makeOpenAiJsonResponse(
            JSON.stringify({ customer_name: "OnlyNameMissingTotal" }),
            "mistral-small-latest",
          );
        }
        return makeOpenAiJsonResponse(
          JSON.stringify({ customer_name: "Chi Lan", total_vnd: 250000 }),
          "openai/gpt-oss-20b",
        );
      });

    const schemaBody = {
      temperature: 0,
      response_format: {
        type: "json_schema",
        json_schema: {
          name: "order",
          strict: true,
          schema: makeOrderSchema(),
        },
      },
      messages: [{ role: "user", content: "Canary schema fallback order test" }],
    };

    const res1 = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(schemaBody),
      }),
    );
    expect(res1.status).toBe(200);
    expect(res1.headers.get("X-GW-Provider")).toBe("groq");
    expect(res1.headers.get("X-GW-Experiment")).toBe(`${canaryExp.id}:treatment`);
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    const json1 = (await res1.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(JSON.parse(json1.choices[0].message.content)).toEqual({
      customer_name: "Chi Lan",
      total_vnd: 250000,
    });

    // Verify mistral recorded canary_schema_invalid failure in provider_health
    const mistralHealth = await env.DB.prepare(
      "SELECT consecutive_failures, last_error_code FROM provider_health WHERE provider = 'mistral'",
    ).first<{ consecutive_failures: number; last_error_code: string | null }>();
    expect(mistralHealth).toEqual({
      consecutive_failures: 1,
      last_error_code: "canary_schema_invalid",
    });

    // Next identical request hits L1 cache populated ONLY by Teacher's valid output (never Student's invalid output)
    fetchSpy.mockClear();
    const res2 = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(schemaBody),
      }),
    );
    expect(res2.status).toBe(200);
    expect(res2.headers.get("X-GW-Cache-Status")).toBe("HIT-L1");
    expect(fetchSpy).not.toHaveBeenCalled();

    // Pause HTTP canary, test cf-byo-lora canary non-JSON HTTP 200 falling back to Teacher
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${canaryExp.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "paused" }),
      }),
    );
    const loraCanaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "LoRA Schema Canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "cf-byo-lora:@cf/mistral/mistral-7b-instruct-v0.2-lora",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(loraCanaryRes.status).toBe(201);
    const loraCanary = (await loraCanaryRes.json()) as { id: string };

    const aiRunBad = vi.fn(async () => ({ response: "not-valid-json-from-lora" }));
    fetchSpy.mockResolvedValueOnce(
      makeOpenAiJsonResponse(
        JSON.stringify({ customer_name: "Anh Tuan", total_vnd: 99000 }),
        "openai/gpt-oss-20b",
      ),
    );
    const loraFallbackRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify(schemaBody),
      }),
      { AI: { run: aiRunBad } as unknown as Ai },
    );
    expect(loraFallbackRes.status).toBe(200);
    expect(aiRunBad).toHaveBeenCalledTimes(1);
    expect(loraFallbackRes.headers.get("X-GW-Provider")).toBe("groq");

    // Roll back canary, activate model_shadow with deeply nested content (>32) & new key prefixes
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${loraCanary.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "rolled_back" }),
      }),
    );
    await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Shadow Redact Depth",
          kind: "model_shadow",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "mistral:mistral-small-latest",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );

    fetchSpy.mockReset();
    fetchSpy
      .mockResolvedValueOnce(makeOpenAiJsonResponse("primary ok"))
      .mockResolvedValueOnce(
        makeOpenAiJsonResponse("shadow AQ.secret1234567890 csk-secretkey1234"),
      );

    const shadowSecretsRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          messages: [
            {
              role: "user",
              content: "Check nvapi-secret123456 hf_secret123456",
            },
          ],
        }),
      }),
    );
    expect(shadowSecretsRes.status).toBe(200);

    const sampleRow = await env.DB.prepare(
      "SELECT input_redacted_json, output_json FROM flywheel_samples ORDER BY created_at DESC LIMIT 1",
    ).first<{ input_redacted_json: string; output_json: string }>();
    expect(sampleRow).toBeTruthy();
    expect(sampleRow?.input_redacted_json).not.toContain("nvapi-secret123456");
    expect(sampleRow?.input_redacted_json).not.toContain("hf_secret123456");
    expect(sampleRow?.output_json).not.toContain("AQ.secret1234567890");
    expect(sampleRow?.output_json).not.toContain("csk-secretkey1234");

    // I-1: Direct shadow redaction depth guard truncates > 32 nesting cleanly
    let deepContent: unknown = "nvapi-secretkey1234 hf_secretkey1234";
    for (let i = 0; i < 36; i += 1) {
      deepContent = { nested: deepContent };
    }
    fetchSpy.mockReset();
    fetchSpy.mockResolvedValueOnce(makeOpenAiJsonResponse("shadow depth ok"));
    const shadowCtx = createExecutionContext();
    runShadowExperimentWaitUntil(
      shadowCtx,
      { ...(env as unknown as Env), ...BASE_TEST_ENV },
      {
        tenantId: "ten_default",
        tenantPlan: "free",
        privacyMode: "standard",
        dailyBudgetUsd: 0,
        apiKeyId: "key_shadow_depth",
        scopes: ["chat"],
        allowedRoutes: ["auto:fastest"],
        rpmLimit: 100,
        rpdLimit: 1000,
        tpmLimit: 100000,
        isInternal: false,
      },
      "req-shadow-depth-1",
      {
        messages: [
          {
            role: "user",
            content: [deepContent as Record<string, unknown>],
          },
        ],
      },
      null,
      {
        provider: "mistral",
        model: "mistral-small-latest",
        experimentRef: "exp_shadow_depth:treatment",
      },
    );
    await waitOnExecutionContext(shadowCtx);
    const depthSample = await env.DB.prepare(
      "SELECT input_redacted_json FROM flywheel_samples WHERE request_id = 'req-shadow-depth-1'",
    ).first<{ input_redacted_json: string }>();
    expect(depthSample?.input_redacted_json).toContain("[REDACTED_DEPTH]");
    expect(depthSample?.input_redacted_json).not.toContain("nvapi-secretkey1234");
  });

  it("11. enforces shadow fetch AbortController timeout/body-cancel/4MiB cap, experiment OCC 409, and safe integer bounds", async () => {
    const baseAuth: import("../src/types").AuthContext = {
      tenantId: "ten_default",
      tenantPlan: "free",
      privacyMode: "standard",
      dailyBudgetUsd: 0,
      apiKeyId: "key_shadow_hardening",
      scopes: ["chat"],
      allowedRoutes: ["auto:fastest"],
      rpmLimit: 100,
      rpdLimit: 1000,
      tpmLimit: 100000,
      isInternal: false,
    };

    // 11a. !res.ok cancels shadow response body cleanly
    let errorBodyCancelled = false;
    const errorStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode("upstream error"));
      },
      cancel() {
        errorBodyCancelled = true;
      },
    });
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(errorStream, { status: 503 }),
    );
    const ctxErr = createExecutionContext();
    runShadowExperimentWaitUntil(
      ctxErr,
      { ...(env as unknown as Env), ...BASE_TEST_ENV },
      baseAuth,
      "req-shadow-err-cancel",
      { messages: [{ role: "user", content: "hi" }] },
      null,
      {
        provider: "mistral",
        model: "mistral-small-latest",
        experimentRef: "exp_shadow_err:treatment",
      },
    );
    await waitOnExecutionContext(ctxErr);
    expect(errorBodyCancelled).toBe(true);
    expect(fetchSpy.mock.calls[0]?.[1]?.signal).toBeInstanceOf(AbortSignal);

    // 11b. > 4 MiB shadow response is capped & cancelled without inserting flywheel_samples
    let largeBodyCancelled = false;
    const fiveMib = new Uint8Array(5 * 1024 * 1024);
    const largeStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(fiveMib);
      },
      cancel() {
        largeBodyCancelled = true;
      },
    });
    fetchSpy.mockReset();
    fetchSpy.mockResolvedValueOnce(
      new Response(largeStream, { status: 200 }),
    );
    const ctxLarge = createExecutionContext();
    runShadowExperimentWaitUntil(
      ctxLarge,
      { ...(env as unknown as Env), ...BASE_TEST_ENV },
      baseAuth,
      "req-shadow-too-large",
      { messages: [{ role: "user", content: "hi" }] },
      null,
      {
        provider: "mistral",
        model: "mistral-small-latest",
        experimentRef: "exp_shadow_cap:treatment",
      },
    );
    await waitOnExecutionContext(ctxLarge);
    expect(largeBodyCancelled).toBe(true);
    const missingSample = await env.DB.prepare(
      "SELECT id FROM flywheel_samples WHERE request_id = 'req-shadow-too-large'",
    ).first();
    expect(missingSample).toBeNull();

    // 11c. Safe integer bounds on prompt version and experiment traffic_pct
    const badVersionRes = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "bounded-prompt",
          system_template: "Hi",
          version: 1_000_001,
        }),
      }),
    );
    expect(badVersionRes.status).toBe(400);

    // 11d. Optimistic concurrency check (409 conflict) on PATCH /admin/experiments/:id
    const expCreateRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "OCC Test Exp",
          kind: "model_shadow",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "mistral:mistral-small-latest",
          traffic_pct: 10,
          status: "active",
        }),
      }),
    );
    expect(expCreateRes.status).toBe(201);
    const createdExp = (await expCreateRes.json()) as { id: string };

    const realPrepare = env.DB.prepare.bind(env.DB);
    const occDb = {
      prepare: (sql: string) => {
        const stmt = realPrepare(sql);
        if (sql.trimStart().startsWith("UPDATE experiments")) {
          return {
            bind: (...args: unknown[]) => ({
              run: async () => {
                void args;
                return { success: true, meta: { changes: 0 } };
              },
            }),
          } as unknown as D1PreparedStatement;
        }
        return stmt;
      },
    } as unknown as D1Database;

    const expOccRes = await callWorker(
      new Request(`http://gateway.local/admin/experiments/${createdExp.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "paused" }),
      }),
      { DB: occDb },
    );
    expect(expOccRes.status).toBe(409);
  });

  it("12. enforces ProxyLLM pinned model across /admin/experiments, legacy DB experiment rows, and canary provider deduplication", async () => {
    const { rawKey } = await createVirtualKey();
    const proxyEnv: Partial<Env> = {
      PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1",
      PROXYLLM_API_KEY: "pxy_test_exp_key_1234",
      PROXYLLM_MODEL: "claude-sonnet-5-5",
    };

    // 12a. POST /admin/experiments rejects non-pinned proxyllm:gpt-5 for model_canary and model_shadow
    for (const kind of ["model_canary", "model_shadow"] as const) {
      const badExpRes = await callWorker(
        new Request("http://gateway.local/admin/experiments", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            name: `Reject unpinned ${kind}`,
            kind,
            control_ref: "groq:openai/gpt-oss-20b",
            treatment_ref: "proxyllm:gpt-5",
            traffic_pct: 100,
            status: "active",
          }),
        }),
        proxyEnv,
      );
      expect(badExpRes.status).toBe(400);
      const errBody = (await badExpRes.json()) as { error: { code: string } };
      expect(errBody.error.code).toBe("invalid_request");
    }

    // 12b. Legacy DB rows with proxyllm:gpt-5 (both canary and shadow) are ignored cleanly without poisoning provider_health
    const nowSec = Math.floor(Date.now() / 1000);
    await env.DB.prepare(
      `INSERT INTO experiments (id, name, kind, control_ref, treatment_ref, traffic_pct, status, created_at, updated_at)
       VALUES (?1, ?2, 'model_canary', 'groq:openai/gpt-oss-20b', 'proxyllm:gpt-5', 100, 'active', ?3, ?3)`,
    )
      .bind("exp_legacy_canary_proxy", "Legacy Proxy Canary", nowSec)
      .run();
    await env.DB.prepare(
      `INSERT INTO experiments (id, name, kind, control_ref, treatment_ref, traffic_pct, status, created_at, updated_at)
       VALUES (?1, ?2, 'model_shadow', 'groq:openai/gpt-oss-20b', 'proxyllm:gpt-5', 100, 'active', ?3, ?3)`,
    )
      .bind("exp_legacy_shadow_proxy", "Legacy Proxy Shadow", nowSec)
      .run();
    clearExperimentsCacheForTest();

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(makeOpenAiJsonResponse("legacy-ignored-ok"));

    const res = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "Legacy proxyllm experiment" }],
        }),
      }),
      proxyEnv,
    );
    expect(res.status).toBe(200);
    expect(res.headers.get("X-GW-Provider")).toBe("groq");
    expect(res.headers.get("X-GW-Experiment")).toBeNull();
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    const proxyHealth = await env.DB.prepare(
      "SELECT circuit_state, consecutive_failures FROM provider_health WHERE provider = 'proxyllm'",
    ).first();
    expect(proxyHealth).toBeNull();

    // 12c. Canary targeting groq:<alt-model> deduplicates groq in the failover chain (never tries groq twice)
    await env.DB.prepare(
      "UPDATE experiments SET status = 'paused' WHERE id IN ('exp_legacy_canary_proxy', 'exp_legacy_shadow_proxy')",
    ).run();
    const groqCanaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Groq Alt Model Canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "groq:llama-3.3-70b-versatile",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(groqCanaryRes.status).toBe(201);

    const calledUrls: string[] = [];
    fetchSpy.mockReset();
    fetchSpy.mockImplementation(async (input) => {
      const url = String(input);
      calledUrls.push(url);
      if (url.includes("api.groq.com")) {
        return new Response("groq failed", { status: 503 });
      }
      return makeOpenAiJsonResponse("dedup-failover-ok", "mistral-small-latest");
    });

    const dedupRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "Canary dedup test" }],
        }),
      }),
      { GEMINI_API_KEY: "" },
    );
    expect(dedupRes.status).toBe(200);
    expect(calledUrls.filter((u) => u.includes("api.groq.com"))).toHaveLength(1);
    expect(dedupRes.headers.get("X-GW-Provider")).toBe("mistral");
  });

  it("13. [I-2] prevents model_canary targeting cf-byo-lora or workers-ai from hijacking tools requests or leaking :treatment headers/cache", async () => {
    const { rawKey } = await createVirtualKey();

    // 13a. Activate cf-byo-lora canary at 100%
    const loraCanaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "LoRA Tools Guard Canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "cf-byo-lora:@cf/mistral/mistral-7b-instruct-v0.2-lora",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(loraCanaryRes.status).toBe(201);
    const loraCanary = (await loraCanaryRes.json()) as { id: string };

    const aiRunSpy = vi.fn(async () => ({
      response: "should-not-be-called-for-tools",
    }));
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_input, init) => {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as {
          model?: string;
        };
        return makeOpenAiJsonResponse("teacher-tools-ok", parsed.model);
      });

    const toolsRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          tools: [
            {
              type: "function",
              function: {
                name: "lookup_order",
                parameters: {
                  type: "object",
                  properties: { id: { type: "string" } },
                  required: ["id"],
                  additionalProperties: false,
                },
              },
            },
          ],
          messages: [{ role: "user", content: "Look up order ORD-1" }],
        }),
      }),
      { AI: { run: aiRunSpy } as unknown as Ai },
    );

    expect(toolsRes.status).toBe(200);
    expect(aiRunSpy).not.toHaveBeenCalled();
    expect(toolsRes.headers.get("X-GW-Provider")).toBe("groq");
    expect(toolsRes.headers.get("X-GW-Experiment")).toBeNull();
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // 13b. Pause cf-byo-lora canary, activate workers-ai canary at 100%
    await callWorker(
      new Request(`http://gateway.local/admin/experiments/${loraCanary.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "paused" }),
      }),
    );

    const waiCanaryRes = await callWorker(
      new Request("http://gateway.local/admin/experiments", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Workers AI Structured Guard Canary",
          kind: "model_canary",
          control_ref: "groq:openai/gpt-oss-20b",
          treatment_ref: "workers-ai:@cf/meta/llama-3.1-8b-instruct",
          traffic_pct: 100,
          status: "active",
        }),
      }),
    );
    expect(waiCanaryRes.status).toBe(201);
    const waiCanary = (await waiCanaryRes.json()) as { id: string };

    // Structured json_schema request skips workers-ai canary
    fetchSpy.mockClear();
    const waiJsonRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          response_format: {
            type: "json_schema",
            json_schema: {
              name: "order",
              strict: true,
              schema: makeOrderSchema(),
            },
          },
          messages: [{ role: "user", content: "Extract JSON" }],
        }),
      }),
      { AI: { run: aiRunSpy } as unknown as Ai },
    );
    expect(waiJsonRes.status).toBe(200);
    expect(aiRunSpy).not.toHaveBeenCalled();
    expect(waiJsonRes.headers.get("X-GW-Provider")).toBe("groq");
    expect(waiJsonRes.headers.get("X-GW-Experiment")).toBeNull();

    // Plain text request with response_format: { type: "text" } DOES route to workers-ai canary
    const aiTextRun = vi.fn(async () => ({
      response: "workers-ai-text-ok",
      usage: { prompt_tokens: 4, completion_tokens: 3, total_tokens: 7 },
    }));
    const waiTextRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Cache": "bypass",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          response_format: { type: "text" },
          messages: [{ role: "user", content: "Plain text greeting" }],
        }),
      }),
      { AI: { run: aiTextRun } as unknown as Ai },
    );
    expect(waiTextRes.status).toBe(200);
    expect(aiTextRun).toHaveBeenCalledTimes(1);
    expect(waiTextRes.headers.get("X-GW-Provider")).toBe("workers-ai");
    expect(waiTextRes.headers.get("X-GW-Experiment")).toBe(
      `${waiCanary.id}:treatment`,
    );
  });
});
