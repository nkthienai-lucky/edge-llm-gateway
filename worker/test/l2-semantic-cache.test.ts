import {
  env,
  createExecutionContext,
  waitOnExecutionContext,
} from "cloudflare:test";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearHealthCacheForTest } from "../src/circuit-breaker";
import { clearL0CacheForDb, storeExactCache } from "../src/cache";
import { canonicalCacheKey } from "../src/canonical";
import worker from "../src/index";
import { computeSchemaHash } from "../src/schema-check";
import {
  MIN_SEMANTIC_TEXT_CHARS,
  buildSemanticVectorId,
  extractSingleTurnSemanticText,
  isSemanticCacheEligible,
  lookupSemanticCache,
  upsertSemanticCacheVector,
} from "../src/semantic-cache";
import type {
  CacheDecision,
  ChatCompletionRequest,
  Env,
} from "../src/types";

const BASE_TEST_ENV: Partial<Env> = {
  GROQ_API_KEY: "gsk_test_semantic_cache",
  DEFAULT_ROUTE_MODE: "auto:fastest",
  ENABLE_SEMANTIC_CACHE: "true",
  SEMANTIC_CACHE_THRESHOLD: "0.96",
  CF_EMBEDDING_MODEL: "@cf/qwen/qwen3-embedding-0.6b",
};

function makeOrderResponseFormat(requiredFields: string[] = ["customer_name", "total_vnd"]) {
  return {
    type: "json_schema",
    json_schema: {
      name: "order_extract",
      strict: true,
      schema: {
        type: "object",
        additionalProperties: false,
        required: requiredFields,
        properties: {
          customer_name: { type: "string" },
          total_vnd: { type: "integer" },
        },
      },
    },
  };
}

function makeCompletionPayload(content: string, model = "openai/gpt-oss-20b"): string {
  return JSON.stringify({
    id: "chatcmpl-semantic-1",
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
      prompt_tokens: 20,
      completion_tokens: 10,
      total_tokens: 30,
    },
  });
}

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

async function callWorkerStream(
  req: Request,
  overrideEnv: Partial<Env> = {},
): Promise<{ res: Response; text: string }> {
  const ctx = createExecutionContext();
  const res = await worker.fetch(
    req,
    { ...(env as unknown as Env), ...BASE_TEST_ENV, ...overrideEnv },
    ctx,
  );
  const text = await res.text();
  await waitOnExecutionContext(ctx);
  return { res, text };
}

async function createVirtualKey(opts: {
  name?: string;
  tenant_id?: string;
  privacy_mode?: "standard" | "strict";
} = {}): Promise<{ id: string; rawKey: string }> {
  const res = await callWorker(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: opts.name ?? "l2-test-key",
        tenant_id: opts.tenant_id ?? "ten_default",
        privacy_mode: opts.privacy_mode ?? "standard",
        scopes: ["chat", "embed", "mcp"],
        allowed_routes: [
          "auto:fastest",
          "auto:smart",
          "auto:quota",
          "auto:distilled",
          "explicit",
        ],
        rpm_limit: 100,
        rpd_limit: 1000,
        tpm_limit: 200000,
      }),
    }),
  );
  expect(res.status).toBe(201);
  const body = (await res.json()) as { id: string; raw_key: string };
  return { id: body.id, rawKey: body.raw_key };
}

describe("Task 3: L2 Semantic Cache & /v1/chat/completions L1/L2 Integration", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    clearL0CacheForDb(env.DB);
    await env.DB.batch([
      env.DB.prepare("DELETE FROM exact_cache"),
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

  it("1. enforces single-turn eligibility guard (multi-turn, short text, tools, exact-only, strict privacy, disabled flag)", () => {
    const defaultDecision: CacheDecision = {
      allowRead: true,
      allowWrite: true,
      allowSemantic: true,
      cacheControl: "default",
    };
    const exactOnlyDecision: CacheDecision = {
      allowRead: true,
      allowWrite: true,
      allowSemantic: false,
      cacheControl: "exact-only",
    };
    const bypassDecision: CacheDecision = {
      allowRead: false,
      allowWrite: false,
      allowSemantic: false,
      cacheControl: "bypass",
    };
    const mockEnv: Env = {
      ...(env as unknown as Env),
      ...BASE_TEST_ENV,
      AI: { run: vi.fn() } as unknown as Ai,
      VEC: { query: vi.fn(), upsert: vi.fn() } as unknown as VectorizeIndex,
    };

    // Valid single-turn (user only)
    const singleUser: ChatCompletionRequest = {
      messages: [
        { role: "user", content: "  To\u0302i muo\u0302\u0301n tra cu\u031b\u0301u \u0111o\u031bn ha\u0300ng hom nay.  " },
      ],
      temperature: 0,
    };
    const extractedSingle = extractSingleTurnSemanticText(singleUser);
    expect(extractedSingle).not.toBeNull();
    expect(extractedSingle).toBe(extractedSingle!.normalize("NFC").trim());
    expect(isSemanticCacheEligible(singleUser, defaultDecision, mockEnv)).toBe(true);

    // Valid single-turn with system + user
    const systemPlusUser: ChatCompletionRequest = {
      messages: [
        { role: "system", content: "Ban la tro ly ban hang." },
        { role: "user", content: "Toi muon kiem tra tinh trang don hang #12345." },
      ],
    };
    expect(extractSingleTurnSemanticText(systemPlusUser)).toBe(
      "[system]\nBan la tro ly ban hang.\n[user]\nToi muon kiem tra tinh trang don hang #12345.",
    );

    // Short user text (< 16 chars) even with long system prompt must return null
    expect(
      extractSingleTurnSemanticText({
        messages: [
          { role: "system", content: "Very long system instructions that exceed sixteen chars easily." },
          { role: "user", content: "Xin chao ban" },
        ],
      }),
    ).toBeNull();
    expect(MIN_SEMANTIC_TEXT_CHARS).toBe(16);

    // Multi-turn (>= 2 user messages or assistant/tool role) must return null
    expect(
      extractSingleTurnSemanticText({
        messages: [
          { role: "user", content: "Cau hoi thu nhat du dai hon muoi sau ky tu" },
          { role: "assistant", content: "Tra loi thu nhat" },
          { role: "user", content: "Cau hoi thu hai du dai hon muoi sau ky tu" },
        ],
      }),
    ).toBeNull();
    expect(
      extractSingleTurnSemanticText({
        messages: [
          { role: "user", content: "Cau hoi thu nhat du dai hon muoi sau ky tu" },
          { role: "user", content: "Cau hoi thu hai du dai hon muoi sau ky tu" },
        ],
      }),
    ).toBeNull();
    expect(
      extractSingleTurnSemanticText({
        messages: [
          { role: "system", content: "System 1" },
          { role: "system", content: "System 2" },
          { role: "user", content: "Cau hoi thu nhat du dai hon muoi sau ky tu" },
        ],
      }),
    ).toBeNull();

    // Tools or tool_choice disqualifies semantic cache
    expect(
      extractSingleTurnSemanticText({
        messages: [{ role: "user", content: "Hay goi ham tra cuu thoi tiet Ha Noi ngay." }],
        tools: [{ type: "function", function: { name: "get_weather" } }],
      }),
    ).toBeNull();
    expect(
      extractSingleTurnSemanticText({
        messages: [{ role: "user", content: "Hay goi ham tra cuu thoi tiet Ha Noi ngay." }],
        tool_choice: "auto",
      }),
    ).toBeNull();
    expect(
      extractSingleTurnSemanticText({
        messages: [{ role: "user", content: "Hay goi ham tra cuu thoi tiet Ha Noi ngay." }],
        tool_choice: null,
      }),
    ).toBe("Hay goi ham tra cuu thoi tiet Ha Noi ngay.");

    // Cache control exact-only, bypass, ENABLE_SEMANTIC_CACHE=false, missing AI/VEC
    expect(isSemanticCacheEligible(singleUser, exactOnlyDecision, mockEnv)).toBe(false);
    expect(isSemanticCacheEligible(singleUser, bypassDecision, mockEnv)).toBe(false);
    expect(
      isSemanticCacheEligible(singleUser, defaultDecision, {
        ...mockEnv,
        ENABLE_SEMANTIC_CACHE: "false",
      }),
    ).toBe(false);
    expect(
      isSemanticCacheEligible(singleUser, defaultDecision, {
        ...mockEnv,
        AI: undefined,
      }),
    ).toBe(false);
    expect(
      isSemanticCacheEligible(singleUser, defaultDecision, {
        ...mockEnv,
        VEC: undefined,
      }),
    ).toBe(false);
  });

  it("2. returns HIT-L2 with X-GW-Provider: cache without calling upstream when cosine >= 0.96 and verifies exact 5-key Vectorize filter", async () => {
    const key = await createVirtualKey();
    const nowSec = Math.floor(Date.now() / 1000);
    const responseFormat = makeOrderResponseFormat();
    const schemaHash = await computeSchemaHash(
      responseFormat.json_schema.schema,
    );

    const originalMessages = [
      { role: "user" as const, content: "Toi muon kiem tra don hang so 9988 ngay bay gio." },
    ];
    const exactKey = await canonicalCacheKey({
      tenant_scope: "ten_default",
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      prompt_ref: null,
      experiment_variant: "none",
      temperature: 0,
      max_tokens: null,
      response_format: responseFormat,
      tools: null,
      tool_choice: null,
      messages: originalMessages,
    });
    const vectorId = buildSemanticVectorId("ten_default", exactKey);
    expect(vectorId).toBe(`sc_${exactKey.slice(0, 48)}`);
    expect(vectorId.length).toBeLessThanOrEqual(64);

    const cachedContent = JSON.stringify({ customer_name: "Lan", total_vnd: 450000 });
    const stored = await storeExactCache(env as unknown as Env, {
      cacheKey: exactKey,
      tenantId: "ten_default",
      vectorId,
      modelUsed: "openai/gpt-oss-20b",
      provider: "groq",
      responseJson: makeCompletionPayload(cachedContent),
      promptTokens: 20,
      completionTokens: 10,
      nowSec,
      expiresAt: nowSec + 3600,
      responseFormat,
    });
    expect(stored).toBe(true);

    const embeddingVec = [0.25, 0.5, 0.75, 0.1];
    const aiRun = vi.fn(async () => ({ data: [embeddingVec] }));
    const vecQuery = vi.fn(async () => ({
      count: 1,
      matches: [
        {
          id: vectorId,
          score: 0.975,
          metadata: {
            tenant_id: "ten_default",
            model_group: "auto:fastest",
            prompt_ref: "none",
            schema_hash: schemaHash,
            experiment_variant: "none",
            exact_cache_key: exactKey,
            expires_at: nowSec + 3600,
          },
        },
      ],
    }));

    const upstreamFetch = vi.fn(async () => {
      throw new Error("Upstream fetch should not be called on HIT-L2");
    });
    vi.stubGlobal("fetch", upstreamFetch);

    // Paraphrased query (L1 exact miss, L2 semantic hit)
    const res = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          response_format: responseFormat,
          messages: [
            { role: "user", content: "Lam on kiem tra giup toi trang thai don hang 9988." },
          ],
        }),
      }),
      {
        AI: { run: aiRun } as unknown as Ai,
        VEC: { query: vecQuery, upsert: vi.fn() } as unknown as VectorizeIndex,
      },
    );

    expect(res.status).toBe(200);
    expect(res.headers.get("x-gw-cache-status")).toBe("HIT-L2");
    expect(res.headers.get("x-gw-provider")).toBe("cache");
    expect(res.headers.get("x-gw-model-used")).toBe("openai/gpt-oss-20b");
    expect(upstreamFetch).not.toHaveBeenCalled();

    expect(aiRun).toHaveBeenCalledTimes(1);
    expect(aiRun).toHaveBeenCalledWith("@cf/qwen/qwen3-embedding-0.6b", {
      text: ["Lam on kiem tra giup toi trang thai don hang 9988."],
    });
    expect(vecQuery).toHaveBeenCalledTimes(1);
    expect(vecQuery).toHaveBeenCalledWith(embeddingVec, {
      topK: 5,
      filter: {
        tenant_id: "ten_default",
        model_group: "auto:fastest",
        prompt_ref: "none",
        schema_hash: schemaHash,
        experiment_variant: "none",
      },
      returnMetadata: "all",
    });

    const jsonBody = (await res.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(jsonBody.choices[0].message.content).toBe(cachedContent);

    // Streaming HIT-L2 (distinct paraphrase) also synthesizes OpenAI SSE cleanly
    const { res: streamRes, text: streamText } = await callWorkerStream(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          stream: true,
          response_format: responseFormat,
          messages: [
            { role: "user", content: "Vui long kiem tra trang thai don hang 9988 cho toi." },
          ],
        }),
      }),
      {
        AI: { run: aiRun } as unknown as Ai,
        VEC: { query: vecQuery, upsert: vi.fn() } as unknown as VectorizeIndex,
      },
    );
    expect(streamRes.status).toBe(200);
    expect(streamRes.headers.get("x-gw-cache-status")).toBe("HIT-L2");
    expect(streamRes.headers.get("x-gw-provider")).toBe("cache");
    expect(streamText).toContain('"object":"chat.completion.chunk"');
    expect(streamText).toContain("data: [DONE]");
    expect(upstreamFetch).not.toHaveBeenCalled();

    // Verify telemetry & /admin/overview reflect hit_l2 and hit_rate cleanly
    const overviewRes = await callWorker(
      new Request("http://gateway.local/admin/overview", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(overviewRes.status).toBe(200);
    const overview = (await overviewRes.json()) as {
      total_requests: number;
      cache: { hit_l1: number; hit_l2: number; miss: number; hit_rate: number };
    };
    expect(overview.total_requests).toBe(2);
    expect(overview.cache.hit_l2).toBe(2);
    expect(overview.cache.hit_rate).toBe(1);

    // Ensure provider_health was NOT incremented/recorded for provider = "cache"
    const cacheHealth = await env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM provider_health WHERE provider = 'cache'",
    ).first<{ cnt: number }>();
    expect(cacheHealth?.cnt).toBe(0);
  });

  it("3. falls through to MISS + upstream when score < threshold, D1 pointer is dangling/expired, or Vectorize/AI fails", async () => {
    const key = await createVirtualKey();
    const nowSec = Math.floor(Date.now() / 1000);
    const mockAi = {
      run: vi.fn(async () => ({ data: [[0.1, 0.2, 0.3]] })),
    } as unknown as Ai;

    // 3a. Below threshold (0.91 < 0.96) -> MISS + upstream call
    const lowScoreVec = {
      query: vi.fn(async () => ({
        count: 1,
        matches: [
          {
            id: "sc_ten_default_low",
            score: 0.91,
            metadata: { exact_cache_key: "nonexistent_low" },
          },
        ],
      })),
      upsert: vi.fn(async () => ({ count: 1, ids: [] })),
    } as unknown as VectorizeIndex;

    const upstreamMock = vi.fn(async () =>
      new Response(makeCompletionPayload("Fresh upstream answer"), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", upstreamMock);

    const lowRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [{ role: "user", content: "Cau hoi co diem similarity thap hon nguong." }],
        }),
      }),
      { AI: mockAi, VEC: lowScoreVec },
    );
    expect(lowRes.status).toBe(200);
    expect(lowRes.headers.get("x-gw-cache-status")).toBe("MISS");
    expect(lowRes.headers.get("x-gw-provider")).toBe("groq");
    expect(upstreamMock).toHaveBeenCalledTimes(1);

    // 3b. High score (>= 0.96) but dangling D1 pointer (missing or expired) -> silent MISS without 500
    const expiredKey = "dangling_or_expired_key_123";
    await storeExactCache(env as unknown as Env, {
      cacheKey: expiredKey,
      tenantId: "ten_default",
      modelUsed: "openai/gpt-oss-20b",
      provider: "groq",
      responseJson: makeCompletionPayload("Stale answer"),
      promptTokens: 10,
      completionTokens: 5,
      nowSec: nowSec - 7200,
      expiresAt: nowSec - 60,
    });

    const danglingVec = {
      query: vi.fn(async () => ({
        count: 1,
        matches: [
          {
            id: "sc_ten_default_dangling",
            score: 0.99,
            metadata: { exact_cache_key: expiredKey, expires_at: nowSec + 100 },
          },
        ],
      })),
      upsert: vi.fn(async () => ({ count: 1, ids: [] })),
    } as unknown as VectorizeIndex;

    upstreamMock.mockClear();
    const danglingRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [{ role: "user", content: "Cau hoi tro toi mot ban ghi da het han trong D1." }],
        }),
      }),
      { AI: mockAi, VEC: danglingVec },
    );
    expect(danglingRes.status).toBe(200);
    expect(danglingRes.headers.get("x-gw-cache-status")).toBe("MISS");
    expect(upstreamMock).toHaveBeenCalledTimes(1);

    // 3c. Vectorize query failure degrades gracefully to MISS (no 500)
    const failingVec = {
      query: vi.fn(async () => {
        throw new Error("Vectorize temporary outage");
      }),
      upsert: vi.fn(async () => {
        throw new Error("Vectorize upsert temporary outage");
      }),
    } as unknown as VectorizeIndex;

    upstreamMock.mockClear();
    const failVecRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          messages: [{ role: "user", content: "Vectorize bi loi nhung gateway van hoat dong." }],
        }),
      }),
      { AI: mockAi, VEC: failingVec },
    );
    expect(failVecRes.status).toBe(200);
    expect(failVecRes.headers.get("x-gw-cache-status")).toBe("MISS");
    expect(upstreamMock).toHaveBeenCalledTimes(1);

    // Direct helper error resilience check
    const lookupNull = await lookupSemanticCache(
      {
        ...(env as unknown as Env),
        AI: { run: vi.fn().mockRejectedValue(new Error("AI fail")) } as unknown as Ai,
        VEC: failingVec,
      },
      {
        queryText: "Valid query text >= 16 chars",
        tenantId: "ten_default",
        modelGroup: "auto:fastest",
        promptRef: "none",
        schemaHash: "none",
        experimentVariant: "none",
        nowSec,
      },
    );
    expect(lookupNull).toBeNull();

    await expect(
      upsertSemanticCacheVector(
        {
          ...(env as unknown as Env),
          AI: mockAi,
          VEC: failingVec,
        },
        {
          vectorId: "sc_ten_default_abc",
          exactCacheKey: "abc",
          queryText: "Valid query text >= 16 chars",
          tenantId: "ten_default",
          modelGroup: "auto:fastest",
          promptRef: "none",
          schemaHash: "none",
          experimentVariant: "none",
          expiresAt: nowSec + 3600,
        },
      ),
    ).resolves.toBeUndefined();
  });

  it("4. stores D1 exact_cache + calls VEC.upsert (no raw response JSON) on valid completion, and skips both when json_schema fails", async () => {
    const key = await createVirtualKey();
    const responseFormat = makeOrderResponseFormat();
    const schemaHash = await computeSchemaHash(
      responseFormat.json_schema.schema,
    );

    const embeddingVec = [0.4, 0.5, 0.6];
    const aiRun = vi.fn(async () => ({ data: [embeddingVec] }));
    const vecQuery = vi.fn(async () => ({ count: 0, matches: [] }));
    const vecUpsert = vi.fn(async (_vectors: VectorizeVector[]) => ({
      count: 1,
      ids: ["sc_1"],
    }));

    // 4a. Valid schema-compliant completion -> writes D1 exact_cache + VEC.upsert
    const validContent = JSON.stringify({ customer_name: "Minh", total_vnd: 120000 });
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(makeCompletionPayload(validContent), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    const validPrompt = "Trich xuat don hang cho anh Minh tong 120000 dong.";
    const validRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          response_format: responseFormat,
          messages: [{ role: "user", content: validPrompt }],
        }),
      }),
      {
        AI: { run: aiRun } as unknown as Ai,
        VEC: { query: vecQuery, upsert: vecUpsert } as unknown as VectorizeIndex,
      },
    );

    expect(validRes.status).toBe(200);
    expect(validRes.headers.get("x-gw-cache-status")).toBe("MISS");

    const expectedExactKey = await canonicalCacheKey({
      tenant_scope: "ten_default",
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      prompt_ref: null,
      experiment_variant: "none",
      temperature: 0,
      max_tokens: null,
      response_format: responseFormat,
      tools: null,
      tool_choice: null,
      messages: [{ role: "user", content: validPrompt }],
    });
    const expectedVectorId = buildSemanticVectorId("ten_default", expectedExactKey);

    const d1Row = await env.DB.prepare(
      "SELECT cache_key, vector_id FROM exact_cache WHERE cache_key = ?1",
    )
      .bind(expectedExactKey)
      .first<{ cache_key: string; vector_id: string | null }>();
    expect(d1Row).toEqual({
      cache_key: expectedExactKey,
      vector_id: expectedVectorId,
    });

    expect(vecUpsert).toHaveBeenCalledTimes(1);
    const upsertedVectors = vecUpsert.mock.calls[0][0] as Array<{
      id: string;
      values: number[];
      metadata: Record<string, unknown>;
    }>;
    expect(upsertedVectors).toHaveLength(1);
    expect(upsertedVectors[0].id).toBe(expectedVectorId);
    expect(upsertedVectors[0].values).toEqual(embeddingVec);
    expect(upsertedVectors[0].metadata).toMatchObject({
      tenant_id: "ten_default",
      model_group: "auto:fastest",
      prompt_ref: "none",
      schema_hash: schemaHash,
      experiment_variant: "none",
      exact_cache_key: expectedExactKey,
    });
    expect(typeof upsertedVectors[0].metadata.expires_at).toBe("number");
    // Never store raw response JSON in Vectorize metadata
    expect(upsertedVectors[0].metadata).not.toHaveProperty("response_json");
    expect(JSON.stringify(upsertedVectors[0].metadata)).not.toContain("Minh");

    // 4b. Invalid JSON against response_format -> stored === false -> skips both D1 and VEC.upsert
    vecUpsert.mockClear();
    vecQuery.mockClear();
    aiRun.mockClear();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(makeCompletionPayload("{not valid json"), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    const badSchemaPrompt = "Trich xuat don hang bi loi dinh dang JSON tu upstream.";
    const badSchemaRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          temperature: 0,
          response_format: responseFormat,
          messages: [{ role: "user", content: badSchemaPrompt }],
        }),
      }),
      {
        AI: { run: aiRun } as unknown as Ai,
        VEC: { query: vecQuery, upsert: vecUpsert } as unknown as VectorizeIndex,
      },
    );
    expect(badSchemaRes.status).toBe(200);
    expect(vecUpsert).not.toHaveBeenCalled();
    const badExactKey = await canonicalCacheKey({
      tenant_scope: "ten_default",
      route_mode: "auto:fastest",
      model_group: "auto:fastest",
      prompt_ref: null,
      experiment_variant: "none",
      temperature: 0,
      max_tokens: null,
      response_format: responseFormat,
      tools: null,
      tool_choice: null,
      messages: [{ role: "user", content: badSchemaPrompt }],
    });
    const badD1Row = await env.DB.prepare(
      "SELECT cache_key FROM exact_cache WHERE cache_key = ?1",
    )
      .bind(badExactKey)
      .first();
    expect(badD1Row).toBeNull();
  });

  it("5. repeated identical request hits L1 (HIT-L1) with 0 calls to env.AI or env.VEC and updates /admin/overview hit_l1/hit_l2/hit_rate", async () => {
    const key = await createVirtualKey();
    const aiRun = vi.fn(async () => ({ data: [[0.2, 0.3, 0.4]] }));
    const vecQuery = vi.fn(async () => ({ count: 0, matches: [] }));
    const vecUpsert = vi.fn(async () => ({ count: 1, ids: ["sc_x"] }));

    const upstreamFetch = vi.fn(async () =>
      new Response(makeCompletionPayload("Ket qua chinh xac cho L1 cache."), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", upstreamFetch);

    const requestBody = JSON.stringify({
      model: "auto:fastest",
      temperature: 0,
      messages: [
        { role: "user", content: "Hay giai thich ngan gon kien truc Edge Cache L1 va L2." },
      ],
    });

    // First call: MISS -> upstream -> writes D1 + Vectorize
    const firstRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: requestBody,
      }),
      {
        AI: { run: aiRun } as unknown as Ai,
        VEC: { query: vecQuery, upsert: vecUpsert } as unknown as VectorizeIndex,
      },
    );
    expect(firstRes.status).toBe(200);
    expect(firstRes.headers.get("x-gw-cache-status")).toBe("MISS");
    expect(upstreamFetch).toHaveBeenCalledTimes(1);
    expect(vecUpsert).toHaveBeenCalledTimes(1);

    // Second identical call: HIT-L1 -> 0 calls to AI, VEC, or upstream fetch
    aiRun.mockClear();
    vecQuery.mockClear();
    vecUpsert.mockClear();
    upstreamFetch.mockClear();

    const secondRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${key.rawKey}`,
          "Content-Type": "application/json",
        },
        body: requestBody,
      }),
      {
        AI: { run: aiRun } as unknown as Ai,
        VEC: { query: vecQuery, upsert: vecUpsert } as unknown as VectorizeIndex,
      },
    );
    expect(secondRes.status).toBe(200);
    expect(secondRes.headers.get("x-gw-cache-status")).toBe("HIT-L1");
    expect(secondRes.headers.get("x-gw-provider")).toBe("cache");
    expect(aiRun).not.toHaveBeenCalled();
    expect(vecQuery).not.toHaveBeenCalled();
    expect(vecUpsert).not.toHaveBeenCalled();
    expect(upstreamFetch).not.toHaveBeenCalled();

    // /admin/overview reflects 1 MISS + 1 HIT-L1 (hit_rate = 0.5)
    const overviewRes = await callWorker(
      new Request("http://gateway.local/admin/overview", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(overviewRes.status).toBe(200);
    const overview = (await overviewRes.json()) as {
      total_requests: number;
      cache: { hit_l1: number; hit_l2: number; miss: number; hit_rate: number };
    };
    expect(overview.total_requests).toBe(2);
    expect(overview.cache.hit_l1).toBe(1);
    expect(overview.cache.hit_l2).toBe(0);
    expect(overview.cache.miss).toBe(1);
    expect(overview.cache.hit_rate).toBe(0.5);
  });

  it("6. I-10/I-11: bounds vector ID <= 64 chars for long tenantIds and falls through topK=5 to live match when top match is dangling", async () => {
    const nowSec = Math.floor(Date.now() / 1000);
    const longTenantId = "ten_" + "x".repeat(60);
    const sampleKey = "a".repeat(64);
    const vecId = buildSemanticVectorId(longTenantId, sampleKey);
    expect(vecId).toBe(`sc_${"a".repeat(48)}`);
    expect(vecId.length).toBe(51);
    expect(vecId.length).toBeLessThanOrEqual(64);

    // Seed live D1 entry for match #2 while match #1 points to missing/expired key
    const liveKey = "live_topk_key_" + "b".repeat(50);
    await storeExactCache(env as unknown as Env, {
      cacheKey: liveKey,
      tenantId: "ten_default",
      modelUsed: "openai/gpt-oss-20b",
      provider: "groq",
      responseJson: makeCompletionPayload("Recovered from match #2"),
      promptTokens: 12,
      completionTokens: 6,
      nowSec,
      expiresAt: nowSec + 3600,
    });

    const mockAi = {
      run: vi.fn(async () => ({ data: [[0.1, 0.2, 0.3]] })),
    } as unknown as Ai;
    const mockVec = {
      query: vi.fn(async () => ({
        count: 2,
        matches: [
          {
            id: "sc_dangling_top1",
            score: 0.99,
            metadata: {
              exact_cache_key: "missing_dangling_key",
              expires_at: nowSec + 3600,
            },
          },
          {
            id: "sc_live_top2",
            score: 0.97,
            metadata: {
              exact_cache_key: liveKey,
              expires_at: nowSec + 3600,
            },
          },
        ],
      })),
    } as unknown as VectorizeIndex;

    const hit = await lookupSemanticCache(
      { ...(env as unknown as Env), AI: mockAi, VEC: mockVec },
      {
        queryText: "Valid query text exceeding sixteen chars",
        tenantId: "ten_default",
        modelGroup: "auto:fastest",
        promptRef: "none",
        schemaHash: "none",
        experimentVariant: "none",
        nowSec,
      },
    );

    expect(hit).not.toBeNull();
    expect(hit?.score).toBe(0.97);
    expect(hit?.payload.cacheKey).toBe(liveKey);
  });
});
