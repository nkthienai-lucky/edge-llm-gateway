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
import * as telemetryModule from "../src/telemetry";
import type { Env } from "../src/types";

const BASE_TEST_ENV: Partial<Env> = {
  GROQ_API_KEY: "gsk_test_flywheel_key",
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

async function createVirtualKey(): Promise<{ id: string; rawKey: string }> {
  const res = await callWorker(
    new Request("http://gateway.local/admin/keys", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.ADMIN_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: "flywheel-test-key",
        tenant_id: "ten_default",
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
        tpm_limit: 500000,
      }),
    }),
  );
  expect(res.status).toBe(201);
  const body = (await res.json()) as { id: string; raw_key: string };
  return { id: body.id, rawKey: body.raw_key };
}

async function seedFlywheelSample(opts: {
  id: string;
  request_id?: string;
  task_type?: string;
  prompt_slug?: string | null;
  input_redacted_json?: string;
  output_json?: string;
  schema_valid?: number | null;
  judge_score?: number | null;
  split?: string;
  created_at?: number;
}): Promise<void> {
  const nowSec = Math.floor(Date.now() / 1000);
  await env.DB.prepare(
    `INSERT INTO flywheel_samples (
       id, request_id, tenant_id, task_type, prompt_slug,
       teacher_provider, teacher_model, input_redacted_json, output_json,
       schema_valid, judge_score, split, created_at
     ) VALUES (?1, ?2, 'ten_default', ?3, ?4, 'groq', 'qwen/qwen3.8-27b', ?5, ?6, ?7, ?8, ?9, ?10)`,
  )
    .bind(
      opts.id,
      opts.request_id ?? `req_${opts.id}`,
      opts.task_type ?? "json_extract",
      opts.prompt_slug ?? "json-extract",
      opts.input_redacted_json ?? '[{"role":"user","content":"extract order"}]',
      opts.output_json ?? '{"content":"{\\"ok\\":true}"}',
      opts.schema_valid === undefined ? 1 : opts.schema_valid,
      opts.judge_score === undefined ? null : opts.judge_score,
      opts.split ?? "unassigned",
      opts.created_at ?? nowSec,
    )
    .run();
}

describe("M3 Task 1: Flywheel, Feedback, Model Registry, Prompt Toggle, X-GW-Session & Retention", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    clearExperimentsCacheForTest();
    clearPromptCacheForTest();
    await env.DB.batch([
      env.DB.prepare("DELETE FROM flywheel_samples"),
      env.DB.prepare("DELETE FROM model_versions"),
      env.DB.prepare("DELETE FROM prompts"),
      env.DB.prepare("DELETE FROM request_logs"),
      env.DB.prepare("DELETE FROM hourly_rollups"),
      env.DB.prepare("DELETE FROM rate_limit_windows"),
      env.DB.prepare("DELETE FROM api_keys"),
    ]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("1. enforces 503 misconfigured and 401 unauthorized before 404/405 on all new admin routes", async () => {
    const endpoints: Array<{ method: string; path: string }> = [
      { method: "GET", path: "/admin/flywheel/samples" },
      { method: "PATCH", path: "/admin/flywheel/samples/flw_missing" },
      { method: "GET", path: "/admin/flywheel/export" },
      { method: "POST", path: "/admin/feedback" },
      { method: "GET", path: "/admin/models" },
      { method: "POST", path: "/admin/models" },
      { method: "PATCH", path: "/admin/models/mv_missing" },
      { method: "PATCH", path: "/admin/prompts/prm_missing" },
      { method: "DELETE", path: "/admin/prompts/prm_missing" },
    ];

    for (const ep of endpoints) {
      const misconfigured = await callWorker(
        new Request(`http://gateway.local${ep.path}`, { method: ep.method }),
        { ADMIN_TOKEN: "   " },
      );
      expect(misconfigured.status, `${ep.method} ${ep.path}`).toBe(503);

      const unauth = await callWorker(
        new Request(`http://gateway.local${ep.path}`, { method: ep.method }),
      );
      expect(unauth.status, `${ep.method} ${ep.path}`).toBe(401);
      const errBody = (await unauth.json()) as { error: { code: string } };
      expect(errBody.error.code).toBe("unauthorized");
    }

    const badMethodSamples = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples", {
        method: "POST",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(badMethodSamples.status).toBe(405);

    const badMethodFeedback = await callWorker(
      new Request("http://gateway.local/admin/feedback", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(badMethodFeedback.status).toBe(405);

    const badMethodPromptPatch = await callWorker(
      new Request("http://gateway.local/admin/prompts/prm_missing", {
        method: "DELETE",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(badMethodPromptPatch.status).toBe(405);
  });

  it("2. GET/PATCH /admin/flywheel/samples filters, validates, scrubs PII, and returns 404 on missing id", async () => {
    const baseTs = 1796000000;
    await seedFlywheelSample({
      id: "flw_1",
      task_type: "json_extract",
      schema_valid: 1,
      judge_score: 0.95,
      split: "train",
      created_at: baseTs + 10,
    });
    await seedFlywheelSample({
      id: "flw_2",
      task_type: "tool_call",
      schema_valid: 0,
      judge_score: 0.4,
      split: "unassigned",
      created_at: baseTs + 20,
    });
    await seedFlywheelSample({
      id: "flw_3",
      task_type: "json_extract",
      schema_valid: 1,
      judge_score: null,
      split: "unassigned",
      created_at: baseTs + 30,
    });

    const filteredRes = await callWorker(
      new Request(
        "http://gateway.local/admin/flywheel/samples?task_type=json_extract&schema_valid=1&min_judge_score=0.9",
        {
          method: "GET",
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        },
      ),
    );
    expect(filteredRes.status).toBe(200);
    const filteredBody = (await filteredRes.json()) as {
      samples: Array<{ id: string; judge_score: number | null }>;
      limit: number;
      offset: number;
    };
    expect(filteredBody.samples.map((s) => s.id)).toEqual(["flw_1"]);
    expect(filteredBody.limit).toBe(50);
    expect(filteredBody.offset).toBe(0);

    const pagedRes = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples?limit=1&offset=1", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(pagedRes.status).toBe(200);
    const pagedBody = (await pagedRes.json()) as {
      samples: Array<{ id: string }>;
    };
    expect(pagedBody.samples.map((s) => s.id)).toEqual(["flw_2"]);

    for (const badQuery of [
      "schema_valid=2",
      "split=bogus",
      "min_judge_score=1.2",
      "limit=201",
      "limit=0",
      "offset=-1",
    ]) {
      const badRes = await callWorker(
        new Request(`http://gateway.local/admin/flywheel/samples?${badQuery}`, {
          method: "GET",
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        }),
      );
      expect(badRes.status, badQuery).toBe(400);
    }

    const patchMissing = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples/flw_unknown", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ split: "train" }),
      }),
    );
    expect(patchMissing.status).toBe(404);

    const patchBad = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples/flw_3", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ judge_score: 1.5 }),
      }),
    );
    expect(patchBad.status).toBe(400);

    const patchOk = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples/flw_3", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          judge_score: 0.92,
          split: "dpo_pref",
          schema_valid: true,
          output_json:
            '{"email":"alice@example.com","phone":"+84901234567","key":"gsk_secret123456"}',
        }),
      }),
    );
    expect(patchOk.status).toBe(200);
    const patched = (await patchOk.json()) as {
      id: string;
      judge_score: number | null;
      split: string;
      schema_valid: number;
      output_json: string;
    };
    expect(patched.judge_score).toBe(0.92);
    expect(patched.split).toBe("dpo_pref");
    expect(patched.schema_valid).toBe(1);
    expect(patched.output_json).not.toContain("alice@example.com");
    expect(patched.output_json).not.toContain("+84901234567");
    expect(patched.output_json).not.toContain("gsk_secret123456");
    expect(patched.output_json).toContain("[REDACTED_EMAIL]");
    expect(patched.output_json).toContain("[REDACTED_PHONE]");
    expect(patched.output_json).toContain("[REDACTED_KEY]");
  });

  it("3. GET /admin/flywheel/export returns NDJSON, honors allow_unscored, and double-scrubs PII", async () => {
    await seedFlywheelSample({
      id: "exp_scored_ok",
      schema_valid: 1,
      judge_score: 0.9,
      split: "unassigned",
      input_redacted_json:
        '[{"role":"user","content":"Email me at user@corp.vn or call 0912345678, token Bearer abcdefghij"}]',
      output_json: '{"ip":"192.168.1.42","cccd":"123456789012"}',
    });
    await seedFlywheelSample({
      id: "exp_unscored_ok",
      schema_valid: 1,
      judge_score: null,
      split: "unassigned",
    });
    await seedFlywheelSample({
      id: "exp_low_score",
      schema_valid: 1,
      judge_score: 0.5,
      split: "unassigned",
    });
    await seedFlywheelSample({
      id: "exp_invalid_schema",
      schema_valid: 0,
      judge_score: 0.99,
      split: "unassigned",
    });
    await seedFlywheelSample({
      id: "exp_excluded",
      schema_valid: 1,
      judge_score: 0.99,
      split: "excluded",
    });

    const defaultExport = await callWorker(
      new Request("http://gateway.local/admin/flywheel/export", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(defaultExport.status).toBe(200);
    expect(defaultExport.headers.get("content-type")).toBe(
      "application/x-ndjson; charset=utf-8",
    );
    const defaultText = await defaultExport.text();
    const defaultLines = defaultText
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line) as {
        id: string;
        input_redacted_json: string;
        output_json: string;
      });
    expect(defaultLines.map((l) => l.id)).toEqual(["exp_scored_ok"]);
    expect(defaultLines[0].input_redacted_json).toContain("[REDACTED_EMAIL]");
    expect(defaultLines[0].input_redacted_json).toContain("[REDACTED_PHONE]");
    expect(defaultLines[0].input_redacted_json).toContain("Bearer [REDACTED]");
    expect(defaultLines[0].output_json).toContain("[REDACTED_IP]");
    expect(defaultLines[0].output_json).toContain("[REDACTED_NUM]");
    expect(defaultText).not.toContain("user@corp.vn");
    expect(defaultText).not.toContain("0912345678");
    expect(defaultText).not.toContain("192.168.1.42");
    expect(defaultText).not.toContain("123456789012");

    const unscoredExport = await callWorker(
      new Request(
        "http://gateway.local/admin/flywheel/export?allow_unscored=true&limit=10",
        {
          method: "GET",
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        },
      ),
    );
    expect(unscoredExport.status).toBe(200);
    const unscoredIds = (await unscoredExport.text())
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => (JSON.parse(line) as { id: string }).id);
    expect(unscoredIds.sort()).toEqual(["exp_scored_ok", "exp_unscored_ok"]);

    const badExport = await callWorker(
      new Request("http://gateway.local/admin/flywheel/export?limit=1001", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(badExport.status).toBe(400);
  });

  it("4. POST /admin/feedback validates request_logs, skips synthetic rows without expected_json, preserves existing schema_valid/output_json, and upserts scrubbed expected_json without duplicates", async () => {
    const nowSec = Math.floor(Date.now() / 1000);
    await env.DB.batch([
      env.DB.prepare(
        `INSERT INTO request_logs (
           id, tenant_id, api_key_id, route_mode, provider, model_used,
           prompt_ref, experiment_ref, cache_status, status_code, error_code,
           ttft_ms, total_ms, prompt_tokens, completion_tokens, estimated_cost_usd, created_at
         ) VALUES ('req_insert_1', 'ten_default', 'key_1', 'auto:smart', 'groq', 'qwen/qwen3.8-27b',
                   'order-extract@v2', NULL, 'MISS', 200, NULL, 120, 350, 20, 15, 0, ?1)`,
      ).bind(nowSec),
      env.DB.prepare(
        `INSERT INTO request_logs (
           id, tenant_id, api_key_id, route_mode, provider, model_used,
           prompt_ref, experiment_ref, cache_status, status_code, error_code,
           ttft_ms, total_ms, prompt_tokens, completion_tokens, estimated_cost_usd, created_at
         ) VALUES ('req_update_1', 'ten_default', 'key_1', 'auto:smart', 'groq', 'qwen/qwen3.8-27b',
                   NULL, NULL, 'MISS', 200, NULL, 100, 250, 10, 10, 0, ?1)`,
      ).bind(nowSec),
      env.DB.prepare(
        `INSERT INTO request_logs (
           id, tenant_id, api_key_id, route_mode, provider, model_used,
           prompt_ref, experiment_ref, cache_status, status_code, error_code,
           ttft_ms, total_ms, prompt_tokens, completion_tokens, estimated_cost_usd, created_at
         ) VALUES ('req_no_sample_1', 'ten_default', 'key_1', 'auto:fastest', 'groq', 'openai/gpt-oss-20b',
                   NULL, NULL, 'MISS', 200, NULL, 80, 180, 12, 8, 0, ?1)`,
      ).bind(nowSec),
    ]);
    await seedFlywheelSample({
      id: "flw_existing_req",
      request_id: "req_update_1",
      output_json: '{"original":"keep_me"}',
      schema_valid: 0,
      judge_score: null,
    });

    const missingLogRes = await callWorker(
      new Request("http://gateway.local/admin/feedback", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ request_id: "req_does_not_exist", score: 1 }),
      }),
    );
    expect(missingLogRes.status).toBe(404);

    const invalidScoreRes = await callWorker(
      new Request("http://gateway.local/admin/feedback", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ request_id: "req_insert_1", score: 2 }),
      }),
    );
    expect(invalidScoreRes.status).toBe(400);

    // Feedback without expected_json on request_logs with no flywheel_samples row returns null and inserts 0 synthetic rows
    const noSampleRes = await callWorker(
      new Request("http://gateway.local/admin/feedback", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ request_id: "req_no_sample_1", score: 1 }),
      }),
    );
    expect(noSampleRes.status).toBe(200);
    const noSampleBody = (await noSampleRes.json()) as {
      ok: boolean;
      request_id: string;
      flywheel_sample_id: string | null;
      judge_score: number;
      langfuse_queued: boolean;
    };
    expect(noSampleBody).toEqual({
      ok: true,
      request_id: "req_no_sample_1",
      flywheel_sample_id: null,
      judge_score: 1,
      langfuse_queued: false,
    });
    const syntheticCount = await env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM flywheel_samples WHERE request_id = 'req_no_sample_1'",
    ).first<{ cnt: number }>();
    expect(syntheticCount?.cnt).toBe(0);

    // Insert new flywheel_samples entry from request_logs when expected_json is provided (schema_valid=1 even if score < 0.85)
    const insertRes = await callWorker(
      new Request("http://gateway.local/admin/feedback", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          request_id: "req_insert_1",
          score: 0.5,
          expected_json: { customer_email: "bob@vietnam.vn", ok: true },
          comment: "Corrected extraction",
        }),
      }),
    );
    expect(insertRes.status).toBe(200);
    const insertBody = (await insertRes.json()) as {
      ok: boolean;
      request_id: string;
      flywheel_sample_id: string | null;
      judge_score: number;
      langfuse_queued: boolean;
    };
    expect(insertBody.ok).toBe(true);
    expect(insertBody.request_id).toBe("req_insert_1");
    expect(insertBody.judge_score).toBe(0.5);
    expect(insertBody.langfuse_queued).toBe(false);
    expect(insertBody.flywheel_sample_id).toMatch(/^flw_/);

    const insertedRow = await env.DB.prepare(
      "SELECT prompt_slug, teacher_provider, teacher_model, output_json, schema_valid, judge_score FROM flywheel_samples WHERE id = ?1",
    )
      .bind(insertBody.flywheel_sample_id)
      .first<{
        prompt_slug: string | null;
        teacher_provider: string;
        teacher_model: string;
        output_json: string;
        schema_valid: number;
        judge_score: number;
      }>();
    expect(insertedRow).toMatchObject({
      prompt_slug: "order-extract",
      teacher_provider: "groq",
      teacher_model: "qwen/qwen3.8-27b",
      schema_valid: 1,
      judge_score: 0.5,
    });
    expect(insertedRow?.output_json).toContain("[REDACTED_EMAIL]");
    expect(insertedRow?.output_json).not.toContain("bob@vietnam.vn");

    // Subsequent feedback with expected_json on same request_id updates existing row without duplicating
    const upsertRes = await callWorker(
      new Request("http://gateway.local/admin/feedback", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          request_id: "req_insert_1",
          score: 1,
          expected_json: { customer_email: "alice@vietnam.vn", ok: true },
        }),
      }),
    );
    expect(upsertRes.status).toBe(200);
    const upsertBody = (await upsertRes.json()) as {
      flywheel_sample_id: string | null;
      judge_score: number;
    };
    expect(upsertBody.flywheel_sample_id).toBe(insertBody.flywheel_sample_id);
    expect(upsertBody.judge_score).toBe(1);
    const reqInsertCount = await env.DB.prepare(
      "SELECT COUNT(*) AS cnt FROM flywheel_samples WHERE request_id = 'req_insert_1'",
    ).first<{ cnt: number }>();
    expect(reqInsertCount?.cnt).toBe(1);

    // Existing flywheel_samples row preserves schema_valid and output_json on feedback without expected_json (both score 0 and score 1)
    for (const score of [0, 1]) {
      const updateRes = await callWorker(
        new Request("http://gateway.local/admin/feedback", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            request_id: "req_update_1",
            score,
          }),
        }),
      );
      expect(updateRes.status).toBe(200);
      const updateBody = (await updateRes.json()) as {
        flywheel_sample_id: string | null;
        judge_score: number;
      };
      expect(updateBody.flywheel_sample_id).toBe("flw_existing_req");
      expect(updateBody.judge_score).toBe(score);

      const preserved = await env.DB.prepare(
        "SELECT schema_valid, output_json, judge_score FROM flywheel_samples WHERE id = 'flw_existing_req'",
      ).first<{ schema_valid: number; output_json: string; judge_score: number }>();
      expect(preserved).toEqual({
        schema_valid: 0,
        output_json: '{"original":"keep_me"}',
        judge_score: score,
      });
    }
  });

  it("5. /admin/models enforces all 4 promotion gates on POST and PATCH without mutating failed rows", async () => {
    const validPayload = {
      id: "mv_qwen35_4b_v1",
      base_model: "Qwen/Qwen3.5-4B",
      method: "bf16_lora_sft",
      quantization: "fp8",
      serving_target: "modal-vllm",
      artifact_uri: "hf://test/qwen35-4b-json@v1",
      artifact_sha256: "sha256_artifact_1",
      eval_dataset_sha256: "sha256_eval_1",
      schema_pass_rate: 0.96,
      field_f1: 0.85,
      abstention_accuracy: 0.92,
      teacher_field_f1: 0.9,
      p95_ttft_ms: 850,
    };

    // Initial candidate registration succeeds
    const createRes = await callWorker(
      new Request("http://gateway.local/admin/models", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(validPayload),
      }),
    );
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as { id: string; status: string };
    expect(created.id).toBe("mv_qwen35_4b_v1");
    expect(created.status).toBe("candidate");

    // Duplicate id -> 409 conflict
    const dupRes = await callWorker(
      new Request("http://gateway.local/admin/models", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(validPayload),
      }),
    );
    expect(dupRes.status).toBe(409);

    // Direct POST as canary with failing gate -> 400
    const directFailRes = await callWorker(
      new Request("http://gateway.local/admin/models", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          ...validPayload,
          id: "mv_fail_direct",
          status: "canary",
          schema_pass_rate: 0.94,
        }),
      }),
    );
    expect(directFailRes.status).toBe(400);

    // Register a failing candidate for each of the 4 gates + missing teacher_field_f1
    const gateCases: Array<{
      id: string;
      patch: Record<string, unknown>;
      expectedHint: string;
    }> = [
      {
        id: "mv_gate_schema",
        patch: { schema_pass_rate: 0.94, status: "canary" },
        expectedHint: "schema_pass_rate",
      },
      {
        id: "mv_gate_f1",
        patch: { field_f1: 0.8, teacher_field_f1: 0.9, status: "canary" },
        expectedHint: "field_f1",
      },
      {
        id: "mv_gate_missing_teacher",
        patch: { teacher_field_f1: null, status: "active" },
        expectedHint: "teacher_field_f1",
      },
      {
        id: "mv_gate_abstain",
        patch: { abstention_accuracy: 0.89, status: "canary" },
        expectedHint: "abstention_accuracy",
      },
      {
        id: "mv_gate_ttft",
        patch: { p95_ttft_ms: 1201, status: "active" },
        expectedHint: "p95_ttft_ms",
      },
    ];

    for (const tc of gateCases) {
      const regRes = await callWorker(
        new Request("http://gateway.local/admin/models", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ ...validPayload, id: tc.id }),
        }),
      );
      expect(regRes.status).toBe(201);

      const patchFail = await callWorker(
        new Request(`http://gateway.local/admin/models/${tc.id}`, {
          method: "PATCH",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify(tc.patch),
        }),
      );
      expect(patchFail.status, tc.id).toBe(400);
      const err = (await patchFail.json()) as {
        error: { code: string; message: string };
      };
      expect(err.error.code).toBe("invalid_request");
      expect(err.error.message).toContain(tc.expectedHint);

      // Verify row remained unmodified as 'candidate'
      const row = await env.DB.prepare(
        "SELECT status FROM model_versions WHERE id = ?1",
      )
        .bind(tc.id)
        .first<{ status: string }>();
      expect(row?.status).toBe("candidate");
    }

    // Passing promotion: candidate -> canary -> active
    const toCanary = await callWorker(
      new Request("http://gateway.local/admin/models/mv_qwen35_4b_v1", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "canary" }),
      }),
    );
    expect(toCanary.status).toBe(200);
    expect(((await toCanary.json()) as { status: string }).status).toBe(
      "canary",
    );

    const toActive = await callWorker(
      new Request("http://gateway.local/admin/models/mv_qwen35_4b_v1", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "active" }),
      }),
    );
    expect(toActive.status).toBe(200);
    expect(((await toActive.json()) as { status: string }).status).toBe(
      "active",
    );

    // Filter GET /admin/models
    const listActive = await callWorker(
      new Request(
        "http://gateway.local/admin/models?status=active&serving_target=modal-vllm&quantization=fp8",
        {
          method: "GET",
          headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
        },
      ),
    );
    expect(listActive.status).toBe(200);
    const listBody = (await listActive.json()) as {
      models: Array<{ id: string; status: string }>;
    };
    expect(listBody.models.map((m) => m.id)).toEqual(["mv_qwen35_4b_v1"]);

    // Missing id -> 404
    const missingPatch = await callWorker(
      new Request("http://gateway.local/admin/models/mv_nonexistent", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "archived" }),
      }),
    );
    expect(missingPatch.status).toBe(404);
  });

  it("6. PATCH /admin/prompts/:id updates only is_active boolean and rejects immutable fields", async () => {
    const createRes = await callWorker(
      new Request("http://gateway.local/admin/prompts", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          slug: "invoice-parse",
          system_template: "Parse invoice JSON.",
          default_route: "auto:smart",
        }),
      }),
    );
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as {
      id: string;
      is_active: boolean;
    };
    expect(created.is_active).toBe(true);

    // Reject unknown mutable fields (e.g. system_template)
    const badExtraField = await callWorker(
      new Request(`http://gateway.local/admin/prompts/${created.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          is_active: false,
          system_template: "Hijacked",
        }),
      }),
    );
    expect(badExtraField.status).toBe(400);

    // Reject non-boolean is_active
    const badType = await callWorker(
      new Request(`http://gateway.local/admin/prompts/${created.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ is_active: 0 }),
      }),
    );
    expect(badType.status).toBe(400);

    // Missing prompt id -> 404
    const missingRes = await callWorker(
      new Request("http://gateway.local/admin/prompts/prm_missing_id", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ is_active: false }),
      }),
    );
    expect(missingRes.status).toBe(404);

    // Valid toggle -> 200
    const deactivateRes = await callWorker(
      new Request(`http://gateway.local/admin/prompts/${created.id}`, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ is_active: false }),
      }),
    );
    expect(deactivateRes.status).toBe(200);
    const deactivated = (await deactivateRes.json()) as {
      id: string;
      is_active: boolean;
      system_template: string;
    };
    expect(deactivated.id).toBe(created.id);
    expect(deactivated.is_active).toBe(false);
    expect(deactivated.system_template).toBe("Parse invoice JSON.");
  });

  it("7. X-GW-Session validates printable ASCII 1..128 and propagates sessionId onto TelemetryRecord", async () => {
    const { rawKey } = await createVirtualKey();

    // Invalid control/whitespace/oversized session IDs -> 400 invalid_request
    for (const badSession of [
      "bad session with spaces",
      "bad\x01ctrl",
      "a".repeat(129),
    ]) {
      const badRes = await callWorker(
        new Request("http://gateway.local/v1/chat/completions", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${rawKey}`,
            "Content-Type": "application/json",
            "X-GW-Session": badSession,
          },
          body: JSON.stringify({
            model: "auto:fastest",
            messages: [{ role: "user", content: "hi" }],
          }),
        }),
      );
      expect(badRes.status).toBe(400);
      const errBody = (await badRes.json()) as { error: { code: string } };
      expect(errBody.error.code).toBe("invalid_request");
    }

    const telemetrySpy = vi.spyOn(telemetryModule, "writeTelemetryNow");
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          id: "chatcmpl-sess-1",
          object: "chat.completion",
          created: 1733270400,
          model: "llama-3.3-70b-versatile",
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: "ok" },
              finish_reason: "stop",
            },
          ],
          usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const okRes = await callWorker(
      new Request("http://gateway.local/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "X-GW-Session": "  sess_order_42  ",
        },
        body: JSON.stringify({
          model: "auto:fastest",
          messages: [{ role: "user", content: "hello session" }],
        }),
      }),
    );
    expect(okRes.status).toBe(200);
    expect(telemetrySpy).toHaveBeenCalledTimes(1);
    const recorded = telemetrySpy.mock.calls[0][2];
    expect(recorded.sessionId).toBe("sess_order_42");
  });

  it("8. scheduled() prunes >14d low-score/failed flywheel_samples and caps unassigned rows at 20,000", async () => {
    const fixedNowMs = Date.parse("2026-12-04T00:00:00.000Z");
    const nowSpy = vi.spyOn(Date, "now").mockReturnValue(fixedNowMs);
    try {
      const nowSec = Math.floor(fixedNowMs / 1000);
      const oldSec = nowSec - 15 * 86400;
      const recentSec = nowSec - 2 * 86400;

      // Seed 4 boundary rows first
      await seedFlywheelSample({
        id: "old_failed_schema",
        schema_valid: 0,
        judge_score: 0.99,
        split: "unassigned",
        created_at: oldSec,
      });
      await seedFlywheelSample({
        id: "old_low_score",
        schema_valid: 1,
        judge_score: 0.84,
        split: "unassigned",
        created_at: oldSec,
      });
      await seedFlywheelSample({
        id: "old_good_score",
        schema_valid: 1,
        judge_score: 0.9,
        split: "train",
        created_at: oldSec,
      });
      await seedFlywheelSample({
        id: "recent_failed_schema",
        schema_valid: 0,
        judge_score: 0.1,
        split: "train",
        created_at: recentSec,
      });

      // Seed 20,005 unassigned passing rows (created_at ascending from oldSec + 100)
      const batchStmts: D1PreparedStatement[] = [];
      const CHUNK = 30;
      const TOTAL_UNASSIGNED = 20005;
      for (let start = 0; start < TOTAL_UNASSIGNED; start += CHUNK) {
        const end = Math.min(TOTAL_UNASSIGNED, start + CHUNK);
        const valuesSql: string[] = [];
        const binds: Array<string | number> = [];
        for (let i = start; i < end; i++) {
          const base = (i - start) * 3;
          valuesSql.push(
            `(?${base + 1}, ?${base + 2}, 'ten_default', 'json_extract', 'p', 'groq', 'm', '[]', '{}', 1, 0.95, 'unassigned', ?${base + 3})`,
          );
          binds.push(`cap_${String(i).padStart(5, "0")}`, `req_cap_${i}`, oldSec + 100 + i);
        }
        batchStmts.push(
          env.DB.prepare(
            `INSERT INTO flywheel_samples (
               id, request_id, tenant_id, task_type, prompt_slug,
               teacher_provider, teacher_model, input_redacted_json, output_json,
               schema_valid, judge_score, split, created_at
             ) VALUES ${valuesSql.join(", ")}`,
          ).bind(...binds),
        );
      }
      await env.DB.batch(batchStmts);

      const ctx = createExecutionContext();
      await worker.scheduled(
        { cron: "0 */6 * * *", scheduledTime: nowSec * 1000, noRetry() {} },
        env as unknown as Env,
        ctx,
      );
      await waitOnExecutionContext(ctx);

      const [
        oldFailed,
        oldLow,
        oldGood,
        recentFailed,
        unassignedCount,
        oldestKeptCap,
        deletedOldestCap,
      ] = await Promise.all([
        env.DB.prepare("SELECT id FROM flywheel_samples WHERE id = 'old_failed_schema'").first(),
        env.DB.prepare("SELECT id FROM flywheel_samples WHERE id = 'old_low_score'").first(),
        env.DB.prepare("SELECT id FROM flywheel_samples WHERE id = 'old_good_score'").first(),
        env.DB.prepare("SELECT id FROM flywheel_samples WHERE id = 'recent_failed_schema'").first(),
        env.DB.prepare(
          "SELECT COUNT(*) AS cnt FROM flywheel_samples WHERE split = 'unassigned'",
        ).first<{ cnt: number }>(),
        env.DB.prepare("SELECT id FROM flywheel_samples WHERE id = 'cap_00005'").first(),
        env.DB.prepare("SELECT id FROM flywheel_samples WHERE id = 'cap_00000'").first(),
      ]);

      expect(oldFailed).toBeNull();
      expect(oldLow).toBeNull();
      expect(oldGood).not.toBeNull();
      expect(recentFailed).not.toBeNull();
      expect(unassignedCount?.cnt).toBe(20000);
      expect(deletedOldestCap).toBeNull();
      expect(oldestKeptCap).not.toBeNull();
    } finally {
      nowSpy.mockRestore();
    }
  });

  it("9. enforces model lifecycle transitions, optimistic concurrency (409), safe integer bounds, JSON-preserving scrubbing, and curated 14d retention", async () => {
    // 9a. Safe integer & upper bound validation on offset and p95_ttft_ms
    const hugeOffset = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples?offset=10000001", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(hugeOffset.status).toBe(400);

    const validModelPayload = {
      id: "mv_lifecycle_1",
      base_model: "Qwen/Qwen3.5-4B",
      method: "bf16_lora_sft",
      quantization: "fp8",
      serving_target: "modal-vllm",
      artifact_uri: "hf://test/qwen35-4b-json@v1",
      artifact_sha256: "sha256_artifact_1",
      eval_dataset_sha256: "sha256_eval_1",
      schema_pass_rate: 0.97,
      field_f1: 0.88,
      abstention_accuracy: 0.94,
      teacher_field_f1: 0.92,
      p95_ttft_ms: 620,
    };

    const badTtftPost = await callWorker(
      new Request("http://gateway.local/admin/models", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          ...validModelPayload,
          id: "mv_bad_ttft",
          p95_ttft_ms: 600001,
        }),
      }),
    );
    expect(badTtftPost.status).toBe(400);

    // 9b. Strict lifecycle transitions on PATCH /admin/models/:id
    const regRes = await callWorker(
      new Request("http://gateway.local/admin/models", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(validModelPayload),
      }),
    );
    expect(regRes.status).toBe(201);

    // Forbidden: candidate -> active (skipping canary) -> 409 conflict
    const skipCanary = await callWorker(
      new Request("http://gateway.local/admin/models/mv_lifecycle_1", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "active" }),
      }),
    );
    expect(skipCanary.status).toBe(409);

    // Valid: candidate -> canary -> active -> archived
    for (const nextStatus of ["canary", "active", "archived"] as const) {
      if (nextStatus === "archived") {
        // Forbidden while active: active -> canary / active -> candidate
        for (const forbidden of ["candidate", "canary"]) {
          const revRes = await callWorker(
            new Request("http://gateway.local/admin/models/mv_lifecycle_1", {
              method: "PATCH",
              headers: {
                Authorization: `Bearer ${env.ADMIN_TOKEN}`,
                "Content-Type": "application/json",
              },
              body: JSON.stringify({ status: forbidden }),
            }),
          );
          expect(revRes.status).toBe(409);
        }
      }
      const stepRes = await callWorker(
        new Request("http://gateway.local/admin/models/mv_lifecycle_1", {
          method: "PATCH",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ status: nextStatus }),
        }),
      );
      expect(stepRes.status).toBe(200);
    }

    // Forbidden: archived -> candidate / canary / active
    for (const reviveStatus of ["candidate", "canary", "active"]) {
      const reviveRes = await callWorker(
        new Request("http://gateway.local/admin/models/mv_lifecycle_1", {
          method: "PATCH",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ status: reviveStatus }),
        }),
      );
      expect(reviveRes.status).toBe(409);
    }

    // 9c. Optimistic concurrency check (409 conflict when meta.changes === 0)
    await seedFlywheelSample({
      id: "flw_occ_1",
      split: "unassigned",
      output_json: '{"total_vnd":150000000,"phone":"0912345678"}',
    });

    // Reject invalid JSON string in output_json with 400
    const badJsonSample = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples/flw_occ_1", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ output_json: "{not-valid-json" }),
      }),
    );
    expect(badJsonSample.status).toBe(400);

    // Valid JSON string preserves numeric 150000000 while redacting PII strings
    const okJsonSample = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples/flw_occ_1", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          output_json:
            '{"total_vnd":150000000,"phone":"0912.345.678","land1":"+84-24-3825-1234","land2":"(+84) 24-3825-1234","land3":"(+84)2838251234","land4":"024.38.251.234"}',
          split: "dpo_pref",
        }),
      }),
    );
    expect(okJsonSample.status).toBe(200);
    const okJsonBody = (await okJsonSample.json()) as { output_json: string };
    const parsedOut = JSON.parse(okJsonBody.output_json) as {
      total_vnd: number;
      phone: string;
      land1: string;
      land2: string;
      land3: string;
      land4: string;
    };
    expect(parsedOut).toEqual({
      total_vnd: 150000000,
      phone: "[REDACTED_PHONE]",
      land1: "[REDACTED_PHONE]",
      land2: "[REDACTED_PHONE]",
      land3: "[REDACTED_PHONE]",
      land4: "[REDACTED_PHONE]",
    });

    // Simulate concurrent modification during PATCH -> 409 conflict
    const realPrepare = env.DB.prepare.bind(env.DB);
    const occDb = {
      prepare: (sql: string) => {
        const stmt = realPrepare(sql);
        if (sql.trimStart().startsWith("UPDATE flywheel_samples")) {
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
    const occRes = await callWorker(
      new Request("http://gateway.local/admin/flywheel/samples/flw_occ_1", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ split: "train" }),
      }),
      { DB: occDb },
    );
    expect(occRes.status).toBe(409);

    // 9d. Curated dpo_pref and train rows >14d old are NEVER deleted by scheduled()
    const fixedNowMs = Date.parse("2026-12-04T00:00:00.000Z");
    const nowSpy = vi.spyOn(Date, "now").mockReturnValue(fixedNowMs);
    try {
      const nowSec = Math.floor(fixedNowMs / 1000);
      const oldSec = nowSec - 30 * 86400;
      await seedFlywheelSample({
        id: "old_curated_dpo",
        schema_valid: 0,
        judge_score: 0.2,
        split: "dpo_pref",
        created_at: oldSec,
      });
      await seedFlywheelSample({
        id: "old_curated_train",
        schema_valid: 0,
        judge_score: 0.3,
        split: "train",
        created_at: oldSec,
      });

      const ctx = createExecutionContext();
      await worker.scheduled(
        { cron: "0 */6 * * *", scheduledTime: nowSec * 1000, noRetry() {} },
        env as unknown as Env,
        ctx,
      );
      await waitOnExecutionContext(ctx);

      const keptDpo = await env.DB.prepare(
        "SELECT id FROM flywheel_samples WHERE id = 'old_curated_dpo'",
      ).first();
      const keptTrain = await env.DB.prepare(
        "SELECT id FROM flywheel_samples WHERE id = 'old_curated_train'",
      ).first();
      expect(keptDpo).not.toBeNull();
      expect(keptTrain).not.toBeNull();
    } finally {
      nowSpy.mockRestore();
    }
  });

  it("10. honors configurable PROMOTION_MAX_P95_TTFT_MS when present and defaults to 1200", async () => {
    const regCustomOk = await callWorker(
      new Request("http://gateway.local/admin/models", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          id: "mv_custom_ttft_ok",
          base_model: "Qwen/Qwen3.5-4B",
          method: "dpo",
          quantization: "fp8",
          serving_target: "modal-vllm",
          artifact_uri: "hf://test/qwen35-4b-json@v2",
          artifact_sha256: "sha256_artifact_2",
          eval_dataset_sha256: "sha256_eval_2",
          schema_pass_rate: 0.96,
          field_f1: 0.87,
          abstention_accuracy: 0.95,
          teacher_field_f1: 0.9,
          p95_ttft_ms: 2400,
        }),
      }),
    );
    expect(regCustomOk.status).toBe(201);

    const listDefaultRes = await callWorker(
      new Request("http://gateway.local/admin/models", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
    );
    expect(listDefaultRes.status).toBe(200);
    const listDefaultBody = (await listDefaultRes.json()) as {
      models: Array<{ id: string }>;
      promotion_max_p95_ttft_ms: number;
    };
    expect(listDefaultBody.promotion_max_p95_ttft_ms).toBe(1200);
    expect(listDefaultBody.models.map((m) => m.id)).toContain("mv_custom_ttft_ok");

    const listCustomRes = await callWorker(
      new Request("http://gateway.local/admin/models", {
        method: "GET",
        headers: { Authorization: `Bearer ${env.ADMIN_TOKEN}` },
      }),
      { PROMOTION_MAX_P95_TTFT_MS: "2500" },
    );
    expect(listCustomRes.status).toBe(200);
    const listCustomBody = (await listCustomRes.json()) as {
      models: Array<{ id: string }>;
      promotion_max_p95_ttft_ms: number;
    };
    expect(listCustomBody.promotion_max_p95_ttft_ms).toBe(2500);

    const defaultLimitFail = await callWorker(
      new Request("http://gateway.local/admin/models/mv_custom_ttft_ok", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "canary" }),
      }),
    );
    expect(defaultLimitFail.status).toBe(400);
    const defaultFailJson = (await defaultLimitFail.json()) as {
      error: { code: string; message: string };
    };
    expect(defaultFailJson.error.code).toBe("invalid_request");
    expect(defaultFailJson.error.message).toContain("<= 1200");

    for (const invalidTtft of ["0", "-10", "NaN", "1200.5", "60001"]) {
      const invalidConfigRes = await callWorker(
        new Request("http://gateway.local/admin/models/mv_custom_ttft_ok", {
          method: "PATCH",
          headers: {
            Authorization: `Bearer ${env.ADMIN_TOKEN}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ status: "canary" }),
        }),
        { PROMOTION_MAX_P95_TTFT_MS: invalidTtft },
      );
      expect(invalidConfigRes.status).toBe(500);
      const invalidJson = (await invalidConfigRes.json()) as {
        error: { code: string; message: string };
      };
      expect(invalidJson.error.code).toBe("internal_error");
    }

    const canaryPass = await callWorker(
      new Request("http://gateway.local/admin/models/mv_custom_ttft_ok", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "canary" }),
      }),
      { PROMOTION_MAX_P95_TTFT_MS: "2500" },
    );
    expect(canaryPass.status).toBe(200);

    const promotePass = await callWorker(
      new Request("http://gateway.local/admin/models/mv_custom_ttft_ok", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ status: "active" }),
      }),
      { PROMOTION_MAX_P95_TTFT_MS: "2500" },
    );
    expect(promotePass.status).toBe(200);

    const promoteFail = await callWorker(
      new Request("http://gateway.local/admin/models/mv_custom_ttft_ok", {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${env.ADMIN_TOKEN}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ p95_ttft_ms: 2501, status: "active" }),
      }),
      { PROMOTION_MAX_P95_TTFT_MS: "2500" },
    );
    expect(promoteFail.status).toBe(400);
    const failJson = (await promoteFail.json()) as { error: { message: string } };
    expect(failJson.error.message).toContain("<= 2500");
  });
});
