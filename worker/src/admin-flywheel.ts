import { judgeFlywheelSampleWithDecision } from "./decisions";
import { GatewayError, parseJsonBody } from "./errors";
import { exportLangfuseScoreWaitUntil, isLangfuseConfigured } from "./llmops";
import { redactPiiJsonValue, redactPiiText } from "./redact";
import type { Env } from "./types";

const DEFAULT_MAX_REQUEST_BYTES = 65536;

export type FlywheelSplit = "unassigned" | "train" | "dpo_pref" | "excluded";
export type ModelTrainMethod = "qlora_sft" | "bf16_lora_sft" | "dpo" | "grpo";
export type ModelQuantization =
  | "unquantized_lora"
  | "nvfp4"
  | "gguf_dynamic_2_0"
  | "gguf_q4_k_m"
  | "gguf_iq3_s"
  | "awq_4bit"
  | "fp8"
  | "fp16";
export type ServingTarget =
  | "cf-byo-lora"
  | "modal-vllm"
  | "local-llama-server";
export type ModelVersionStatus = "candidate" | "canary" | "active" | "archived";

const VALID_SPLITS = new Set<FlywheelSplit>([
  "unassigned",
  "train",
  "dpo_pref",
  "excluded",
]);

const VALID_MODEL_METHODS = new Set<ModelTrainMethod>([
  "qlora_sft",
  "bf16_lora_sft",
  "dpo",
  "grpo",
]);

const VALID_QUANTIZATIONS = new Set<ModelQuantization>([
  "unquantized_lora",
  "nvfp4",
  "gguf_dynamic_2_0",
  "gguf_q4_k_m",
  "gguf_iq3_s",
  "awq_4bit",
  "fp8",
  "fp16",
]);

const VALID_SERVING_TARGETS = new Set<ServingTarget>([
  "cf-byo-lora",
  "modal-vllm",
  "local-llama-server",
]);

const VALID_MODEL_STATUSES = new Set<ModelVersionStatus>([
  "candidate",
  "canary",
  "active",
  "archived",
]);

const MAX_OFFSET = 10_000_000;
const MAX_P95_TTFT_MS = 600_000;

const ALLOWED_MODEL_TRANSITIONS: Record<
  ModelVersionStatus,
  ReadonlySet<ModelVersionStatus>
> = {
  candidate: new Set<ModelVersionStatus>(["candidate", "canary", "archived"]),
  canary: new Set<ModelVersionStatus>(["canary", "active", "archived"]),
  active: new Set<ModelVersionStatus>(["active", "archived"]),
  archived: new Set<ModelVersionStatus>(["archived"]),
};

const MODEL_ID_RE = /^[a-zA-Z0-9._-]{1,128}$/;

interface FlywheelSampleRow {
  id: string;
  request_id: string;
  tenant_id: string;
  task_type: string;
  prompt_slug: string | null;
  teacher_provider: string;
  teacher_model: string;
  input_redacted_json: string;
  output_json: string;
  schema_valid: number | null;
  judge_score: number | null;
  split: string;
  created_at: number;
}

interface RequestLogLookupRow {
  id: string;
  tenant_id: string;
  provider: string;
  model_used: string;
  prompt_ref: string | null;
  created_at: number;
}

interface ModelVersionRow {
  id: string;
  base_model: string;
  method: string;
  quantization: string;
  serving_target: string;
  artifact_uri: string;
  artifact_sha256: string;
  eval_dataset_sha256: string;
  schema_pass_rate: number;
  field_f1: number;
  abstention_accuracy: number;
  teacher_field_f1: number | null;
  p95_ttft_ms: number;
  status: string;
  created_at: number;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseMaxRequestBytes(env: Env): number {
  const parsed = Number(env.MAX_REQUEST_BYTES);
  return Number.isFinite(parsed) && parsed > 0
    ? Math.floor(parsed)
    : DEFAULT_MAX_REQUEST_BYTES;
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
    },
  });
}

function formatFlywheelSample(row: FlywheelSampleRow) {
  return {
    id: row.id,
    request_id: row.request_id,
    tenant_id: row.tenant_id,
    task_type: row.task_type,
    prompt_slug: row.prompt_slug,
    teacher_provider: row.teacher_provider,
    teacher_model: row.teacher_model,
    input_redacted_json: row.input_redacted_json,
    output_json: row.output_json,
    schema_valid: row.schema_valid === null ? null : Number(row.schema_valid),
    judge_score: row.judge_score === null ? null : Number(row.judge_score),
    split: row.split,
    created_at: Number(row.created_at),
  };
}

function formatModelVersion(row: ModelVersionRow) {
  return {
    id: row.id,
    base_model: row.base_model,
    method: row.method,
    quantization: row.quantization,
    serving_target: row.serving_target,
    artifact_uri: row.artifact_uri,
    artifact_sha256: row.artifact_sha256,
    eval_dataset_sha256: row.eval_dataset_sha256,
    schema_pass_rate: Number(row.schema_pass_rate),
    field_f1: Number(row.field_f1),
    abstention_accuracy: Number(row.abstention_accuracy),
    teacher_field_f1:
      row.teacher_field_f1 === null ? null : Number(row.teacher_field_f1),
    p95_ttft_ms: Number(row.p95_ttft_ms),
    status: row.status,
    created_at: Number(row.created_at),
  };
}

function parseEnumFilter<T extends string>(
  raw: string | null,
  validSet: ReadonlySet<T>,
  paramName: string,
): T | null {
  if (raw === null || raw.trim().length === 0) {
    return null;
  }
  const trimmed = raw.trim();
  if (!validSet.has(trimmed as T)) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Query parameter '${paramName}' must be one of ${Array.from(validSet).join(", ")}.`,
    );
  }
  return trimmed as T;
}

function parseIntQuery(
  raw: string | null,
  paramName: string,
  min: number,
  max: number | null,
  fallback: number,
): number {
  if (raw === null || raw.trim().length === 0) {
    return fallback;
  }
  const parsed = Number(raw.trim());
  if (
    !Number.isSafeInteger(parsed) ||
    parsed < min ||
    (max !== null && parsed > max)
  ) {
    const rangeDesc =
      max !== null ? `between ${min} and ${max}` : `>= ${min}`;
    throw new GatewayError(
      400,
      "invalid_request",
      `Query parameter '${paramName}' must be an integer ${rangeDesc}.`,
    );
  }
  return parsed;
}

function parseUnitScoreQuery(
  raw: string | null,
  paramName: string,
): number | null {
  if (raw === null || raw.trim().length === 0) {
    return null;
  }
  const parsed = Number(raw.trim());
  if (!Number.isFinite(parsed) || parsed < 0 || parsed > 1) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Query parameter '${paramName}' must be a finite number between 0 and 1.`,
    );
  }
  return parsed;
}

function parseBooleanQuery(
  raw: string | null,
  paramName: string,
  fallback: boolean,
): boolean {
  if (raw === null || raw.trim().length === 0) {
    return fallback;
  }
  const normalized = raw.trim().toLowerCase();
  if (normalized === "true") {
    return true;
  }
  if (normalized === "false") {
    return false;
  }
  throw new GatewayError(
    400,
    "invalid_request",
    `Query parameter '${paramName}' must be 'true' or 'false'.`,
  );
}

function parseRequiredNonEmptyString(
  value: unknown,
  fieldName: string,
): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Field '${fieldName}' is required and must be a non-empty string.`,
    );
  }
  return value.trim();
}

function parseRequiredEnum<T extends string>(
  value: unknown,
  validSet: ReadonlySet<T>,
  fieldName: string,
): T {
  if (typeof value !== "string" || !validSet.has(value.trim() as T)) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Field '${fieldName}' must be one of ${Array.from(validSet).join(", ")}.`,
    );
  }
  return value.trim() as T;
}

function parseRequiredUnitScore(value: unknown, fieldName: string): number {
  if (
    typeof value !== "number" ||
    !Number.isFinite(value) ||
    value < 0 ||
    value > 1
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Field '${fieldName}' must be a finite number between 0 and 1.`,
    );
  }
  return value;
}

function parseNonNegativeSafeInt(
  value: unknown,
  fieldName: string,
  max: number,
): number {
  if (
    typeof value !== "number" ||
    !Number.isSafeInteger(value) ||
    value < 0 ||
    value > max
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Field '${fieldName}' must be a safe integer between 0 and ${max}.`,
    );
  }
  return value;
}

function parseScrubbedJsonPayload(
  value: unknown,
  fieldName: string,
): string {
  if (typeof value === "string") {
    let parsed: unknown;
    try {
      parsed = JSON.parse(value);
    } catch {
      throw new GatewayError(
        400,
        "invalid_request",
        `Field '${fieldName}' must be valid JSON.`,
      );
    }
    return JSON.stringify(redactPiiJsonValue(parsed));
  }
  if (typeof value === "object" && value !== null) {
    return JSON.stringify(redactPiiJsonValue(value));
  }
  throw new GatewayError(
    400,
    "invalid_request",
    `Field '${fieldName}' must be a valid JSON string or object/array.`,
  );
}

function scrubStoredJsonField(raw: string): string {
  try {
    const parsed = JSON.parse(raw) as unknown;
    return JSON.stringify(redactPiiJsonValue(parsed));
  } catch {
    return redactPiiText(raw);
  }
}

function extractPromptSlugFromRef(promptRef: string | null): string | null {
  if (!promptRef) {
    return null;
  }
  const trimmed = promptRef.trim();
  if (trimmed.length === 0) {
    return null;
  }
  const atIdx = trimmed.indexOf("@");
  return atIdx === -1 ? trimmed : trimmed.slice(0, atIdx);
}

/**
 * Emits Langfuse score (`POST /api/public/scores`) asynchronously via `ctx.waitUntil`.
 */
export function enqueueFeedbackScoreWaitUntil(
  ctx: ExecutionContext,
  env: Env,
  input: {
    requestId: string;
    score: number;
    comment: string | null;
  },
): boolean {
  const configured = isLangfuseConfigured(env);
  if (configured) {
    ctx.waitUntil(exportLangfuseScoreWaitUntil(env, input).catch(() => {}));
  }
  return configured;
}

const DEFAULT_PROMOTION_MAX_P95_TTFT_MS = 1200;

function resolvePromotionMaxP95TtftMs(env: Env): number {
  const raw = env.PROMOTION_MAX_P95_TTFT_MS?.trim();
  if (!raw) {
    return DEFAULT_PROMOTION_MAX_P95_TTFT_MS;
  }
  const parsed = Number(raw);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 60000) {
    throw new GatewayError(
      500,
      "internal_error",
      "Invalid PROMOTION_MAX_P95_TTFT_MS configuration.",
    );
  }
  return parsed;
}

/**
 * Strictly enforces all 4 Promotion Gate criteria (docs/06 §5) before
 * allowing a Student model to enter `canary` or `active` status.
 */
function assertPromotionGatePasses(
  targetStatus: ModelVersionStatus,
  metrics: {
    schema_pass_rate: number;
    field_f1: number;
    abstention_accuracy: number;
    teacher_field_f1: number | null;
    p95_ttft_ms: number;
  },
  maxP95TtftMs = DEFAULT_PROMOTION_MAX_P95_TTFT_MS,
): void {
  if (targetStatus !== "canary" && targetStatus !== "active") {
    return;
  }

  const failures: string[] = [];
  if (
    !Number.isFinite(metrics.schema_pass_rate) ||
    metrics.schema_pass_rate < 0.95
  ) {
    failures.push(
      `schema_pass_rate (${metrics.schema_pass_rate}) must be >= 0.95`,
    );
  }

  if (
    metrics.teacher_field_f1 === null ||
    !Number.isFinite(metrics.teacher_field_f1) ||
    metrics.teacher_field_f1 <= 0
  ) {
    failures.push("teacher_field_f1 must be a finite number > 0");
  } else if (
    !Number.isFinite(metrics.field_f1) ||
    metrics.field_f1 + 1e-12 < 0.9 * metrics.teacher_field_f1
  ) {
    failures.push(
      `field_f1 (${metrics.field_f1}) must be >= 0.90 * teacher_field_f1 (${0.9 * metrics.teacher_field_f1})`,
    );
  }

  if (
    !Number.isFinite(metrics.abstention_accuracy) ||
    metrics.abstention_accuracy < 0.9
  ) {
    failures.push(
      `abstention_accuracy (${metrics.abstention_accuracy}) must be >= 0.90`,
    );
  }

  if (
    !Number.isFinite(metrics.p95_ttft_ms) ||
    metrics.p95_ttft_ms > maxP95TtftMs
  ) {
    failures.push(
      `p95_ttft_ms (${metrics.p95_ttft_ms}) must be <= ${maxP95TtftMs}`,
    );
  }

  if (failures.length > 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Promotion gate failed for status '${targetStatus}': ${failures.join("; ")}.`,
    );
  }
}

function assertValidModelTransition(
  currentStatus: ModelVersionStatus,
  targetStatus: ModelVersionStatus,
): void {
  const allowed = ALLOWED_MODEL_TRANSITIONS[currentStatus];
  if (!allowed || !allowed.has(targetStatus)) {
    throw new GatewayError(
      409,
      "conflict",
      `Cannot transition model version from '${currentStatus}' to '${targetStatus}'.`,
    );
  }
}

async function listFlywheelSamples(env: Env, url: URL): Promise<Response> {
  const taskType = url.searchParams.get("task_type")?.trim() ?? "";
  const schemaValidRaw = url.searchParams.get("schema_valid")?.trim() ?? "";
  const split = parseEnumFilter(
    url.searchParams.get("split"),
    VALID_SPLITS,
    "split",
  );
  const minJudgeScore = parseUnitScoreQuery(
    url.searchParams.get("min_judge_score"),
    "min_judge_score",
  );
  const limit = parseIntQuery(
    url.searchParams.get("limit"),
    "limit",
    1,
    200,
    50,
  );
  const offset = parseIntQuery(
    url.searchParams.get("offset"),
    "offset",
    0,
    MAX_OFFSET,
    0,
  );

  let schemaValid: number | null = null;
  if (schemaValidRaw.length > 0) {
    if (schemaValidRaw !== "0" && schemaValidRaw !== "1") {
      throw new GatewayError(
        400,
        "invalid_request",
        "Query parameter 'schema_valid' must be '0' or '1'.",
      );
    }
    schemaValid = Number(schemaValidRaw);
  }

  const conditions: string[] = [];
  const binds: Array<string | number> = [];

  if (taskType.length > 0) {
    binds.push(taskType);
    conditions.push(`task_type = ?${binds.length}`);
  }
  if (schemaValid !== null) {
    binds.push(schemaValid);
    conditions.push(`schema_valid = ?${binds.length}`);
  }
  if (split !== null) {
    binds.push(split);
    conditions.push(`split = ?${binds.length}`);
  }
  if (minJudgeScore !== null) {
    binds.push(minJudgeScore);
    conditions.push(`judge_score >= ?${binds.length}`);
  }

  const whereClause =
    conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";

  binds.push(limit);
  const limitBind = `?${binds.length}`;
  binds.push(offset);
  const offsetBind = `?${binds.length}`;

  const result = await env.DB.prepare(
    `SELECT id, request_id, tenant_id, task_type, prompt_slug, teacher_provider,
            teacher_model, input_redacted_json, output_json, schema_valid,
            judge_score, split, created_at
     FROM flywheel_samples
     ${whereClause}
     ORDER BY created_at DESC, id ASC
     LIMIT ${limitBind} OFFSET ${offsetBind}`,
  )
    .bind(...binds)
    .all<FlywheelSampleRow>();

  return jsonResponse(
    {
      samples: (result.results ?? []).map(formatFlywheelSample),
      limit,
      offset,
    },
    200,
  );
}

async function patchFlywheelSample(
  req: Request,
  env: Env,
  sampleId: string,
): Promise<Response> {
  const rawBody = await parseJsonBody<unknown>(req, parseMaxRequestBytes(env));
  if (!isPlainObject(rawBody)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  const hasJudgeScore = "judge_score" in rawBody;
  const hasSplit = "split" in rawBody;
  const hasSchemaValid = "schema_valid" in rawBody;
  const hasOutputJson = "output_json" in rawBody;

  if (!hasJudgeScore && !hasSplit && !hasSchemaValid && !hasOutputJson) {
    throw new GatewayError(
      400,
      "invalid_request",
      "PATCH requires at least one of 'judge_score', 'split', 'schema_valid', or 'output_json'.",
    );
  }

  let nextJudgeScore: number | null | undefined;
  if (hasJudgeScore) {
    if (rawBody.judge_score === null) {
      nextJudgeScore = null;
    } else {
      nextJudgeScore = parseRequiredUnitScore(
        rawBody.judge_score,
        "judge_score",
      );
    }
  }

  let nextSplit: FlywheelSplit | undefined;
  if (hasSplit) {
    nextSplit = parseRequiredEnum(rawBody.split, VALID_SPLITS, "split");
  }

  let nextSchemaValid: number | undefined;
  if (hasSchemaValid) {
    if (typeof rawBody.schema_valid === "boolean") {
      nextSchemaValid = rawBody.schema_valid ? 1 : 0;
    } else if (rawBody.schema_valid === 0 || rawBody.schema_valid === 1) {
      nextSchemaValid = rawBody.schema_valid;
    } else {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'schema_valid' must be 0, 1, or boolean.",
      );
    }
  }

  let nextOutputJson: string | undefined;
  if (hasOutputJson) {
    nextOutputJson = parseScrubbedJsonPayload(
      rawBody.output_json,
      "output_json",
    );
  }

  const existing = await env.DB.prepare(
    `SELECT id, request_id, tenant_id, task_type, prompt_slug, teacher_provider,
            teacher_model, input_redacted_json, output_json, schema_valid,
            judge_score, split, created_at
     FROM flywheel_samples
     WHERE id = ?1
     LIMIT 1`,
  )
    .bind(sampleId)
    .first<FlywheelSampleRow>();

  if (!existing) {
    throw new GatewayError(404, "not_found", "Flywheel sample not found.");
  }

  const finalJudgeScore =
    nextJudgeScore !== undefined ? nextJudgeScore : existing.judge_score;
  const finalSplit = nextSplit !== undefined ? nextSplit : existing.split;
  const finalSchemaValid =
    nextSchemaValid !== undefined ? nextSchemaValid : existing.schema_valid;
  const finalOutputJson =
    nextOutputJson !== undefined ? nextOutputJson : existing.output_json;

  const updateRes = await env.DB.prepare(
    `UPDATE flywheel_samples
     SET judge_score = ?1, split = ?2, schema_valid = ?3, output_json = ?4
     WHERE id = ?5
       AND split = ?6
       AND (judge_score IS ?7)
       AND (schema_valid IS ?8)
       AND output_json = ?9`,
  )
    .bind(
      finalJudgeScore,
      finalSplit,
      finalSchemaValid,
      finalOutputJson,
      sampleId,
      existing.split,
      existing.judge_score === null ? null : Number(existing.judge_score),
      existing.schema_valid === null ? null : Number(existing.schema_valid),
      existing.output_json,
    )
    .run();

  if (Number(updateRes.meta?.changes ?? 0) === 0) {
    throw new GatewayError(
      409,
      "conflict",
      "Flywheel sample was modified concurrently; retry.",
    );
  }

  return jsonResponse(
    formatFlywheelSample({
      ...existing,
      judge_score: finalJudgeScore,
      split: finalSplit,
      schema_valid: finalSchemaValid,
      output_json: finalOutputJson,
    }),
    200,
  );
}

async function exportFlywheelSamples(env: Env, url: URL): Promise<Response> {
  const taskType = url.searchParams.get("task_type")?.trim() ?? "";
  const split = parseEnumFilter(
    url.searchParams.get("split"),
    VALID_SPLITS,
    "split",
  );
  const minScore =
    parseUnitScoreQuery(url.searchParams.get("min_score"), "min_score") ?? 0.85;
  const allowUnscored = parseBooleanQuery(
    url.searchParams.get("allow_unscored"),
    "allow_unscored",
    false,
  );
  const limit = parseIntQuery(
    url.searchParams.get("limit"),
    "limit",
    1,
    1000,
    500,
  );

  const conditions: string[] = ["schema_valid = 1"];
  const binds: Array<string | number> = [];

  if (taskType.length > 0) {
    binds.push(taskType);
    conditions.push(`task_type = ?${binds.length}`);
  }

  if (split !== null) {
    binds.push(split);
    conditions.push(`split = ?${binds.length}`);
  } else {
    conditions.push("split != 'excluded'");
  }

  binds.push(minScore);
  const scoreBind = `?${binds.length}`;
  if (allowUnscored) {
    conditions.push(`(judge_score IS NULL OR judge_score >= ${scoreBind})`);
  } else {
    conditions.push(`(judge_score IS NOT NULL AND judge_score >= ${scoreBind})`);
  }

  binds.push(limit);
  const limitBind = `?${binds.length}`;

  const result = await env.DB.prepare(
    `SELECT id, request_id, tenant_id, task_type, prompt_slug, teacher_provider,
            teacher_model, input_redacted_json, output_json, schema_valid,
            judge_score, split, created_at
     FROM flywheel_samples
     WHERE ${conditions.join(" AND ")}
     ORDER BY created_at DESC, id ASC
     LIMIT ${limitBind}`,
  )
    .bind(...binds)
    .all<FlywheelSampleRow>();

  const rows = result.results ?? [];
  const ndjsonLines = rows.map((row) =>
    JSON.stringify({
      ...formatFlywheelSample(row),
      input_redacted_json: scrubStoredJsonField(row.input_redacted_json),
      output_json: scrubStoredJsonField(row.output_json),
    }),
  );

  const body = ndjsonLines.length > 0 ? `${ndjsonLines.join("\n")}\n` : "";
  return new Response(body, {
    status: 200,
    headers: {
      "Content-Type": "application/x-ndjson; charset=utf-8",
    },
  });
}

async function handleFeedback(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
): Promise<Response> {
  const rawBody = await parseJsonBody<unknown>(req, parseMaxRequestBytes(env));
  if (!isPlainObject(rawBody)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  const requestId = parseRequiredNonEmptyString(
    rawBody.request_id,
    "request_id",
  );
  const score = parseRequiredUnitScore(rawBody.score, "score");

  let redactedExpectedJson: string | null = null;
  if (rawBody.expected_json !== undefined && rawBody.expected_json !== null) {
    redactedExpectedJson = parseScrubbedJsonPayload(
      rawBody.expected_json,
      "expected_json",
    );
  }

  let comment: string | null = null;
  if (rawBody.comment !== undefined && rawBody.comment !== null) {
    if (typeof rawBody.comment !== "string") {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'comment' must be a string or null.",
      );
    }
    comment = redactPiiText(rawBody.comment.trim());
  }

  const logRow = await env.DB.prepare(
    `SELECT id, tenant_id, provider, model_used, prompt_ref, created_at
     FROM request_logs
     WHERE id = ?1
     LIMIT 1`,
  )
    .bind(requestId)
    .first<RequestLogLookupRow>();

  if (!logRow) {
    throw new GatewayError(404, "not_found", "Request log not found.");
  }

  const existingSample = await env.DB.prepare(
    `SELECT id
     FROM flywheel_samples
     WHERE request_id = ?1
     ORDER BY created_at DESC, id ASC
     LIMIT 1`,
  )
    .bind(requestId)
    .first<{ id: string }>();

  let flywheelSampleId: string | null = null;

  if (existingSample) {
    flywheelSampleId = existingSample.id;
    if (redactedExpectedJson === null) {
      await env.DB.prepare(
        `UPDATE flywheel_samples
         SET judge_score = ?1
         WHERE id = ?2`,
      )
        .bind(score, flywheelSampleId)
        .run();
    } else {
      await env.DB.prepare(
        `UPDATE flywheel_samples
         SET judge_score = ?1, output_json = ?2, schema_valid = 1
         WHERE id = ?3`,
      )
        .bind(score, redactedExpectedJson, flywheelSampleId)
        .run();
    }
  } else if (redactedExpectedJson !== null) {
    const candidateId = `flw_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
    const createdAt = Math.floor(Date.now() / 1000);
    const insertResult = await env.DB.prepare(
      `INSERT INTO flywheel_samples (
         id, request_id, tenant_id, task_type, prompt_slug,
         teacher_provider, teacher_model, input_redacted_json, output_json,
         schema_valid, judge_score, split, created_at
       )
       SELECT ?1, ?2, ?3, 'json_extract', ?4, ?5, ?6, '[]', ?7, 1, ?8, 'unassigned', ?9
       WHERE NOT EXISTS (
         SELECT 1 FROM flywheel_samples WHERE request_id = ?2
       )`,
    )
      .bind(
        candidateId,
        requestId,
        logRow.tenant_id,
        extractPromptSlugFromRef(logRow.prompt_ref),
        logRow.provider,
        logRow.model_used,
        redactedExpectedJson,
        score,
        createdAt,
      )
      .run();

    if (Number(insertResult.meta?.changes ?? 0) > 0) {
      flywheelSampleId = candidateId;
    } else {
      const winner = await env.DB.prepare(
        `SELECT id
         FROM flywheel_samples
         WHERE request_id = ?1
         ORDER BY created_at DESC, id ASC
         LIMIT 1`,
      )
        .bind(requestId)
        .first<{ id: string }>();
      if (winner) {
        flywheelSampleId = winner.id;
        await env.DB.prepare(
          `UPDATE flywheel_samples
           SET judge_score = ?1, output_json = ?2, schema_valid = 1
           WHERE id = ?3`,
        )
          .bind(score, redactedExpectedJson, flywheelSampleId)
          .run();
      }
    }
  }

  const langfuseQueued = enqueueFeedbackScoreWaitUntil(ctx, env, {
    requestId,
    score,
    comment,
  });

  return jsonResponse(
    {
      ok: true,
      request_id: requestId,
      flywheel_sample_id: flywheelSampleId,
      judge_score: score,
      langfuse_queued: langfuseQueued,
    },
    200,
  );
}

async function listModelVersions(env: Env, url: URL): Promise<Response> {
  const promotionMaxP95TtftMs = resolvePromotionMaxP95TtftMs(env);
  const status = parseEnumFilter(
    url.searchParams.get("status"),
    VALID_MODEL_STATUSES,
    "status",
  );
  const servingTarget = parseEnumFilter(
    url.searchParams.get("serving_target"),
    VALID_SERVING_TARGETS,
    "serving_target",
  );
  const quantization = parseEnumFilter(
    url.searchParams.get("quantization"),
    VALID_QUANTIZATIONS,
    "quantization",
  );

  const conditions: string[] = [];
  const binds: string[] = [];
  if (status !== null) {
    binds.push(status);
    conditions.push(`status = ?${binds.length}`);
  }
  if (servingTarget !== null) {
    binds.push(servingTarget);
    conditions.push(`serving_target = ?${binds.length}`);
  }
  if (quantization !== null) {
    binds.push(quantization);
    conditions.push(`quantization = ?${binds.length}`);
  }

  const whereClause =
    conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";

  const result = await env.DB.prepare(
    `SELECT id, base_model, method, quantization, serving_target,
            artifact_uri, artifact_sha256, eval_dataset_sha256,
            schema_pass_rate, field_f1, abstention_accuracy, teacher_field_f1,
            p95_ttft_ms, status, created_at
     FROM model_versions
     ${whereClause}
     ORDER BY created_at DESC, id ASC`,
  )
    .bind(...binds)
    .all<ModelVersionRow>();

  return jsonResponse(
    {
      models: (result.results ?? []).map(formatModelVersion),
      promotion_max_p95_ttft_ms: promotionMaxP95TtftMs,
    },
    200,
  );
}

async function createModelVersion(req: Request, env: Env): Promise<Response> {
  const rawBody = await parseJsonBody<unknown>(req, parseMaxRequestBytes(env));
  if (!isPlainObject(rawBody)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  let id: string;
  if (rawBody.id !== undefined) {
    const trimmed = parseRequiredNonEmptyString(rawBody.id, "id");
    if (!MODEL_ID_RE.test(trimmed)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'id' must be 1-128 alphanumeric, '.', '_', or '-' characters.",
      );
    }
    id = trimmed;
  } else {
    id = `mv_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
  }

  const baseModel = parseRequiredNonEmptyString(
    rawBody.base_model,
    "base_model",
  );
  const method = parseRequiredEnum(
    rawBody.method,
    VALID_MODEL_METHODS,
    "method",
  );
  const quantization = parseRequiredEnum(
    rawBody.quantization,
    VALID_QUANTIZATIONS,
    "quantization",
  );
  const servingTarget = parseRequiredEnum(
    rawBody.serving_target,
    VALID_SERVING_TARGETS,
    "serving_target",
  );
  const artifactUri = parseRequiredNonEmptyString(
    rawBody.artifact_uri,
    "artifact_uri",
  );
  const artifactSha256 = parseRequiredNonEmptyString(
    rawBody.artifact_sha256,
    "artifact_sha256",
  );
  const evalDatasetSha256 = parseRequiredNonEmptyString(
    rawBody.eval_dataset_sha256,
    "eval_dataset_sha256",
  );
  const schemaPassRate = parseRequiredUnitScore(
    rawBody.schema_pass_rate,
    "schema_pass_rate",
  );
  const fieldF1 = parseRequiredUnitScore(rawBody.field_f1, "field_f1");
  const abstentionAccuracy = parseRequiredUnitScore(
    rawBody.abstention_accuracy,
    "abstention_accuracy",
  );

  const p95TtftMs = parseNonNegativeSafeInt(
    rawBody.p95_ttft_ms,
    "p95_ttft_ms",
    MAX_P95_TTFT_MS,
  );

  let teacherFieldF1: number | null = null;
  if (
    rawBody.teacher_field_f1 !== undefined &&
    rawBody.teacher_field_f1 !== null
  ) {
    teacherFieldF1 = parseRequiredUnitScore(
      rawBody.teacher_field_f1,
      "teacher_field_f1",
    );
  }

  const status: ModelVersionStatus =
    rawBody.status !== undefined
      ? parseRequiredEnum(rawBody.status, VALID_MODEL_STATUSES, "status")
      : "candidate";

  const maxP95TtftMs = resolvePromotionMaxP95TtftMs(env);
  assertPromotionGatePasses(
    status,
    {
      schema_pass_rate: schemaPassRate,
      field_f1: fieldF1,
      abstention_accuracy: abstentionAccuracy,
      teacher_field_f1: teacherFieldF1,
      p95_ttft_ms: p95TtftMs,
    },
    maxP95TtftMs,
  );

  const createdAt = Math.floor(Date.now() / 1000);
  try {
    await env.DB.prepare(
      `INSERT INTO model_versions (
         id, base_model, method, quantization, serving_target,
         artifact_uri, artifact_sha256, eval_dataset_sha256,
         schema_pass_rate, field_f1, abstention_accuracy, teacher_field_f1,
         p95_ttft_ms, status, created_at
       ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)`,
    )
      .bind(
        id,
        baseModel,
        method,
        quantization,
        servingTarget,
        artifactUri,
        artifactSha256,
        evalDatasetSha256,
        schemaPassRate,
        fieldF1,
        abstentionAccuracy,
        teacherFieldF1,
        p95TtftMs,
        status,
        createdAt,
      )
      .run();
  } catch (err) {
    const msg = err instanceof Error ? err.message : "";
    if (msg.includes("UNIQUE") || msg.includes("PRIMARY KEY")) {
      throw new GatewayError(
        409,
        "conflict",
        `Model version '${id}' already exists.`,
      );
    }
    throw err;
  }

  return jsonResponse(
    formatModelVersion({
      id,
      base_model: baseModel,
      method,
      quantization,
      serving_target: servingTarget,
      artifact_uri: artifactUri,
      artifact_sha256: artifactSha256,
      eval_dataset_sha256: evalDatasetSha256,
      schema_pass_rate: schemaPassRate,
      field_f1: fieldF1,
      abstention_accuracy: abstentionAccuracy,
      teacher_field_f1: teacherFieldF1,
      p95_ttft_ms: p95TtftMs,
      status,
      created_at: createdAt,
    }),
    201,
  );
}

async function patchModelVersion(
  req: Request,
  env: Env,
  modelId: string,
): Promise<Response> {
  const rawBody = await parseJsonBody<unknown>(req, parseMaxRequestBytes(env));
  if (!isPlainObject(rawBody)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  const allowedKeys = new Set([
    "status",
    "schema_pass_rate",
    "field_f1",
    "abstention_accuracy",
    "teacher_field_f1",
    "p95_ttft_ms",
  ]);
  const providedKeys = Object.keys(rawBody);
  if (providedKeys.length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      "PATCH requires at least one of 'status', 'schema_pass_rate', 'field_f1', 'abstention_accuracy', 'teacher_field_f1', or 'p95_ttft_ms'.",
    );
  }
  const unknownKeys = providedKeys.filter((k) => !allowedKeys.has(k));
  if (unknownKeys.length > 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Unsupported mutable field(s) on /admin/models/:id: ${unknownKeys.join(", ")}.`,
    );
  }

  let nextStatusInput: ModelVersionStatus | undefined;
  if ("status" in rawBody) {
    nextStatusInput = parseRequiredEnum(
      rawBody.status,
      VALID_MODEL_STATUSES,
      "status",
    );
  }

  let nextSchemaPassRateInput: number | undefined;
  if ("schema_pass_rate" in rawBody) {
    nextSchemaPassRateInput = parseRequiredUnitScore(
      rawBody.schema_pass_rate,
      "schema_pass_rate",
    );
  }

  let nextFieldF1Input: number | undefined;
  if ("field_f1" in rawBody) {
    nextFieldF1Input = parseRequiredUnitScore(rawBody.field_f1, "field_f1");
  }

  let nextAbstentionAccuracyInput: number | undefined;
  if ("abstention_accuracy" in rawBody) {
    nextAbstentionAccuracyInput = parseRequiredUnitScore(
      rawBody.abstention_accuracy,
      "abstention_accuracy",
    );
  }

  let nextTeacherFieldF1Input: number | null | undefined;
  if ("teacher_field_f1" in rawBody) {
    if (rawBody.teacher_field_f1 === null) {
      nextTeacherFieldF1Input = null;
    } else {
      nextTeacherFieldF1Input = parseRequiredUnitScore(
        rawBody.teacher_field_f1,
        "teacher_field_f1",
      );
    }
  }

  let nextP95TtftMsInput: number | undefined;
  if ("p95_ttft_ms" in rawBody) {
    nextP95TtftMsInput = parseNonNegativeSafeInt(
      rawBody.p95_ttft_ms,
      "p95_ttft_ms",
      MAX_P95_TTFT_MS,
    );
  }

  const existing = await env.DB.prepare(
    `SELECT id, base_model, method, quantization, serving_target,
            artifact_uri, artifact_sha256, eval_dataset_sha256,
            schema_pass_rate, field_f1, abstention_accuracy, teacher_field_f1,
            p95_ttft_ms, status, created_at
     FROM model_versions
     WHERE id = ?1
     LIMIT 1`,
  )
    .bind(modelId)
    .first<ModelVersionRow>();

  if (!existing) {
    throw new GatewayError(404, "not_found", "Model version not found.");
  }

  const finalStatus = (nextStatusInput ?? existing.status) as ModelVersionStatus;
  const finalSchemaPassRate =
    nextSchemaPassRateInput ?? Number(existing.schema_pass_rate);
  const finalFieldF1 = nextFieldF1Input ?? Number(existing.field_f1);
  const finalAbstentionAccuracy =
    nextAbstentionAccuracyInput ?? Number(existing.abstention_accuracy);
  const finalTeacherFieldF1 =
    nextTeacherFieldF1Input !== undefined
      ? nextTeacherFieldF1Input
      : existing.teacher_field_f1 === null
        ? null
        : Number(existing.teacher_field_f1);
  const finalP95TtftMs = nextP95TtftMsInput ?? Number(existing.p95_ttft_ms);

  const maxP95TtftMs = resolvePromotionMaxP95TtftMs(env);
  assertPromotionGatePasses(
    finalStatus,
    {
      schema_pass_rate: finalSchemaPassRate,
      field_f1: finalFieldF1,
      abstention_accuracy: finalAbstentionAccuracy,
      teacher_field_f1: finalTeacherFieldF1,
      p95_ttft_ms: finalP95TtftMs,
    },
    maxP95TtftMs,
  );
  assertValidModelTransition(
    existing.status as ModelVersionStatus,
    finalStatus,
  );

  const existingTeacherFieldF1 =
    existing.teacher_field_f1 === null
      ? null
      : Number(existing.teacher_field_f1);

  const updateRes = await env.DB.prepare(
    `UPDATE model_versions
     SET status = ?1,
         schema_pass_rate = ?2,
         field_f1 = ?3,
         abstention_accuracy = ?4,
         teacher_field_f1 = ?5,
         p95_ttft_ms = ?6
     WHERE id = ?7
       AND status = ?8
       AND schema_pass_rate = ?9
       AND field_f1 = ?10
       AND abstention_accuracy = ?11
       AND (teacher_field_f1 IS ?12)
       AND p95_ttft_ms = ?13`,
  )
    .bind(
      finalStatus,
      finalSchemaPassRate,
      finalFieldF1,
      finalAbstentionAccuracy,
      finalTeacherFieldF1,
      finalP95TtftMs,
      modelId,
      existing.status,
      Number(existing.schema_pass_rate),
      Number(existing.field_f1),
      Number(existing.abstention_accuracy),
      existingTeacherFieldF1,
      Number(existing.p95_ttft_ms),
    )
    .run();

  if (Number(updateRes.meta?.changes ?? 0) === 0) {
    throw new GatewayError(
      409,
      "conflict",
      "Model version was modified concurrently; retry.",
    );
  }

  return jsonResponse(
    formatModelVersion({
      ...existing,
      status: finalStatus,
      schema_pass_rate: finalSchemaPassRate,
      field_f1: finalFieldF1,
      abstention_accuracy: finalAbstentionAccuracy,
      teacher_field_f1: finalTeacherFieldF1,
      p95_ttft_ms: finalP95TtftMs,
    }),
    200,
  );
}

async function autoJudgeFlywheelSamples(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
): Promise<Response> {
  const maxBytes = parseMaxRequestBytes(env);
  const rawText = await req.text();
  if (rawText.length > maxBytes) {
    throw new GatewayError(
      413,
      "payload_too_large",
      "Request body exceeds limit.",
    );
  }
  let rawBody: Record<string, unknown> = {};
  if (rawText.trim().length > 0) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawText);
    } catch {
      throw new GatewayError(
        400,
        "invalid_request",
        "Request body must be valid JSON.",
      );
    }
    if (!isPlainObject(parsed)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Request body must be a JSON object.",
      );
    }
    rawBody = parsed;
  }

  let limit = 20;
  if (rawBody.limit !== undefined) {
    if (
      typeof rawBody.limit !== "number" ||
      !Number.isSafeInteger(rawBody.limit) ||
      rawBody.limit < 1 ||
      rawBody.limit > 50
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'limit' must be an integer between 1 and 50.",
      );
    }
    limit = rawBody.limit;
  }

  let taskType = "";
  if (rawBody.task_type !== undefined && rawBody.task_type !== null) {
    if (
      typeof rawBody.task_type !== "string" ||
      rawBody.task_type.trim().length === 0
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'task_type' must be a non-empty string when provided.",
      );
    }
    taskType = rawBody.task_type.trim();
  }

  const dryRun = rawBody.dry_run === true;
  if (rawBody.dry_run !== undefined && typeof rawBody.dry_run !== "boolean") {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'dry_run' must be a boolean.",
    );
  }
  const onlyUnscored = rawBody.only_unscored !== false;
  if (
    rawBody.only_unscored !== undefined &&
    typeof rawBody.only_unscored !== "boolean"
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'only_unscored' must be a boolean.",
    );
  }

  const conditions: string[] = [];
  const binds: Array<string | number> = [];
  if (onlyUnscored) {
    conditions.push("judge_score IS NULL");
  }
  if (taskType.length > 0) {
    binds.push(taskType);
    conditions.push(`task_type = ?${binds.length}`);
  }
  const whereClause =
    conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";
  binds.push(limit);

  const queryRes = await env.DB.prepare(
    `SELECT id, request_id, tenant_id, task_type, prompt_slug, teacher_provider,
            teacher_model, input_redacted_json, output_json, schema_valid,
            judge_score, split, created_at
     FROM flywheel_samples
     ${whereClause}
     ORDER BY created_at DESC, id ASC
     LIMIT ?${binds.length}`,
  )
    .bind(...binds)
    .all<FlywheelSampleRow>();

  const rows = queryRes.results ?? [];
  const splitCounts = { train: 0, dpo_pref: 0, excluded: 0 };
  const results: Array<{
    id: string;
    request_id: string;
    judge_score: number;
    split: "train" | "dpo_pref" | "excluded";
    accuracy_score: number;
    format_score: number;
    hallucination_prob: number;
    training_worthiness: string;
  }> = [];
  let failedCount = 0;
  const dbStatements: D1PreparedStatement[] = [];

  const CONCURRENCY = 4;
  for (let i = 0; i < rows.length; i += CONCURRENCY) {
    const chunk = rows.slice(i, i + CONCURRENCY);
    const settled = await Promise.allSettled(
      chunk.map(async (row) => {
        const judged = await judgeFlywheelSampleWithDecision(row, env);
        return { row, judged };
      }),
    );

    for (const item of settled) {
      if (item.status === "rejected") {
        failedCount += 1;
        continue;
      }
      const { row, judged } = item.value;
      splitCounts[judged.split] += 1;
      results.push({
        id: row.id,
        request_id: row.request_id,
        judge_score: judged.judgeScore,
        split: judged.split,
        accuracy_score: judged.accuracyScore,
        format_score: judged.formatScore,
        hallucination_prob: judged.hallucinationProb,
        training_worthiness: judged.trainingWorthiness,
      });

      if (!dryRun) {
        dbStatements.push(
          env.DB.prepare(
            `UPDATE flywheel_samples
             SET judge_score = ?1, split = ?2
             WHERE id = ?3`,
          ).bind(judged.judgeScore, judged.split, row.id),
        );
        enqueueFeedbackScoreWaitUntil(ctx, env, {
          requestId: row.request_id,
          score: judged.judgeScore,
          comment: `decision-1:${judged.trainingWorthiness} (acc=${judged.accuracyScore}, fmt=${judged.formatScore}, hal=${judged.hallucinationProb})`,
        });
      }
    }
  }

  if (!dryRun && dbStatements.length > 0) {
    await env.DB.batch(dbStatements);
  }

  return jsonResponse(
    {
      ok: true,
      dry_run: dryRun,
      judged_count: results.length,
      failed_count: failedCount,
      split_counts: splitCounts,
      results,
    },
    200,
  );
}

/**
 * Dispatches `/admin/flywheel/*`, `/admin/feedback`, and `/admin/models*`.
 */
export async function handleAdminFlywheel(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  url: URL,
  pathname: string,
): Promise<Response> {
  if (pathname === "/admin/flywheel/samples") {
    if (req.method !== "GET") {
      throw new GatewayError(
        405,
        "method_not_allowed",
        `Method ${req.method} is not allowed on /admin/flywheel/samples.`,
      );
    }
    return listFlywheelSamples(env, url);
  }

  if (pathname.startsWith("/admin/flywheel/samples/")) {
    const sampleId = pathname.slice("/admin/flywheel/samples/".length);
    if (!sampleId || sampleId.includes("/")) {
      throw new GatewayError(404, "not_found", "Route not found.");
    }
    if (req.method !== "PATCH") {
      throw new GatewayError(
        405,
        "method_not_allowed",
        `Method ${req.method} is not allowed on /admin/flywheel/samples/:id.`,
      );
    }
    return patchFlywheelSample(req, env, sampleId);
  }

  if (pathname === "/admin/flywheel/export") {
    if (req.method !== "GET") {
      throw new GatewayError(
        405,
        "method_not_allowed",
        `Method ${req.method} is not allowed on /admin/flywheel/export.`,
      );
    }
    return exportFlywheelSamples(env, url);
  }

  if (pathname === "/admin/flywheel/auto-judge") {
    if (req.method !== "POST") {
      throw new GatewayError(
        405,
        "method_not_allowed",
        `Method ${req.method} is not allowed on /admin/flywheel/auto-judge.`,
      );
    }
    return autoJudgeFlywheelSamples(req, env, ctx);
  }

  if (pathname === "/admin/feedback") {
    if (req.method !== "POST") {
      throw new GatewayError(
        405,
        "method_not_allowed",
        `Method ${req.method} is not allowed on /admin/feedback.`,
      );
    }
    return handleFeedback(req, env, ctx);
  }

  if (pathname === "/admin/models") {
    if (req.method === "GET") {
      return listModelVersions(env, url);
    }
    if (req.method === "POST") {
      return createModelVersion(req, env);
    }
    throw new GatewayError(
      405,
      "method_not_allowed",
      `Method ${req.method} is not allowed on /admin/models.`,
    );
  }

  if (pathname.startsWith("/admin/models/")) {
    const modelId = pathname.slice("/admin/models/".length);
    if (!modelId || modelId.includes("/")) {
      throw new GatewayError(404, "not_found", "Route not found.");
    }
    if (req.method !== "PATCH") {
      throw new GatewayError(
        405,
        "method_not_allowed",
        `Method ${req.method} is not allowed on /admin/models/:id.`,
      );
    }
    return patchModelVersion(req, env, modelId);
  }

  throw new GatewayError(404, "not_found", "Route not found.");
}
