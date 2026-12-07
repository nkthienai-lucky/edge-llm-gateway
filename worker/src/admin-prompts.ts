import { GatewayError, parseJsonBody } from "./errors";
import {
  clearExperimentsCache,
  parseProviderModelRef,
  type ExperimentRow,
} from "./experiments";
import {
  clearPromptCache,
  listPromptRecords,
  parsePromptSpec,
  type PromptRow,
} from "./prompts";
import {
  getPinnedProviderModel,
  isPinnedProviderModelAllowed,
} from "./router";
import type {
  Env,
  ExperimentKind,
  ExperimentStatus,
  RouteMode,
} from "./types";

const DEFAULT_MAX_REQUEST_BYTES = 65536;

const VALID_PROMPT_ROUTES = new Set<RouteMode>([
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
  "auto:decision",
]);

const VALID_EXPERIMENT_KINDS = new Set<ExperimentKind>([
  "prompt_ab",
  "model_canary",
  "model_shadow",
]);

const VALID_EXPERIMENT_STATUSES = new Set<ExperimentStatus>([
  "draft",
  "active",
  "paused",
  "promoted",
  "rolled_back",
]);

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

function parseOptionalBooleanQuery(
  raw: string | null,
  paramName: string,
  fallback: boolean,
): boolean {
  if (raw === null || raw.trim() === "") {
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

function normalizeSchemaInput(rawSchema: unknown): {
  schemaJsonText: string | null;
  schemaObj: Record<string, unknown> | null;
} {
  if (rawSchema === undefined || rawSchema === null) {
    return { schemaJsonText: null, schemaObj: null };
  }
  if (isPlainObject(rawSchema)) {
    return {
      schemaJsonText: JSON.stringify(rawSchema),
      schemaObj: rawSchema,
    };
  }
  if (typeof rawSchema === "string") {
    const trimmed = rawSchema.trim();
    if (trimmed.length === 0) {
      return { schemaJsonText: null, schemaObj: null };
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'json_schema' must be valid JSON.",
      );
    }
    if (!isPlainObject(parsed)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'json_schema' must decode to a JSON object.",
      );
    }
    return {
      schemaJsonText: JSON.stringify(parsed),
      schemaObj: parsed,
    };
  }
  throw new GatewayError(
    400,
    "invalid_request",
    "Field 'json_schema' must be a JSON object, JSON string, or null.",
  );
}

function formatExperimentRow(row: ExperimentRow) {
  return {
    id: row.id,
    name: row.name,
    kind: row.kind,
    control_ref: row.control_ref,
    treatment_ref: row.treatment_ref,
    traffic_pct: Number(row.traffic_pct),
    status: row.status,
    created_at: Number(row.created_at),
    updated_at: Number(row.updated_at),
  };
}

/**
 * Handles `POST /admin/prompts` and `GET /admin/prompts`.
 */
export async function handleAdminPrompts(
  req: Request,
  env: Env,
  url: URL,
): Promise<Response> {
  if (req.method === "GET") {
    const slugFilter = url.searchParams.get("slug")?.trim() || undefined;
    const activeOnly = parseOptionalBooleanQuery(
      url.searchParams.get("active_only"),
      "active_only",
      true,
    );
    const records = await listPromptRecords(env.DB, {
      slugFilter,
      activeOnly,
    });
    return jsonResponse(
      {
        prompts: records.map((rec) => ({
          id: rec.id,
          slug: rec.slug,
          version: rec.version,
          prompt_ref: rec.promptRef,
          system_template: rec.systemTemplate,
          json_schema: rec.jsonSchema,
          default_route: rec.defaultRoute,
          is_active: rec.isActive,
          created_at: rec.createdAt,
        })),
      },
      200,
    );
  }

  if (req.method !== "POST") {
    throw new GatewayError(
      405,
      "method_not_allowed",
      `Method ${req.method} is not allowed on /admin/prompts.`,
    );
  }

  const rawBody = await parseJsonBody<unknown>(req, parseMaxRequestBytes(env));
  if (!isPlainObject(rawBody)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  if (typeof rawBody.slug !== "string") {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'slug' is required and must be a string.",
    );
  }
  const parsedSlug = parsePromptSpec(rawBody.slug);
  if (parsedSlug.version !== null) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'slug' must not include '@v<N>'; pass optional integer 'version' separately.",
    );
  }
  const slug = parsedSlug.slug;

  if (
    typeof rawBody.system_template !== "string" ||
    rawBody.system_template.trim().length === 0
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'system_template' is required and must be a non-empty string.",
    );
  }
  const systemTemplate = rawBody.system_template;

  let version: number;
  if (rawBody.version !== undefined) {
    if (
      typeof rawBody.version !== "number" ||
      !Number.isSafeInteger(rawBody.version) ||
      rawBody.version < 1 ||
      rawBody.version > 1_000_000
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'version' must be a safe positive integer.",
      );
    }
    version = rawBody.version;
  } else {
    const maxRow = await env.DB.prepare(
      "SELECT COALESCE(MAX(version), 0) AS max_version FROM prompts WHERE slug = ?1",
    )
      .bind(slug)
      .first<{ max_version: number }>();
    version = Number(maxRow?.max_version ?? 0) + 1;
  }

  let defaultRoute: RouteMode = "auto:smart";
  if (rawBody.default_route !== undefined) {
    if (
      typeof rawBody.default_route !== "string" ||
      !VALID_PROMPT_ROUTES.has(rawBody.default_route.trim() as RouteMode)
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'default_route' must be one of auto:fastest, auto:smart, auto:quota, auto:distilled, auto:decision.",
      );
    }
    defaultRoute = rawBody.default_route.trim() as RouteMode;
  }

  let isActive = true;
  if (rawBody.is_active !== undefined) {
    if (typeof rawBody.is_active !== "boolean") {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'is_active' must be a boolean.",
      );
    }
    isActive = rawBody.is_active;
  }

  const { schemaJsonText, schemaObj } = normalizeSchemaInput(rawBody.json_schema);
  const promptId = `prm_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
  const createdAt = Math.floor(Date.now() / 1000);

  try {
    await env.DB.prepare(
      `INSERT INTO prompts (
         id, slug, version, system_template, json_schema, default_route, is_active, created_at
       ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)`,
    )
      .bind(
        promptId,
        slug,
        version,
        systemTemplate,
        schemaJsonText,
        defaultRoute,
        isActive ? 1 : 0,
        createdAt,
      )
      .run();
    clearExperimentsCache();
  } catch (err) {
    const msg = err instanceof Error ? err.message : "";
    if (msg.includes("UNIQUE")) {
      throw new GatewayError(
        409,
        "conflict",
        `Prompt '${slug}@v${version}' already exists.`,
      );
    }
    throw err;
  }
  clearPromptCache();

  return jsonResponse(
    {
      id: promptId,
      slug,
      version,
      prompt_ref: `${slug}@v${version}`,
      system_template: systemTemplate,
      json_schema: schemaObj,
      default_route: defaultRoute,
      is_active: isActive,
      created_at: createdAt,
    },
    201,
  );
}

function parseStoredPromptSchema(
  rawSchema: string | null,
): Record<string, unknown> | null {
  if (rawSchema === null || rawSchema.trim().length === 0) {
    return null;
  }
  try {
    const parsed = JSON.parse(rawSchema) as unknown;
    return isPlainObject(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/**
 * Handles `PATCH /admin/prompts/:id`, accepting `{ is_active: boolean }` ONLY
 * so prompt templates remain immutable after creation.
 */
export async function handlePatchAdminPrompt(
  req: Request,
  env: Env,
  promptId: string,
): Promise<Response> {
  const rawBody = await parseJsonBody<unknown>(req, parseMaxRequestBytes(env));
  if (!isPlainObject(rawBody)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Request body must be a JSON object.",
    );
  }

  const keys = Object.keys(rawBody);
  if (keys.length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      "PATCH requires field 'is_active'.",
    );
  }
  const unknownKeys = keys.filter((key) => key !== "is_active");
  if (unknownKeys.length > 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Unsupported mutable field(s) on /admin/prompts/:id: ${unknownKeys.join(", ")}. Only 'is_active' may be updated.`,
    );
  }
  if (typeof rawBody.is_active !== "boolean") {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'is_active' must be a boolean.",
    );
  }

  const existing = await env.DB.prepare(
    `SELECT id, slug, version, system_template, json_schema, default_route, is_active, created_at
     FROM prompts
     WHERE id = ?1
     LIMIT 1`,
  )
    .bind(promptId)
    .first<PromptRow>();

  if (!existing) {
    throw new GatewayError(404, "not_found", "Prompt not found.");
  }

  await env.DB.prepare("UPDATE prompts SET is_active = ?1 WHERE id = ?2")
    .bind(rawBody.is_active ? 1 : 0, promptId)
    .run();
  clearPromptCache();

  const version = Number(existing.version);
  return jsonResponse(
    {
      id: existing.id,
      slug: existing.slug,
      version,
      prompt_ref: `${existing.slug}@v${version}`,
      system_template: existing.system_template,
      json_schema: parseStoredPromptSchema(existing.json_schema),
      default_route: existing.default_route,
      is_active: rawBody.is_active,
      created_at: Number(existing.created_at),
    },
    200,
  );
}

function validateTrafficPct(value: unknown): number {
  if (
    typeof value !== "number" ||
    !Number.isSafeInteger(value) ||
    value < 0 ||
    value > 100
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'traffic_pct' must be an integer between 0 and 100.",
    );
  }
  return value;
}

function validateExperimentStatus(value: unknown): ExperimentStatus {
  if (
    typeof value !== "string" ||
    !VALID_EXPERIMENT_STATUSES.has(value.trim() as ExperimentStatus)
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'status' must be one of draft, active, paused, promoted, rolled_back.",
    );
  }
  return value.trim() as ExperimentStatus;
}

/**
 * Handles `POST /admin/experiments`, `GET /admin/experiments`, and
 * `PATCH /admin/experiments/:id`.
 */
export async function handleAdminExperiments(
  req: Request,
  env: Env,
  url: URL,
  pathname: string,
): Promise<Response> {
  if (pathname === "/admin/experiments") {
    if (req.method === "GET") {
      const statusFilter = url.searchParams.get("status")?.trim() ?? "";
      const kindFilter = url.searchParams.get("kind")?.trim() ?? "";

      const conditions: string[] = [];
      const binds: string[] = [];
      if (statusFilter.length > 0) {
        validateExperimentStatus(statusFilter);
        binds.push(statusFilter);
        conditions.push(`status = ?${binds.length}`);
      }
      if (kindFilter.length > 0) {
        if (!VALID_EXPERIMENT_KINDS.has(kindFilter as ExperimentKind)) {
          throw new GatewayError(
            400,
            "invalid_request",
            "Query parameter 'kind' must be prompt_ab, model_canary, or model_shadow.",
          );
        }
        binds.push(kindFilter);
        conditions.push(`kind = ?${binds.length}`);
      }

      const whereClause =
        conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";
      const result = await env.DB.prepare(
        `SELECT id, name, kind, control_ref, treatment_ref, traffic_pct, status, created_at, updated_at
         FROM experiments
         ${whereClause}
         ORDER BY created_at DESC, id ASC`,
      )
        .bind(...binds)
        .all<ExperimentRow>();

      return jsonResponse(
        {
          experiments: (result.results ?? []).map(formatExperimentRow),
        },
        200,
      );
    }

    if (req.method !== "POST") {
      throw new GatewayError(
        405,
        "method_not_allowed",
        `Method ${req.method} is not allowed on /admin/experiments.`,
      );
    }

    const rawBody = await parseJsonBody<unknown>(req, parseMaxRequestBytes(env));
    if (!isPlainObject(rawBody)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Request body must be a JSON object.",
      );
    }

    if (typeof rawBody.name !== "string" || rawBody.name.trim().length === 0) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'name' is required and must be a non-empty string.",
      );
    }
    const name = rawBody.name.trim();
    if (name.length > 128) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'name' must be at most 128 characters.",
      );
    }

    if (
      typeof rawBody.kind !== "string" ||
      !VALID_EXPERIMENT_KINDS.has(rawBody.kind.trim() as ExperimentKind)
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'kind' must be one of prompt_ab, model_canary, model_shadow.",
      );
    }
    const kind = rawBody.kind.trim() as ExperimentKind;

    if (
      typeof rawBody.control_ref !== "string" ||
      rawBody.control_ref.trim().length === 0
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'control_ref' is required and must be a non-empty string.",
      );
    }
    const controlRef = rawBody.control_ref.trim();

    if (
      typeof rawBody.treatment_ref !== "string" ||
      rawBody.treatment_ref.trim().length === 0
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'treatment_ref' is required and must be a non-empty string.",
      );
    }
    const treatmentRef = rawBody.treatment_ref.trim();

    if (kind === "prompt_ab") {
      parsePromptSpec(controlRef);
      parsePromptSpec(treatmentRef);
    } else {
      const parsedTreatment = parseProviderModelRef(treatmentRef);
      if (!parsedTreatment) {
        throw new GatewayError(
          400,
          "invalid_request",
          `Experiment kind '${kind}' requires 'treatment_ref' in '<provider>:<model>' format.`,
        );
      }
      if (
        !isPinnedProviderModelAllowed(
          parsedTreatment.provider,
          parsedTreatment.model,
          env,
        )
      ) {
        const pinnedModel = getPinnedProviderModel(
          parsedTreatment.provider,
          env,
        );
        throw new GatewayError(
          400,
          "invalid_request",
          `Provider '${parsedTreatment.provider}' is restricted to pinned model '${pinnedModel}'.`,
        );
      }
    }

    const trafficPct =
      rawBody.traffic_pct !== undefined
        ? validateTrafficPct(rawBody.traffic_pct)
        : 10;
    const status =
      rawBody.status !== undefined
        ? validateExperimentStatus(rawBody.status)
        : "active";

    const id = `exp_${crypto.randomUUID().replace(/-/g, "").slice(0, 20)}`;
    const nowSec = Math.floor(Date.now() / 1000);

    await env.DB.prepare(
      `INSERT INTO experiments (
         id, name, kind, control_ref, treatment_ref, traffic_pct, status, created_at, updated_at
       ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)`,
    )
      .bind(
        id,
        name,
        kind,
        controlRef,
        treatmentRef,
        trafficPct,
        status,
        nowSec,
        nowSec,
      )
      .run();
    clearExperimentsCache();

    return jsonResponse(
      {
        id,
        name,
        kind,
        control_ref: controlRef,
        treatment_ref: treatmentRef,
        traffic_pct: trafficPct,
        status,
        created_at: nowSec,
        updated_at: nowSec,
      },
      201,
    );
  }

  if (pathname.startsWith("/admin/experiments/")) {
    const expId = pathname.slice("/admin/experiments/".length);
    if (!expId || expId.includes("/")) {
      throw new GatewayError(404, "not_found", "Route not found.");
    }

    if (req.method !== "PATCH") {
      throw new GatewayError(
        405,
        "method_not_allowed",
        `Method ${req.method} is not allowed on /admin/experiments/:id.`,
      );
    }

    const rawBody = await parseJsonBody<unknown>(req, parseMaxRequestBytes(env));
    if (!isPlainObject(rawBody)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Request body must be a JSON object.",
      );
    }

    if (rawBody.status === undefined && rawBody.traffic_pct === undefined) {
      throw new GatewayError(
        400,
        "invalid_request",
        "PATCH requires at least one of 'status' or 'traffic_pct'.",
      );
    }

    const existing = await env.DB.prepare(
      `SELECT id, name, kind, control_ref, treatment_ref, traffic_pct, status, created_at, updated_at
       FROM experiments
       WHERE id = ?1
       LIMIT 1`,
    )
      .bind(expId)
      .first<ExperimentRow>();

    if (!existing) {
      throw new GatewayError(404, "not_found", "Experiment not found.");
    }

    const nextStatus =
      rawBody.status !== undefined
        ? validateExperimentStatus(rawBody.status)
        : existing.status;
    const nextTrafficPct =
      rawBody.traffic_pct !== undefined
        ? validateTrafficPct(rawBody.traffic_pct)
        : Number(existing.traffic_pct);
    const updatedAt = Math.floor(Date.now() / 1000);

    const updateRes = await env.DB.prepare(
      `UPDATE experiments
       SET status = ?1, traffic_pct = ?2, updated_at = ?3
       WHERE id = ?4
         AND status = ?5
         AND traffic_pct = ?6
         AND updated_at = ?7`,
    )
      .bind(
        nextStatus,
        nextTrafficPct,
        updatedAt,
        expId,
        existing.status,
        Number(existing.traffic_pct),
        Number(existing.updated_at),
      )
      .run();
    clearExperimentsCache();

    if (Number(updateRes.meta?.changes ?? 0) === 0) {
      throw new GatewayError(
        409,
        "conflict",
        "Experiment was modified concurrently; retry.",
      );
    }
    clearExperimentsCache();

    return jsonResponse(
      formatExperimentRow({
        ...existing,
        status: nextStatus,
        traffic_pct: nextTrafficPct,
        updated_at: updatedAt,
      }),
      200,
    );
  }

  throw new GatewayError(404, "not_found", "Route not found.");
}
