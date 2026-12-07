import { GatewayError } from "./errors";
import { setBoundedMapEntry } from "./utils";
import type {
  ChatCompletionRequest,
  ChatMessage,
  ResolvedPrompt,
  RouteMode,
} from "./types";

const SLUG_PATTERN = /^[a-zA-Z0-9._-]+$/;
const VERSION_PART_PATTERN = /^v([1-9]\d*)$/;
const PROMPT_CACHE_TTL_MS = 15_000;
const immutablePromptCache = new Map<
  string,
  { value: ResolvedPrompt; expiresAt: number }
>();
let immutablePromptCacheDb: D1Database | null = null;

export function clearPromptCache(): void {
  immutablePromptCache.clear();
  immutablePromptCacheDb = null;
}

export function clearPromptCacheForTest(): void {
  clearPromptCache();
}

const VALID_PROMPT_ROUTES = new Set<RouteMode>([
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
  "explicit",
]);

export interface PromptRow {
  id: string;
  slug: string;
  version: number;
  system_template: string;
  json_schema: string | null;
  default_route: string;
  is_active: number;
  created_at: number;
}

export interface PromptRecord extends ResolvedPrompt {
  isActive: boolean;
  createdAt: number;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Parses a prompt specification in `<slug>` or `<slug>@v<N>` format, throwing
 * `400 invalid_request` on malformed slugs or non-positive version suffixes.
 */
export function parsePromptSpec(spec: string): {
  slug: string;
  version: number | null;
} {
  const trimmed = spec.trim();
  if (trimmed.length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Prompt specification must not be empty.",
    );
  }

  const atIndex = trimmed.indexOf("@");
  if (atIndex === -1) {
    if (!SLUG_PATTERN.test(trimmed) || trimmed.length > 128) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Invalid prompt slug '${trimmed}'.`,
      );
    }
    return { slug: trimmed, version: null };
  }

  const slug = trimmed.slice(0, atIndex);
  const versionPart = trimmed.slice(atIndex + 1);
  if (!SLUG_PATTERN.test(slug) || slug.length > 128) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Invalid prompt slug in '${trimmed}'.`,
    );
  }

  const versionMatch = VERSION_PART_PATTERN.exec(versionPart);
  if (!versionMatch) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Invalid prompt version in '${trimmed}'; expected '<slug>@v<N>' with positive integer N.`,
    );
  }

  const version = Number(versionMatch[1]);
  if (!Number.isSafeInteger(version) || version < 1) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Invalid prompt version number in '${trimmed}'.`,
    );
  }

  return { slug, version };
}

function normalizePromptRoute(rawRoute: string): RouteMode {
  const trimmed = rawRoute.trim();
  if (VALID_PROMPT_ROUTES.has(trimmed as RouteMode)) {
    return trimmed as RouteMode;
  }
  return "auto:smart";
}

function parsePromptSchema(rawSchema: string | null): Record<string, unknown> | null {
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

function rowToPromptRecord(row: PromptRow): PromptRecord {
  const version = Number(row.version);
  return {
    id: row.id,
    slug: row.slug,
    version,
    promptRef: `${row.slug}@v${version}`,
    systemTemplate: row.system_template,
    jsonSchema: parsePromptSchema(row.json_schema),
    defaultRoute: normalizePromptRoute(row.default_route),
    isActive: row.is_active === 1,
    createdAt: Number(row.created_at),
  };
}

function toResolvedPrompt(record: PromptRecord): ResolvedPrompt {
  return {
    id: record.id,
    slug: record.slug,
    version: record.version,
    promptRef: record.promptRef,
    systemTemplate: record.systemTemplate,
    jsonSchema: record.jsonSchema,
    defaultRoute: record.defaultRoute,
  };
}

/**
 * Loads an active prompt from D1 by `<slug>` (highest active version) or
 * `<slug>@v<N>` (exact active version). Throws `404 not_found` when absent.
 */
export async function loadPromptBySpec(
  db: D1Database,
  spec: string,
): Promise<ResolvedPrompt> {
  const parsed = parsePromptSpec(spec);

  if (parsed.version !== null) {
    if (immutablePromptCacheDb !== db) {
      immutablePromptCache.clear();
      immutablePromptCacheDb = db;
    }
    const cacheKey = `${parsed.slug}@v${parsed.version}`;
    const nowMs = Date.now();
    const cached = immutablePromptCache.get(cacheKey);
    if (cached && nowMs < cached.expiresAt) {
      return cached.value;
    }
    if (cached) {
      immutablePromptCache.delete(cacheKey);
    }

    const row = await db
      .prepare(
        `SELECT id, slug, version, system_template, json_schema, default_route, is_active, created_at
         FROM prompts
         WHERE slug = ?1 AND version = ?2 AND is_active = 1
         LIMIT 1`,
      )
      .bind(parsed.slug, parsed.version)
      .first<PromptRow>();

    if (!row) {
      throw new GatewayError(
        404,
        "not_found",
        `Active prompt '${spec.trim()}' was not found.`,
      );
    }

    const resolved = toResolvedPrompt(rowToPromptRecord(row));
    setBoundedMapEntry(
      immutablePromptCache,
      cacheKey,
      { value: resolved, expiresAt: nowMs + PROMPT_CACHE_TTL_MS },
      256,
    );
    return resolved;
  }

  const row = await db
    .prepare(
      `SELECT id, slug, version, system_template, json_schema, default_route, is_active, created_at
       FROM prompts
       WHERE slug = ?1 AND is_active = 1
       ORDER BY version DESC
       LIMIT 1`,
    )
    .bind(parsed.slug)
    .first<PromptRow>();

  if (!row) {
    throw new GatewayError(
      404,
      "not_found",
      `Active prompt '${spec.trim()}' was not found.`,
    );
  }

  return toResolvedPrompt(rowToPromptRecord(row));
}

/**
 * Queries prompt registry rows from D1 with optional `slug` and `activeOnly`
 * filtering, ordered by slug ascending and version descending.
 */
export async function listPromptRecords(
  db: D1Database,
  opts: { slugFilter?: string; activeOnly?: boolean } = {},
): Promise<PromptRecord[]> {
  const slug = opts.slugFilter?.trim() ?? "";
  const activeOnly = opts.activeOnly ?? true;

  const conditions: string[] = [];
  const binds: Array<string | number> = [];

  if (activeOnly) {
    conditions.push("is_active = 1");
  }
  if (slug.length > 0) {
    binds.push(slug);
    conditions.push(`slug = ?${binds.length}`);
  }

  const whereClause =
    conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";
  const sql = `SELECT id, slug, version, system_template, json_schema, default_route, is_active, created_at
    FROM prompts
    ${whereClause}
    ORDER BY slug ASC, version DESC`;

  const result = await db
    .prepare(sql)
    .bind(...binds)
    .all<PromptRow>();

  return (result.results ?? []).map(rowToPromptRecord);
}

/**
 * Lists active prompt definitions from D1 (optionally filtered by `slug`),
 * reusable by `/admin/prompts` and MCP `prompts/list`.
 */
export async function listActivePrompts(
  db: D1Database,
  slugFilter?: string,
): Promise<ResolvedPrompt[]> {
  const records = await listPromptRecords(db, {
    slugFilter,
    activeOnly: true,
  });
  return records.map(toResolvedPrompt);
}

/**
 * Validates `X-GW-Prompt-Mode` (`null`, `""`, `"prepend"`, or `"override"`).
 */
export function parsePromptMode(
  modeHeader: string | null,
): "prepend" | "override" {
  if (modeHeader === null) {
    return "prepend";
  }
  const normalized = modeHeader.trim().toLowerCase();
  if (normalized === "" || normalized === "prepend") {
    return "prepend";
  }
  if (normalized === "override") {
    return "override";
  }
  throw new GatewayError(
    400,
    "invalid_request",
    `Invalid X-GW-Prompt-Mode value '${modeHeader}'; expected 'prepend' or 'override'.`,
  );
}

/**
 * Clones `body` without mutating caller objects, injects `prompt.systemTemplate`
 * at `messages[0]` (preserving static prefix for Groq prompt caching), and
 * attaches `prompt.jsonSchema` as `response_format` when caller omitted it.
 */
export function applyPromptToBody(
  body: ChatCompletionRequest,
  prompt: ResolvedPrompt,
  modeHeader: string | null,
): ChatCompletionRequest {
  const mode = parsePromptMode(modeHeader);
  const systemMsg: ChatMessage = {
    role: "system",
    content: prompt.systemTemplate,
  };

  const callerMessages =
    mode === "override"
      ? body.messages.filter((msg) => msg.role !== "system")
      : [...body.messages];

  const mergedMessages: ChatMessage[] = [systemMsg, ...callerMessages];

  const cloned: ChatCompletionRequest = {
    ...body,
    messages: mergedMessages,
  };

  if (body.response_format === undefined && prompt.jsonSchema !== null) {
    cloned.response_format = {
      type: "json_schema",
      json_schema: {
        name: prompt.slug.replace(/[^a-zA-Z0-9_-]/g, "_"),
        strict: true,
        schema: prompt.jsonSchema,
      },
    };
  }

  return cloned;
}
