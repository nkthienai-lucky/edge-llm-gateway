export const ADMIN_TOKEN_STORAGE_KEY = "gw_admin_token";
export const VIRTUAL_KEY_STORAGE_KEY = "gw_virtual_key";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId?: string;

  constructor(status: number, code: string, message: string, requestId?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

function safeSessionGet(key: string): string {
  try {
    return typeof sessionStorage !== "undefined" ? (sessionStorage.getItem(key) ?? "") : "";
  } catch {
    return "";
  }
}

function safeSessionSet(key: string, value: string): void {
  try {
    if (typeof sessionStorage === "undefined") {
      return;
    }
    const trimmed = value.trim();
    if (trimmed.length === 0) {
      sessionStorage.removeItem(key);
    } else {
      sessionStorage.setItem(key, trimmed);
    }
  } catch {
    // Ignore storage quota / security errors in restricted contexts.
  }
}

export function getAdminToken(): string {
  return safeSessionGet(ADMIN_TOKEN_STORAGE_KEY);
}

export function setAdminToken(token: string): void {
  safeSessionSet(ADMIN_TOKEN_STORAGE_KEY, token);
}

export function clearAdminToken(): void {
  safeSessionSet(ADMIN_TOKEN_STORAGE_KEY, "");
}

export function getVirtualKey(): string {
  return safeSessionGet(VIRTUAL_KEY_STORAGE_KEY);
}

export function setVirtualKey(key: string): void {
  safeSessionSet(VIRTUAL_KEY_STORAGE_KEY, key);
}

export function clearVirtualKey(): void {
  safeSessionSet(VIRTUAL_KEY_STORAGE_KEY, "");
}

function assertRelativeAdminPath(path: string): void {
  if (
    typeof path !== "string" ||
    !path.startsWith("/") ||
    path.startsWith("//") ||
    path.includes("\\")
  ) {
    throw new ApiError(400, "invalid_path", "Admin requests must use a relative /admin/* path.");
  }

  let parsed: URL;
  try {
    parsed = new URL(path, "https://relative.invalid");
  } catch {
    throw new ApiError(400, "invalid_path", "Admin requests must use a relative /admin/* path.");
  }

  const rawSegments = path.split("?")[0].split("#")[0].split("/");
  if (
    parsed.origin !== "https://relative.invalid" ||
    rawSegments.some((seg) => seg === "." || seg === "..") ||
    (parsed.pathname !== "/admin" && !parsed.pathname.startsWith("/admin/"))
  ) {
    throw new ApiError(400, "invalid_path", "Admin requests must use a relative /admin/* path.");
  }
}

async function parseErrorResponse(res: Response): Promise<ApiError> {
  let code = `http_${res.status}`;
  let message = `Request failed with HTTP ${res.status}`;
  let requestId = res.headers.get("X-GW-Request-Id") ?? undefined;

  try {
    const text = await res.text();
    if (text.trim().length > 0) {
      const parsed = JSON.parse(text) as {
        error?: { code?: unknown; message?: unknown; request_id?: unknown };
      };
      if (parsed && typeof parsed.error === "object" && parsed.error !== null) {
        if (typeof parsed.error.code === "string" && parsed.error.code.length > 0) {
          code = parsed.error.code;
        }
        if (typeof parsed.error.message === "string" && parsed.error.message.length > 0) {
          message = parsed.error.message;
        }
        if (typeof parsed.error.request_id === "string" && parsed.error.request_id.length > 0) {
          requestId = parsed.error.request_id;
        }
      }
    }
  } catch {
    // Keep fallback HTTP error message when body is non-JSON.
  }

  return new ApiError(res.status, code, message, requestId);
}

export async function adminFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  assertRelativeAdminPath(path);
  const token = getAdminToken().trim();
  if (!token) {
    throw new ApiError(
      401,
      "missing_admin_token",
      "Admin token is required. Enter your ADMIN_TOKEN in the session bar.",
    );
  }

  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);
  if (init.body !== undefined && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(path, {
    ...init,
    headers,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  return (await res.json()) as T;
}

export async function adminFetchText(path: string, init: RequestInit = {}): Promise<string> {
  assertRelativeAdminPath(path);
  const token = getAdminToken().trim();
  if (!token) {
    throw new ApiError(
      401,
      "missing_admin_token",
      "Admin token is required. Enter your ADMIN_TOKEN in the session bar.",
    );
  }

  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);

  const res = await fetch(path, {
    ...init,
    headers,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  return await res.text();
}

export interface HealthResponse {
  status: string;
  region: string;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/health");
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return (await res.json()) as HealthResponse;
}

export type RouteMode =
  | "auto:fastest"
  | "auto:smart"
  | "auto:quota"
  | "auto:distilled"
  | "auto:decision"
  | "explicit";

export interface ProviderHealthRow {
  provider: string;
  circuit_state: "CLOSED" | "OPEN" | "HALF_OPEN" | string;
  ewma_ttft_ms: number;
  consecutive_failures: number;
  cooldown_until: number;
  daily_requests: number;
  daily_tokens: number;
  quota_day: string;
  last_error_code: string | null;
  updated_at: number;
}

export interface OverviewResponse {
  window_hours: number;
  total_requests: number;
  error_count: number;
  cache: {
    hit_l1: number;
    hit_l2: number;
    miss: number;
    bypass: number;
    hit_rate: number;
  };
  latency_ms: {
    p50_ttft_ms: number | null;
    p95_ttft_ms: number | null;
  };
  providers: ProviderHealthRow[];
}

export interface RequestLogRow {
  id: string;
  tenant_id: string;
  api_key_id: string;
  route_mode: string;
  provider: string;
  model_used: string;
  prompt_ref: string | null;
  experiment_ref: string | null;
  cache_status: string;
  status_code: number;
  error_code: string | null;
  ttft_ms: number | null;
  total_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  estimated_cost_usd: number;
  created_at: number;
}

export interface ApiKeyRecord {
  id: string;
  tenant_id: string;
  name: string;
  key_prefix: string;
  scopes: string[];
  allowed_routes: string[];
  rpm_limit: number;
  rpd_limit: number;
  tpm_limit: number;
  is_active: boolean;
  last_used_at: number | null;
  expires_at: number | null;
  created_at: number;
}

export interface CreatedApiKeyRecord extends ApiKeyRecord {
  raw_key: string;
}

export interface PromptRecord {
  id: string;
  slug: string;
  version: number;
  prompt_ref: string;
  system_template: string;
  json_schema: Record<string, unknown> | null;
  default_route: string;
  is_active: boolean;
  created_at: number;
}

export type ExperimentKind = "prompt_ab" | "model_canary" | "model_shadow";
export type ExperimentStatus =
  | "draft"
  | "active"
  | "paused"
  | "promoted"
  | "rolled_back";

export interface ExperimentRecord {
  id: string;
  name: string;
  kind: ExperimentKind;
  control_ref: string;
  treatment_ref: string;
  traffic_pct: number;
  status: ExperimentStatus;
  created_at: number;
  updated_at: number;
}

export interface CachePurgeResponse {
  purged_rows: number;
  purged_vectors: number;
  circuit_breakers_reset: boolean;
}

export type FlywheelSplit = "unassigned" | "train" | "dpo_pref" | "excluded";

export interface FlywheelSampleRecord {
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
  split: FlywheelSplit;
  created_at: number;
}

export type ModelVersionStatus = "candidate" | "canary" | "active" | "archived";

export interface ModelVersionRecord {
  id: string;
  base_model: string;
  method: "qlora_sft" | "bf16_lora_sft" | "dpo" | "grpo";
  quantization: string;
  serving_target: "cf-byo-lora" | "modal-vllm" | "local-llama-server";
  artifact_uri: string;
  artifact_sha256: string;
  eval_dataset_sha256: string;
  schema_pass_rate: number;
  field_f1: number;
  abstention_accuracy: number;
  teacher_field_f1: number | null;
  p95_ttft_ms: number;
  status: ModelVersionStatus;
  created_at: number;
}

export interface ListModelsResponse {
  models: ModelVersionRecord[];
  promotion_max_p95_ttft_ms?: number;
}

export async function listModels(): Promise<ListModelsResponse> {
  return adminFetch<ListModelsResponse>("/admin/models");
}

export interface PlaygroundInput {
  virtualKey: string;
  routeMode: RouteMode;
  provider?: string;
  model?: string;
  systemPrompt?: string;
  userPrompt: string;
  temperature?: number;
  promptRef?: string;
}

export interface PlaygroundResult {
  content: string;
  requestId: string | null;
  provider: string | null;
  modelUsed: string | null;
  cacheStatus: string | null;
  ttftMs: string | null;
  totalClientMs: number;
  promptVersion: string | null;
  experimentRef: string | null;
  usage: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
  } | null;
}

export async function runPlaygroundCompletion(
  input: PlaygroundInput,
): Promise<PlaygroundResult> {
  const key = input.virtualKey.trim();
  if (!key) {
    throw new ApiError(
      401,
      "missing_virtual_key",
      "A Gateway Virtual Key (gw_live_...) is required for Playground inference.",
    );
  }

  const messages: Array<{ role: "system" | "user"; content: string }> = [];
  if (input.systemPrompt && input.systemPrompt.trim().length > 0) {
    messages.push({ role: "system", content: input.systemPrompt.trim() });
  }
  messages.push({ role: "user", content: input.userPrompt });

  let bodyModel: string | undefined;
  const trimmedModel = input.model?.trim() ?? "";
  const trimmedProvider = input.provider?.trim() ?? "";
  if (input.routeMode === "explicit") {
    if (trimmedModel.includes(":")) {
      bodyModel = trimmedModel;
    } else if (trimmedProvider && trimmedModel) {
      bodyModel = `${trimmedProvider}:${trimmedModel}`;
    } else {
      throw new ApiError(
        400,
        "invalid_request",
        "Explicit route requires provider and model (or '<provider>:<model>').",
      );
    }
  } else {
    bodyModel = trimmedModel.length > 0 ? trimmedModel : input.routeMode;
  }

  const headers = new Headers({
    Authorization: `Bearer ${key}`,
    "Content-Type": "application/json",
    "X-GW-Route": input.routeMode,
  });
  if (input.promptRef && input.promptRef.trim().length > 0) {
    headers.set("X-GW-Prompt", input.promptRef.trim());
  }

  const payload: Record<string, unknown> = {
    model: bodyModel,
    messages,
    stream: false,
  };
  if (input.temperature !== undefined && Number.isFinite(input.temperature)) {
    payload.temperature = input.temperature;
  }

  const startedAt = performance.now();
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  });
  const totalClientMs = Math.max(0, Math.round(performance.now() - startedAt));

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  const json = (await res.json()) as {
    model?: string;
    choices?: Array<{ message?: { content?: string | null; tool_calls?: unknown[] } }>;
    usage?: {
      prompt_tokens?: number;
      completion_tokens?: number;
      total_tokens?: number;
    };
  };

  const msg = json.choices?.[0]?.message;
  const content =
    typeof msg?.content === "string"
      ? msg.content
      : msg?.tool_calls
        ? JSON.stringify(msg.tool_calls, null, 2)
        : "";

  return {
    content,
    requestId: res.headers.get("X-GW-Request-Id"),
    provider: res.headers.get("X-GW-Provider"),
    modelUsed: res.headers.get("X-GW-Model-Used") ?? json.model ?? null,
    cacheStatus: res.headers.get("X-GW-Cache-Status"),
    ttftMs: res.headers.get("X-GW-TTFT-Ms"),
    totalClientMs,
    promptVersion: res.headers.get("X-GW-Prompt-Version"),
    experimentRef: res.headers.get("X-GW-Experiment"),
    usage: json.usage ?? null,
  };
}

export interface GateCheck {
  label: string;
  actual: string;
  target: string;
  passed: boolean;
}

export interface PromotionGateResult {
  eligible: boolean;
  nextStatus: "canary" | "active" | null;
  failures: string[];
  checks: GateCheck[];
}

/**
 * Mirrors worker/src/admin-flywheel.ts `assertPromotionGatePasses` (docs/06 §5)
 * so the UI disables promotion and explains every unmet rule before submit.
 */
export function evaluatePromotionGate(
  model: Pick<
    ModelVersionRecord,
    | "status"
    | "schema_pass_rate"
    | "field_f1"
    | "abstention_accuracy"
    | "teacher_field_f1"
    | "p95_ttft_ms"
  >,
  maxP95TtftMs = 1200,
): PromotionGateResult {
  const limit =
    typeof maxP95TtftMs === "number" &&
    Number.isFinite(maxP95TtftMs) &&
    maxP95TtftMs >= 1
      ? Math.trunc(maxP95TtftMs)
      : 1200;

  const nextStatus: "canary" | "active" | null =
    model.status === "candidate"
      ? "canary"
      : model.status === "canary"
        ? "active"
        : null;

  const schemaPassed =
    Number.isFinite(model.schema_pass_rate) && model.schema_pass_rate >= 0.95;

  const hasTeacherF1 =
    model.teacher_field_f1 !== null &&
    Number.isFinite(model.teacher_field_f1) &&
    model.teacher_field_f1 > 0;
  const f1Target = hasTeacherF1 ? 0.9 * (model.teacher_field_f1 as number) : null;
  const f1Passed =
    hasTeacherF1 &&
    Number.isFinite(model.field_f1) &&
    model.field_f1 + 1e-12 >= (f1Target as number);

  const abstentionPassed =
    Number.isFinite(model.abstention_accuracy) && model.abstention_accuracy >= 0.9;

  const latencyPassed =
    Number.isFinite(model.p95_ttft_ms) && model.p95_ttft_ms <= limit;

  const failures: string[] = [];
  if (!schemaPassed) {
    failures.push(
      `Schema pass rate ${(model.schema_pass_rate * 100).toFixed(1)}% < 95.0%`,
    );
  }
  if (!hasTeacherF1) {
    failures.push("Teacher Field F1 must be > 0");
  } else if (!f1Passed) {
    failures.push(
      `Field F1 ${(model.field_f1 * 100).toFixed(1)}% < 90% of Teacher (${((f1Target as number) * 100).toFixed(1)}%)`,
    );
  }
  if (!abstentionPassed) {
    failures.push(
      `Abstention accuracy ${(model.abstention_accuracy * 100).toFixed(1)}% < 90.0%`,
    );
  }
  if (!latencyPassed) {
    failures.push(`P95 TTFT ${model.p95_ttft_ms} ms > ${limit} ms`);
  }

  const checks: GateCheck[] = [
    {
      label: "Schema Pass",
      actual: `${(model.schema_pass_rate * 100).toFixed(1)}%`,
      target: ">= 95.0%",
      passed: schemaPassed,
    },
    {
      label: "Field F1 vs Teacher",
      actual: `${(model.field_f1 * 100).toFixed(1)}%`,
      target:
        f1Target !== null ? `>= ${(f1Target * 100).toFixed(1)}%` : "Teacher F1 > 0",
      passed: f1Passed,
    },
    {
      label: "Abstention Acc",
      actual: `${(model.abstention_accuracy * 100).toFixed(1)}%`,
      target: ">= 90.0%",
      passed: abstentionPassed,
    },
    {
      label: "P95 TTFT",
      actual: `${model.p95_ttft_ms} ms`,
      target: `<= ${limit} ms`,
      passed: latencyPassed,
    },
  ];

  return {
    eligible: nextStatus !== null && failures.length === 0,
    nextStatus,
    failures,
    checks,
  };
}

export interface AutoJudgeItemResult {
  id: string;
  request_id: string;
  judge_score: number;
  split: "train" | "dpo_pref" | "excluded";
  accuracy_score: number;
  format_score: number;
  hallucination_prob: number;
  training_worthiness: string;
}

export interface AutoJudgeResponse {
  ok: boolean;
  dry_run: boolean;
  judged_count: number;
  failed_count: number;
  budget_exhausted?: boolean;
  split_counts: {
    train: number;
    dpo_pref: number;
    excluded: number;
  };
  results?: AutoJudgeItemResult[];
}

export async function triggerFlywheelAutoJudge(
  opts: {
    limit?: number;
    dry_run?: boolean;
    only_unscored?: boolean;
    task_type?: string;
  } = {},
): Promise<AutoJudgeResponse> {
  return await adminFetch<AutoJudgeResponse>("/admin/flywheel/auto-judge", {
    method: "POST",
    body: JSON.stringify(opts),
  });
}
