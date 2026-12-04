import { ALL_PROVIDER_IDS } from "./circuit-breaker";
import {
  applyPromptToBody,
  loadPromptBySpec,
  parsePromptMode,
  parsePromptSpec,
} from "./prompts";
import {
  buildUpstreamRequest,
  invokeWorkersAi,
  isWorkersAiProvider,
} from "./providers";
import { isProviderConfigured } from "./router";
import {
  extractJsonSchemaFromResponseFormat,
  validateJsonAgainstSchema,
} from "./schema-check";
import type {
  AuthContext,
  ChatCompletionRequest,
  ChatMessage,
  Env,
  ExperimentKind,
  ExperimentStatus,
  ProviderCandidate,
  ProviderId,
  ResolvedExperiment,
  ResolvedPrompt,
} from "./types";

export interface ExperimentRow {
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

export interface CanaryCandidateSpec {
  provider: ProviderId;
  model: string;
}

export interface ShadowCandidateSpec {
  provider: ProviderId;
  model: string;
  experimentRef: string;
}

export interface PromptAndExperimentResolution {
  prompt: ResolvedPrompt | null;
  experiment: ResolvedExperiment | null;
  promptExperiment: ResolvedExperiment | null;
  canaryExperiment: ResolvedExperiment | null;
  shadowExperiment: ResolvedExperiment | null;
  effectiveBody: ChatCompletionRequest;
  canaryCandidateSpec: CanaryCandidateSpec | null;
  shadowCandidateSpec: ShadowCandidateSpec | null;
}

/**
 * Pure deterministic 0..99 integer hash (FNV-1a 32-bit unsigned `% 100`)
 * used to split experiment traffic cleanly without state.
 */
export function deterministicBucket(seed: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < seed.length; i += 1) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0) % 100;
}

/**
 * Parses `<provider>:<model>` references used in `model_canary` / `model_shadow`
 * experiment definitions. Returns `null` when invalid.
 */
export function parseProviderModelRef(
  ref: string,
): { provider: ProviderId; model: string } | null {
  const trimmed = ref.trim();
  const colonIdx = trimmed.indexOf(":");
  if (colonIdx <= 0) {
    return null;
  }
  const providerPart = trimmed.slice(0, colonIdx).trim();
  const modelPart = trimmed.slice(colonIdx + 1).trim();
  if (
    !(ALL_PROVIDER_IDS as readonly string[]).includes(providerPart) ||
    modelPart.length === 0
  ) {
    return null;
  }
  return { provider: providerPart as ProviderId, model: modelPart };
}

function redactPiiString(text: string): string {
  return text
    .replace(/\bBearer\s+[A-Za-z0-9._-]{8,}\b/gi, "Bearer [REDACTED]")
    .replace(/\b(?:gw_live|sk|gsk|pk)_[A-Za-z0-9_-]{6,}\b/g, "[REDACTED_KEY]")
    .replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g, "[REDACTED_KEY]")
    .replace(
      /[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g,
      "[REDACTED_EMAIL]",
    )
    .replace(/\b(?:\d{1,3}\.){3}\d{1,3}\b/g, "[REDACTED_IP]")
    .replace(/(?:\+84|0)\d{8,10}\b/g, "[REDACTED_PHONE]")
    .replace(/\b\d{9,16}\b/g, "[REDACTED_NUM]");
}

function redactContentValue(value: unknown): unknown {
  if (typeof value === "string") {
    return redactPiiString(value);
  }
  if (Array.isArray(value)) {
    return value.map((item) => redactContentValue(item));
  }
  if (typeof value === "object" && value !== null) {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = redactContentValue(v);
    }
    return out;
  }
  return value;
}

function redactMessagesForFlywheel(messages: ChatMessage[]): string {
  const redacted = messages.map((msg) => ({
    role: msg.role,
    content: redactContentValue(msg.content),
  }));
  return JSON.stringify(redacted);
}

/**
 * Resolves `X-GW-Prompt` (including active `prompt_ab` experiments when `@v<N>`
 * is omitted) and active `model_canary` / `model_shadow` experiments prior to
 * routing and cache key computation.
 */
export async function resolvePromptAndExperiment(
  req: Request,
  body: ChatCompletionRequest,
  env: Env,
  requestId: string,
): Promise<PromptAndExperimentResolution> {
  const promptModeHeader = req.headers.get("x-gw-prompt-mode");
  parsePromptMode(promptModeHeader);

  const rawPromptHeader = req.headers.get("x-gw-prompt");
  const promptHeader =
    typeof rawPromptHeader === "string" && rawPromptHeader.trim().length > 0
      ? rawPromptHeader.trim()
      : null;

  const activeExpsResult = await env.DB.prepare(
    `SELECT id, name, kind, control_ref, treatment_ref, traffic_pct, status, created_at, updated_at
     FROM experiments
     WHERE status = 'active'
     ORDER BY created_at ASC, id ASC`,
  ).all<ExperimentRow>();
  const activeExperiments = activeExpsResult.results ?? [];

  let prompt: ResolvedPrompt | null = null;
  let promptExperiment: ResolvedExperiment | null = null;
  let canaryExperiment: ResolvedExperiment | null = null;
  let shadowExperiment: ResolvedExperiment | null = null;
  let effectiveBody = body;
  let canaryCandidateSpec: CanaryCandidateSpec | null = null;
  let shadowCandidateSpec: ShadowCandidateSpec | null = null;

  if (promptHeader !== null) {
    const parsedSpec = parsePromptSpec(promptHeader);
    if (parsedSpec.version === null) {
      const abExp = activeExperiments.find(
        (exp) =>
          exp.kind === "prompt_ab" &&
          (exp.control_ref === parsedSpec.slug ||
            exp.control_ref.startsWith(`${parsedSpec.slug}@`)),
      );
      if (abExp) {
        const variant: "control" | "treatment" =
          deterministicBucket(`${abExp.id}:${requestId}`) <
          Number(abExp.traffic_pct)
            ? "treatment"
            : "control";
        const targetSpec =
          variant === "treatment" ? abExp.treatment_ref : abExp.control_ref;
        prompt = await loadPromptBySpec(env.DB, targetSpec);
        promptExperiment = {
          id: abExp.id,
          kind: "prompt_ab",
          variant,
          experimentVariant: `${abExp.id}:${variant}`,
          targetRef: prompt.promptRef,
        };
      } else {
        prompt = await loadPromptBySpec(env.DB, promptHeader);
      }
    } else {
      prompt = await loadPromptBySpec(env.DB, promptHeader);
    }

    effectiveBody = applyPromptToBody(body, prompt, promptModeHeader);
  }

  const canaryExp = activeExperiments.find((exp) => exp.kind === "model_canary");
  if (canaryExp) {
    const variant: "control" | "treatment" =
      deterministicBucket(`${canaryExp.id}:${requestId}`) <
      Number(canaryExp.traffic_pct)
        ? "treatment"
        : "control";
    const targetRef =
      variant === "treatment" ? canaryExp.treatment_ref : canaryExp.control_ref;

    if (variant === "treatment") {
      canaryCandidateSpec = parseProviderModelRef(canaryExp.treatment_ref);
    }
    if (variant === "control" || canaryCandidateSpec !== null) {
      canaryExperiment = {
        id: canaryExp.id,
        kind: "model_canary",
        variant,
        experimentVariant: `${canaryExp.id}:${variant}`,
        targetRef,
      };
    }
  }

  const shadowExp = activeExperiments.find((exp) => exp.kind === "model_shadow");
  if (shadowExp) {
    const variant: "control" | "treatment" =
      deterministicBucket(`${shadowExp.id}:${requestId}`) <
      Number(shadowExp.traffic_pct)
        ? "treatment"
        : "control";
    const targetRef =
      variant === "treatment" ? shadowExp.treatment_ref : shadowExp.control_ref;

    if (variant === "treatment") {
      const parsedShadow = parseProviderModelRef(shadowExp.treatment_ref);
      if (parsedShadow) {
        shadowCandidateSpec = {
          provider: parsedShadow.provider,
          model: parsedShadow.model,
          experimentRef: `${shadowExp.id}:treatment`,
        };
      }
    }
    if (variant === "control" || shadowCandidateSpec !== null) {
      shadowExperiment = {
        id: shadowExp.id,
        kind: "model_shadow",
        variant,
        experimentVariant: `${shadowExp.id}:${variant}`,
        targetRef,
      };
    }
  }

  const experiment = promptExperiment ?? canaryExperiment ?? shadowExperiment;

  return {
    prompt,
    experiment,
    promptExperiment,
    canaryExperiment,
    shadowExperiment,
    effectiveBody,
    canaryCandidateSpec,
    shadowCandidateSpec,
  };
}

function extractShadowAssistantText(payload: unknown): string {
  if (typeof payload !== "object" || payload === null) {
    return "";
  }
  const obj = payload as Record<string, unknown>;
  if (Array.isArray(obj.choices) && obj.choices.length > 0) {
    const first = obj.choices[0];
    if (typeof first === "object" && first !== null) {
      const msg = (first as { message?: unknown }).message;
      if (typeof msg === "object" && msg !== null) {
        const content = (msg as { content?: unknown }).content;
        if (typeof content === "string") {
          return content;
        }
      }
    }
  }
  if (typeof obj.response === "string") {
    return obj.response;
  }
  return "";
}

/**
 * Runs an asynchronous non-streaming shadow inference via `ctx.waitUntil`,
 * validates optional `json_schema`, and persists a redacted sample into
 * `flywheel_samples`. Never throws and skips when privacy mode is strict.
 */
export function runShadowExperimentWaitUntil(
  ctx: ExecutionContext,
  env: Env,
  auth: AuthContext,
  requestId: string,
  body: ChatCompletionRequest,
  prompt: ResolvedPrompt | null,
  shadowSpec: ShadowCandidateSpec,
  commercialSafe = false,
): void {
  if (auth.privacyMode === "strict") {
    return;
  }
  if (
    (commercialSafe || auth.tenantPlan === "pro") &&
    shadowSpec.provider === "nvidia-nim"
  ) {
    return;
  }
  if (!isProviderConfigured(shadowSpec.provider, env, true)) {
    return;
  }

  const candidate: ProviderCandidate = {
    provider: shadowSpec.provider,
    model: shadowSpec.model,
    score: 0,
  };
  const shadowBody: ChatCompletionRequest = {
    ...body,
    stream: false,
    stream_options: undefined,
  };

  ctx.waitUntil(
    (async () => {
      try {
        let rawPayload: unknown;
        if (isWorkersAiProvider(candidate.provider)) {
          rawPayload = await invokeWorkersAi(candidate, shadowBody, env);
        } else {
          const { url, init } = buildUpstreamRequest(candidate, shadowBody, env);
          const res = await fetch(url, init);
          if (!res.ok) {
            return;
          }
          rawPayload = (await res.json()) as unknown;
        }

        const assistantText = extractShadowAssistantText(rawPayload);
        const schema = extractJsonSchemaFromResponseFormat(body.response_format);
        let schemaValid: number | null = null;
        if (schema !== null) {
          try {
            const parsedOutput = JSON.parse(assistantText) as unknown;
            schemaValid = validateJsonAgainstSchema(parsedOutput, schema).valid
              ? 1
              : 0;
          } catch {
            schemaValid = 0;
          }
        }

        const taskType =
          schema !== null
            ? "json_extract"
            : Array.isArray(body.tools) && body.tools.length > 0
              ? "tool_call"
              : "chat";
        const sampleId = `flw_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
        const createdAt = Math.floor(Date.now() / 1000);

        await env.DB.prepare(
          `INSERT INTO flywheel_samples (
             id, request_id, tenant_id, task_type, prompt_slug,
             teacher_provider, teacher_model, input_redacted_json, output_json,
             schema_valid, judge_score, split, created_at
           ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, NULL, 'unassigned', ?11)`,
        )
          .bind(
            sampleId,
            requestId,
            auth.tenantId,
            taskType,
            prompt?.slug ?? null,
            shadowSpec.provider,
            shadowSpec.model,
            redactMessagesForFlywheel(body.messages),
            JSON.stringify({
              content: redactPiiString(assistantText),
              experiment_ref: shadowSpec.experimentRef,
            }),
            schemaValid,
            createdAt,
          )
          .run();
      } catch {
        // Shadow experiment execution is best-effort and must never fail or throw.
      }
    })(),
  );
}
