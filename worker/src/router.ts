import {
  ALL_PROVIDER_IDS,
  DEFAULT_EWMA_TTFT_MS,
  MODAL_WARM_TTL_SEC,
  getIsolateProviderSignal,
  isHalfOpenProbeActive,
  normalizeNowSec,
  updateHealthCacheFromRow,
  utcDateYYYYMMDD,
} from "./circuit-breaker";
import { GatewayError } from "./errors";
import { validateOutboundUrl } from "./providers";
import { estimateInputTokens } from "./ratelimit";
import type {
  AuthContext,
  ChatCompletionRequest,
  Env,
  ProviderCandidate,
  ProviderHealthRow,
  ProviderId,
  RouteMode,
  RoutingContext,
} from "./types";

const VALID_ROUTE_MODES: readonly RouteMode[] = [
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
  "auto:decision",
  "explicit",
];

const AUTO_ROUTE_MODES: readonly RouteMode[] = [
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
  "auto:decision",
];

const OPENAI_ROUTE_ALIASES: Record<string, RouteMode> = {
  "gpt-4o": "auto:smart",
  "gpt-4o-mini": "auto:fastest",
  "gpt-3.5-turbo": "auto:fastest",
};

const GROQ_TPM_GUARD_MAX_TOKENS = 6000;
const SMART_LONG_CONTEXT_THRESHOLD = 4000;
export const MODAL_WARM_CACHE_TTL_MS = MODAL_WARM_TTL_SEC * 1000;
const MODAL_HEALTH_PREWARM_TIMEOUT_MS = 5_000;

let modalWarmCache: { warmUntilMs: number; url: string } | null = null;
const inFlightModalPrewarms = new Map<string, Promise<boolean>>();

export function clearModalWarmCacheForTest(): void {
  modalWarmCache = null;
  inFlightModalPrewarms.clear();
}

export const SOFT_DAILY_CAPS: Record<ProviderId, number> = {
  groq: 900,
  gemini: 800,
  mistral: 800,
  "nvidia-nim": 500,
  "cerebras-opt": 500,
  "workers-ai": 150,
  "cf-byo-lora": 300,
  "modal-vllm": 200,
  openrouter: 45,
  sambanova: 18,
  "custom-openai": 800,
  proxyllm: 400,
  "paid-overflow": 5000,
};

// Keep fallback / low-RPD / shared-Neuron-pool providers in Tier 1 so fast EWMA
// samples never cause them to jump ahead of Tier-0 primary free teachers.
const FALLBACK_TIER_PROVIDERS: ReadonlySet<ProviderId> = new Set<ProviderId>([
  "nvidia-nim",
  "sambanova",
  "openrouter",
  "workers-ai",
  "custom-openai",
  "proxyllm",
]);

// Tier 2 paid overflow valve is strictly isolated to `pro` and `internal` tenants.
const OVERFLOW_TIER_PROVIDERS: ReadonlySet<ProviderId> = new Set<ProviderId>([
  "paid-overflow",
]);

const FASTEST_CHAIN: readonly ProviderId[] = [
  "groq",
  "cerebras-opt",
  "cf-byo-lora",
  "mistral",
  "gemini",
  "proxyllm",
  "nvidia-nim",
  "workers-ai",
  "openrouter",
  "custom-openai",
  "paid-overflow",
];

const SMART_SHORT_CHAIN: readonly ProviderId[] = [
  "groq",
  "gemini",
  "mistral",
  "proxyllm",
  "openrouter",
  "sambanova",
  "nvidia-nim",
  "workers-ai",
  "custom-openai",
  "paid-overflow",
];

const SMART_LONG_CHAIN: readonly ProviderId[] = [
  "gemini",
  "mistral",
  "sambanova",
  "proxyllm",
  "nvidia-nim",
  "groq",
  "openrouter",
  "workers-ai",
  "custom-openai",
  "paid-overflow",
];

const QUOTA_TIE_ORDER: readonly ProviderId[] = [
  "groq",
  "gemini",
  "mistral",
  "nvidia-nim",
  "cerebras-opt",
  "workers-ai",
  "cf-byo-lora",
  "modal-vllm",
  "openrouter",
  "sambanova",
  "paid-overflow",
];

const DISTILLED_STUDENT_CHAIN: readonly ProviderId[] = [
  "cf-byo-lora",
  "modal-vllm",
];

const DISTILLED_FALLBACK_CHAIN: readonly ProviderId[] = [
  "groq",
  "gemini",
  "mistral",
  "proxyllm",
  "workers-ai",
  "openrouter",
  "custom-openai",
  "paid-overflow",
];

function nonEmpty(value: string | undefined | null): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
}

/**
 * Returns the pinned model identifier for providers locked to a single model
 * (currently `proxyllm`), or `null` when the provider permits arbitrary models.
 */
export function getPinnedProviderModel(
  provider: ProviderId,
  env: Env,
): string | null {
  if (provider === "proxyllm") {
    return nonEmpty(env.PROXYLLM_MODEL) ?? "claude-sonnet-5-5";
  }
  return null;
}

/**
 * Validates that `model` matches the provider's pinned model when applicable.
 */
export function isPinnedProviderModelAllowed(
  provider: ProviderId,
  model: string,
  env: Env,
): boolean {
  const pinnedModel = getPinnedProviderModel(provider, env);
  if (pinnedModel === null) {
    return true;
  }
  return model === pinnedModel;
}

function normalizeModalBaseUrl(env: Env): string | null {
  const raw = nonEmpty(env.MODAL_VLLM_BASE_URL);
  if (!raw) {
    return null;
  }
  let base = raw.replace(/\/+$/, "");
  if (base.endsWith("/v1/chat/completions")) {
    base = base.slice(0, -"/v1/chat/completions".length);
  } else if (base.endsWith("/v1")) {
    base = base.slice(0, -"/v1".length);
  }
  base = base.replace(/\/+$/, "");
  return base.length > 0 ? base : null;
}

export function isModalPrewarmEnabled(env: Env): boolean {
  return (
    normalizeModalBaseUrl(env) !== null &&
    env.MODAL_HEALTH_PREWARM?.trim().toLowerCase() === "true"
  );
}

export function markModalWarmInIsolate(
  env: Env,
  nowMs = Date.now(),
): void {
  const baseUrl = normalizeModalBaseUrl(env);
  if (!baseUrl) {
    return;
  }
  const warmUntilMs = nowMs + MODAL_WARM_CACHE_TTL_MS;
  if (
    !modalWarmCache ||
    modalWarmCache.url !== baseUrl ||
    warmUntilMs > modalWarmCache.warmUntilMs
  ) {
    modalWarmCache = { warmUntilMs, url: baseUrl };
  }
}

export function isModalWarm(
  env: Env,
  nowMs = Date.now(),
  healthMap?: Map<ProviderId, ProviderHealthRow>,
  nowSec = Math.floor(nowMs / 1000),
): boolean {
  const baseUrl = normalizeModalBaseUrl(env);
  if (!baseUrl) {
    return false;
  }
  if (
    modalWarmCache &&
    modalWarmCache.url === baseUrl &&
    nowMs < modalWarmCache.warmUntilMs
  ) {
    return true;
  }
  const dbWarmUntil = healthMap?.get("modal-vllm")?.warm_until;
  return typeof dbWarmUntil === "number" && dbWarmUntil > nowSec;
}

function excludeColdModalWhenUnwarm(
  candidates: ProviderCandidate[],
  env: Env,
  healthMap?: Map<ProviderId, ProviderHealthRow>,
  nowSec?: number,
): ProviderCandidate[] {
  const nowMs = Date.now();
  const checkSec =
    typeof nowSec === "number" && Number.isFinite(nowSec)
      ? Math.floor(nowSec)
      : Math.floor(nowMs / 1000);
  if (!isModalPrewarmEnabled(env) || isModalWarm(env, nowMs, healthMap, checkSec)) {
    return candidates;
  }
  const withoutModal = candidates.filter(
    (candidate) => candidate.provider !== "modal-vllm",
  );
  return withoutModal.length > 0 ? withoutModal : candidates;
}

/**
 * Non-blocking Modal `/health` prewarm intended for `ctx.waitUntil(...)`.
 * Deduplicates concurrent in-flight probes per normalized base URL, validates
 * `${baseUrl}/health` with `validateOutboundUrl`, attaches optional
 * `Authorization: Bearer ${env.MODAL_VLLM_AUTH_TOKEN}`, passes `redirect: "error"`,
 * enforces a 5000ms timeout, cancels the body cleanly, and caches warm state for 30s on HTTP 200.
 */
export async function prewarmModalHealthWaitUntil(env: Env): Promise<boolean> {
  if (!isModalPrewarmEnabled(env)) {
    return false;
  }
  const baseUrl = normalizeModalBaseUrl(env);
  if (!baseUrl) {
    return false;
  }
  if (isModalWarm(env)) {
    return true;
  }

  const existing = inFlightModalPrewarms.get(baseUrl);
  if (existing) {
    return existing;
  }

  const task = (async (): Promise<boolean> => {
    let healthUrl: string;
    try {
      healthUrl = validateOutboundUrl(`${baseUrl}/health`).toString();
    } catch {
      return false;
    }

    const headers: Record<string, string> = {};
    const token = nonEmpty(env.MODAL_VLLM_AUTH_TOKEN);
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }

    const controller = new AbortController();
    const timer = setTimeout(
      () => controller.abort(),
      MODAL_HEALTH_PREWARM_TIMEOUT_MS,
    );
    try {
      const res = await fetch(healthUrl, {
        method: "GET",
        headers,
        redirect: "error",
        signal: controller.signal,
      });
      if (res.body) {
        await res.body.cancel().catch(() => {});
      }
      if (res.status === 200) {
        const nowMs = Date.now();
        markModalWarmInIsolate(env, nowMs);
        if (env.DB) {
          const nowSec = Math.floor(nowMs / 1000);
          const today = utcDateYYYYMMDD(nowSec);
          const warmUntil = nowSec + MODAL_WARM_TTL_SEC;
          try {
            const row = await env.DB.prepare(
              `INSERT INTO provider_health (
                 provider, circuit_state, ewma_ttft_ms, consecutive_failures,
                 cooldown_until, daily_requests, daily_tokens, quota_day,
                 last_error_code, updated_at, warm_until
               ) VALUES ('modal-vllm', 'CLOSED', ?1, 0, 0, 0, 0, ?2, NULL, ?3, ?4)
               ON CONFLICT(provider) DO UPDATE SET
                 warm_until = MAX(provider_health.warm_until, excluded.warm_until)
               RETURNING *`,
            )
              .bind(DEFAULT_EWMA_TTFT_MS, today, nowSec, warmUntil)
              .first<ProviderHealthRow>();
            updateHealthCacheFromRow(env.DB, "modal-vllm", row);
          } catch {
            // Best-effort cross-POP warmth persistence; in-isolate cache is already warm.
          }
        }
        return true;
      }
      return false;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  })().finally(() => {
    inFlightModalPrewarms.delete(baseUrl);
  });

  inFlightModalPrewarms.set(baseUrl, task);
  return task;
}

export const prewarmModalHealth = prewarmModalHealthWaitUntil;

function isProviderId(value: string): value is ProviderId {
  return (ALL_PROVIDER_IDS as readonly string[]).includes(value);
}

function isRouteMode(value: string): value is RouteMode {
  return (VALID_ROUTE_MODES as readonly string[]).includes(value);
}

const SAFE_HEADER_TOKEN_RE = /^[\x21-\x7E]+$/;

function parseExplicitModel(
  rawModel: string | undefined,
): { provider: ProviderId; model: string } {
  const trimmed = typeof rawModel === "string" ? rawModel.trim() : "";
  if (trimmed.length === 0 || !SAFE_HEADER_TOKEN_RE.test(trimmed)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Explicit route requires printable ASCII model in '<provider>:<model>' format without whitespace.",
    );
  }
  const colonIdx = trimmed.indexOf(":");
  if (colonIdx <= 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Explicit route requires model in '<provider>:<model>' format.",
    );
  }
  const providerPart = trimmed.slice(0, colonIdx).trim();
  const modelPart = trimmed.slice(colonIdx + 1).trim();
  if (!isProviderId(providerPart) || modelPart.length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Unsupported provider or empty model in '${trimmed}'.`,
    );
  }
  return { provider: providerPart, model: modelPart };
}

function resolveDefaultRouteMode(rawDefault: string | undefined): RouteMode {
  const candidate = nonEmpty(rawDefault);
  if (
    candidate !== null &&
    (AUTO_ROUTE_MODES as readonly string[]).includes(candidate)
  ) {
    return candidate as RouteMode;
  }
  return "auto:fastest";
}

/**
 * Lightweight side-effect-free route-mode pre-resolver used by the 1-RTT D1
 * auth+rate-limit fast path. Returns `null` on invalid route syntax so standard
 * post-auth 400 validation handles malformed inputs cleanly without burning quota.
 */
export function tryPreResolveRouteMode(
  req: Request,
  rawBodyModel: unknown,
  env: Env,
): RouteMode | null {
  if (rawBodyModel !== undefined && typeof rawBodyModel !== "string") {
    return null;
  }
  const headerRoute = nonEmpty(req.headers.get("x-gw-route"));
  const bodyModel = nonEmpty(rawBodyModel as string | undefined);

  if (headerRoute !== null) {
    if (!isRouteMode(headerRoute)) {
      return null;
    }
    if (headerRoute === "explicit") {
      try {
        const parsed = parseExplicitModel(bodyModel ?? undefined);
        if (!isPinnedProviderModelAllowed(parsed.provider, parsed.model, env)) {
          return null;
        }
      } catch {
        return null;
      }
    }
    return headerRoute;
  }
  if (bodyModel !== null && bodyModel.startsWith("auto:")) {
    if (!isRouteMode(bodyModel) || bodyModel === "explicit") {
      return null;
    }
    return bodyModel;
  }
  if (bodyModel !== null && Object.hasOwn(OPENAI_ROUTE_ALIASES, bodyModel)) {
    return OPENAI_ROUTE_ALIASES[bodyModel];
  }
  if (bodyModel !== null && bodyModel.includes(":")) {
    try {
      const parsed = parseExplicitModel(bodyModel);
      if (!isPinnedProviderModelAllowed(parsed.provider, parsed.model, env)) {
        return null;
      }
      return "explicit";
    } catch {
      return null;
    }
  }
  return resolveDefaultRouteMode(env.DEFAULT_ROUTE_MODE);
}

/**
 * Resolves routing precedence (X-GW-Route > body.model > promptDefaultRoute > DEFAULT_ROUTE_MODE),
 * enforces key allowedRoutes, and computes hard filter inputs.
 */
export function resolveRoutingContext(
  req: Request,
  body: ChatCompletionRequest,
  auth: AuthContext,
  env: Env,
  promptDefaultRoute?: string,
  precomputedEstTokens?: number,
): RoutingContext {
  if (body.model !== undefined && typeof body.model !== "string") {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'model' must be a string when provided.",
    );
  }

  const headerRoute = nonEmpty(req.headers.get("x-gw-route"));
  const bodyModel = nonEmpty(body.model);

  let routeMode: RouteMode;
  let explicitProvider: ProviderId | undefined;
  let explicitModel: string | undefined;

  if (headerRoute !== null) {
    if (!isRouteMode(headerRoute)) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Invalid X-GW-Route value '${headerRoute}'.`,
      );
    }
    routeMode = headerRoute;
    if (routeMode === "explicit") {
      const parsed = parseExplicitModel(body.model);
      explicitProvider = parsed.provider;
      explicitModel = parsed.model;
    }
  } else if (bodyModel !== null && bodyModel.startsWith("auto:")) {
    if (!isRouteMode(bodyModel) || bodyModel === "explicit") {
      throw new GatewayError(
        400,
        "invalid_request",
        `Invalid auto route mode '${bodyModel}'.`,
      );
    }
    routeMode = bodyModel;
  } else if (bodyModel !== null && Object.hasOwn(OPENAI_ROUTE_ALIASES, bodyModel)) {
    routeMode = OPENAI_ROUTE_ALIASES[bodyModel];
  } else if (bodyModel !== null && bodyModel.includes(":")) {
    const parsed = parseExplicitModel(bodyModel);
    routeMode = "explicit";
    explicitProvider = parsed.provider;
    explicitModel = parsed.model;
  } else if (nonEmpty(promptDefaultRoute) !== null) {
    routeMode = resolveDefaultRouteMode(promptDefaultRoute);
  } else {
    routeMode = resolveDefaultRouteMode(env.DEFAULT_ROUTE_MODE);
  }

  if (auth.allowedRoutes.length > 0 && !auth.allowedRoutes.includes(routeMode)) {
    throw new GatewayError(
      403,
      "route_forbidden",
      `Route mode '${routeMode}' is not allowed for this API key.`,
    );
  }

  if (
    explicitProvider !== undefined &&
    explicitModel !== undefined &&
    !isPinnedProviderModelAllowed(explicitProvider, explicitModel, env)
  ) {
    const pinnedModel = getPinnedProviderModel(explicitProvider, env);
    throw new GatewayError(
      400,
      "invalid_request",
      `Provider '${explicitProvider}' is restricted to pinned model '${pinnedModel}'.`,
    );
  }

  const noFallback =
    req.headers.get("x-gw-no-fallback")?.trim().toLowerCase() === "true";
  const privacyHeader = req.headers.get("x-data-privacy")?.trim().toLowerCase();
  const privacyMode =
    privacyHeader === "strict" || auth.privacyMode === "strict"
      ? "strict"
      : "standard";
  const commercialHeader = req.headers
    .get("x-commercial-safe")
    ?.trim()
    .toLowerCase();
  const commercialSafe =
    commercialHeader === "true" || auth.tenantPlan === "pro";
  const requiresTools = Boolean(
    Array.isArray(body.tools) && body.tools.length > 0,
  );
  const rf = body.response_format;
  const requiresStructured =
    rf !== undefined &&
    rf !== null &&
    (typeof (rf as { type?: unknown }).type === "string"
      ? (rf as { type: string }).type !== "text"
      : Boolean(rf));

  return {
    routeMode,
    explicitProvider,
    explicitModel,
    noFallback,
    privacyMode,
    commercialSafe,
    estInputTokens:
      typeof precomputedEstTokens === "number" &&
      Number.isFinite(precomputedEstTokens)
        ? precomputedEstTokens
        : estimateInputTokens(body),
    tenantPlan: auth.tenantPlan,
    requiresStructuredOrTools: Boolean(requiresStructured || requiresTools),
    requiresTools,
  };
}

export function isProviderConfigured(
  provider: ProviderId,
  env: Env,
  hasExplicitModel = false,
): boolean {
  switch (provider) {
    case "groq":
      return nonEmpty(env.GROQ_API_KEY) !== null;
    case "gemini":
      return nonEmpty(env.GEMINI_API_KEY) !== null;
    case "mistral":
      return nonEmpty(env.MISTRAL_API_KEY) !== null;
    case "sambanova":
      return nonEmpty(env.SAMBANOVA_API_KEY) !== null;
    case "nvidia-nim":
      return nonEmpty(env.NVIDIA_NIM_API_KEY) !== null;
    case "openrouter":
      return nonEmpty(env.OPENROUTER_API_KEY) !== null;
    case "cerebras-opt":
      return nonEmpty(env.CEREBRAS_API_KEY) !== null;
    case "workers-ai":
      return (
        Boolean(env.AI) &&
        (hasExplicitModel || nonEmpty(env.CF_WORKERS_AI_CHAT_MODEL) !== null)
      );
    case "cf-byo-lora":
      return Boolean(env.AI) && nonEmpty(env.CF_BYO_LORA_ID) !== null;
    case "modal-vllm":
      return nonEmpty(env.MODAL_VLLM_BASE_URL) !== null;
    case "custom-openai":
      return (
        nonEmpty(env.CUSTOM_OPENAI_BASE_URL) !== null &&
        nonEmpty(env.CUSTOM_OPENAI_API_KEY) !== null &&
        (hasExplicitModel || nonEmpty(env.CUSTOM_OPENAI_MODEL) !== null)
      );
    case "proxyllm":
      return (
        nonEmpty(env.PROXYLLM_BASE_URL) !== null &&
        nonEmpty(env.PROXYLLM_API_KEY) !== null &&
        (hasExplicitModel || nonEmpty(env.PROXYLLM_MODEL) !== null)
      );
    case "paid-overflow":
      return (
        nonEmpty(env.PAID_OVERFLOW_BASE_URL) !== null &&
        nonEmpty(env.PAID_OVERFLOW_API_KEY) !== null &&
        (hasExplicitModel || nonEmpty(env.PAID_OVERFLOW_MODEL) !== null)
      );
  }
}

export function defaultModelForProvider(
  provider: ProviderId,
  routeMode: RouteMode,
  env: Env,
): string {
  switch (provider) {
    case "groq":
      return routeMode === "auto:fastest"
        ? (nonEmpty(env.GROQ_FAST_MODEL) ?? "openai/gpt-oss-20b")
        : (nonEmpty(env.GROQ_MODEL) ?? "qwen/qwen3.8-27b");
    case "gemini":
      return routeMode === "auto:smart"
        ? (nonEmpty(env.GEMINI_SMART_MODEL) ??
            nonEmpty(env.GEMINI_MODEL) ??
            "gemini-3.5-flash-lite")
        : (nonEmpty(env.GEMINI_MODEL) ?? "gemini-3.5-flash-lite");
    case "mistral":
      return nonEmpty(env.MISTRAL_MODEL) ?? "mistral-small-latest";
    case "sambanova":
      return nonEmpty(env.SAMBANOVA_MODEL) ?? "openai/gpt-oss-120b";
    case "nvidia-nim":
      return "qwen/qwen3.5-9b";
    case "openrouter":
      return "openrouter/free";
    case "cerebras-opt":
      return "qwen-3.8-27b";
    case "cf-byo-lora":
      return (
        nonEmpty(env.CF_BYO_LORA_MODEL) ??
        "@cf/mistral/mistral-7b-instruct-v0.2-lora"
      );
    case "workers-ai":
      return nonEmpty(env.CF_WORKERS_AI_CHAT_MODEL) ?? "";
    case "modal-vllm":
      return nonEmpty(env.MODAL_VLLM_LORA_NAME) ?? "default";
    case "custom-openai":
      return nonEmpty(env.CUSTOM_OPENAI_MODEL) ?? "default";
    case "proxyllm":
      return nonEmpty(env.PROXYLLM_MODEL) ?? "claude-sonnet-5-5";
    case "paid-overflow":
      return nonEmpty(env.PAID_OVERFLOW_MODEL) ?? "default";
  }
}

export function isProviderEligible(
  provider: ProviderId,
  ctx: RoutingContext,
  healthMap: Map<ProviderId, ProviderHealthRow>,
  env: Env,
  nowSec: number,
  hasExplicitModel = false,
  forCanary = false,
  db?: D1Database,
): boolean {
  if (!isProviderConfigured(provider, env, hasExplicitModel)) {
    return false;
  }
  if (
    provider === "paid-overflow" &&
    ctx.tenantPlan !== "pro" &&
    ctx.tenantPlan !== "internal"
  ) {
    return false;
  }
  if (ctx.privacyMode === "strict" && provider === "gemini") {
    return false;
  }
  if (ctx.commercialSafe && provider === "nvidia-nim") {
    return false;
  }
  if (
    (!hasExplicitModel || forCanary) &&
    ctx.requiresStructuredOrTools &&
    provider === "workers-ai"
  ) {
    return false;
  }
  if (forCanary && provider === "cf-byo-lora" && ctx.requiresTools) {
    return false;
  }
  if (
    !hasExplicitModel &&
    provider === "cf-byo-lora" &&
    (ctx.requiresTools ||
      (ctx.requiresStructuredOrTools && ctx.routeMode !== "auto:distilled"))
  ) {
    return false;
  }
  if (
    ctx.estInputTokens > GROQ_TPM_GUARD_MAX_TOKENS &&
    provider === "groq"
  ) {
    return false;
  }

  const health = healthMap.get(provider);
  if (health && health.circuit_state === "OPEN" && nowSec < health.cooldown_until) {
    return false;
  }
  if (
    db &&
    !hasExplicitModel &&
    health &&
    (health.circuit_state === "HALF_OPEN" ||
      (health.circuit_state === "OPEN" && nowSec >= health.cooldown_until)) &&
    isHalfOpenProbeActive(db, provider)
  ) {
    return false;
  }

  return true;
}

interface ScoredCandidate {
  candidate: ProviderCandidate;
  quotaRatio: number;
  tier: number;
  tieIndex: number;
}

function scoreProvider(
  provider: ProviderId,
  model: string,
  tieIndex: number,
  healthMap: Map<ProviderId, ProviderHealthRow>,
  today: string,
  ctx?: RoutingContext,
  env?: Env,
  db?: D1Database,
): ScoredCandidate {
  const row = healthMap.get(provider);
  const ewma = row?.ewma_ttft_ms ?? DEFAULT_EWMA_TTFT_MS;
  const dailyRequests =
    row && row.quota_day === today ? row.daily_requests : 0;
  let dailyCap = SOFT_DAILY_CAPS[provider];
  if (provider === "paid-overflow" && env?.PAID_OVERFLOW_DAILY_CAP) {
    const parsedCap = Number(env.PAID_OVERFLOW_DAILY_CAP);
    const floored = Number.isFinite(parsedCap) ? Math.floor(parsedCap) : 0;
    if (floored >= 1) {
      dailyCap = floored;
    }
  }
  const quotaRatio = dailyRequests / dailyCap;
  const isolateSig = getIsolateProviderSignal(db, provider);
  const jitterTerm = isolateSig ? 0.15 * (isolateSig.jitterEmaMs / 1000) : 0;
  const quotaCliffPenalty =
    quotaRatio > 0.75 ? 3.0 * (quotaRatio - 0.75) * (quotaRatio - 0.75) : 0;
  const consecutiveFailures = Math.min(
    5,
    Math.max(0, row?.consecutive_failures ?? 0),
  );
  const failurePenalty =
    0.75 * consecutiveFailures + 2.0 * (isolateSig?.errorEma ?? 0);
  const score =
    0.65 * (ewma / 1000) +
    0.35 * quotaRatio +
    jitterTerm +
    quotaCliffPenalty +
    failurePenalty;
  const isLongSmartSamba =
    provider === "sambanova" &&
    ctx?.routeMode === "auto:smart" &&
    ctx.estInputTokens > SMART_LONG_CONTEXT_THRESHOLD;
  const tier = OVERFLOW_TIER_PROVIDERS.has(provider)
    ? 2
    : FALLBACK_TIER_PROVIDERS.has(provider) && !isLongSmartSamba
      ? 1
      : 0;

  return {
    candidate: { provider, model, score },
    quotaRatio,
    tier,
    tieIndex,
  };
}

function rankChainByScore(
  chain: readonly ProviderId[],
  ctx: RoutingContext,
  healthMap: Map<ProviderId, ProviderHealthRow>,
  env: Env,
  nowSec: number,
  today: string,
  excluded?: ProviderId,
  db?: D1Database,
): ProviderCandidate[] {
  const scored: ScoredCandidate[] = [];
  for (let i = 0; i < chain.length; i++) {
    const provider = chain[i];
    if (provider === excluded) {
      continue;
    }
    if (!isProviderEligible(provider, ctx, healthMap, env, nowSec, false, false, db)) {
      continue;
    }
    const model = defaultModelForProvider(provider, ctx.routeMode, env);
    scored.push(scoreProvider(provider, model, i, healthMap, today, ctx, env, db));
  }

  scored.sort(
    (a, b) =>
      a.tier - b.tier ||
      a.candidate.score - b.candidate.score ||
      a.tieIndex - b.tieIndex,
  );
  return scored.map((entry) => entry.candidate);
}

/**
 * Selects ordered provider candidates for the given routing context after
 * applying configuration, privacy/commercial/TPM guards, circuit state, and EWMA scoring.
 */
export function selectCandidates(
  ctx: RoutingContext,
  healthMap: Map<ProviderId, ProviderHealthRow>,
  env: Env,
  nowSec: number,
  db?: D1Database,
): ProviderCandidate[] {
  const ts = normalizeNowSec(nowSec);
  const today = utcDateYYYYMMDD(ts);

  switch (ctx.routeMode) {
    case "explicit": {
      const results: ProviderCandidate[] = [];
      if (
        ctx.explicitProvider &&
        ctx.explicitModel &&
        isProviderEligible(ctx.explicitProvider, ctx, healthMap, env, ts, true, false, db)
      ) {
        results.push(
          scoreProvider(
            ctx.explicitProvider,
            ctx.explicitModel,
            0,
            healthMap,
            today,
            ctx,
            env,
            db,
          ).candidate,
        );
      }
      if (ctx.noFallback) {
        return results;
      }
      const fallbacks = rankChainByScore(
        FASTEST_CHAIN,
        ctx,
        healthMap,
        env,
        ts,
        today,
        ctx.explicitProvider,
        db,
      );
      return results.concat(fallbacks);
    }

    case "auto:fastest":
      return rankChainByScore(FASTEST_CHAIN, ctx, healthMap, env, ts, today, undefined, db);

    case "auto:smart": {
      const chain =
        ctx.estInputTokens > SMART_LONG_CONTEXT_THRESHOLD
          ? SMART_LONG_CHAIN
          : SMART_SHORT_CHAIN;
      return rankChainByScore(chain, ctx, healthMap, env, ts, today, undefined, db);
    }

    case "auto:quota":
    case "auto:decision": {
      const scored: ScoredCandidate[] = [];
      for (let i = 0; i < QUOTA_TIE_ORDER.length; i++) {
        const provider = QUOTA_TIE_ORDER[i];
        if (!isProviderEligible(provider, ctx, healthMap, env, ts, false, false, db)) {
          continue;
        }
        const model = defaultModelForProvider(provider, ctx.routeMode, env);
        scored.push(scoreProvider(provider, model, i, healthMap, today, ctx, env, db));
      }
      scored.sort(
        (a, b) =>
          (a.tier === 2 ? 1 : 0) - (b.tier === 2 ? 1 : 0) ||
          a.quotaRatio - b.quotaRatio ||
          a.candidate.score - b.candidate.score ||
          a.tieIndex - b.tieIndex,
      );
      return excludeColdModalWhenUnwarm(
        scored.map((entry) => entry.candidate),
        env,
        healthMap,
        ts,
      );
    }

    case "auto:distilled": {
      const students = rankChainByScore(
        DISTILLED_STUDENT_CHAIN,
        ctx,
        healthMap,
        env,
        ts,
        today,
        undefined,
        db,
      );
      const fallbacks = rankChainByScore(
        DISTILLED_FALLBACK_CHAIN,
        ctx,
        healthMap,
        env,
        ts,
        today,
        undefined,
        db,
      );
      return excludeColdModalWhenUnwarm(
        students.concat(fallbacks),
        env,
        healthMap,
        ts,
      );
    }
  }
}
