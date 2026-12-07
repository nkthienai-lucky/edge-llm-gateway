export type ProviderId =
  | "groq"
  | "gemini"
  | "mistral"
  | "sambanova"
  | "nvidia-nim"
  | "openrouter"
  | "workers-ai"
  | "cf-byo-lora"
  | "modal-vllm"
  | "cerebras-opt"
  | "custom-openai"
  | "proxyllm"
  | "paid-overflow";

export type RouteMode =
  | "auto:fastest"
  | "auto:smart"
  | "auto:quota"
  | "auto:distilled"
  | "auto:decision"
  | "explicit";

export type CircuitState = "CLOSED" | "OPEN" | "HALF_OPEN";
export type PrivacyMode = "standard" | "strict";
export type TenantPlan = "free" | "pro" | "internal";
export type CacheStatus = "HIT-L1" | "HIT-L2" | "MISS" | "BYPASS";

export interface Env {
  DB: D1Database;
  AI?: Ai;
  VEC?: VectorizeIndex;
  ANALYTICS?: AnalyticsEngineDataset;

  // Core secrets (fail-closed if ADMIN_TOKEN or KEY_PEPPER is unset/blank)
  ADMIN_TOKEN?: string;
  KEY_PEPPER?: string;
  INTERNAL_TOKEN?: string;

  // Gateway configuration
  ENVIRONMENT?: string;
  DEFAULT_ROUTE_MODE?: string;
  ENABLE_SEMANTIC_CACHE?: string;
  ENABLE_D1_HOURLY_ROLLUPS?: string;
  SEMANTIC_CACHE_THRESHOLD?: string;
  MAX_REQUEST_BYTES?: string;
  TTFT_TIMEOUT_MS?: string;
  IDLE_CHUNK_TIMEOUT_MS?: string;
  HEDGE_DELAY_MS?: string;
  ENABLE_CRON_AUTO_JUDGE?: string;
  ALERT_WEBHOOK_URL?: string;
  TELEMETRY_SAMPLE_RATE?: string;
  DETAIL_LOG_SAMPLE_RATE?: string;
  CF_EMBEDDING_MODEL?: string;
  CF_WORKERS_AI_CHAT_MODEL?: string;
  CF_BYO_LORA_MODEL?: string;
  CF_BYO_LORA_ID?: string;

  // Upstream provider secrets & model overrides
  GROQ_API_KEY?: string;
  GROQ_MODEL?: string;
  GROQ_FAST_MODEL?: string;
  GROQ_GUARD_MODEL?: string;
  GEMINI_API_KEY?: string;
  GEMINI_MODEL?: string;
  GEMINI_SMART_MODEL?: string;
  GEMINI_DECISION_MODEL?: string;
  DECISION_TIMEOUT_MS?: string;
  DECISION_GUARDRAIL_MODE?: string;
  DECISION_INJECTION_THRESHOLD?: string;
  DECISION_FRESH_THRESHOLD?: string;
  GEMINI_DECISION_COMMERCIAL_SAFE?: string;
  GEMINI_LIVE_MODEL?: string;
  GEMINI_LIVE_THINKING_MODEL?: string;
  GEMINI_LIVE_TRANSLATE_MODEL?: string;
  GEMINI_LIVE_TRANSCRIBE_MODEL?: string;
  MISTRAL_API_KEY?: string;
  MISTRAL_MODEL?: string;
  SAMBANOVA_API_KEY?: string;
  SAMBANOVA_MODEL?: string;
  OPENROUTER_API_KEY?: string;
  NVIDIA_NIM_API_KEY?: string;
  CEREBRAS_API_KEY?: string;
  MODAL_VLLM_BASE_URL?: string;
  MODAL_VLLM_AUTH_TOKEN?: string;
  MODAL_VLLM_LORA_NAME?: string;
  MODAL_HEALTH_PREWARM?: string;
  PROMOTION_MAX_P95_TTFT_MS?: string;
  CUSTOM_OPENAI_BASE_URL?: string;
  CUSTOM_OPENAI_API_KEY?: string;
  CUSTOM_OPENAI_MODEL?: string;
  PROXYLLM_BASE_URL?: string;
  PROXYLLM_API_KEY?: string;
  PROXYLLM_MODEL?: string;
  PAID_OVERFLOW_BASE_URL?: string;
  PAID_OVERFLOW_API_KEY?: string;
  PAID_OVERFLOW_MODEL?: string;
  PAID_OVERFLOW_DAILY_CAP?: string;

  // Optional Upstash Redis L1 accelerator
  UPSTASH_REDIS_REST_URL?: string;
  UPSTASH_REDIS_REST_TOKEN?: string;
  UPSTASH_CACHE_ONLY?: string;

  // Optional 3-target LLMOps exporters (Langfuse Cloud + Grafana Cloud OTLP)
  LANGFUSE_PUBLIC_KEY?: string;
  LANGFUSE_SECRET_KEY?: string;
  LANGFUSE_BASE_URL?: string;
  LANGFUSE_LOG_CACHE_HITS?: string;
  GRAFANA_OTLP_ENDPOINT?: string;
  GRAFANA_INSTANCE_ID?: string;
  GRAFANA_API_TOKEN?: string;
}

export interface AuthContext {
  tenantId: string;
  tenantPlan: TenantPlan;
  privacyMode: PrivacyMode;
  dailyBudgetUsd: number;
  apiKeyId: string;
  scopes: string[];
  allowedRoutes: string[];
  rpmLimit: number;
  rpdLimit: number;
  tpmLimit: number;
  isInternal: boolean;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null | Array<Record<string, unknown>>;
  name?: string;
  tool_calls?: unknown[];
  tool_call_id?: string;
}

export interface ChatCompletionRequest {
  model?: string;
  messages: ChatMessage[];
  temperature?: number;
  max_tokens?: number;
  stream?: boolean;
  response_format?: Record<string, unknown>;
  tools?: unknown[];
  tool_choice?: unknown;
  [key: string]: unknown;
}

export interface RoutingContext {
  routeMode: RouteMode;
  explicitProvider?: ProviderId;
  explicitModel?: string;
  noFallback: boolean;
  privacyMode: PrivacyMode;
  commercialSafe: boolean;
  estInputTokens: number;
  tenantPlan?: TenantPlan;
  requiresStructuredOrTools?: boolean;
  requiresTools?: boolean;
}

export interface ProviderHealthRow {
  provider: ProviderId;
  circuit_state: CircuitState;
  ewma_ttft_ms: number;
  consecutive_failures: number;
  cooldown_until: number;
  daily_requests: number;
  daily_tokens: number;
  quota_day: string;
  last_error_code: string | null;
  updated_at: number;
  warm_until?: number;
}

export interface ProviderCandidate {
  provider: ProviderId;
  model: string;
  score: number;
}

export interface CachedCompletionPayload {
  cacheKey: string;
  tenantId: string;
  vectorId: string | null;
  modelUsed: string;
  provider: string;
  responseJson: string;
  promptTokens: number;
  completionTokens: number;
  expiresAt: number;
}

export interface CacheDecision {
  allowRead: boolean;
  allowWrite: boolean;
  allowSemantic: boolean;
  cacheControl: "default" | "bypass" | "exact-only";
}

export interface StoreExactCacheInput {
  cacheKey: string;
  tenantId: string;
  vectorId?: string | null;
  modelUsed: string;
  provider: string;
  responseJson: string;
  parsedResponse?: Record<string, unknown>;
  byteLength?: number;
  prebuiltJsonBytes?: Uint8Array;
  startedPurgeEpoch?: number;
  promptTokens: number;
  completionTokens: number;
  ttlSec?: number;
  nowSec?: number;
  expiresAt?: number;
  responseFormat?: unknown;
}

export interface ResolvedPrompt {
  id: string;
  slug: string;
  version: number;
  promptRef: string;
  systemTemplate: string;
  jsonSchema: Record<string, unknown> | null;
  defaultRoute: RouteMode;
  schemaHash?: string;
  strictSchemaCompatible?: boolean;
  schemaCharLen?: number;
  systemTemplateRedacted?: string;
}

export type ExperimentKind = "prompt_ab" | "model_canary" | "model_shadow";
export type ExperimentStatus =
  | "draft"
  | "active"
  | "paused"
  | "promoted"
  | "rolled_back";

export interface ResolvedExperiment {
  id: string;
  kind: ExperimentKind;
  variant: "control" | "treatment";
  experimentVariant: string;
  targetRef: string;
}
