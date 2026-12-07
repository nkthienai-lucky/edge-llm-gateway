import { env } from "cloudflare:test";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearHealthCacheForTest,
  loadProviderHealth,
  recordProviderOutcome,
} from "../src/circuit-breaker";
import { GatewayError } from "../src/errors";
import {
  defaultModelForProvider,
  isProviderEligible,
  resolveRoutingContext,
  selectCandidates,
} from "../src/router";
import type {
  AuthContext,
  ChatCompletionRequest,
  Env,
  ProviderHealthRow,
  ProviderId,
} from "../src/types";

function makeAuth(overrides: Partial<AuthContext> = {}): AuthContext {
  return {
    tenantId: "ten_router_test",
    tenantPlan: "free",
    privacyMode: "standard",
    dailyBudgetUsd: 0,
    apiKeyId: "key_router_test",
    scopes: ["chat", "embed", "mcp"],
    allowedRoutes: [],
    rpmLimit: 60,
    rpdLimit: 1000,
    tpmLimit: 100000,
    isInternal: false,
    ...overrides,
  };
}

function makeEnv(overrides: Partial<Env> = {}): Env {
  return {
    ...env,
    DEFAULT_ROUTE_MODE: "auto:fastest",
    GROQ_API_KEY: "gsk_test",
    GEMINI_API_KEY: "gem_test",
    MISTRAL_API_KEY: "mis_test",
    SAMBANOVA_API_KEY: "sn_test",
    NVIDIA_NIM_API_KEY: "nv_test",
    OPENROUTER_API_KEY: "or_test",
    CF_WORKERS_AI_CHAT_MODEL: "@cf/meta/llama-3.1-8b-instruct",
    AI: {} as Ai,
    ...overrides,
  };
}

function makeBody(
  overrides: Partial<ChatCompletionRequest> = {},
): ChatCompletionRequest {
  return {
    messages: [{ role: "user", content: "Hello gateway" }],
    ...overrides,
  };
}

function makeHealthMap(
  overrides: Partial<Record<ProviderId, Partial<ProviderHealthRow>>> = {},
  nowSec = 1796300000,
): Map<ProviderId, ProviderHealthRow> {
  const quotaDay = new Date(nowSec * 1000).toISOString().slice(0, 10);
  const providers: ProviderId[] = [
    "groq",
    "gemini",
    "mistral",
    "sambanova",
    "nvidia-nim",
    "openrouter",
    "workers-ai",
    "cf-byo-lora",
    "modal-vllm",
    "cerebras-opt",
    "custom-openai",
    "proxyllm",
  ];
  const map = new Map<ProviderId, ProviderHealthRow>();
  for (const provider of providers) {
    map.set(provider, {
      provider,
      circuit_state: "CLOSED",
      ewma_ttft_ms: 500,
      consecutive_failures: 0,
      cooldown_until: 0,
      daily_requests: 0,
      daily_tokens: 0,
      quota_day: quotaDay,
      last_error_code: null,
      updated_at: nowSec,
      ...overrides[provider],
    });
  }
  return map;
}

describe("Task 4: Smart Router, Precedence Matrix, Filters & Circuit Breaker", () => {
  beforeEach(async () => {
    clearHealthCacheForTest();
    await env.DB.prepare("DELETE FROM provider_health").run();
  });

  describe("1. Routing precedence and auth.allowedRoutes", () => {
    it("gives X-GW-Route precedence over body.model and OpenAI aliases", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-GW-Route": "auto:smart" },
      });
      const ctx = resolveRoutingContext(
        req,
        makeBody({ model: "gpt-4o-mini" }),
        makeAuth(),
        makeEnv(),
      );
      expect(ctx.routeMode).toBe("auto:smart");
      expect(ctx.explicitProvider).toBeUndefined();
      expect(ctx.explicitModel).toBeUndefined();
    });

    it("maps OpenAI aliases gpt-4o -> auto:smart and gpt-4o-mini / gpt-3.5-turbo -> auto:fastest", () => {
      const baseReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      expect(
        resolveRoutingContext(
          baseReq,
          makeBody({ model: "gpt-4o" }),
          makeAuth(),
          makeEnv(),
        ).routeMode,
      ).toBe("auto:smart");

      expect(
        resolveRoutingContext(
          baseReq,
          makeBody({ model: "gpt-4o-mini" }),
          makeAuth(),
          makeEnv(),
        ).routeMode,
      ).toBe("auto:fastest");

      expect(
        resolveRoutingContext(
          baseReq,
          makeBody({ model: "gpt-3.5-turbo" }),
          makeAuth(),
          makeEnv(),
        ).routeMode,
      ).toBe("auto:fastest");
    });

    it("parses <provider>:<model> into explicit mode and preserves colons inside model name", () => {
      const baseReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const groqCtx = resolveRoutingContext(
        baseReq,
        makeBody({ model: "groq:qwen/qwen3.8-27b" }),
        makeAuth(),
        makeEnv(),
      );
      expect(groqCtx.routeMode).toBe("explicit");
      expect(groqCtx.explicitProvider).toBe("groq");
      expect(groqCtx.explicitModel).toBe("qwen/qwen3.8-27b");

      const orCtx = resolveRoutingContext(
        baseReq,
        makeBody({ model: "openrouter:meta-llama/llama-3.3-70b-instruct:free" }),
        makeAuth(),
        makeEnv(),
      );
      expect(orCtx.routeMode).toBe("explicit");
      expect(orCtx.explicitProvider).toBe("openrouter");
      expect(orCtx.explicitModel).toBe(
        "meta-llama/llama-3.3-70b-instruct:free",
      );
    });

    it("falls back to env.DEFAULT_ROUTE_MODE (auto:fastest) when omitted", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const ctx = resolveRoutingContext(
        req,
        makeBody({ model: undefined }),
        makeAuth(),
        makeEnv({ DEFAULT_ROUTE_MODE: "auto:fastest" }),
      );
      expect(ctx.routeMode).toBe("auto:fastest");
    });

    it("does not match Object.prototype keys like constructor or toString as OpenAI aliases", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      for (const protoKey of ["constructor", "toString"]) {
        const ctx = resolveRoutingContext(
          req,
          makeBody({ model: protoKey }),
          makeAuth(),
          makeEnv({ DEFAULT_ROUTE_MODE: "auto:fastest" }),
        );
        expect(ctx.routeMode).toBe("auto:fastest");
        const candidates = selectCandidates(
          ctx,
          makeHealthMap(),
          makeEnv(),
          1796300000,
        );
        expect(candidates.length).toBeGreaterThan(0);
      }
    });

    it("enforces auth.allowedRoutes with 403 route_forbidden when non-empty", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-GW-Route": "auto:smart" },
      });
      const restrictedAuth = makeAuth({ allowedRoutes: ["auto:fastest"] });

      try {
        resolveRoutingContext(req, makeBody(), restrictedAuth, makeEnv());
        expect.unreachable("Expected 403 route_forbidden");
      } catch (err) {
        expect(err).toBeInstanceOf(GatewayError);
        const gwErr = err as GatewayError;
        expect(gwErr.status).toBe(403);
        expect(gwErr.code).toBe("route_forbidden");
      }
    });

    it("rejects invalid X-GW-Route, unknown auto: modes, unsupported explicit providers, and malformed explicit models", () => {
      const env = makeEnv();
      const auth = makeAuth();

      const invalidHeaderReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-GW-Route": "auto:nonexistent" },
      });
      expect(() =>
        resolveRoutingContext(invalidHeaderReq, makeBody(), auth, env),
      ).toThrowError(GatewayError);
      try {
        resolveRoutingContext(invalidHeaderReq, makeBody(), auth, env);
      } catch (err) {
        expect(err).toMatchObject({ status: 400, code: "invalid_request" });
      }

      const explicitMissingColonReq = new Request(
        "https://gw.test/v1/chat/completions",
        {
          method: "POST",
          headers: { "X-GW-Route": "explicit" },
        },
      );
      try {
        resolveRoutingContext(
          explicitMissingColonReq,
          makeBody({ model: "groq-only-no-colon" }),
          auth,
          env,
        );
        expect.unreachable("Expected 400 invalid_request");
      } catch (err) {
        expect(err).toMatchObject({ status: 400, code: "invalid_request" });
      }

      const plainReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });

      for (const badModel of [
        "auto:unknown",
        "auto:explicit",
        "unknown-provider:some-model",
        "groq:",
      ]) {
        try {
          resolveRoutingContext(
            plainReq,
            makeBody({ model: badModel }),
            auth,
            env,
          );
          expect.unreachable(`Expected 400 invalid_request for ${badModel}`);
        } catch (err) {
          expect(err).toBeInstanceOf(GatewayError);
          expect(err).toMatchObject({ status: 400, code: "invalid_request" });
        }
      }
    });
  });

  describe("2. Hard Eligibility Filters", () => {
    const nowSec = 1796300000;

    it("skips providers with unconfigured API keys or bindings", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const sparseEnv = makeEnv({
        GROQ_API_KEY: "",
        GEMINI_API_KEY: undefined,
        MISTRAL_API_KEY: "mis_only",
        SAMBANOVA_API_KEY: "",
        NVIDIA_NIM_API_KEY: "",
        OPENROUTER_API_KEY: "",
        AI: undefined,
      });
      const ctx = resolveRoutingContext(req, makeBody(), makeAuth(), sparseEnv);
      const candidates = selectCandidates(
        ctx,
        makeHealthMap({}, nowSec),
        sparseEnv,
        nowSec,
      );
      expect(candidates.map((c) => c.provider)).toEqual(["mistral"]);
      expect(candidates[0].model).toBe("mistral-small-latest");
    });

    it("removes gemini when X-Data-Privacy: strict or auth.privacyMode === strict", () => {
      const strictHeaderReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-Data-Privacy": "strict" },
      });
      const ctxHeader = resolveRoutingContext(
        strictHeaderReq,
        makeBody(),
        makeAuth({ privacyMode: "standard" }),
        makeEnv(),
      );
      expect(ctxHeader.privacyMode).toBe("strict");
      const candidatesHeader = selectCandidates(
        ctxHeader,
        makeHealthMap({}, nowSec),
        makeEnv(),
        nowSec,
      );
      expect(candidatesHeader.some((c) => c.provider === "gemini")).toBe(false);

      const standardReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const ctxTenant = resolveRoutingContext(
        standardReq,
        makeBody(),
        makeAuth({ privacyMode: "strict" }),
        makeEnv(),
      );
      expect(ctxTenant.privacyMode).toBe("strict");
      const candidatesTenant = selectCandidates(
        ctxTenant,
        makeHealthMap({}, nowSec),
        makeEnv(),
        nowSec,
      );
      expect(candidatesTenant.some((c) => c.provider === "gemini")).toBe(false);
    });

    it("removes nvidia-nim when X-Commercial-Safe: true or auth.tenantPlan === pro", () => {
      const commReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-Commercial-Safe": "true" },
      });
      const ctxHeader = resolveRoutingContext(
        commReq,
        makeBody(),
        makeAuth({ tenantPlan: "free" }),
        makeEnv(),
      );
      expect(ctxHeader.commercialSafe).toBe(true);
      expect(
        selectCandidates(
          ctxHeader,
          makeHealthMap({}, nowSec),
          makeEnv(),
          nowSec,
        ).some((c) => c.provider === "nvidia-nim"),
      ).toBe(false);

      const normalReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const ctxPro = resolveRoutingContext(
        normalReq,
        makeBody(),
        makeAuth({ tenantPlan: "pro" }),
        makeEnv(),
      );
      expect(ctxPro.commercialSafe).toBe(true);
      expect(
        selectCandidates(
          ctxPro,
          makeHealthMap({}, nowSec),
          makeEnv(),
          nowSec,
        ).some((c) => c.provider === "nvidia-nim"),
      ).toBe(false);
    });

    it("removes groq when estimated input tokens > 6000 (8k TPM guard)", () => {
      // > 6000 tokens at ~3.2 chars/token => > 19200 chars
      const hugeText = "a".repeat(20000);
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const ctx = resolveRoutingContext(
        req,
        makeBody({ messages: [{ role: "user", content: hugeText }] }),
        makeAuth(),
        makeEnv(),
      );
      expect(ctx.estInputTokens).toBeGreaterThan(6000);
      const candidates = selectCandidates(
        ctx,
        makeHealthMap({}, nowSec),
        makeEnv(),
        nowSec,
      );
      expect(candidates.some((c) => c.provider === "groq")).toBe(false);
    });

    it("emits at most 1 candidate when X-GW-No-Fallback: true with explicit route", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-GW-No-Fallback": "true" },
      });
      const ctx = resolveRoutingContext(
        req,
        makeBody({ model: "mistral:mistral-large-latest" }),
        makeAuth(),
        makeEnv(),
      );
      const candidates = selectCandidates(
        ctx,
        makeHealthMap({}, nowSec),
        makeEnv(),
        nowSec,
      );
      expect(candidates).toHaveLength(1);
      expect(candidates[0].provider).toBe("mistral");
      expect(candidates[0].model).toBe("mistral-large-latest");

      // If explicit provider is OPEN, noFallback returns 0 candidates
      const openHealth = makeHealthMap(
        {
          mistral: {
            circuit_state: "OPEN",
            cooldown_until: nowSec + 45,
          },
        },
        nowSec,
      );
      expect(
        selectCandidates(ctx, openHealth, makeEnv(), nowSec),
      ).toHaveLength(0);
    });

    it("allows explicit workers-ai:<model> when AI binding exists without CF_WORKERS_AI_CHAT_MODEL, while keeping auto modes gated on default model", () => {
      const envNoDefault = makeEnv({
        CF_WORKERS_AI_CHAT_MODEL: "",
        AI: {} as Ai,
      });

      const explicitReq = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-GW-No-Fallback": "true" },
      });
      const explicitCtx = resolveRoutingContext(
        explicitReq,
        makeBody({ model: "workers-ai:@cf/meta/llama-3.1-8b-instruct" }),
        makeAuth(),
        envNoDefault,
      );
      const explicitCandidates = selectCandidates(
        explicitCtx,
        makeHealthMap({}, nowSec),
        envNoDefault,
        nowSec,
      );
      expect(explicitCandidates).toHaveLength(1);
      expect(explicitCandidates[0]).toMatchObject({
        provider: "workers-ai",
        model: "@cf/meta/llama-3.1-8b-instruct",
      });

      const autoCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({ model: "auto:fastest" }),
        makeAuth(),
        envNoDefault,
      );
      const autoCandidates = selectCandidates(
        autoCtx,
        makeHealthMap({}, nowSec),
        envNoDefault,
        nowSec,
      );
      expect(autoCandidates.some((c) => c.provider === "workers-ai")).toBe(
        false,
      );
    });
  });

  describe("3. Scoring, late-2026 default chains, and auto:quota", () => {
    const nowSec = 1796300000;

    it("produces the late-2026 default chains and models in healthy initial state", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const fullEnv = makeEnv();
      const health = makeHealthMap({}, nowSec);

      const fastestCtx = resolveRoutingContext(
        req,
        makeBody({ model: "auto:fastest" }),
        makeAuth(),
        fullEnv,
      );
      const fastest = selectCandidates(fastestCtx, health, fullEnv, nowSec);
      expect(fastest.map((c) => c.provider)).toEqual([
        "groq",
        "mistral",
        "gemini",
        "nvidia-nim",
        "workers-ai",
        "openrouter",
      ]);
      expect(fastest[0].model).toBe("openai/gpt-oss-20b");

      const smartShortCtx = resolveRoutingContext(
        req,
        makeBody({ model: "auto:smart" }),
        makeAuth(),
        fullEnv,
      );
      const smartShort = selectCandidates(
        smartShortCtx,
        health,
        fullEnv,
        nowSec,
      );
      expect(smartShort[0]).toMatchObject({
        provider: "groq",
        model: "qwen/qwen3.8-27b",
      });
      expect(smartShort.map((c) => c.provider)).toContain("sambanova");
      expect(smartShort.find((c) => c.provider === "sambanova")?.model).toBe(
        "openai/gpt-oss-120b",
      );
      expect(smartShort.find((c) => c.provider === "gemini")?.model).toBe(
        "gemini-3.5-flash-lite",
      );
      expect(smartShort.find((c) => c.provider === "nvidia-nim")?.model).toBe(
        "qwen/qwen3.5-9b",
      );
      expect(smartShort.find((c) => c.provider === "openrouter")?.model).toBe(
        "openrouter/free",
      );
    });

    it("orders candidates by 0.65 * (ewma_ttft_ms / 1000) + 0.35 * (daily_requests / soft_daily_cap)", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-GW-Route": "auto:fastest" },
      });
      const subEnv = makeEnv({
        SAMBANOVA_API_KEY: "",
        NVIDIA_NIM_API_KEY: "",
        OPENROUTER_API_KEY: "",
        AI: undefined,
      });

      // groq: 0.65*(1200/1000) + 0.35*(450/900) = 0.78 + 0.175 = 0.955
      // gemini: 0.65*(400/1000) + 0.35*(80/800) = 0.26 + 0.035 = 0.295
      // mistral: 0.65*(600/1000) + 0.35*(400/800) = 0.39 + 0.175 = 0.565
      const health = makeHealthMap(
        {
          groq: { ewma_ttft_ms: 1200, daily_requests: 450 },
          gemini: { ewma_ttft_ms: 400, daily_requests: 80 },
          mistral: { ewma_ttft_ms: 600, daily_requests: 400 },
        },
        nowSec,
      );

      const ctx = resolveRoutingContext(req, makeBody(), makeAuth(), subEnv);
      const candidates = selectCandidates(ctx, health, subEnv, nowSec);
      expect(candidates.map((c) => c.provider)).toEqual([
        "gemini",
        "mistral",
        "groq",
      ]);
      expect(candidates[0].score).toBeCloseTo(0.295, 6);
      expect(candidates[1].score).toBeCloseTo(0.565, 6);
      expect(candidates[2].score).toBeCloseTo(0.955, 6);
    });

    it("sorts auto:quota ascending by daily_requests / soft_daily_cap with score tie-break", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
        headers: { "X-GW-Route": "auto:quota" },
      });
      const quotaEnv = makeEnv({
        NVIDIA_NIM_API_KEY: "",
        AI: undefined,
      });

      // groq: 450/900 = 0.50
      // gemini: 160/800 = 0.20
      // mistral: 160/800 = 0.20 (tie on ratio -> lower ewma_ttft_ms wins!)
      // sambanova: 15/18 = 0.8333
      // openrouter: 4/45 = 0.0888
      const health = makeHealthMap(
        {
          groq: { ewma_ttft_ms: 150, daily_requests: 450 },
          gemini: { ewma_ttft_ms: 600, daily_requests: 160 },
          mistral: { ewma_ttft_ms: 300, daily_requests: 160 },
          sambanova: { ewma_ttft_ms: 200, daily_requests: 15 },
          openrouter: { ewma_ttft_ms: 900, daily_requests: 4 },
        },
        nowSec,
      );

      const ctx = resolveRoutingContext(req, makeBody(), makeAuth(), quotaEnv);
      const candidates = selectCandidates(ctx, health, quotaEnv, nowSec);
      expect(candidates.map((c) => c.provider)).toEqual([
        "openrouter",
        "mistral",
        "gemini",
        "groq",
        "sambanova",
      ]);
    });

    it("handles auto:smart >4000 tokens, auto:distilled student tier, optional cerebras-opt, and env model overrides", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const richEnv = makeEnv({
        CEREBRAS_API_KEY: "cer_test",
        CF_BYO_LORA_ID: "lora_v1",
        MODAL_VLLM_BASE_URL: "https://modal.example.com",
        GROQ_FAST_MODEL: "custom/groq-fast",
        GROQ_MODEL: "custom/groq-smart",
      });
      const health = makeHealthMap({}, nowSec);

      const fastest = selectCandidates(
        resolveRoutingContext(
          req,
          makeBody({ model: "auto:fastest" }),
          makeAuth(),
          richEnv,
        ),
        health,
        richEnv,
        nowSec,
      );
      expect(fastest.slice(0, 3).map((c) => c.provider)).toEqual([
        "groq",
        "cerebras-opt",
        "cf-byo-lora",
      ]);
      expect(fastest[0].model).toBe("custom/groq-fast");
      expect(fastest[1].model).toBe("qwen-3.8-27b");
      expect(fastest[2].model).toBe("@cf/mistral/mistral-7b-instruct-v0.2-lora");

      // > 4000 tokens (but <= 6000) in auto:smart prioritizes gemini -> mistral -> sambanova
      const mediumText = "x".repeat(14000); // ~4375 tokens
      const smartLongCtx = resolveRoutingContext(
        req,
        makeBody({
          model: "auto:smart",
          messages: [{ role: "user", content: mediumText }],
        }),
        makeAuth(),
        richEnv,
      );
      expect(smartLongCtx.estInputTokens).toBeGreaterThan(4000);
      expect(smartLongCtx.estInputTokens).toBeLessThanOrEqual(6000);
      const smartLong = selectCandidates(smartLongCtx, health, richEnv, nowSec);
      expect(smartLong.slice(0, 3).map((c) => c.provider)).toEqual([
        "gemini",
        "mistral",
        "sambanova",
      ]);
      expect(smartLong.find((c) => c.provider === "groq")?.model).toBe(
        "custom/groq-smart",
      );

      // auto:distilled prioritizes cf-byo-lora -> modal-vllm -> teacher fallbacks
      const distilled = selectCandidates(
        resolveRoutingContext(
          req,
          makeBody({ model: "auto:distilled" }),
          makeAuth(),
          richEnv,
        ),
        health,
        richEnv,
        nowSec,
      );
      expect(distilled.slice(0, 4).map((c) => c.provider)).toEqual([
        "cf-byo-lora",
        "modal-vllm",
        "groq",
        "gemini",
      ]);
      expect(distilled[1].model).toBe("default");
    });

    it("uses MODAL_VLLM_LORA_NAME when set and falls back to default when unset across auto:distilled and auto:quota", () => {
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const unsetEnv = makeEnv({
        MODAL_VLLM_BASE_URL: "https://modal.example.com",
        MODAL_VLLM_LORA_NAME: undefined,
      });
      const blankEnv = makeEnv({
        MODAL_VLLM_BASE_URL: "https://modal.example.com",
        MODAL_VLLM_LORA_NAME: "   ",
      });
      const loraEnv = makeEnv({
        MODAL_VLLM_BASE_URL: "https://modal.example.com",
        MODAL_VLLM_LORA_NAME: " qwen35-4b-bf16-dpo ",
      });
      const health = makeHealthMap(
        {
          groq: { daily_requests: 10 },
          gemini: { daily_requests: 10 },
          mistral: { daily_requests: 10 },
          sambanova: { daily_requests: 10 },
          "nvidia-nim": { daily_requests: 10 },
          openrouter: { daily_requests: 10 },
          "workers-ai": { daily_requests: 10 },
          "modal-vllm": { daily_requests: 0 },
        },
        nowSec,
      );

      for (const mode of ["auto:distilled", "auto:quota"] as const) {
        expect(defaultModelForProvider("modal-vllm", mode, unsetEnv)).toBe(
          "default",
        );
        expect(defaultModelForProvider("modal-vllm", mode, blankEnv)).toBe(
          "default",
        );
        expect(defaultModelForProvider("modal-vllm", mode, loraEnv)).toBe(
          "qwen35-4b-bf16-dpo",
        );

        const unsetCandidates = selectCandidates(
          resolveRoutingContext(
            req,
            makeBody({ model: mode }),
            makeAuth(),
            unsetEnv,
          ),
          health,
          unsetEnv,
          nowSec,
        );
        expect(
          unsetCandidates.find((c) => c.provider === "modal-vllm")?.model,
        ).toBe("default");

        const loraCandidates = selectCandidates(
          resolveRoutingContext(
            req,
            makeBody({ model: mode }),
            makeAuth(),
            loraEnv,
          ),
          health,
          loraEnv,
          nowSec,
        );
        expect(
          loraCandidates.find((c) => c.provider === "modal-vllm")?.model,
        ).toBe("qwen35-4b-bf16-dpo");
      }
    });
  });

  describe("4. Circuit Breaker state machine and 15s isolate cache", () => {
    it("transitions CLOSED -> OPEN after 3 failures, blocks until cooldown, doubles on HALF_OPEN failure up to 300s, and resets on success", async () => {
      const t0 = 1796300000;

      // 2 failures stay CLOSED
      await recordProviderOutcome(env.DB, "groq", false, null, "503", null, t0);
      await recordProviderOutcome(
        env.DB,
        "groq",
        false,
        null,
        "timeout",
        null,
        t0 + 1,
      );
      let health = await loadProviderHealth(env.DB, t0 + 1);
      expect(health.get("groq")?.circuit_state).toBe("CLOSED");
      expect(health.get("groq")?.consecutive_failures).toBe(2);

      // 3rd failure with Retry-After=75 opens circuit with cooldown = max(60, 75) = 75s
      await recordProviderOutcome(
        env.DB,
        "groq",
        false,
        null,
        "429",
        75,
        t0 + 2,
      );
      // Immediate read in same isolate MUST see OPEN without waiting 15s cache expiry
      health = await loadProviderHealth(env.DB, t0 + 3);
      expect(health.get("groq")?.circuit_state).toBe("OPEN");
      expect(health.get("groq")?.cooldown_until).toBe(t0 + 2 + 75);

      // Blocked before cooldown_until
      const req = new Request("https://gw.test/v1/chat/completions", {
        method: "POST",
      });
      const ctx = resolveRoutingContext(req, makeBody(), makeAuth(), makeEnv());
      const beforeCooldown = selectCandidates(ctx, health, makeEnv(), t0 + 76);
      expect(beforeCooldown.some((c) => c.provider === "groq")).toBe(false);

      // At cooldown_until -> HALF_OPEN allows selection
      const tHalf1 = t0 + 2 + 75;
      const healthHalf1 = await loadProviderHealth(env.DB, tHalf1);
      expect(healthHalf1.get("groq")?.circuit_state).toBe("HALF_OPEN");
      const duringHalf = selectCandidates(
        ctx,
        healthHalf1,
        makeEnv(),
        tHalf1,
      );
      expect(duringHalf.some((c) => c.provider === "groq")).toBe(true);

      // Failure in HALF_OPEN doubles previous cooldown (75 * 2 = 150s)
      await recordProviderOutcome(
        env.DB,
        "groq",
        false,
        null,
        "502",
        null,
        tHalf1,
      );
      health = await loadProviderHealth(env.DB, tHalf1 + 1);
      expect(health.get("groq")?.circuit_state).toBe("OPEN");
      expect(health.get("groq")?.cooldown_until).toBe(tHalf1 + 150);

      // Another HALF_OPEN failure doubles 150 -> 300s (capped at 300s)
      const tHalf2 = tHalf1 + 150;
      await recordProviderOutcome(
        env.DB,
        "groq",
        false,
        null,
        "502",
        null,
        tHalf2,
      );
      health = await loadProviderHealth(env.DB, tHalf2 + 1);
      expect(health.get("groq")?.cooldown_until).toBe(tHalf2 + 300);

      // Another HALF_OPEN failure stays capped at 300s
      const tHalf3 = tHalf2 + 300;
      await recordProviderOutcome(
        env.DB,
        "groq",
        false,
        null,
        "502",
        null,
        tHalf3,
      );
      health = await loadProviderHealth(env.DB, tHalf3 + 1);
      expect(health.get("groq")?.cooldown_until).toBe(tHalf3 + 300);

      // Recovery on success in HALF_OPEN resets failures and updates EWMA (0.25*ttft + 0.75*old)
      const tRecover = tHalf3 + 300;
      await recordProviderOutcome(
        env.DB,
        "groq",
        true,
        200,
        null,
        null,
        tRecover,
      );
      health = await loadProviderHealth(env.DB, tRecover + 1);
      const groq = health.get("groq");
      expect(groq?.circuit_state).toBe("CLOSED");
      expect(groq?.consecutive_failures).toBe(0);
      expect(groq?.cooldown_until).toBe(0);
      expect(groq?.last_error_code).toBeNull();
      // 0.25 * 200 + 0.75 * 500 = 50 + 375 = 425
      expect(groq?.ewma_ttft_ms).toBeCloseTo(425, 6);
    });

    it("caches health in-isolate for < 15s and resets daily counters on UTC day rollover", async () => {
      const day1 = Math.floor(Date.parse("2026-12-03T23:59:50Z") / 1000);
      await recordProviderOutcome(env.DB, "mistral", true, 300, null, null, day1);

      const prepareSpy = vi.spyOn(env.DB, "prepare");
      await loadProviderHealth(env.DB, day1);
      expect(prepareSpy).toHaveBeenCalledTimes(1);

      // Within 15s -> cache hit (0 extra D1 queries)
      await loadProviderHealth(env.DB, day1 + 5);
      expect(prepareSpy).toHaveBeenCalledTimes(1);

      // Across UTC midnight (even within 15s) -> daily_requests resets to 0
      const day2 = day1 + 12; // 2026-12-04T00:00:02Z
      const rolled = await loadProviderHealth(env.DB, day2);
      expect(rolled.get("mistral")?.daily_requests).toBe(0);
      expect(rolled.get("mistral")?.daily_tokens).toBe(0);
      expect(rolled.get("mistral")?.quota_day).toBe("2026-12-04");
      expect(prepareSpy).toHaveBeenCalledTimes(1);

      // At >= 15s -> cache expires and refreshes from D1
      await loadProviderHealth(env.DB, day1 + 15);
      expect(prepareSpy).toHaveBeenCalledTimes(2);

      prepareSpy.mockRestore();
    });

    it("preserves active 300s OPEN cooldown_until and cooldown_until - updated_at on repeat failures while OPEN", async () => {
      const t0 = 1796300000;
      const quotaDay = new Date(t0 * 1000).toISOString().slice(0, 10);

      // Seed provider in OPEN state with 300s backoff (cooldown_until - updated_at = 300)
      await env.DB.prepare(
        `INSERT INTO provider_health (
           provider, circuit_state, ewma_ttft_ms, consecutive_failures,
           cooldown_until, daily_requests, daily_tokens, quota_day, last_error_code, updated_at
         ) VALUES ('gemini', 'OPEN', 400, 5, ?1, 10, 100, ?2, 'http_502', ?3)`,
      )
        .bind(t0 + 300, quotaDay, t0)
        .run();

      // Concurrent/in-flight failure arrives 10s into the 300s OPEN cooldown with no Retry-After (default 60s)
      await recordProviderOutcome(
        env.DB,
        "gemini",
        false,
        null,
        "http_503",
        null,
        t0 + 10,
      );

      const afterRepeat = await env.DB.prepare(
        "SELECT circuit_state, consecutive_failures, cooldown_until, updated_at, last_error_code FROM provider_health WHERE provider = 'gemini'",
      ).first<{
        circuit_state: string;
        consecutive_failures: number;
        cooldown_until: number;
        updated_at: number;
        last_error_code: string | null;
      }>();

      expect(afterRepeat).toEqual({
        circuit_state: "OPEN",
        consecutive_failures: 6,
        cooldown_until: t0 + 300,
        updated_at: t0,
        last_error_code: "http_503",
      });
      expect(afterRepeat!.cooldown_until - afterRepeat!.updated_at).toBe(300);

      // Subsequent HALF_OPEN failure at t0 + 300 keeps full 300s backoff instead of collapsing to 120s
      await recordProviderOutcome(
        env.DB,
        "gemini",
        false,
        null,
        "http_502",
        null,
        t0 + 300,
      );
      const afterHalfOpenFail = await loadProviderHealth(env.DB, t0 + 301);
      expect(afterHalfOpenFail.get("gemini")?.cooldown_until).toBe(
        t0 + 300 + 300,
      );
    });

    it("opens persistent billing/auth errors (http_402/http_401) directly to 300s cooldown while keeping transient 60s default", async () => {
      const t0 = 1796400000;
      for (let i = 0; i < 3; i++) {
        await recordProviderOutcome(
          env.DB,
          "custom-openai",
          false,
          null,
          "http_402",
          null,
          t0 + i,
        );
      }
      for (let i = 0; i < 3; i++) {
        await recordProviderOutcome(
          env.DB,
          "openrouter",
          false,
          null,
          "http_401",
          null,
          t0 + i,
        );
      }
      for (let i = 0; i < 3; i++) {
        await recordProviderOutcome(
          env.DB,
          "groq",
          false,
          null,
          "rate_limited",
          null,
          t0 + i,
        );
      }

      const health = await loadProviderHealth(env.DB, t0 + 5);
      expect(health.get("custom-openai")?.circuit_state).toBe("OPEN");
      expect(health.get("custom-openai")?.cooldown_until).toBe(t0 + 2 + 300);
      expect(health.get("openrouter")?.circuit_state).toBe("OPEN");
      expect(health.get("openrouter")?.cooldown_until).toBe(t0 + 2 + 300);
      expect(health.get("groq")?.circuit_state).toBe("OPEN");
      expect(health.get("groq")?.cooldown_until).toBe(t0 + 2 + 60);
    });

    it("atomically increments daily_requests + daily_tokens concurrently and prevents day1 stragglers from regressing day2", async () => {
      const day1Late = Math.floor(Date.parse("2026-12-03T23:59:59Z") / 1000);
      const day2Early = Math.floor(Date.parse("2026-12-04T00:00:02Z") / 1000);

      // Concurrent successes on day2 atomically sum all requests and tokens
      await Promise.all([
        recordProviderOutcome(env.DB, "mistral", true, 120, null, null, day2Early, 30),
        recordProviderOutcome(env.DB, "mistral", true, 140, null, null, day2Early, 45),
        recordProviderOutcome(env.DB, "mistral", true, 160, null, null, day2Early, 25),
      ]);

      // In-flight straggler from 23:59:59Z finishes after day2 row exists -> must NOT reset day2 counters
      await recordProviderOutcome(env.DB, "mistral", true, 200, null, null, day1Late, 500);

      const mistralRow = await env.DB.prepare(
        "SELECT daily_requests, daily_tokens, quota_day FROM provider_health WHERE provider = 'mistral'",
      ).first<{ daily_requests: number; daily_tokens: number; quota_day: string }>();

      expect(mistralRow).toEqual({
        daily_requests: 3,
        daily_tokens: 100,
        quota_day: "2026-12-04",
      });
    });

    it("keeps Tier-1 fallback providers below untouched Tier-0 primary teachers and rejects non-string body.model with 400", () => {
      const nowSec = 1796300000;
      const fullEnv = makeEnv();
      const health = makeHealthMap(
        {
          "workers-ai": { ewma_ttft_ms: 200, daily_requests: 2 },
          sambanova: { ewma_ttft_ms: 150, daily_requests: 1 },
        },
        nowSec,
      );

      const fastest = selectCandidates(
        resolveRoutingContext(
          new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
          makeBody({ model: "auto:fastest" }),
          makeAuth(),
          fullEnv,
        ),
        health,
        fullEnv,
        nowSec,
      );
      const groqIdx = fastest.findIndex((c) => c.provider === "groq");
      const workersAiIdx = fastest.findIndex((c) => c.provider === "workers-ai");
      expect(groqIdx).toBe(0);
      expect(workersAiIdx).toBeGreaterThan(groqIdx);

      try {
        resolveRoutingContext(
          new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
          makeBody({ model: 123 as unknown as string }),
          makeAuth(),
          fullEnv,
        );
        expect.unreachable("Expected 400 invalid_request for numeric body.model");
      } catch (err) {
        expect(err).toMatchObject({ status: 400, code: "invalid_request" });
      }
    });

    it("skips custom-openai when unset and routes when CUSTOM_OPENAI_* env vars are configured", () => {
      const nowSec = 1796300000;
      const customEnv = makeEnv({
        GROQ_API_KEY: "",
        GEMINI_API_KEY: "",
        MISTRAL_API_KEY: "",
        SAMBANOVA_API_KEY: "",
        NVIDIA_NIM_API_KEY: "",
        OPENROUTER_API_KEY: "",
        AI: undefined,
        CUSTOM_OPENAI_BASE_URL: "https://api.vilao.ai/v1",
        CUSTOM_OPENAI_API_KEY: "sk-test-custom",
        CUSTOM_OPENAI_MODEL: "jpt/gpt-5.6-luna",
      });

      const autoCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({ model: "auto:fastest" }),
        makeAuth(),
        customEnv,
      );
      const selected = selectCandidates(
        autoCtx,
        makeHealthMap({}, nowSec),
        customEnv,
        nowSec,
      );
      expect(selected).toHaveLength(1);
      expect(selected[0]).toMatchObject({
        provider: "custom-openai",
        model: "jpt/gpt-5.6-luna",
      });

      // When Tier-0 providers (groq/gemini) are configured, custom-openai stays Tier-1 even with lower EWMA,
      // and is omitted from auto:quota rotation.
      const tierCustomEnv = makeEnv({
        CUSTOM_OPENAI_BASE_URL: "https://api.vilao.ai/v1",
        CUSTOM_OPENAI_API_KEY: "sk-test-custom",
        CUSTOM_OPENAI_MODEL: "jpt/gpt-5.6-luna",
      });
      const customTierHealth = makeHealthMap(
        {
          groq: { ewma_ttft_ms: 500 },
          gemini: { ewma_ttft_ms: 500 },
          "custom-openai": { ewma_ttft_ms: 80 },
        },
        nowSec,
      );
      for (const mode of ["auto:fastest", "auto:smart"] as const) {
        const rankedCustom = selectCandidates(
          resolveRoutingContext(
            new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
            makeBody({ model: mode }),
            makeAuth(),
            tierCustomEnv,
          ),
          customTierHealth,
          tierCustomEnv,
          nowSec,
        );
        const groqIdx = rankedCustom.findIndex((c) => c.provider === "groq");
        const geminiIdx = rankedCustom.findIndex((c) => c.provider === "gemini");
        const customIdx = rankedCustom.findIndex((c) => c.provider === "custom-openai");
        expect(customIdx).toBeGreaterThan(groqIdx);
        expect(customIdx).toBeGreaterThan(geminiIdx);
      }

      const customQuotaProviders = selectCandidates(
        resolveRoutingContext(
          new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
          makeBody({ model: "auto:quota" }),
          makeAuth(),
          tierCustomEnv,
        ),
        makeHealthMap({}, nowSec),
        tierCustomEnv,
        nowSec,
      ).map((c) => c.provider);
      expect(customQuotaProviders).not.toContain("custom-openai");
    });

    it("skips proxyllm when unset, keeps it Tier-1 below groq/gemini, and routes explicit proxyllm:claude-sonnet-5-5", () => {
      const nowSec = 1796300000;

      // Without PROXYLLM_API_KEY, proxyllm is skipped even if PROXYLLM_BASE_URL & PROXYLLM_MODEL are set
      const unconfiguredEnv = makeEnv({
        PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1",
        PROXYLLM_MODEL: "claude-sonnet-5-5",
      });
      const autoSmartCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({ model: "auto:smart" }),
        makeAuth(),
        unconfiguredEnv,
      );
      expect(
        selectCandidates(
          autoSmartCtx,
          makeHealthMap({}, nowSec),
          unconfiguredEnv,
          nowSec,
        ).some((c) => c.provider === "proxyllm"),
      ).toBe(false);

      // Configured proxyllm stays Tier-1 below Tier-0 groq/gemini even with faster EWMA
      const configuredEnv = makeEnv({
        PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1",
        PROXYLLM_API_KEY: "pxy_test_key",
        PROXYLLM_MODEL: "claude-sonnet-5-5",
      });
      const tierHealth = makeHealthMap(
        {
          groq: { ewma_ttft_ms: 500 },
          gemini: { ewma_ttft_ms: 500 },
          proxyllm: { ewma_ttft_ms: 80 },
        },
        nowSec,
      );
      const ranked = selectCandidates(
        autoSmartCtx,
        tierHealth,
        configuredEnv,
        nowSec,
      );
      const groqIdx = ranked.findIndex((c) => c.provider === "groq");
      const geminiIdx = ranked.findIndex((c) => c.provider === "gemini");
      const proxyIdx = ranked.findIndex((c) => c.provider === "proxyllm");
      expect(groqIdx).toBeGreaterThanOrEqual(0);
      expect(geminiIdx).toBeGreaterThanOrEqual(0);
      expect(proxyIdx).toBeGreaterThan(groqIdx);
      expect(proxyIdx).toBeGreaterThan(geminiIdx);
      expect(ranked[proxyIdx].model).toBe("claude-sonnet-5-5");

      // Explicit proxyllm:claude-sonnet-5-5 works even if PROXYLLM_MODEL is omitted
      const explicitOnlyEnv = makeEnv({
        GROQ_API_KEY: "",
        GEMINI_API_KEY: "",
        MISTRAL_API_KEY: "",
        SAMBANOVA_API_KEY: "",
        NVIDIA_NIM_API_KEY: "",
        OPENROUTER_API_KEY: "",
        AI: undefined,
        PROXYLLM_BASE_URL: "https://api.proxyllm.eu/v1",
        PROXYLLM_API_KEY: "pxy_test_key",
      });
      const explicitCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", {
          method: "POST",
          headers: { "X-GW-No-Fallback": "true" },
        }),
        makeBody({ model: "proxyllm:claude-sonnet-5-5" }),
        makeAuth(),
        explicitOnlyEnv,
      );
      const explicitCandidates = selectCandidates(
        explicitCtx,
        makeHealthMap({}, nowSec),
        explicitOnlyEnv,
        nowSec,
      );
      expect(explicitCandidates).toHaveLength(1);
      expect(explicitCandidates[0]).toMatchObject({
        provider: "proxyllm",
        model: "claude-sonnet-5-5",
      });

      // proxyllm is omitted from auto:quota rotation (stays Tier-1 fallback / explicit),
      // and workers-ai is filtered out when response_format or tools are present.
      const structuredQuotaCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", {
          method: "POST",
        }),
        makeBody({
          model: "auto:quota",
          response_format: {
            type: "json_schema",
            json_schema: { name: "test", schema: { type: "object" } },
          },
        }),
        makeAuth(),
        configuredEnv,
      );
      const structuredQuotaProviders = selectCandidates(
        structuredQuotaCtx,
        makeHealthMap({}, nowSec),
        configuredEnv,
        nowSec,
      ).map((c) => c.provider);
      expect(structuredQuotaProviders).not.toContain("workers-ai");
      expect(structuredQuotaProviders).not.toContain("proxyllm");

      const toolsFastestCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", {
          method: "POST",
        }),
        makeBody({
          model: "auto:fastest",
          tools: [{ type: "function", function: { name: "get_weather" } }],
        }),
        makeAuth(),
        configuredEnv,
      );
      const toolsFastestProviders = selectCandidates(
        toolsFastestCtx,
        makeHealthMap({}, nowSec),
        configuredEnv,
        nowSec,
      ).map((c) => c.provider);
      expect(toolsFastestProviders).not.toContain("workers-ai");

      // Plain text auto:quota still permits workers-ai, and explicit workers-ai still works.
      const plainQuotaProviders = selectCandidates(
        resolveRoutingContext(
          new Request("https://gw.test/v1/chat/completions", {
            method: "POST",
          }),
          makeBody({ model: "auto:quota" }),
          makeAuth(),
          configuredEnv,
        ),
        makeHealthMap({}, nowSec),
        configuredEnv,
        nowSec,
      ).map((c) => c.provider);
      expect(plainQuotaProviders).toContain("workers-ai");
      expect(plainQuotaProviders).not.toContain("proxyllm");

      // Explicit proxyllm:<other-model> must be rejected to enforce exclusive claude-sonnet-5-5 pin
      expect(() =>
        resolveRoutingContext(
          new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
          makeBody({ model: "proxyllm:gpt-5" }),
          makeAuth(),
          explicitOnlyEnv,
        ),
      ).toThrowError(GatewayError);
      try {
        resolveRoutingContext(
          new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
          makeBody({ model: "proxyllm:gpt-5" }),
          makeAuth(),
          explicitOnlyEnv,
        );
      } catch (err) {
        expect(err).toMatchObject({ status: 400, code: "invalid_request" });
      }
    });

    it("skips cf-byo-lora when tools are present on auto:distilled/auto:fastest while allowing it for json_extract auto:distilled", () => {
      const nowSec = 1796300000;
      const loraEnv = makeEnv({
        AI: {} as Ai,
        CF_BYO_LORA_ID: "lora_distilled_v1",
        CF_BYO_LORA_MODEL: "@cf/mistral/mistral-7b-instruct-v0.2-lora",
      });

      const toolsDistilledCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({
          model: "auto:distilled",
          tools: [{ type: "function", function: { name: "get_weather" } }],
        }),
        makeAuth(),
        loraEnv,
      );
      expect(toolsDistilledCtx.requiresTools).toBe(true);
      const toolsDistilledProviders = selectCandidates(
        toolsDistilledCtx,
        makeHealthMap({}, nowSec),
        loraEnv,
        nowSec,
      ).map((c) => c.provider);
      expect(toolsDistilledProviders).not.toContain("cf-byo-lora");
      expect(toolsDistilledProviders).not.toContain("workers-ai");

      const toolsFastestCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({
          model: "auto:fastest",
          tools: [{ type: "function", function: { name: "get_weather" } }],
        }),
        makeAuth(),
        loraEnv,
      );
      const toolsFastestProviders = selectCandidates(
        toolsFastestCtx,
        makeHealthMap({}, nowSec),
        loraEnv,
        nowSec,
      ).map((c) => c.provider);
      expect(toolsFastestProviders).not.toContain("cf-byo-lora");

      const jsonDistilledCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({
          model: "auto:distilled",
          response_format: {
            type: "json_schema",
            json_schema: { name: "extract", schema: { type: "object" } },
          },
        }),
        makeAuth(),
        loraEnv,
      );
      expect(jsonDistilledCtx.requiresTools).toBe(false);
      expect(jsonDistilledCtx.requiresStructuredOrTools).toBe(true);
      const jsonDistilledProviders = selectCandidates(
        jsonDistilledCtx,
        makeHealthMap({}, nowSec),
        loraEnv,
        nowSec,
      ).map((c) => c.provider);
      expect(jsonDistilledProviders[0]).toBe("cf-byo-lora");

      // Teacher routes (auto:fastest, auto:quota, auto:smart) must NOT route json_schema
      // requests to cf-byo-lora because invokeWorkersAi strips response_format.
      for (const teacherMode of ["auto:fastest", "auto:quota", "auto:smart"] as const) {
        const jsonTeacherCtx = resolveRoutingContext(
          new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
          makeBody({
            model: teacherMode,
            response_format: {
              type: "json_schema",
              json_schema: { name: "extract", schema: { type: "object" } },
            },
          }),
          makeAuth(),
          loraEnv,
        );
        const jsonTeacherProviders = selectCandidates(
          jsonTeacherCtx,
          makeHealthMap({}, nowSec),
          loraEnv,
          nowSec,
        ).map((c) => c.provider);
        expect(jsonTeacherProviders).not.toContain("cf-byo-lora");
        expect(jsonTeacherProviders).not.toContain("workers-ai");
      }
    });

    it("[I-2] treats response_format.type === 'text' as non-structured and rejects cf-byo-lora / workers-ai canary eligibility on tools/structured requests", () => {
      const nowSec = 1796300000;
      const fullEnv = makeEnv({
        AI: {} as Ai,
        CF_BYO_LORA_ID: "lora_distilled_v1",
        CF_WORKERS_AI_CHAT_MODEL: "@cf/meta/llama-3.1-8b-instruct",
      });
      const health = makeHealthMap({}, nowSec);

      // response_format: { type: "text" } is non-structured -> workers-ai stays eligible
      const textRfCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({
          model: "auto:quota",
          response_format: { type: "text" },
        }),
        makeAuth(),
        fullEnv,
      );
      expect(textRfCtx.requiresStructuredOrTools).toBe(false);
      expect(textRfCtx.requiresTools).toBe(false);
      const textQuotaProviders = selectCandidates(
        textRfCtx,
        health,
        fullEnv,
        nowSec,
      ).map((c) => c.provider);
      expect(textQuotaProviders).toContain("workers-ai");
      expect(
        isProviderEligible("workers-ai", textRfCtx, health, fullEnv, nowSec, true, true),
      ).toBe(true);

      // tools request -> cf-byo-lora and workers-ai rejected when forCanary=true, while explicit (forCanary=false) remains allowed
      const toolsCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({
          model: "auto:fastest",
          tools: [{ type: "function", function: { name: "get_weather" } }],
        }),
        makeAuth(),
        fullEnv,
      );
      expect(toolsCtx.requiresTools).toBe(true);
      expect(
        isProviderEligible("cf-byo-lora", toolsCtx, health, fullEnv, nowSec, true, true),
      ).toBe(false);
      expect(
        isProviderEligible("workers-ai", toolsCtx, health, fullEnv, nowSec, true, true),
      ).toBe(false);
      expect(
        isProviderEligible("cf-byo-lora", toolsCtx, health, fullEnv, nowSec, true, false),
      ).toBe(true);

      // json_schema request -> cf-byo-lora canary allowed (json_extract), workers-ai canary rejected
      const jsonCtx = resolveRoutingContext(
        new Request("https://gw.test/v1/chat/completions", { method: "POST" }),
        makeBody({
          model: "auto:fastest",
          response_format: {
            type: "json_schema",
            json_schema: { name: "extract", schema: { type: "object" } },
          },
        }),
        makeAuth(),
        fullEnv,
      );
      expect(
        isProviderEligible("cf-byo-lora", jsonCtx, health, fullEnv, nowSec, true, true),
      ).toBe(true);
      expect(
        isProviderEligible("workers-ai", jsonCtx, health, fullEnv, nowSec, true, true),
      ).toBe(false);
    });
  });
});
