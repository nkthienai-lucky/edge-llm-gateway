import { GatewayError } from "./errors";
import { setBoundedMapEntry } from "./utils";
import type {
  ChatCompletionRequest,
  Env,
  ProviderCandidate,
  ProviderId,
} from "./types";

const OPENAI_CHAT_FIELDS = [
  "messages",
  "temperature",
  "top_p",
  "n",
  "stream",
  "stream_options",
  "stop",
  "max_tokens",
  "max_completion_tokens",
  "presence_penalty",
  "frequency_penalty",
  "logit_bias",
  "logprobs",
  "top_logprobs",
  "user",
  "seed",
  "response_format",
  "tools",
  "tool_choice",
  "parallel_tool_calls",
  "reasoning_effort",
] as const;

const PROVIDER_ENDPOINTS: Partial<Record<ProviderId, string>> = {
  groq: "https://api.groq.com/openai/v1/chat/completions",
  gemini:
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
  mistral: "https://api.mistral.ai/v1/chat/completions",
  sambanova: "https://api.sambanova.ai/v1/chat/completions",
  "nvidia-nim": "https://integrate.api.nvidia.com/v1/chat/completions",
  openrouter: "https://openrouter.ai/api/v1/chat/completions",
  "cerebras-opt": "https://api.cerebras.ai/v1/chat/completions",
};

const validatedDynamicEndpointCache = new Map<string, string>();

function ssrfError(reason: string): GatewayError {
  return new GatewayError(400, "invalid_request", reason);
}

function parseIPv4Octets(host: string): [number, number, number, number] | null {
  const parts = host.split(".");
  if (parts.length !== 4) {
    return null;
  }
  const octets: number[] = [];
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) {
      return null;
    }
    const n = Number(part);
    if (!Number.isInteger(n) || n < 0 || n > 255) {
      return null;
    }
    octets.push(n);
  }
  return [octets[0], octets[1], octets[2], octets[3]];
}

function isBlockedIPv4(octets: [number, number, number, number]): boolean {
  const [a, b] = octets;
  if (a === 0) return true; // 0.0.0.0/8
  if (a === 10) return true; // 10.0.0.0/8 (RFC1918)
  if (a === 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 (CGNAT)
  if (a === 127) return true; // 127.0.0.0/8 (loopback)
  if (a === 169 && b === 254) return true; // 169.254.0.0/16 (link-local)
  if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12 (RFC1918)
  if (a === 192 && b === 168) return true; // 192.168.0.0/16 (RFC1918)
  if (a >= 224) return true; // Multicast & reserved
  return false;
}

function parseIPv6Hextets(host: string): number[] | null {
  if (!host.includes(":") || host.includes("%")) {
    return null;
  }

  let working = host;
  let embeddedIpv4Groups: number[] | null = null;
  const lastColon = working.lastIndexOf(":");
  const tail = working.slice(lastColon + 1);
  if (tail.includes(".")) {
    const octets = parseIPv4Octets(tail);
    if (!octets) {
      return null;
    }
    embeddedIpv4Groups = [
      (octets[0] << 8) | octets[1],
      (octets[2] << 8) | octets[3],
    ];
    working = working.slice(0, lastColon);
    if (working.endsWith(":")) {
      working += "0";
    }
  }

  const doubleColonParts = working.split("::");
  if (doubleColonParts.length > 2) {
    return null;
  }

  const parseSegmentList = (segStr: string): number[] | null => {
    if (segStr === "") {
      return [];
    }
    const segments = segStr.split(":");
    const out: number[] = [];
    for (const seg of segments) {
      if (!/^[0-9a-f]{1,4}$/i.test(seg)) {
        return null;
      }
      out.push(Number.parseInt(seg, 16));
    }
    return out;
  };

  const head = parseSegmentList(doubleColonParts[0]);
  if (!head) {
    return null;
  }
  const tailGroups =
    doubleColonParts.length === 2 ? parseSegmentList(doubleColonParts[1]) : [];
  if (!tailGroups) {
    return null;
  }

  const suffix = embeddedIpv4Groups ?? [];
  const totalFixed = head.length + tailGroups.length + suffix.length;
  if (doubleColonParts.length === 1) {
    if (totalFixed !== 8) {
      return null;
    }
    return [...head, ...suffix];
  }

  const missing = 8 - totalFixed;
  if (missing < 1) {
    return null;
  }
  return [...head, ...new Array<number>(missing).fill(0), ...tailGroups, ...suffix];
}

function isBlockedIPv6(groups: number[]): boolean {
  const [g0, g1, g2, g3, g4, g5, g6, g7] = groups;

  // Unspecified :: and loopback ::1
  if (
    g0 === 0 &&
    g1 === 0 &&
    g2 === 0 &&
    g3 === 0 &&
    g4 === 0 &&
    g5 === 0 &&
    g6 === 0 &&
    (g7 === 0 || g7 === 1)
  ) {
    return true;
  }

  // Unique local fc00::/7
  if ((g0 & 0xfe00) === 0xfc00) return true;
  // Link-local fe80::/10 and deprecated site-local fec0::/10
  if ((g0 & 0xffc0) === 0xfe80 || (g0 & 0xffc0) === 0xfec0) return true;
  // Multicast ff00::/8
  if ((g0 & 0xff00) === 0xff00) return true;
  // 6to4 2002::/16 and Teredo 2001:0000::/32
  if (g0 === 0x2002 || (g0 === 0x2001 && g1 === 0x0000)) return true;
  // Discard-only 100::/64
  if (g0 === 0x0100 && g1 === 0 && g2 === 0 && g3 === 0) return true;

  // IPv4-mapped ::ffff:0:0/96, IPv4-compatible ::/96, and IPv4-translated ::ffff:0:0:0/96
  if (g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0) {
    if (g4 === 0 && (g5 === 0xffff || g5 === 0)) {
      return true;
    }
    if (g4 === 0xffff && g5 === 0) {
      return true;
    }
  }

  // NAT64 well-known 64:ff9b::/96 and local-use 64:ff9b:1::/48
  if (g0 === 0x0064 && g1 === 0xff9b) {
    if (
      (g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0) ||
      g2 === 0x0001
    ) {
      return true;
    }
  }

  return false;
}

/**
 * Validates an outbound upstream URL against SSRF rules:
 * HTTPS on port 443 only, no credentials, and no localhost, private,
 * link-local, CGNAT, ULA, IPv4-mapped, or NAT64 addresses.
 */
export function validateOutboundUrl(rawUrl: string): URL {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw ssrfError("Invalid upstream URL.");
  }

  if (parsed.protocol !== "https:") {
    throw ssrfError("Upstream URL must use HTTPS.");
  }
  if (parsed.username !== "" || parsed.password !== "") {
    throw ssrfError("Upstream URL must not contain embedded credentials.");
  }
  if (parsed.port !== "" && parsed.port !== "443") {
    throw ssrfError("Upstream URL must use port 443.");
  }

  let host = parsed.hostname.toLowerCase().replace(/\.+$/, "");
  if (host.startsWith("[") && host.endsWith("]")) {
    host = host.slice(1, -1);
  }

  if (
    host.length === 0 ||
    host === "localhost" ||
    host.endsWith(".localhost") ||
    host.endsWith(".local") ||
    host.endsWith(".internal")
  ) {
    throw ssrfError("Upstream URL points to a blocked local or internal host.");
  }

  const ipv4 = parseIPv4Octets(host);
  if (ipv4 && isBlockedIPv4(ipv4)) {
    throw ssrfError("Upstream URL points to a blocked IPv4 range.");
  }

  if (host.includes(":")) {
    if (host.includes("%")) {
      throw ssrfError("Upstream URL must not contain an IPv6 zone identifier.");
    }
    const ipv6 = parseIPv6Hextets(host);
    if (!ipv6 || isBlockedIPv6(ipv6)) {
      throw ssrfError("Upstream URL points to a blocked IPv6 range.");
    }
  }

  return parsed;
}

export function isWorkersAiProvider(provider: ProviderId): boolean {
  return provider === "workers-ai" || provider === "cf-byo-lora";
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const STRICT_INCOMPATIBLE_KEYWORDS = [
  "patternProperties",
  "dependentSchemas",
  "dependencies",
  "if",
  "then",
  "else",
  "unevaluatedProperties",
] as const;

const strictSchemaCompatMemo = new WeakMap<object, boolean>();

/**
 * Memoizes precomputed strict-schema compatibility for immutable cached
 * prompt schemas so `sanitizeUpstreamBody` avoids re-walking the schema AST.
 */
export function markSchemaStrictCompatible(
  schema: Record<string, unknown>,
  compatible: boolean,
): void {
  strictSchemaCompatMemo.set(schema, compatible);
}

/**
 * OpenAI/Groq `json_schema` strict mode rejects non-object schema nodes,
 * object schemas where `additionalProperties !== false`, object schemas where
 * `properties` / `required` do not match 1:1, or unsupported dynamic keywords.
 */
export const MAX_STRICT_SCHEMA_DEPTH = 32;

/**
 * Checks whether a JSON Schema satisfies OpenAI strict structured output rules.
 */
export function isStrictJsonSchemaCompatible(
  node: unknown,
  seen = new Set<unknown>(),
  depth = 0,
): boolean {
  if (depth > MAX_STRICT_SCHEMA_DEPTH) {
    return false;
  }
  if (!isPlainObject(node)) {
    return false;
  }
  if (seen.has(node)) {
    return true;
  }
  seen.add(node);

  for (const badKey of STRICT_INCOMPATIBLE_KEYWORDS) {
    if (node[badKey] !== undefined) {
      return false;
    }
  }

  if (node.properties !== undefined && !isPlainObject(node.properties)) {
    return false;
  }

  const isObjectSchemaNode =
    isPlainObject(node.properties) ||
    node.type === "object" ||
    (Array.isArray(node.type) && node.type.includes("object")) ||
    node.additionalProperties !== undefined;

  if (isObjectSchemaNode && node.additionalProperties !== false) {
    return false;
  }

  const props = isPlainObject(node.properties) ? node.properties : null;
  if (node.required !== undefined) {
    if (!Array.isArray(node.required)) {
      return false;
    }
    for (const item of node.required) {
      if (
        typeof item !== "string" ||
        props === null ||
        !Object.hasOwn(props, item)
      ) {
        return false;
      }
    }
  }

  if (props !== null) {
    const requiredSet = Array.isArray(node.required)
      ? new Set(node.required as string[])
      : new Set<string>();
    for (const [key, propSchema] of Object.entries(props)) {
      if (!requiredSet.has(key)) {
        return false;
      }
      if (!isStrictJsonSchemaCompatible(propSchema, seen, depth + 1)) {
        return false;
      }
    }
  }

  for (const key of ["items", "not"] as const) {
    const child = node[key];
    if (child === undefined) {
      continue;
    }
    if (Array.isArray(child)) {
      for (const item of child) {
        if (!isStrictJsonSchemaCompatible(item, seen, depth + 1)) {
          return false;
        }
      }
    } else if (!isStrictJsonSchemaCompatible(child, seen, depth + 1)) {
      return false;
    }
  }

  for (const listKey of ["prefixItems", "anyOf", "oneOf", "allOf"] as const) {
    const list = node[listKey];
    if (list === undefined) {
      continue;
    }
    if (!Array.isArray(list)) {
      return false;
    }
    for (const item of list) {
      if (!isStrictJsonSchemaCompatible(item, seen, depth + 1)) {
        return false;
      }
    }
  }

  for (const defsKey of ["$defs", "definitions"] as const) {
    const defs = node[defsKey];
    if (defs === undefined) {
      continue;
    }
    if (!isPlainObject(defs)) {
      return false;
    }
    for (const defSchema of Object.values(defs)) {
      if (!isStrictJsonSchemaCompatible(defSchema, seen, depth + 1)) {
        return false;
      }
    }
  }

  return true;
}

/**
 * Only specific Groq models (currently `openai/gpt-oss-*` and `moonshotai/kimi-k2*`)
 * support OpenAI `json_schema` / tool `strict: true`; other Groq models such as
 * `qwen/qwen3.8-27b` return HTTP 400 when `strict: true` is sent.
 */
export function groqModelSupportsStrictJsonSchema(model: string): boolean {
  const normalized = model.trim().toLowerCase();
  return (
    normalized.startsWith("openai/gpt-oss-") ||
    normalized.startsWith("moonshotai/kimi-k2")
  );
}

function sanitizeUpstreamBody(
  body: ChatCompletionRequest,
  model: string,
  provider?: ProviderId,
): Record<string, unknown> {
  const payload: Record<string, unknown> = { model };
  for (const field of OPENAI_CHAT_FIELDS) {
    const val = body[field];
    if (val !== undefined) {
      payload[field] = val;
    }
  }
  const groqSupportsStrict =
    provider === "groq" ? groqModelSupportsStrictJsonSchema(model) : true;
  if (provider === "groq" && isPlainObject(payload.response_format)) {
    const rf = payload.response_format;
    if (rf.type === "json_schema" && isPlainObject(rf.json_schema)) {
      const js = rf.json_schema;
      if (
        js.strict === true &&
        (!groqSupportsStrict ||
          (js.schema !== undefined &&
            !(isPlainObject(js.schema) && strictSchemaCompatMemo.get(js.schema) === true) &&
            ((isPlainObject(js.schema) && strictSchemaCompatMemo.get(js.schema) === false) ||
              !isStrictJsonSchemaCompatible(js.schema))))
      ) {
        payload.response_format = {
          ...rf,
          json_schema: {
            ...js,
            strict: false,
          },
        };
      }
    }
  }
  if (provider === "groq" && Array.isArray(payload.tools)) {
    let changed = false;
    const clonedTools = payload.tools.map((tool) => {
      if (isPlainObject(tool) && isPlainObject(tool.function)) {
        const fn = tool.function;
        if (
          fn.strict === true &&
          (!groqSupportsStrict ||
            (fn.parameters !== undefined &&
              !isStrictJsonSchemaCompatible(fn.parameters)))
        ) {
          changed = true;
          return {
            ...tool,
            function: {
              ...fn,
              strict: false,
            },
          };
        }
      }
      return tool;
    });
    if (changed) {
      payload.tools = clonedTools;
    }
  }
  if (body.stream === true && body.stream_options === undefined) {
    payload.stream_options = { include_usage: true };
  }
  return payload;
}

function resolveOpenAiCompatibleEndpoint(
  rawBase: string | undefined,
  label: string,
): string {
  const base = (rawBase ?? "").trim().replace(/\/+$/, "");
  if (!base) {
    throw new GatewayError(
      502,
      "provider_unconfigured",
      `${label} upstream is not configured.`,
    );
  }
  if (base.endsWith("/chat/completions")) {
    return base;
  }
  if (base.endsWith("/v1")) {
    return `${base}/chat/completions`;
  }
  return `${base}/v1/chat/completions`;
}

function resolveApiKey(provider: ProviderId, env: Env): string | null {
  switch (provider) {
    case "groq":
      return env.GROQ_API_KEY?.trim() || null;
    case "gemini":
      return env.GEMINI_API_KEY?.trim() || null;
    case "mistral":
      return env.MISTRAL_API_KEY?.trim() || null;
    case "sambanova":
      return env.SAMBANOVA_API_KEY?.trim() || null;
    case "nvidia-nim":
      return env.NVIDIA_NIM_API_KEY?.trim() || null;
    case "openrouter":
      return env.OPENROUTER_API_KEY?.trim() || null;
    case "cerebras-opt":
      return env.CEREBRAS_API_KEY?.trim() || null;
    case "modal-vllm":
      return env.MODAL_VLLM_AUTH_TOKEN?.trim() || null;
    case "custom-openai":
      return env.CUSTOM_OPENAI_API_KEY?.trim() || null;
    case "proxyllm":
      return env.PROXYLLM_API_KEY?.trim() || null;
    case "paid-overflow":
      return env.PAID_OVERFLOW_API_KEY?.trim() || null;
    case "workers-ai":
    case "cf-byo-lora":
      return null;
  }
}

/**
 * Builds a sanitized OpenAI-compatible upstream fetch request with SSRF URL
 * validation, gateway field stripping, and `redirect: "error"`.
 */
export function buildUpstreamRequest(
  candidate: ProviderCandidate,
  body: ChatCompletionRequest,
  env: Env,
): { url: string; init: RequestInit } {
  if (isWorkersAiProvider(candidate.provider)) {
    throw new GatewayError(
      400,
      "invalid_request",
      `Provider '${candidate.provider}' uses Workers AI binding instead of HTTP fetch.`,
    );
  }

  if (candidate.provider === "proxyllm") {
    const pinnedModel = (env.PROXYLLM_MODEL ?? "").trim() || "claude-sonnet-5-5";
    if (candidate.model !== pinnedModel) {
      throw new GatewayError(
        400,
        "invalid_request",
        `Provider 'proxyllm' is restricted to pinned model '${pinnedModel}'.`,
      );
    }
  }

  const staticEndpoint = PROVIDER_ENDPOINTS[candidate.provider];
  let validatedUrl: string;
  if (staticEndpoint) {
    validatedUrl = staticEndpoint;
  } else {
    const rawUrl =
      candidate.provider === "modal-vllm"
        ? resolveOpenAiCompatibleEndpoint(env.MODAL_VLLM_BASE_URL, "Modal vLLM")
        : candidate.provider === "custom-openai"
          ? resolveOpenAiCompatibleEndpoint(
              env.CUSTOM_OPENAI_BASE_URL,
              "Custom OpenAI",
            )
          : candidate.provider === "proxyllm"
            ? resolveOpenAiCompatibleEndpoint(env.PROXYLLM_BASE_URL, "ProxyLLM")
            : candidate.provider === "paid-overflow"
              ? resolveOpenAiCompatibleEndpoint(
                  env.PAID_OVERFLOW_BASE_URL,
                  "Paid Overflow",
                )
              : undefined;

    if (!rawUrl) {
      throw new GatewayError(
        502,
        "provider_unconfigured",
        `No endpoint configured for provider '${candidate.provider}'.`,
      );
    }

    const cached = validatedDynamicEndpointCache.get(rawUrl);
    if (cached !== undefined) {
      validatedUrl = cached;
    } else {
      validatedUrl = validateOutboundUrl(rawUrl).toString();
      setBoundedMapEntry(validatedDynamicEndpointCache, rawUrl, validatedUrl);
    }
  }
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: body.stream ? "text/event-stream" : "application/json",
  };

  const apiKey = resolveApiKey(candidate.provider, env);
  if (apiKey) {
    headers.Authorization = `Bearer ${apiKey}`;
  } else if (candidate.provider !== "modal-vllm") {
    throw new GatewayError(
      502,
      "provider_unconfigured",
      `Missing credentials for provider '${candidate.provider}'.`,
    );
  }

  const payload = sanitizeUpstreamBody(body, candidate.model, candidate.provider);

  return {
    url: validatedUrl,
    init: {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      redirect: "error",
    },
  };
}

/**
 * Executes an inference call via Cloudflare Workers AI (`env.AI.run`) for
 * `workers-ai` or `cf-byo-lora`.
 */
export async function invokeWorkersAi(
  candidate: ProviderCandidate,
  body: ChatCompletionRequest,
  env: Env,
): Promise<unknown> {
  if (!env.AI) {
    throw new GatewayError(
      502,
      "provider_unconfigured",
      "Workers AI binding is not configured.",
    );
  }

  const inputs: Record<string, unknown> = {
    messages: body.messages,
    stream: Boolean(body.stream),
  };
  if (body.temperature !== undefined) {
    inputs.temperature = body.temperature;
  }
  const maxTokens =
    body.max_tokens ??
    (typeof body.max_completion_tokens === "number"
      ? body.max_completion_tokens
      : undefined);
  if (maxTokens !== undefined) {
    inputs.max_tokens = maxTokens;
  }
  if (body.top_p !== undefined) {
    inputs.top_p = body.top_p;
  }
  if (body.stop !== undefined) {
    inputs.stop = body.stop;
  }
  if (body.seed !== undefined) {
    inputs.seed = body.seed;
  }
  if (body.response_format !== undefined) {
    inputs.response_format = body.response_format;
  }
  if (candidate.provider === "cf-byo-lora" && env.CF_BYO_LORA_ID?.trim()) {
    inputs.lora = env.CF_BYO_LORA_ID.trim();
  }

  return env.AI.run(
    candidate.model as keyof AiModels,
    inputs as BaseAiTextGeneration["inputs"],
  );
}
