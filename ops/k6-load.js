import http from 'k6/http';
import { check, sleep } from 'k6';
import { Counter, Trend } from 'k6/metrics';

function parsePositiveInt(raw, fallback) {
  if (raw === undefined || raw === null || String(raw).trim() === '') {
    return fallback;
  }
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : fallback;
}

function parseNonNegativeInt(raw, fallback) {
  if (raw === undefined || raw === null || String(raw).trim() === '') {
    return fallback;
  }
  const n = Number(raw);
  return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
}

const GATEWAY_URL = (__ENV.GATEWAY_URL || 'http://127.0.0.1:8787').replace(/\/+$/, '');
const GATEWAY_API_KEY = (__ENV.GATEWAY_API_KEY || '').trim();
const MODE = (__ENV.MODE || 'mixed').trim().toLowerCase();
const VUS = parsePositiveInt(__ENV.VUS, 20);
const DURATION = (__ENV.DURATION || '3m').trim();
const ROUTE_MODE = (__ENV.ROUTE_MODE || 'auto:fastest').trim();
const MAX_P95_MS = parsePositiveInt(__ENV.MAX_P95_MS, 1200);
const MIXED_SLEEP_MS = parseNonNegativeInt(__ENV.MIXED_SLEEP_MS, 0);

export const gwTtftMs = new Trend('gw_ttft_ms', true);
export const gwCacheHitTtftMs = new Trend('gw_cache_hit_ttft_ms', true);
export const gwMissTtftMs = new Trend('gw_miss_ttft_ms', true);
export const gwCacheHitsTotal = new Counter('gw_cache_hits_total');
export const gwError1102Total = new Counter('gw_error_1102_total');

const thresholds = {
  http_req_failed: ['rate<0.02'],
  gw_error_1102_total: ['count==0'],
  gw_ttft_ms: [`p(95)<${MAX_P95_MS}`],
};
if (MODE === 'mixed') {
  thresholds.gw_cache_hit_ttft_ms = ['p(95)<80'];
  thresholds.gw_cache_hits_total = ['count>0'];
  thresholds.gw_miss_ttft_ms = [`p(95)<${MAX_P95_MS}`];
}

export const options = {
  vus: VUS,
  duration: DURATION,
  thresholds,
};

function getHeaderIgnoreCase(headers, targetName) {
  if (!headers) {
    return '';
  }
  const lowerTarget = targetName.toLowerCase();
  for (const key of Object.keys(headers)) {
    if (key.toLowerCase() === lowerTarget) {
      const value = headers[key];
      return Array.isArray(value) ? String(value[0] || '') : String(value || '');
    }
  }
  return '';
}

function isError1102(status, bodyText) {
  if (status < 400 || typeof bodyText !== 'string' || bodyText.length === 0) {
    return false;
  }
  const bounded = bodyText.slice(0, 8192).replace(/"request_id"\s*:\s*"[^"]*"/g, '');
  return /(?:error\s*code:\s*1102|\bexceededCpu\b|worker\s+exceeded\s+cpu|"code"\s*:\s*1102)/i.test(
    bounded,
  );
}

function recordGatewayMetrics(res, isChatCompletion = false) {
  const bodyText = typeof res.body === 'string' ? res.body : '';
  if (isError1102(res.status, bodyText)) {
    gwError1102Total.add(1);
  }

  const ttftHeader = getHeaderIgnoreCase(res.headers, 'x-gw-ttft-ms');
  const parsedTtft = ttftHeader !== '' ? Number(ttftHeader) : NaN;
  const ttftMs =
    Number.isFinite(parsedTtft) && parsedTtft >= 0
      ? parsedTtft
      : res.timings && Number.isFinite(res.timings.waiting)
        ? res.timings.waiting
        : res.timings && Number.isFinite(res.timings.duration)
          ? res.timings.duration
          : 0;

  gwTtftMs.add(ttftMs);

  const cacheStatus = getHeaderIgnoreCase(res.headers, 'x-gw-cache-status')
    .trim()
    .toUpperCase();
  if (cacheStatus === 'HIT-L1' || cacheStatus === 'HIT-L2') {
    gwCacheHitsTotal.add(1);
    gwCacheHitTtftMs.add(ttftMs);
  } else if (
    isChatCompletion &&
    (cacheStatus === 'MISS' || cacheStatus === 'BYPASS')
  ) {
    gwMissTtftMs.add(ttftMs);
  }
}

function buildAuthHeaders(apiKey, extraHeaders) {
  return Object.assign(
    {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
    },
    extraHeaders || {},
  );
}

const DETERMINISTIC_CACHE_BODY = JSON.stringify({
  model: ROUTE_MODE,
  temperature: 0,
  max_tokens: 24,
  stream: false,
  messages: [
    {
      role: 'system',
      content: 'You are a deterministic gateway load-test responder.',
    },
    {
      role: 'user',
      content: 'Reply with the single token EDGE_GATEWAY_CACHE_OK.',
    },
  ],
});

const STRUCTURED_SCHEMA_BODY = JSON.stringify({
  model: ROUTE_MODE,
  temperature: 0,
  max_tokens: 96,
  stream: false,
  response_format: {
    type: 'json_schema',
    json_schema: {
      name: 'ops_load_extract',
      strict: true,
      schema: {
        type: 'object',
        properties: {
          service: { type: 'string' },
          status: { type: 'string', enum: ['ok', 'degraded'] },
        },
        required: ['service', 'status'],
        additionalProperties: false,
      },
    },
  },
  messages: [
    {
      role: 'system',
      content: 'Extract service status strictly matching the JSON schema.',
    },
    {
      role: 'user',
      content: 'Service edge-llm-gateway is healthy and serving requests.',
    },
  ],
});

export function setup() {
  if (MODE !== 'health' && MODE !== 'health-models' && MODE !== 'mixed') {
    throw new Error(`Unsupported MODE="${MODE}". Expected mixed, health-models, or health.`);
  }
  if (MODE !== 'health' && !GATEWAY_API_KEY) {
    throw new Error(
      'Missing required GATEWAY_API_KEY environment variable (only MODE=health runs without a Virtual Key).',
    );
  }

  const healthRes = http.get(`${GATEWAY_URL}/health`, {
    tags: { endpoint: 'health' },
  });
  const healthOk = check(healthRes, {
    'setup /health status is 200': (r) => r.status === 200,
  });
  if (!healthOk) {
    throw new Error(`Gateway /health check failed in setup(): HTTP ${healthRes.status}`);
  }

  if (MODE === 'health-models') {
    const modelsProbeRes = http.get(`${GATEWAY_URL}/v1/models`, {
      headers: {
        Authorization: `Bearer ${GATEWAY_API_KEY}`,
      },
      tags: { endpoint: 'models_setup' },
    });
    if (modelsProbeRes.status !== 200) {
      throw new Error(
        `Gateway /v1/models probe failed in setup(): HTTP ${modelsProbeRes.status}`,
      );
    }
  }

  // Prime L1 exact cache once before VUs start so 40% cache-hit slice measures HIT-L1/HIT-L2.
  if (MODE === 'mixed') {
    const warmupRes = http.post(
      `${GATEWAY_URL}/v1/chat/completions`,
      DETERMINISTIC_CACHE_BODY,
      {
        headers: buildAuthHeaders(GATEWAY_API_KEY),
        tags: { endpoint: 'warmup_cache' },
      },
    );
    if (warmupRes.status === 401 || warmupRes.status === 403) {
      throw new Error(`Warmup auth failed in setup(): HTTP ${warmupRes.status}`);
    }
    if (warmupRes.status !== 200) {
      console.warn(
        `[k6] Cache warmup returned HTTP ${warmupRes.status}; skipping warmup metrics`,
      );
    } else {
      recordGatewayMetrics(warmupRes, true);
    }
  }

  return {
    mode: MODE,
    gatewayUrl: GATEWAY_URL,
    routeMode: ROUTE_MODE,
  };
}

function runHealthOnly() {
  const res = http.get(`${GATEWAY_URL}/health`, {
    tags: { endpoint: 'health' },
  });
  recordGatewayMetrics(res);
  check(res, {
    'GET /health returns 200': (r) => r.status === 200,
  });
}

function runHealthAndModels() {
  const healthRes = http.get(`${GATEWAY_URL}/health`, {
    tags: { endpoint: 'health' },
  });
  recordGatewayMetrics(healthRes);
  check(healthRes, {
    'GET /health returns 200': (r) => r.status === 200,
  });

  const modelsRes = http.get(`${GATEWAY_URL}/v1/models`, {
    headers: {
      Authorization: `Bearer ${GATEWAY_API_KEY}`,
    },
    tags: { endpoint: 'models' },
  });
  recordGatewayMetrics(modelsRes);
  check(modelsRes, {
    'GET /v1/models returns 200': (r) => r.status === 200,
    'GET /v1/models returns list object': (r) => {
      try {
        return JSON.parse(r.body).object === 'list';
      } catch (_err) {
        return false;
      }
    },
  });
}

function runMixedTraffic() {
  const roll = Math.random();

  if (roll < 0.40) {
    // 40%: Deterministic L1/L2 cache hit request
    const res = http.post(
      `${GATEWAY_URL}/v1/chat/completions`,
      DETERMINISTIC_CACHE_BODY,
      {
        headers: buildAuthHeaders(GATEWAY_API_KEY),
        tags: { slice: 'cache_hit' },
      },
    );
    recordGatewayMetrics(res, true);
    check(res, {
      'cache-hit chat returns 200': (r) => r.status === 200,
      'cache-hit chat includes X-GW-Cache-Status': (r) =>
        getHeaderIgnoreCase(r.headers, 'x-gw-cache-status').trim() !== '',
    });
  } else if (roll < 0.90) {
    // 50%: Streaming SSE chat completion
    const sseBody = JSON.stringify({
      model: ROUTE_MODE,
      temperature: 0.7,
      max_tokens: 48,
      stream: true,
      messages: [
        {
          role: 'user',
          content: `Summarize edge gateway load check vu=${__VU} iter=${__ITER} concisely.`,
        },
      ],
    });
    const res = http.post(`${GATEWAY_URL}/v1/chat/completions`, sseBody, {
      headers: buildAuthHeaders(GATEWAY_API_KEY, { 'X-GW-Cache': 'bypass' }),
      tags: { slice: 'sse_chat' },
    });
    recordGatewayMetrics(res, true);
    check(res, {
      'sse chat returns 200': (r) => r.status === 200,
      'sse chat contains stream frames': (r) =>
        typeof r.body === 'string' && r.body.includes('data:'),
    });
  } else {
    // 10%: Structured json_schema request
    const res = http.post(
      `${GATEWAY_URL}/v1/chat/completions`,
      STRUCTURED_SCHEMA_BODY,
      {
        headers: buildAuthHeaders(GATEWAY_API_KEY, { 'X-GW-Cache': 'bypass' }),
        tags: { slice: 'structured_json' },
      },
    );
    recordGatewayMetrics(res, true);
    check(res, {
      'structured json_schema returns 200': (r) => r.status === 200,
      'structured json_schema returns valid choices JSON': (r) => {
        try {
          const parsed = JSON.parse(r.body);
          return Boolean(parsed && Array.isArray(parsed.choices));
        } catch (_err) {
          return false;
        }
      },
    });
  }
}

export default function () {
  if (MODE === 'health') {
    runHealthOnly();
  } else if (MODE === 'health-models') {
    runHealthAndModels();
  } else {
    runMixedTraffic();
  }

  if (MIXED_SLEEP_MS > 0) {
    sleep(MIXED_SLEEP_MS / 1000);
  }
}
