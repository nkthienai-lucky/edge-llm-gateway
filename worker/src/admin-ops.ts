import { getL0CacheStats } from "./cache";
import {
  getIsolateProviderSignal,
  loadProviderHealth,
  utcDateYYYYMMDD,
} from "./circuit-breaker";
import {
  getIsolateTelemetryDiagnostics,
  isLlmopsConfigured,
} from "./llmops";
import { validateOutboundUrl } from "./providers";
import { redactSecrets } from "./redact";
import { SOFT_DAILY_CAPS, isProviderConfigured } from "./router";
import { getHedgedWinsTotal } from "./stream";
import type { Env, ProviderId } from "./types";

const ALERT_COOLDOWN_SEC = 300;
const lastAlertSentSec = new Map<string, number>();

export function clearAlertCooldownForTest(): void {
  lastAlertSentSec.clear();
}

export interface IncidentWebhookEvent {
  severity: "warning" | "critical";
  eventType: string;
  provider: ProviderId | string;
  message: string;
  environment?: string;
}

/**
 * Fires an optional SSRF-safe incident webhook (`env.ALERT_WEBHOOK_URL`) when a
 * circuit breaker transitions to `OPEN`. Rate-limited per provider/event.
 */
export async function emitIncidentWebhook(
  env: Env,
  event: IncidentWebhookEvent,
  nowSec = Math.floor(Date.now() / 1000),
): Promise<boolean> {
  const rawUrl = env.ALERT_WEBHOOK_URL?.trim();
  if (!rawUrl) {
    return false;
  }
  let targetUrl: string;
  try {
    targetUrl = validateOutboundUrl(rawUrl).toString();
  } catch {
    return false;
  }

  const dedupeKey = `${event.eventType}\0${event.provider}`;
  const prevSec = lastAlertSentSec.get(dedupeKey);
  if (prevSec !== undefined && nowSec - prevSec < ALERT_COOLDOWN_SEC) {
    return false;
  }
  lastAlertSentSec.set(dedupeKey, nowSec);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3000);
  try {
    const payload = {
      service: "edge-llm-gateway",
      environment: event.environment ?? env.ENVIRONMENT ?? "unknown",
      severity: event.severity,
      event_type: event.eventType,
      provider: event.provider,
      message: redactSecrets(event.message).slice(0, 500),
      timestamp: new Date(nowSec * 1000).toISOString(),
    };
    const res = await fetch(targetUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      redirect: "error",
      signal: controller.signal,
    });
    await res.body?.cancel().catch(() => {});
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Handles `GET /admin/health/deep`, probing D1 round-trip latency and reporting
 * per-isolate L0 cache / singleflight / hedge wins and multi-signal provider health.
 */
export async function handleAdminDeepHealth(
  _req: Request,
  env: Env,
): Promise<Response> {
  const nowMs = Date.now();
  const nowSec = Math.floor(nowMs / 1000);
  const today = utcDateYYYYMMDD(nowSec);

  const pingStartMs = Date.now();
  await env.DB.prepare("SELECT 1 AS ok").first();
  const d1PingMs = Math.max(0, Date.now() - pingStartMs);

  const healthMap = await loadProviderHealth(env.DB, nowSec);
  const isolate = getIsolateTelemetryDiagnostics(nowMs);
  const l0 = getL0CacheStats(env.DB);
  const hedgeDelayParsed = Number(env.HEDGE_DELAY_MS ?? "0");

  const providers = Array.from(healthMap.values()).map((row) => {
    const dailyReqs = row.quota_day === today ? row.daily_requests : 0;
    const cap = SOFT_DAILY_CAPS[row.provider];
    const sig = getIsolateProviderSignal(env.DB, row.provider, nowMs);
    return {
      provider: row.provider,
      configured: isProviderConfigured(row.provider, env),
      circuit_state: row.circuit_state,
      ewma_ttft_ms: Math.round(row.ewma_ttft_ms * 100) / 100,
      consecutive_failures: row.consecutive_failures,
      daily_requests: dailyReqs,
      soft_daily_cap: cap,
      quota_utilization_pct:
        cap > 0 ? Math.round((dailyReqs / cap) * 10000) / 100 : 0,
      isolate_error_ema: sig ? Math.round(sig.errorEma * 10000) / 10000 : 0,
      isolate_jitter_ms: sig ? Math.round(sig.jitterEmaMs * 100) / 100 : 0,
      last_error_code: row.last_error_code,
    };
  });

  return new Response(
    JSON.stringify({
      status: "ok",
      environment: env.ENVIRONMENT ?? "unknown",
      isolate: {
        id: isolate.isolateId,
        uptime_sec: isolate.uptimeSec,
      },
      d1_ping_ms: d1PingMs,
      bindings: {
        d1: Boolean(env.DB),
        ai: Boolean(env.AI),
        vectorize: Boolean(env.VEC),
        analytics: Boolean(env.ANALYTICS),
      },
      features: {
        llmops_configured: isLlmopsConfigured(env),
        hedge_delay_ms: Number.isFinite(hedgeDelayParsed)
          ? Math.max(0, Math.floor(hedgeDelayParsed))
          : 0,
        cron_auto_judge:
          env.ENABLE_CRON_AUTO_JUDGE?.trim().toLowerCase() === "true",
        alert_webhook_configured: Boolean(env.ALERT_WEBHOOK_URL?.trim()),
      },
      l0_cache: l0,
      hedged_wins_total: getHedgedWinsTotal(),
      providers,
    }),
    {
      status: 200,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    },
  );
}
