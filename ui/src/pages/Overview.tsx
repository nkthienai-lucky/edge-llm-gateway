import { useCallback, useEffect, useState } from "react";
import {
  adminFetch,
  getVirtualKey,
  runPlaygroundCompletion,
  setVirtualKey,
  type HealthResponse,
  type OverviewResponse,
  type PlaygroundResult,
  type RouteMode,
} from "../api";

interface OverviewProps {
  hasAdminToken: boolean;
  tokenRevision: number;
  health: HealthResponse | null;
  onRefreshHealth: () => Promise<void>;
}

const ROUTE_MODES: RouteMode[] = [
  "auto:fastest",
  "auto:smart",
  "auto:quota",
  "auto:distilled",
  "auto:decision",
  "explicit",
];

function circuitPillClass(state: string): string {
  if (state === "CLOSED") return "pill ok";
  if (state === "HALF_OPEN") return "pill warn";
  return "pill danger";
}

export default function Overview({
  hasAdminToken,
  tokenRevision,
  health,
  onRefreshHealth,
}: OverviewProps) {
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Playground state (uses separate Virtual Key, never ADMIN_TOKEN)
  const [virtualKey, setVirtualKeyState] = useState<string>(() => getVirtualKey());
  const [routeMode, setRouteMode] = useState<RouteMode>("auto:fastest");
  const [provider, setProvider] = useState("");
  const [model, setModel] = useState("");
  const [promptRef, setPromptRef] = useState("");
  const [temperature, setTemperature] = useState("0");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [userPrompt, setUserPrompt] = useState(
    "Reply with a short JSON object confirming gateway health.",
  );
  const [running, setRunning] = useState(false);
  const [pgError, setPgError] = useState<string | null>(null);
  const [pgResult, setPgResult] = useState<PlaygroundResult | null>(null);

  const loadOverview = useCallback(async () => {
    if (!hasAdminToken) {
      setOverview(null);
      setError(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await adminFetch<OverviewResponse>("/admin/overview");
      setOverview(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load overview");
    } finally {
      setLoading(false);
    }
  }, [hasAdminToken]);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview, tokenRevision]);

  const handleRunPlayground = async (event: React.FormEvent) => {
    event.preventDefault();
    setPgError(null);
    setRunning(true);
    try {
      setVirtualKey(virtualKey);
      const parsedTemp = temperature.trim() === "" ? undefined : Number(temperature);
      const res = await runPlaygroundCompletion({
        virtualKey,
        routeMode,
        provider: provider.trim() || undefined,
        model: model.trim() || undefined,
        promptRef: promptRef.trim() || undefined,
        systemPrompt,
        userPrompt,
        temperature: parsedTemp,
      });
      setPgResult(res);
    } catch (err) {
      setPgError(err instanceof Error ? err.message : "Playground request failed");
    } finally {
      setRunning(false);
    }
  };

  const errorRatePct =
    overview && overview.total_requests > 0
      ? ((overview.error_count / overview.total_requests) * 100).toFixed(2)
      : "0.00";

  return (
    <div className="split-2">
      <section className="card" aria-label="Gateway Overview">
        <div className="card-header">
          <h2>24h Overview &amp; Circuit Breakers</h2>
          <div className="row-actions">
            <button
              type="button"
              className="btn sm"
              onClick={() => {
                void onRefreshHealth();
                void loadOverview();
              }}
              disabled={loading}
            >
              {loading ? "Refreshing..." : "Refresh"}
            </button>
          </div>
        </div>

        {error && (
          <div className="banner error" role="alert">
            <span>{error}</span>
          </div>
        )}

        <div className="grid-kpis" style={{ marginBottom: 14 }}>
          <div className="kpi-card">
            <div className="kpi-label">Health</div>
            <div className="kpi-value">
              {health ? health.status.toUpperCase() : "UNKNOWN"}
            </div>
            <div className="kpi-sub">Region: {health?.region ?? "n/a"}</div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Requests (24h)</div>
            <div className="kpi-value">{overview ? overview.total_requests : "—"}</div>
            <div className="kpi-sub">
              Errors: {overview ? `${overview.error_count} (${errorRatePct}%)` : "—"}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">Cache Hit Rate</div>
            <div className="kpi-value">
              {overview ? `${(overview.cache.hit_rate * 100).toFixed(1)}%` : "—"}
            </div>
            <div className="kpi-sub">
              {overview
                ? `L1: ${overview.cache.hit_l1} · L2: ${overview.cache.hit_l2} · Miss: ${overview.cache.miss}`
                : "L1 + L2 semantic"}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">TTFT Latency</div>
            <div className="kpi-value">
              {overview?.latency_ms.p50_ttft_ms !== null &&
              overview?.latency_ms.p50_ttft_ms !== undefined
                ? `${overview.latency_ms.p50_ttft_ms} ms`
                : "—"}
            </div>
            <div className="kpi-sub">
              P95:{" "}
              {overview?.latency_ms.p95_ttft_ms !== null &&
              overview?.latency_ms.p95_ttft_ms !== undefined
                ? `${overview.latency_ms.p95_ttft_ms} ms`
                : "—"}
            </div>
          </div>
        </div>

        <h3 style={{ margin: "12px 0 8px", fontSize: 14 }}>
          Provider Circuit Breakers
        </h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Provider</th>
                <th>State</th>
                <th>EWMA TTFT</th>
                <th>Failures</th>
                <th>Daily Req / Tok</th>
                <th>Last Error</th>
              </tr>
            </thead>
            <tbody>
              {overview && overview.providers.length > 0 ? (
                overview.providers.map((p) => (
                  <tr key={p.provider}>
                    <td className="mono">{p.provider}</td>
                    <td>
                      <span className={circuitPillClass(p.circuit_state)}>
                        {p.circuit_state}
                      </span>
                    </td>
                    <td>{Math.round(p.ewma_ttft_ms)} ms</td>
                    <td>{p.consecutive_failures}</td>
                    <td>
                      {p.daily_requests} / {p.daily_tokens}
                    </td>
                    <td className="mono muted">{p.last_error_code ?? "—"}</td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={6} className="muted">
                    {hasAdminToken
                      ? "No provider telemetry rows yet."
                      : "Enter ADMIN_TOKEN to view provider circuit states."}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card" aria-label="Inference Playground">
        <div className="card-header">
          <h2>Inference Playground</h2>
          <span className="pill info">POST /v1/chat/completions</span>
        </div>

        <form onSubmit={handleRunPlayground} style={{ display: "grid", gap: 10 }}>
          <div className="field">
            <label htmlFor="pg-virtual-key">
              Virtual Key (<code>gw_live_...</code>, sessionStorage — separate from ADMIN_TOKEN)
            </label>
            <input
              id="pg-virtual-key"
              type="password"
              value={virtualKey}
              onChange={(e) => setVirtualKeyState(e.target.value)}
              placeholder="gw_live_..."
              autoComplete="off"
            />
          </div>

          <div className="form-grid">
            <div className="field">
              <label htmlFor="pg-route-mode">Route Mode</label>
              <select
                id="pg-route-mode"
                value={routeMode}
                onChange={(e) => setRouteMode(e.target.value as RouteMode)}
              >
                {ROUTE_MODES.map((mode) => (
                  <option key={mode} value={mode}>
                    {mode}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="pg-provider">Provider (optional / explicit)</label>
              <input
                id="pg-provider"
                type="text"
                value={provider}
                onChange={(e) => setProvider(e.target.value)}
                placeholder="groq, gemini, workers-ai..."
              />
            </div>

            <div className="field">
              <label htmlFor="pg-model">Model (optional)</label>
              <input
                id="pg-model"
                type="text"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder={routeMode === "explicit" ? "provider:model or model" : "optional override"}
              />
            </div>

            <div className="field">
              <label htmlFor="pg-prompt-ref">X-GW-Prompt (optional)</label>
              <input
                id="pg-prompt-ref"
                type="text"
                value={promptRef}
                onChange={(e) => setPromptRef(e.target.value)}
                placeholder="invoice_extract@v1"
              />
            </div>

            <div className="field">
              <label htmlFor="pg-temp">Temperature</label>
              <input
                id="pg-temp"
                type="number"
                step="0.1"
                min="0"
                max="2"
                value={temperature}
                onChange={(e) => setTemperature(e.target.value)}
              />
            </div>
          </div>

          <div className="field">
            <label htmlFor="pg-system">System Prompt (optional)</label>
            <textarea
              id="pg-system"
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              placeholder="Optional system instruction..."
            />
          </div>

          <div className="field">
            <label htmlFor="pg-user">User Prompt</label>
            <textarea
              id="pg-user"
              value={userPrompt}
              onChange={(e) => setUserPrompt(e.target.value)}
              required
            />
          </div>

          <div className="row-actions">
            <button type="submit" className="btn primary" disabled={running}>
              {running ? "Sending..." : "Send Completion"}
            </button>
          </div>
        </form>

        {pgError && (
          <div className="banner error" role="alert" style={{ marginTop: 12 }}>
            <span>{pgError}</span>
          </div>
        )}

        {pgResult && (
          <div style={{ marginTop: 14, display: "grid", gap: 8 }}>
            <div className="row-actions">
              <span className="pill info">
                Provider: {pgResult.provider ?? "—"}
              </span>
              <span className="pill">Model: {pgResult.modelUsed ?? "—"}</span>
              <span className="pill ok">
                Cache: {pgResult.cacheStatus ?? "—"}
              </span>
              <span className="pill">
                TTFT: {pgResult.ttftMs ? `${pgResult.ttftMs} ms` : "—"} · Client:{" "}
                {pgResult.totalClientMs} ms
              </span>
              {pgResult.usage?.total_tokens !== undefined && (
                <span className="pill">Tokens: {pgResult.usage.total_tokens}</span>
              )}
            </div>
            {pgResult.requestId && (
              <div className="muted mono">
                Request ID: {pgResult.requestId}
                {pgResult.promptVersion ? ` · Prompt: ${pgResult.promptVersion}` : ""}
                {pgResult.experimentRef ? ` · Exp: ${pgResult.experimentRef}` : ""}
              </div>
            )}
            <pre className="pre-box">{pgResult.content}</pre>
          </div>
        )}
      </section>
    </div>
  );
}
