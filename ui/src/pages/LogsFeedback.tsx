import { useCallback, useEffect, useMemo, useState } from "react";
import { adminFetch, type RequestLogRow } from "../api";

interface LogsFeedbackProps {
  hasAdminToken: boolean;
  tokenRevision: number;
}

interface FeedbackState {
  score: number;
  pending: boolean;
  message: string;
  error?: string;
}

const VALID_HTTP_STATUS_RE = /^[1-5]\d{2}$/;

function isValidStatusInput(raw: string): boolean {
  const trimmed = raw.trim();
  return trimmed.length === 0 || VALID_HTTP_STATUS_RE.test(trimmed);
}

export default function LogsFeedback({
  hasAdminToken,
  tokenRevision,
}: LogsFeedbackProps) {
  const [logs, setLogs] = useState<RequestLogRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Server query filters + client-side route/cache filters
  const [providerFilter, setProviderFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [debouncedProvider, setDebouncedProvider] = useState("");
  const [debouncedStatus, setDebouncedStatus] = useState("");
  const [routeFilter, setRouteFilter] = useState("");
  const [cacheFilter, setCacheFilter] = useState("");
  const [limit, setLimit] = useState("50");

  const [feedbackMap, setFeedbackMap] = useState<Record<string, FeedbackState>>({});

  useEffect(() => {
    const trimmedStatus = statusFilter.trim();
    const validStatus = isValidStatusInput(trimmedStatus);
    if (
      providerFilter === debouncedProvider &&
      (!validStatus || trimmedStatus === debouncedStatus)
    ) {
      return;
    }
    const timer = setTimeout(() => {
      setDebouncedProvider(providerFilter);
      if (validStatus) {
        setDebouncedStatus(trimmedStatus);
      }
    }, 180);
    return () => clearTimeout(timer);
  }, [providerFilter, statusFilter, debouncedProvider, debouncedStatus]);

  const loadLogs = useCallback(
    async (overrideProvider?: string, overrideStatus?: string) => {
      if (!hasAdminToken) {
        setLogs([]);
        setError(null);
        return;
      }
      setLoading(true);
      setError(null);
      try {
        const effectiveProvider = (overrideProvider ?? debouncedProvider).trim();
        const effectiveStatus = (overrideStatus ?? debouncedStatus).trim();
        const params = new URLSearchParams();
        if (effectiveProvider) params.set("provider", effectiveProvider);
        if (VALID_HTTP_STATUS_RE.test(effectiveStatus)) {
          params.set("status_code", effectiveStatus);
        }
        if (limit.trim()) params.set("limit", limit.trim());
        const qs = params.toString();
        const data = await adminFetch<{ logs: RequestLogRow[]; limit: number }>(
          `/admin/logs${qs ? `?${qs}` : ""}`,
        );
        setLogs(data.logs);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load logs");
      } finally {
        setLoading(false);
      }
    },
    [hasAdminToken, debouncedProvider, debouncedStatus, limit],
  );

  useEffect(() => {
    void loadLogs();
  }, [loadLogs, tokenRevision]);

  const statusInputInvalid =
    statusFilter.trim().length > 0 && !isValidStatusInput(statusFilter);

  const filteredLogs = useMemo(() => {
    return logs.filter((row) => {
      if (routeFilter && row.route_mode !== routeFilter) {
        return false;
      }
      if (cacheFilter && row.cache_status !== cacheFilter) {
        return false;
      }
      return true;
    });
  }, [logs, routeFilter, cacheFilter]);

  const submitFeedback = async (requestId: string, score: 1 | 0) => {
    const prev = feedbackMap[requestId];
    setFeedbackMap((cur) => ({
      ...cur,
      [requestId]: {
        score,
        pending: true,
        message: score === 1 ? "Saving 👍 (1.0)..." : "Saving 👎 (0.0)...",
      },
    }));

    try {
      const res = await adminFetch<{
        ok: boolean;
        request_id: string;
        flywheel_sample_id: string | null;
        judge_score: number;
        langfuse_queued?: boolean;
      }>("/admin/feedback", {
        method: "POST",
        body: JSON.stringify({
          request_id: requestId,
          score,
        }),
      });
      setFeedbackMap((cur) => ({
        ...cur,
        [requestId]: {
          score: res.judge_score,
          pending: false,
          message: res.flywheel_sample_id
            ? `Saved ${res.judge_score.toFixed(1)} (${res.flywheel_sample_id})`
            : `Saved ${res.judge_score.toFixed(1)} (Langfuse)`,
        },
      }));
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Feedback failed";
      setFeedbackMap((cur) => ({
        ...cur,
        [requestId]: {
          score: prev?.score ?? score,
          pending: false,
          message: prev?.message ?? "",
          error: msg,
        },
      }));
    }
  };

  return (
    <section className="card" aria-label="Request Logs and Feedback">
      <div className="card-header">
        <h2>Request Logs &amp; Inline Feedback</h2>
        <button
          type="button"
          className="btn sm"
          onClick={() =>
            void loadLogs(
              providerFilter,
              isValidStatusInput(statusFilter) ? statusFilter.trim() : "",
            )
          }
          disabled={loading}
        >
          {loading ? "Loading..." : "Refresh Logs"}
        </button>
      </div>

      <div className="form-grid" style={{ marginBottom: 14 }}>
        <div className="field">
          <label htmlFor="logs-route-filter">Route Mode</label>
          <select
            id="logs-route-filter"
            value={routeFilter}
            onChange={(e) => setRouteFilter(e.target.value)}
          >
            <option value="">All routes</option>
            <option value="auto:fastest">auto:fastest</option>
            <option value="auto:smart">auto:smart</option>
            <option value="auto:quota">auto:quota</option>
            <option value="auto:distilled">auto:distilled</option>
            <option value="auto:decision">auto:decision</option>
            <option value="decisions">decisions</option>
            <option value="live_token">live_token</option>
            <option value="explicit">explicit</option>
          </select>
        </div>

        <div className="field">
          <label htmlFor="logs-provider-filter">Provider (query)</label>
          <input
            id="logs-provider-filter"
            type="text"
            value={providerFilter}
            onChange={(e) => setProviderFilter(e.target.value)}
            placeholder="e.g. groq, cache, gemini"
          />
        </div>

        <div className="field">
          <label htmlFor="logs-status-filter">HTTP Status (query)</label>
          <input
            id="logs-status-filter"
            type="text"
            inputMode="numeric"
            maxLength={3}
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            placeholder="e.g. 200, 429, 502"
          />
          {statusInputInvalid && (
            <span className="muted" style={{ fontSize: 11 }}>
              Enter 3-digit HTTP status (100–599)
            </span>
          )}
        </div>

        <div className="field">
          <label htmlFor="logs-cache-filter">Cache Status</label>
          <select
            id="logs-cache-filter"
            value={cacheFilter}
            onChange={(e) => setCacheFilter(e.target.value)}
          >
            <option value="">All cache statuses</option>
            <option value="HIT-L1">HIT-L1</option>
            <option value="HIT-L2">HIT-L2</option>
            <option value="MISS">MISS</option>
            <option value="BYPASS">BYPASS</option>
          </select>
        </div>

        <div className="field">
          <label htmlFor="logs-limit">Limit</label>
          <select
            id="logs-limit"
            value={limit}
            onChange={(e) => setLimit(e.target.value)}
          >
            <option value="25">25</option>
            <option value="50">50</option>
            <option value="100">100</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="banner error" role="alert" style={{ marginBottom: 12 }}>
          <span>{error}</span>
        </div>
      )}

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Request ID</th>
              <th>Route</th>
              <th>Provider / Model</th>
              <th>Cache</th>
              <th>Status</th>
              <th>TTFT / Total</th>
              <th>Tokens</th>
              <th>Feedback</th>
            </tr>
          </thead>
          <tbody>
            {filteredLogs.length > 0 ? (
              filteredLogs.map((row) => {
                const fb = feedbackMap[row.id];
                return (
                  <tr key={row.id}>
                    <td className="mono">{row.id}</td>
                    <td className="mono">{row.route_mode}</td>
                    <td>
                      <div className="mono">{row.provider}</div>
                      <div className="muted mono">{row.model_used}</div>
                    </td>
                    <td>
                      <span
                        className={
                          row.cache_status.startsWith("HIT") ? "pill ok" : "pill"
                        }
                      >
                        {row.cache_status}
                      </span>
                    </td>
                    <td>
                      <span
                        className={
                          row.status_code >= 500
                            ? "pill danger"
                            : row.status_code >= 400
                              ? "pill warn"
                              : "pill ok"
                        }
                      >
                        {row.status_code}
                      </span>
                      {row.error_code && (
                        <div className="muted mono">{row.error_code}</div>
                      )}
                    </td>
                    <td>
                      {row.ttft_ms !== null ? `${row.ttft_ms} ms` : "—"} /{" "}
                      {row.total_ms} ms
                    </td>
                    <td>
                      {row.prompt_tokens + row.completion_tokens}
                    </td>
                    <td>
                      <div className="row-actions">
                        <button
                          type="button"
                          className="btn sm"
                          aria-label={`Thumbs up ${row.id}`}
                          disabled={fb?.pending}
                          onClick={() => void submitFeedback(row.id, 1)}
                        >
                          👍 1.0
                        </button>
                        <button
                          type="button"
                          className="btn sm"
                          aria-label={`Thumbs down ${row.id}`}
                          disabled={fb?.pending}
                          onClick={() => void submitFeedback(row.id, 0)}
                        >
                          👎 0.0
                        </button>
                      </div>
                      {fb && !fb.error && (
                        <div className="muted" style={{ marginTop: 4 }}>
                          {fb.message}
                        </div>
                      )}
                      {fb?.error && (
                        <div style={{ color: "#fca5a5", fontSize: 12, marginTop: 4 }}>
                          {fb.error}
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })
            ) : (
              <tr>
                <td colSpan={8} className="muted">
                  {hasAdminToken
                    ? "No matching request logs."
                    : "Enter ADMIN_TOKEN to view request logs."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
