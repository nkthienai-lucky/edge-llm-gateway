import { useCallback, useEffect, useState } from "react";
import {
  adminFetch,
  type ApiKeyRecord,
  type CachePurgeResponse,
  type CreatedApiKeyRecord,
  type ExperimentKind,
  type ExperimentRecord,
  type ExperimentStatus,
  type PromptRecord,
} from "../api";

interface ControlPlaneProps {
  hasAdminToken: boolean;
  tokenRevision: number;
}

export default function ControlPlane({
  hasAdminToken,
  tokenRevision,
}: ControlPlaneProps) {
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [prompts, setPrompts] = useState<PromptRecord[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Create key form
  const [keyName, setKeyName] = useState("");
  const [keyTenant, setKeyTenant] = useState("ten_default");
  const [keyScopes, setKeyScopes] = useState("chat,embed,mcp,decisions,live");
  const [keyRoutes, setKeyRoutes] = useState(
    "auto:fastest,auto:smart,auto:quota,auto:distilled,auto:decision",
  );
  const [keyRpm, setKeyRpm] = useState("20");
  const [keyRpd, setKeyRpd] = useState("500");
  const [createdKey, setCreatedKey] = useState<CreatedApiKeyRecord | null>(null);
  const [copiedKey, setCopiedKey] = useState(false);

  // Create prompt form
  const [promptSlug, setPromptSlug] = useState("");
  const [promptRoute, setPromptRoute] = useState("auto:smart");
  const [promptTemplate, setPromptTemplate] = useState("");
  const [promptSchema, setPromptSchema] = useState("");

  // Create experiment form
  const [expName, setExpName] = useState("");
  const [expKind, setExpKind] = useState<ExperimentKind>("prompt_ab");
  const [expControlRef, setExpControlRef] = useState("");
  const [expTreatmentRef, setExpTreatmentRef] = useState("");
  const [expTrafficPct, setExpTrafficPct] = useState("10");
  const [expStatus, setExpStatus] = useState<ExperimentStatus>("active");

  // Cache purge form
  const [purgeTenant, setPurgeTenant] = useState("");
  const [purgeKey, setPurgeKey] = useState("");
  const [purgeVectorize, setPurgeVectorize] = useState(true);
  const [resetBreakers, setResetBreakers] = useState(false);
  const [purgeResult, setPurgeResult] = useState<CachePurgeResponse | null>(null);

  const loadAll = useCallback(async () => {
    if (!hasAdminToken) {
      setKeys([]);
      setPrompts([]);
      setExperiments([]);
      setError(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [keysRes, promptsRes, expRes] = await Promise.all([
        adminFetch<{ keys: ApiKeyRecord[] }>("/admin/keys"),
        adminFetch<{ prompts: PromptRecord[] }>("/admin/prompts?active_only=false"),
        adminFetch<{ experiments: ExperimentRecord[] }>("/admin/experiments"),
      ]);
      setKeys(keysRes.keys);
      setPrompts(promptsRes.prompts);
      setExperiments(expRes.experiments);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load control plane");
    } finally {
      setLoading(false);
    }
  }, [hasAdminToken]);

  useEffect(() => {
    void loadAll();
  }, [loadAll, tokenRevision]);

  const handleCreateKey = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    setCopiedKey(false);
    try {
      const created = await adminFetch<CreatedApiKeyRecord>("/admin/keys", {
        method: "POST",
        body: JSON.stringify({
          name: keyName.trim(),
          tenant_id: keyTenant.trim() || "ten_default",
          scopes: keyScopes,
          allowed_routes: keyRoutes,
          rpm_limit: Number(keyRpm) || 20,
          rpd_limit: Number(keyRpd) || 500,
        }),
      });
      setCreatedKey(created);
      setKeyName("");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create API key");
    }
  };

  const handleRevokeKey = async (id: string) => {
    setError(null);
    try {
      await adminFetch<{ id: string; revoked: boolean }>(
        `/admin/keys/${encodeURIComponent(id)}`,
        {
          method: "DELETE",
        },
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to revoke API key");
    }
  };

  const handleCreatePrompt = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    try {
      await adminFetch<PromptRecord>("/admin/prompts", {
        method: "POST",
        body: JSON.stringify({
          slug: promptSlug.trim(),
          default_route: promptRoute,
          system_template: promptTemplate,
          json_schema: promptSchema.trim() ? promptSchema.trim() : null,
          is_active: true,
        }),
      });
      setPromptSlug("");
      setPromptTemplate("");
      setPromptSchema("");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create prompt");
    }
  };

  const handleTogglePrompt = async (prompt: PromptRecord) => {
    setError(null);
    try {
      await adminFetch<PromptRecord>(
        `/admin/prompts/${encodeURIComponent(prompt.id)}`,
        {
          method: "PATCH",
          body: JSON.stringify({ is_active: !prompt.is_active }),
        },
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update prompt");
    }
  };

  const handleCreateExperiment = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    try {
      await adminFetch<ExperimentRecord>("/admin/experiments", {
        method: "POST",
        body: JSON.stringify({
          name: expName.trim(),
          kind: expKind,
          control_ref: expControlRef.trim(),
          treatment_ref: expTreatmentRef.trim(),
          traffic_pct: Number(expTrafficPct),
          status: expStatus,
        }),
      });
      setExpName("");
      setExpControlRef("");
      setExpTreatmentRef("");
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create experiment");
    }
  };

  const handlePatchExperiment = async (id: string, status: ExperimentStatus) => {
    setError(null);
    try {
      await adminFetch<ExperimentRecord>(
        `/admin/experiments/${encodeURIComponent(id)}`,
        {
          method: "PATCH",
          body: JSON.stringify({ status }),
        },
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update experiment");
    }
  };

  const handlePurgeCache = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    try {
      const payload: Record<string, unknown> = {
        purge_vectorize: purgeVectorize,
        reset_circuit_breakers: resetBreakers,
      };
      if (purgeTenant.trim()) payload.tenant_id = purgeTenant.trim();
      if (purgeKey.trim()) payload.cache_key = purgeKey.trim();

      const res = await adminFetch<CachePurgeResponse>("/admin/cache/purge", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setPurgeResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Cache purge failed");
    }
  };

  const copyRawKey = async () => {
    if (!createdKey) return;
    try {
      await navigator.clipboard?.writeText(createdKey.raw_key);
      setCopiedKey(true);
    } catch {
      setCopiedKey(false);
    }
  };

  return (
    <div style={{ display: "grid", gap: 16 }}>
      {error && (
        <div className="banner error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="btn sm"
            onClick={() => void loadAll()}
            disabled={loading}
          >
            Retry
          </button>
        </div>
      )}

      <section className="card" aria-label="Virtual Keys">
        <div className="card-header">
          <h2>Virtual Keys</h2>
          <button
            type="button"
            className="btn sm"
            onClick={() => void loadAll()}
            disabled={loading}
          >
            {loading ? "Refreshing..." : "Refresh"}
          </button>
        </div>

        <form onSubmit={handleCreateKey} className="form-grid" style={{ marginBottom: 12 }}>
          <div className="field">
            <label htmlFor="key-name">Key Name</label>
            <input
              id="key-name"
              type="text"
              value={keyName}
              onChange={(e) => setKeyName(e.target.value)}
              placeholder="e.g. staging-eval"
              required
            />
          </div>
          <div className="field">
            <label htmlFor="key-tenant">Tenant ID</label>
            <input
              id="key-tenant"
              type="text"
              value={keyTenant}
              onChange={(e) => setKeyTenant(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="key-scopes">Scopes (CSV)</label>
            <input
              id="key-scopes"
              type="text"
              value={keyScopes}
              onChange={(e) => setKeyScopes(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="key-routes">Allowed Routes (CSV)</label>
            <input
              id="key-routes"
              type="text"
              value={keyRoutes}
              onChange={(e) => setKeyRoutes(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="key-rpm">RPM Limit</label>
            <input
              id="key-rpm"
              type="number"
              min="1"
              value={keyRpm}
              onChange={(e) => setKeyRpm(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="key-rpd">RPD Limit</label>
            <input
              id="key-rpd"
              type="number"
              min="1"
              value={keyRpd}
              onChange={(e) => setKeyRpd(e.target.value)}
            />
          </div>
          <div className="field" style={{ justifyContent: "flex-end" }}>
            <button type="submit" className="btn primary">
              Create Virtual Key
            </button>
          </div>
        </form>

        {createdKey && (
          <div className="banner ok" style={{ marginBottom: 12 }} data-testid="new-key-box">
            <div>
              <div>
                <strong>Plaintext key shown once — copy now:</strong>
              </div>
              <code className="mono">{createdKey.raw_key}</code>
            </div>
            <div className="row-actions">
              <button type="button" className="btn sm" onClick={() => void copyRawKey()}>
                {copiedKey ? "Copied" : "Copy"}
              </button>
              <button
                type="button"
                className="btn sm"
                onClick={() => setCreatedKey(null)}
              >
                Dismiss
              </button>
            </div>
          </div>
        )}

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Name / ID</th>
                <th>Prefix</th>
                <th>Tenant</th>
                <th>Routes</th>
                <th>Limits (RPM/RPD)</th>
                <th>Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {keys.length > 0 ? (
                keys.map((k) => (
                  <tr key={k.id}>
                    <td>
                      <div>{k.name}</div>
                      <div className="muted mono">{k.id}</div>
                    </td>
                    <td className="mono">{k.key_prefix}</td>
                    <td className="mono">{k.tenant_id}</td>
                    <td className="mono">{k.allowed_routes.join(", ")}</td>
                    <td>
                      {k.rpm_limit} / {k.rpd_limit}
                    </td>
                    <td>
                      <span className={k.is_active ? "pill ok" : "pill danger"}>
                        {k.is_active ? "active" : "revoked"}
                      </span>
                    </td>
                    <td>
                      {k.is_active && (
                        <button
                          type="button"
                          className="btn danger sm"
                          onClick={() => void handleRevokeKey(k.id)}
                        >
                          Revoke
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={7} className="muted">
                    No virtual keys found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <div className="split-2">
        <section className="card" aria-label="Prompt Registry">
          <div className="card-header">
            <h2>Prompt Templates</h2>
          </div>

          <form onSubmit={handleCreatePrompt} style={{ display: "grid", gap: 10, marginBottom: 14 }}>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="prompt-slug">Slug</label>
                <input
                  id="prompt-slug"
                  type="text"
                  value={promptSlug}
                  onChange={(e) => setPromptSlug(e.target.value)}
                  placeholder="invoice_extract"
                  required
                />
              </div>
              <div className="field">
                <label htmlFor="prompt-route">Default Route</label>
                <select
                  id="prompt-route"
                  value={promptRoute}
                  onChange={(e) => setPromptRoute(e.target.value)}
                >
                  <option value="auto:smart">auto:smart</option>
                  <option value="auto:fastest">auto:fastest</option>
                  <option value="auto:quota">auto:quota</option>
                  <option value="auto:distilled">auto:distilled</option>
                  <option value="auto:decision">auto:decision</option>
                </select>
              </div>
            </div>

            <div className="field">
              <label htmlFor="prompt-template">System Template</label>
              <textarea
                id="prompt-template"
                value={promptTemplate}
                onChange={(e) => setPromptTemplate(e.target.value)}
                placeholder="Extract fields strictly matching the JSON schema."
                required
              />
            </div>

            <div className="field">
              <label htmlFor="prompt-schema">JSON Schema (optional)</label>
              <textarea
                id="prompt-schema"
                value={promptSchema}
                onChange={(e) => setPromptSchema(e.target.value)}
                placeholder='{"type":"object","properties":{"total":{"type":"number"}}}'
              />
            </div>

            <div>
              <button type="submit" className="btn primary">
                Create Prompt Version
              </button>
            </div>
          </form>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Ref</th>
                  <th>Route</th>
                  <th>Template</th>
                  <th>Status</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {prompts.length > 0 ? (
                  prompts.map((p) => (
                    <tr key={p.id}>
                      <td className="mono">{p.prompt_ref}</td>
                      <td className="mono">{p.default_route}</td>
                      <td className="muted">
                        {p.system_template.length > 80
                          ? `${p.system_template.slice(0, 80)}...`
                          : p.system_template}
                      </td>
                      <td>
                        <span className={p.is_active ? "pill ok" : "pill"}>
                          {p.is_active ? "active" : "inactive"}
                        </span>
                      </td>
                      <td>
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => void handleTogglePrompt(p)}
                        >
                          {p.is_active ? "Deactivate" : "Activate"}
                        </button>
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={5} className="muted">
                      No prompt versions registered.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <div style={{ display: "grid", gap: 16 }}>
          <section className="card" aria-label="Experiments">
            <div className="card-header">
              <h2>A/B, Canary &amp; Shadow Experiments</h2>
            </div>

            <form
              onSubmit={handleCreateExperiment}
              style={{ display: "grid", gap: 10, marginBottom: 14 }}
            >
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="exp-name">Name</label>
                  <input
                    id="exp-name"
                    type="text"
                    value={expName}
                    onChange={(e) => setExpName(e.target.value)}
                    placeholder="student-canary-v1"
                    required
                  />
                </div>
                <div className="field">
                  <label htmlFor="exp-kind">Kind</label>
                  <select
                    id="exp-kind"
                    value={expKind}
                    onChange={(e) => setExpKind(e.target.value as ExperimentKind)}
                  >
                    <option value="prompt_ab">prompt_ab</option>
                    <option value="model_canary">model_canary</option>
                    <option value="model_shadow">model_shadow</option>
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="exp-control">Control Ref</label>
                  <input
                    id="exp-control"
                    type="text"
                    value={expControlRef}
                    onChange={(e) => setExpControlRef(e.target.value)}
                    placeholder={
                      expKind === "prompt_ab"
                        ? "invoice_extract@v1"
                        : "auto:smart"
                    }
                    required
                  />
                </div>
                <div className="field">
                  <label htmlFor="exp-treatment">Treatment Ref</label>
                  <input
                    id="exp-treatment"
                    type="text"
                    value={expTreatmentRef}
                    onChange={(e) => setExpTreatmentRef(e.target.value)}
                    placeholder={
                      expKind === "prompt_ab"
                        ? "invoice_extract@v2"
                        : "cf-byo-lora:student-v1"
                    }
                    required
                  />
                </div>
                <div className="field">
                  <label htmlFor="exp-pct">Traffic %</label>
                  <input
                    id="exp-pct"
                    type="number"
                    min="0"
                    max="100"
                    value={expTrafficPct}
                    onChange={(e) => setExpTrafficPct(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="exp-status">Initial Status</label>
                  <select
                    id="exp-status"
                    value={expStatus}
                    onChange={(e) =>
                      setExpStatus(e.target.value as ExperimentStatus)
                    }
                  >
                    <option value="active">active</option>
                    <option value="draft">draft</option>
                    <option value="paused">paused</option>
                  </select>
                </div>
              </div>
              <div>
                <button type="submit" className="btn primary">
                  Create Experiment
                </button>
              </div>
            </form>

            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>Kind</th>
                    <th>Control → Treatment</th>
                    <th>%</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.length > 0 ? (
                    experiments.map((exp) => (
                      <tr key={exp.id}>
                        <td>{exp.name}</td>
                        <td className="mono">{exp.kind}</td>
                        <td className="mono">
                          {exp.control_ref} → {exp.treatment_ref}
                        </td>
                        <td>{exp.traffic_pct}%</td>
                        <td>
                          <span
                            className={
                              exp.status === "active" || exp.status === "promoted"
                                ? "pill ok"
                                : exp.status === "rolled_back"
                                  ? "pill danger"
                                  : "pill"
                            }
                          >
                            {exp.status}
                          </span>
                        </td>
                        <td>
                          <div className="row-actions">
                            {exp.status !== "active" && (
                              <button
                                type="button"
                                className="btn sm"
                                onClick={() =>
                                  void handlePatchExperiment(exp.id, "active")
                                }
                              >
                                Activate
                              </button>
                            )}
                            {exp.status === "active" && (
                              <button
                                type="button"
                                className="btn sm"
                                onClick={() =>
                                  void handlePatchExperiment(exp.id, "paused")
                                }
                              >
                                Pause
                              </button>
                            )}
                            {exp.status !== "rolled_back" && (
                              <button
                                type="button"
                                className="btn danger sm"
                                onClick={() =>
                                  void handlePatchExperiment(
                                    exp.id,
                                    "rolled_back",
                                  )
                                }
                              >
                                Rollback
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td colSpan={6} className="muted">
                        No experiments configured.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="card" aria-label="Cache Purge">
            <div className="card-header">
              <h2>Cache Purge &amp; Breaker Reset</h2>
            </div>

            <form onSubmit={handlePurgeCache} style={{ display: "grid", gap: 10 }}>
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="purge-tenant">Tenant ID (optional)</label>
                  <input
                    id="purge-tenant"
                    type="text"
                    value={purgeTenant}
                    onChange={(e) => setPurgeTenant(e.target.value)}
                    placeholder="All tenants if empty"
                  />
                </div>
                <div className="field">
                  <label htmlFor="purge-key">Cache Key (optional)</label>
                  <input
                    id="purge-key"
                    type="text"
                    value={purgeKey}
                    onChange={(e) => setPurgeKey(e.target.value)}
                    placeholder="Exact sha256 cache_key"
                  />
                </div>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={purgeVectorize}
                  onChange={(e) => setPurgeVectorize(e.target.checked)}
                />
                <span>Purge L2 Vectorize semantic cache embeddings (`purge_vectorize`)</span>
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={resetBreakers}
                  onChange={(e) => setResetBreakers(e.target.checked)}
                />
                <span>Reset all provider circuit breakers (`reset_circuit_breakers`)</span>
              </label>

              <div>
                <button type="submit" className="btn danger">
                  Purge Cache
                </button>
              </div>
            </form>

            {purgeResult && (
              <div className="banner ok" style={{ marginTop: 12 }}>
                <span>
                  Purged {purgeResult.purged_rows} L1 rows ·{" "}
                  {purgeResult.purged_vectors} L2 vectors · Breakers reset:{" "}
                  {purgeResult.circuit_breakers_reset ? "yes" : "no"}
                </span>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
