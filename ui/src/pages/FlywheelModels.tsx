import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  adminFetch,
  adminFetchText,
  evaluatePromotionGate,
  listModels,
  triggerFlywheelAutoJudge,
  type FlywheelSampleRecord,
  type FlywheelSplit,
  type ModelVersionRecord,
} from "../api";

interface FlywheelModelsProps {
  hasAdminToken: boolean;
  tokenRevision: number;
}

interface SampleDraft {
  split: FlywheelSplit;
  judgeScore: string;
}

interface StatusBanner {
  kind: "ok" | "warn" | "error";
  text: string;
}

export default function FlywheelModels({
  hasAdminToken,
  tokenRevision,
}: FlywheelModelsProps) {
  const [samples, setSamples] = useState<FlywheelSampleRecord[]>([]);
  const [models, setModels] = useState<ModelVersionRecord[]>([]);
  const [promotionMaxP95TtftMs, setPromotionMaxP95TtftMs] = useState(1200);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exportStatus, setExportStatus] = useState<StatusBanner | null>(null);
  const [judgeStatus, setJudgeStatus] = useState<StatusBanner | null>(null);
  const [exporting, setExporting] = useState(false);
  const [autoJudging, setAutoJudging] = useState(false);

  const tokenRevRef = useRef(tokenRevision);
  tokenRevRef.current = tokenRevision;
  const loadSeqRef = useRef(0);
  const exportingRef = useRef(false);
  const autoJudgingRef = useRef(false);

  // Sample filters
  const [splitFilter, setSplitFilter] = useState("");
  const [schemaFilter, setSchemaFilter] = useState("");
  const [minScoreFilter, setMinScoreFilter] = useState("");
  const [teacherFilter, setTeacherFilter] = useState("");

  // Inline edits per sample id
  const [drafts, setDrafts] = useState<Record<string, SampleDraft>>({});

  // Register model form
  const [baseModel, setBaseModel] = useState("Qwen/Qwen3.5-4B");
  const [method, setMethod] = useState<ModelVersionRecord["method"]>("qlora_sft");
  const [quantization, setQuantization] = useState("nvfp4");
  const [servingTarget, setServingTarget] =
    useState<ModelVersionRecord["serving_target"]>("modal-vllm");
  const [artifactUri, setArtifactUri] = useState("");
  const [artifactSha, setArtifactSha] = useState("");
  const [evalSha, setEvalSha] = useState("");
  const [schemaRate, setSchemaRate] = useState("0.96");
  const [fieldF1, setFieldF1] = useState("0.88");
  const [teacherF1, setTeacherF1] = useState("0.92");
  const [abstentionAcc, setAbstentionAcc] = useState("0.93");
  const [p95TtftMs, setP95TtftMs] = useState("650");

  const loadData = useCallback(async (): Promise<boolean> => {
    const seq = ++loadSeqRef.current;
    const revAtStart = tokenRevRef.current;
    if (!hasAdminToken) {
      setSamples([]);
      setModels([]);
      setPromotionMaxP95TtftMs(1200);
      setError(null);
      setExportStatus(null);
      setJudgeStatus(null);
      return true;
    }
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams();
      if (splitFilter) params.set("split", splitFilter);
      if (schemaFilter) params.set("schema_valid", schemaFilter);
      if (minScoreFilter.trim()) {
        params.set("min_judge_score", minScoreFilter.trim());
      }
      const qs = params.toString();

      const [samplesRes, modelsRes] = await Promise.all([
        adminFetch<{ samples: FlywheelSampleRecord[] }>(
          `/admin/flywheel/samples${qs ? `?${qs}` : ""}`,
        ),
        listModels(),
      ]);
      if (seq !== loadSeqRef.current || revAtStart !== tokenRevRef.current) {
        return false;
      }
      setSamples(samplesRes.samples);
      setModels(modelsRes.models);
      setPromotionMaxP95TtftMs(
        typeof modelsRes.promotion_max_p95_ttft_ms === "number" &&
          Number.isFinite(modelsRes.promotion_max_p95_ttft_ms) &&
          modelsRes.promotion_max_p95_ttft_ms >= 1
          ? Math.trunc(modelsRes.promotion_max_p95_ttft_ms)
          : 1200,
      );
      setDrafts((cur) => {
        const next: Record<string, SampleDraft> = { ...cur };
        for (const s of samplesRes.samples) {
          next[s.id] = {
            split: s.split,
            judgeScore: s.judge_score === null ? "" : String(s.judge_score),
          };
        }
        return next;
      });
      return true;
    } catch (err) {
      if (seq === loadSeqRef.current && revAtStart === tokenRevRef.current) {
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load flywheel & models",
        );
      }
      return false;
    } finally {
      if (seq === loadSeqRef.current && revAtStart === tokenRevRef.current) {
        setLoading(false);
      }
    }
  }, [hasAdminToken, splitFilter, schemaFilter, minScoreFilter]);

  useEffect(() => {
    void loadData();
  }, [loadData, tokenRevision]);

  const filteredSamples = useMemo(() => {
    const query = teacherFilter.trim().toLowerCase();
    if (!query) return samples;
    return samples.filter(
      (s) =>
        s.teacher_provider.toLowerCase().includes(query) ||
        s.teacher_model.toLowerCase().includes(query),
    );
  }, [samples, teacherFilter]);

  const handleSaveSample = async (sampleId: string) => {
    const draft = drafts[sampleId];
    if (!draft) return;
    setError(null);
    try {
      const trimmedScore = draft.judgeScore.trim();
      const judge_score = trimmedScore === "" ? null : Number(trimmedScore);
      await adminFetch<FlywheelSampleRecord>(
        `/admin/flywheel/samples/${encodeURIComponent(sampleId)}`,
        {
          method: "PATCH",
          body: JSON.stringify({
            split: draft.split,
            judge_score,
          }),
        },
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update sample");
    }
  };

  const handleExportNdjson = async () => {
    if (exportingRef.current || !hasAdminToken) return;
    exportingRef.current = true;
    const revAtStart = tokenRevRef.current;
    setError(null);
    setExportStatus(null);
    setExporting(true);
    try {
      const params = new URLSearchParams();
      if (splitFilter) params.set("split", splitFilter);
      if (minScoreFilter.trim()) params.set("min_score", minScoreFilter.trim());
      const qs = params.toString();
      const ndjson = await adminFetchText(
        `/admin/flywheel/export${qs ? `?${qs}` : ""}`,
      );
      if (revAtStart !== tokenRevRef.current) {
        return;
      }
      const count = ndjson
        .split("\n")
        .filter((line) => line.trim().length > 0).length;

      if (typeof URL.createObjectURL === "function") {
        const blob = new Blob([ndjson], { type: "application/x-ndjson" });
        const href = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = href;
        anchor.download = "flywheel-samples.ndjson";
        anchor.click();
        URL.revokeObjectURL(href);
      }
      setExportStatus({
        kind: "ok",
        text: `Exported ${count} NDJSON sample(s).`,
      });
    } catch (err) {
      if (revAtStart === tokenRevRef.current) {
        setError(err instanceof Error ? err.message : "Failed to export NDJSON");
      }
    } finally {
      exportingRef.current = false;
      setExporting(false);
    }
  };

  const handleAutoJudge = async () => {
    if (autoJudgingRef.current || !hasAdminToken) return;
    autoJudgingRef.current = true;
    const revAtStart = tokenRevRef.current;
    setError(null);
    setJudgeStatus(null);
    setAutoJudging(true);
    try {
      const res = await triggerFlywheelAutoJudge({ limit: 20 });
      if (revAtStart !== tokenRevRef.current) {
        return;
      }
      const hasFailures = res.failed_count > 0;
      const summary = `Decision-1 judged ${res.judged_count} sample(s): train=${res.split_counts.train}, dpo_pref=${res.split_counts.dpo_pref}, excluded=${res.split_counts.excluded}${hasFailures ? `, failed=${res.failed_count}` : ""}${res.budget_exhausted ? " (budget limit reached)" : ""}.`;
      const banner: StatusBanner = {
        kind: hasFailures
          ? res.judged_count === 0
            ? "error"
            : "warn"
          : res.budget_exhausted
            ? "warn"
            : "ok",
        text: summary,
      };
      const reloaded = await loadData();
      if (revAtStart === tokenRevRef.current) {
        setJudgeStatus(reloaded ? banner : null);
      }
    } catch (err) {
      if (revAtStart === tokenRevRef.current) {
        setError(
          err instanceof Error ? err.message : "Failed to auto-judge samples",
        );
      }
    } finally {
      autoJudgingRef.current = false;
      setAutoJudging(false);
    }
  };

  const handleRegisterModel = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    try {
      await adminFetch<ModelVersionRecord>("/admin/models", {
        method: "POST",
        body: JSON.stringify({
          base_model: baseModel.trim(),
          method,
          quantization,
          serving_target: servingTarget,
          artifact_uri: artifactUri.trim(),
          artifact_sha256: artifactSha.trim(),
          eval_dataset_sha256: evalSha.trim(),
          schema_pass_rate: Number(schemaRate),
          field_f1: Number(fieldF1),
          teacher_field_f1: teacherF1.trim() ? Number(teacherF1) : null,
          abstention_accuracy: Number(abstentionAcc),
          p95_ttft_ms: Math.round(Number(p95TtftMs)),
          status: "candidate",
        }),
      });
      setArtifactUri("");
      setArtifactSha("");
      setEvalSha("");
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to register model");
    }
  };

  const handlePromoteModel = async (
    model: ModelVersionRecord,
    targetStatus: "canary" | "active" | "archived",
  ) => {
    const validTarget =
      (model.status === "candidate" &&
        (targetStatus === "canary" || targetStatus === "archived")) ||
      (model.status === "canary" &&
        (targetStatus === "active" || targetStatus === "archived")) ||
      (model.status === "active" && targetStatus === "archived");
    if (!validTarget) {
      setError(
        `Invalid lifecycle transition: '${model.status}' -> '${targetStatus}'.`,
      );
      return;
    }

    setError(null);
    try {
      await adminFetch<ModelVersionRecord>(
        `/admin/models/${encodeURIComponent(model.id)}`,
        {
          method: "PATCH",
          body: JSON.stringify({ status: targetStatus }),
        },
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Model transition failed");
    }
  };

  return (
    <div style={{ display: "grid", gap: 16 }}>
      {error && (
        <div className="banner error" role="alert">
          <span>{error}</span>
        </div>
      )}

      <section className="card" aria-label="Model Registry and Promotion Gate">
        <div className="card-header">
          <h2>Model Registry &amp; Promotion Gate</h2>
          <div className="row-actions">
            <span className="pill" data-testid="promotion-ttft-limit">
              P95 TTFT &lt;= {promotionMaxP95TtftMs} ms
            </span>
            <button
              type="button"
              className="btn sm"
              onClick={() => void loadData()}
              disabled={loading}
            >
              {loading ? "Refreshing..." : "Refresh"}
            </button>
          </div>
        </div>

        <form
          onSubmit={handleRegisterModel}
          className="form-grid"
          style={{ marginBottom: 16 }}
        >
          <div className="field">
            <label htmlFor="mv-base">Base Model</label>
            <input
              id="mv-base"
              type="text"
              value={baseModel}
              onChange={(e) => setBaseModel(e.target.value)}
              required
            />
          </div>
          <div className="field">
            <label htmlFor="mv-method">Method</label>
            <select
              id="mv-method"
              value={method}
              onChange={(e) =>
                setMethod(e.target.value as ModelVersionRecord["method"])
              }
            >
              <option value="qlora_sft">qlora_sft</option>
              <option value="bf16_lora_sft">bf16_lora_sft</option>
              <option value="dpo">dpo</option>
              <option value="grpo">grpo</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="mv-quant">Quantization</label>
            <select
              id="mv-quant"
              value={quantization}
              onChange={(e) => setQuantization(e.target.value)}
            >
              <option value="nvfp4">nvfp4</option>
              <option value="unquantized_lora">unquantized_lora</option>
              <option value="gguf_dynamic_2_0">gguf_dynamic_2_0</option>
              <option value="gguf_q4_k_m">gguf_q4_k_m</option>
              <option value="gguf_iq3_s">gguf_iq3_s</option>
              <option value="awq_4bit">awq_4bit</option>
              <option value="fp8">fp8</option>
              <option value="fp16">fp16</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="mv-target">Serving Target</label>
            <select
              id="mv-target"
              value={servingTarget}
              onChange={(e) =>
                setServingTarget(
                  e.target.value as ModelVersionRecord["serving_target"],
                )
              }
            >
              <option value="modal-vllm">modal-vllm</option>
              <option value="cf-byo-lora">cf-byo-lora</option>
              <option value="local-llama-server">local-llama-server</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="mv-uri">Artifact URI</label>
            <input
              id="mv-uri"
              type="text"
              value={artifactUri}
              onChange={(e) => setArtifactUri(e.target.value)}
              placeholder="hf://org/model@rev"
              required
            />
          </div>
          <div className="field">
            <label htmlFor="mv-sha">Artifact SHA-256</label>
            <input
              id="mv-sha"
              type="text"
              value={artifactSha}
              onChange={(e) => setArtifactSha(e.target.value)}
              required
            />
          </div>
          <div className="field">
            <label htmlFor="mv-eval-sha">Eval Dataset SHA-256</label>
            <input
              id="mv-eval-sha"
              type="text"
              value={evalSha}
              onChange={(e) => setEvalSha(e.target.value)}
              required
            />
          </div>
          <div className="field">
            <label htmlFor="mv-schema-rate">Schema Pass Rate (0..1)</label>
            <input
              id="mv-schema-rate"
              type="number"
              step="0.01"
              min="0"
              max="1"
              value={schemaRate}
              onChange={(e) => setSchemaRate(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="mv-f1">Field F1 (0..1)</label>
            <input
              id="mv-f1"
              type="number"
              step="0.01"
              min="0"
              max="1"
              value={fieldF1}
              onChange={(e) => setFieldF1(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="mv-teacher-f1">Teacher Field F1 (0..1)</label>
            <input
              id="mv-teacher-f1"
              type="number"
              step="0.01"
              min="0"
              max="1"
              value={teacherF1}
              onChange={(e) => setTeacherF1(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="mv-abstain">Abstention Acc (0..1)</label>
            <input
              id="mv-abstain"
              type="number"
              step="0.01"
              min="0"
              max="1"
              value={abstentionAcc}
              onChange={(e) => setAbstentionAcc(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="mv-ttft">P95 TTFT (ms)</label>
            <input
              id="mv-ttft"
              type="number"
              min="0"
              value={p95TtftMs}
              onChange={(e) => setP95TtftMs(e.target.value)}
            />
          </div>
          <div className="field" style={{ justifyContent: "flex-end" }}>
            <button type="submit" className="btn primary">
              Register Candidate
            </button>
          </div>
        </form>

        <div style={{ display: "grid", gap: 12 }}>
          {models.length > 0 ? (
            models.map((m) => {
              const gate = evaluatePromotionGate(m, promotionMaxP95TtftMs);
              const canOfferPromote =
                (m.status === "candidate" && gate.nextStatus === "canary") ||
                (m.status === "canary" && gate.nextStatus === "active");
              const promoteLabel =
                gate.nextStatus === "canary"
                  ? "Promote to Canary"
                  : gate.nextStatus === "active"
                    ? "Promote to Active"
                    : m.status === "active"
                      ? "Active"
                      : "Archived";

              return (
                <div
                  key={m.id}
                  className="kpi-card"
                  data-testid={`model-card-${m.id}`}
                >
                  <div className="card-header" style={{ marginBottom: 6 }}>
                    <div>
                      <strong className="mono">{m.id}</strong>{" "}
                      <span className="muted">
                        · {m.base_model} · {m.method} · {m.quantization} ·{" "}
                        {m.serving_target}
                      </span>
                    </div>
                    <div className="row-actions">
                      <span
                        className={
                          m.status === "active"
                            ? "pill ok"
                            : m.status === "canary"
                              ? "pill info"
                              : m.status === "archived"
                                ? "pill"
                                : "pill warn"
                        }
                      >
                        {m.status}
                      </span>

                      {canOfferPromote && gate.nextStatus && (
                        <button
                          type="button"
                          className="btn primary sm"
                          disabled={!gate.eligible}
                          title={
                            gate.eligible
                              ? `Promote ${m.id} to ${gate.nextStatus}`
                              : `Promotion blocked: ${gate.failures.join("; ")}`
                          }
                          onClick={() =>
                            void handlePromoteModel(m, gate.nextStatus!)
                          }
                        >
                          {promoteLabel}
                        </button>
                      )}

                      {m.status !== "archived" && (
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => void handlePromoteModel(m, "archived")}
                        >
                          Archive
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="gate-grid">
                    {gate.checks.map((chk) => (
                      <div
                        key={chk.label}
                        className={`gate-item ${chk.passed ? "pass" : "fail"}`}
                      >
                        <div className="muted">{chk.label}</div>
                        <div>
                          <strong>{chk.actual}</strong>{" "}
                          <span className="muted">({chk.target})</span>
                        </div>
                      </div>
                    ))}
                  </div>

                  {!gate.eligible && gate.nextStatus && (
                    <div
                      role="status"
                      style={{ color: "#fca5a5", fontSize: 12, marginTop: 8 }}
                    >
                      Gate blocked: {gate.failures.join(" · ")}
                    </div>
                  )}
                </div>
              );
            })
          ) : (
            <div className="muted">
              {hasAdminToken
                ? "No registered student models yet."
                : "Enter ADMIN_TOKEN to inspect model versions."}
            </div>
          )}
        </div>
      </section>

      <section className="card" aria-label="Flywheel Samples">
        <div className="card-header">
          <h2>Data Flywheel Samples</h2>
          <div className="row-actions">
            <button
              type="button"
              className="btn sm"
              onClick={() => void handleAutoJudge()}
              disabled={!hasAdminToken || autoJudging}
            >
              {autoJudging ? "Judging..." : "Auto-Judge (Decision-1)"}
            </button>
            <button
              type="button"
              className="btn primary sm"
              onClick={() => void handleExportNdjson()}
              disabled={!hasAdminToken || exporting}
            >
              {exporting ? "Exporting..." : "Export NDJSON"}
            </button>
          </div>
        </div>

        {judgeStatus && (
          <div
            className={`banner ${judgeStatus.kind}`}
            role={judgeStatus.kind === "error" ? "alert" : "status"}
            style={{ marginBottom: 12 }}
          >
            <span>{judgeStatus.text}</span>
          </div>
        )}

        {exportStatus && (
          <div
            className={`banner ${exportStatus.kind}`}
            role={exportStatus.kind === "error" ? "alert" : "status"}
            style={{ marginBottom: 12 }}
          >
            <span>{exportStatus.text}</span>
          </div>
        )}

        <div className="form-grid" style={{ marginBottom: 12 }}>
          <div className="field">
            <label htmlFor="flw-split-filter">Split</label>
            <select
              id="flw-split-filter"
              value={splitFilter}
              onChange={(e) => setSplitFilter(e.target.value)}
            >
              <option value="">All splits</option>
              <option value="unassigned">unassigned</option>
              <option value="train">train</option>
              <option value="dpo_pref">dpo_pref</option>
              <option value="excluded">excluded</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="flw-schema-filter">Schema Valid</label>
            <select
              id="flw-schema-filter"
              value={schemaFilter}
              onChange={(e) => setSchemaFilter(e.target.value)}
            >
              <option value="">Any</option>
              <option value="1">Valid (1)</option>
              <option value="0">Invalid (0)</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="flw-min-score">Min Judge Score</label>
            <input
              id="flw-min-score"
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={minScoreFilter}
              onChange={(e) => setMinScoreFilter(e.target.value)}
              placeholder="0.85"
            />
          </div>
          <div className="field">
            <label htmlFor="flw-teacher-filter">Teacher Filter</label>
            <input
              id="flw-teacher-filter"
              type="text"
              value={teacherFilter}
              onChange={(e) => setTeacherFilter(e.target.value)}
              placeholder="groq, gemini, qwen..."
            />
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Sample / Request</th>
                <th>Task / Teacher</th>
                <th>Schema</th>
                <th>Preview</th>
                <th>Curate (Split &amp; Score)</th>
              </tr>
            </thead>
            <tbody>
              {filteredSamples.length > 0 ? (
                filteredSamples.map((s) => {
                  const draft = drafts[s.id] ?? {
                    split: s.split,
                    judgeScore: s.judge_score === null ? "" : String(s.judge_score),
                  };
                  return (
                    <tr key={s.id}>
                      <td>
                        <div className="mono">{s.id}</div>
                        <div className="muted mono">{s.request_id}</div>
                      </td>
                      <td>
                        <div>{s.task_type}</div>
                        <div className="muted mono">
                          {s.teacher_provider}:{s.teacher_model}
                        </div>
                      </td>
                      <td>
                        <span
                          className={
                            s.schema_valid === 1
                              ? "pill ok"
                              : s.schema_valid === 0
                                ? "pill danger"
                                : "pill"
                          }
                        >
                          {s.schema_valid === 1
                            ? "valid"
                            : s.schema_valid === 0
                              ? "invalid"
                              : "n/a"}
                        </span>
                      </td>
                      <td style={{ maxWidth: 320 }}>
                        <div className="muted mono">
                          {s.output_json.length > 140
                            ? `${s.output_json.slice(0, 140)}...`
                            : s.output_json}
                        </div>
                      </td>
                      <td>
                        <div className="row-actions">
                          <select
                            aria-label={`Split for ${s.id}`}
                            value={draft.split}
                            onChange={(e) =>
                              setDrafts((cur) => ({
                                ...cur,
                                [s.id]: {
                                  ...draft,
                                  split: e.target.value as FlywheelSplit,
                                },
                              }))
                            }
                          >
                            <option value="unassigned">unassigned</option>
                            <option value="train">train</option>
                            <option value="dpo_pref">dpo_pref</option>
                            <option value="excluded">excluded</option>
                          </select>
                          <input
                            aria-label={`Judge score for ${s.id}`}
                            type="number"
                            step="0.05"
                            min="0"
                            max="1"
                            style={{ width: 80 }}
                            value={draft.judgeScore}
                            onChange={(e) =>
                              setDrafts((cur) => ({
                                ...cur,
                                [s.id]: { ...draft, judgeScore: e.target.value },
                              }))
                            }
                            placeholder="0..1"
                          />
                          <button
                            type="button"
                            className="btn sm"
                            onClick={() => void handleSaveSample(s.id)}
                          >
                            Save
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })
              ) : (
                <tr>
                  <td colSpan={5} className="muted">
                    {hasAdminToken
                      ? "No matching flywheel samples."
                      : "Enter ADMIN_TOKEN to browse flywheel samples."}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
