import { useCallback, useEffect, useState } from "react";
import {
  clearAdminToken,
  fetchHealth,
  getAdminToken,
  setAdminToken,
  type HealthResponse,
} from "./api";
import ControlPlane from "./pages/ControlPlane";
import FlywheelModels from "./pages/FlywheelModels";
import LogsFeedback from "./pages/LogsFeedback";
import Overview from "./pages/Overview";

export type NavTab = "overview" | "logs" | "control" | "flywheel";

const TABS: Array<{ id: NavTab; label: string }> = [
  { id: "overview", label: "Overview & Playground" },
  { id: "logs", label: "Logs & Feedback" },
  { id: "control", label: "Control Plane" },
  { id: "flywheel", label: "Flywheel & Model Registry" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
  const [adminToken, setAdminTokenState] = useState<string>(() => getAdminToken());
  const [tokenInput, setTokenInput] = useState<string>(() => getAdminToken());
  const [tokenRevision, setTokenRevision] = useState(0);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const loadHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "Health check failed");
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  const handleSaveToken = (event: React.FormEvent) => {
    event.preventDefault();
    const trimmed = tokenInput.trim();
    setAdminToken(trimmed);
    setAdminTokenState(trimmed);
    setTokenRevision((n) => n + 1);
  };

  const handleClearToken = () => {
    clearAdminToken();
    setTokenInput("");
    setAdminTokenState("");
    setTokenRevision((n) => n + 1);
  };

  const hasAdminToken = adminToken.trim().length > 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Edge LLM Gateway</h1>
          {health ? (
            <span className="pill ok" data-testid="health-badge">
              {health.status} · {health.region}
            </span>
          ) : healthError ? (
            <span className="pill danger" data-testid="health-badge">
              health error: {healthError}
            </span>
          ) : (
            <span className="pill" data-testid="health-badge">
              checking /health...
            </span>
          )}
        </div>

        <form className="token-bar" onSubmit={handleSaveToken}>
          <label htmlFor="admin-token-input">ADMIN_TOKEN (sessionStorage)</label>
          <input
            id="admin-token-input"
            type="password"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            placeholder="Paste runtime ADMIN_TOKEN"
            autoComplete="off"
          />
          <button type="submit" className="btn primary sm">
            Save Token
          </button>
          {hasAdminToken && (
            <button type="button" className="btn sm" onClick={handleClearToken}>
              Clear
            </button>
          )}
        </form>
      </header>

      <nav className="nav-tabs" aria-label="Primary sections">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={activeTab === tab.id}
            className={`tab-btn${activeTab === tab.id ? " active" : ""}`}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      <main className="main-content">
        {!hasAdminToken && (
          <div className="banner warn" role="status">
            <span>
              Admin session token not set. Enter <code>ADMIN_TOKEN</code> above to query{" "}
              <code>/admin/*</code> endpoints (stored in <code>sessionStorage</code> only).
            </span>
          </div>
        )}

        {activeTab === "overview" && (
          <Overview
            hasAdminToken={hasAdminToken}
            tokenRevision={tokenRevision}
            health={health}
            onRefreshHealth={loadHealth}
          />
        )}
        {activeTab === "logs" && (
          <LogsFeedback hasAdminToken={hasAdminToken} tokenRevision={tokenRevision} />
        )}
        {activeTab === "control" && (
          <ControlPlane hasAdminToken={hasAdminToken} tokenRevision={tokenRevision} />
        )}
        {activeTab === "flywheel" && (
          <FlywheelModels hasAdminToken={hasAdminToken} tokenRevision={tokenRevision} />
        )}
      </main>
    </div>
  );
}
