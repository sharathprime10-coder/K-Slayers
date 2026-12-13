import React, { useEffect, useState } from "react";
import { SelectionTarget, MeshCanvas } from "./components/MeshCanvas";
import { AppTab, Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { OverviewStrip } from "./components/OverviewStrip";
import { InspectorAndEvents } from "./components/InspectorAndEvents";
import { SensorTable } from "./components/SensorTable";
import { EvaluationView } from "./components/EvaluationView";
import { PlaybookView } from "./components/PlaybookView";
import { useMeshSocket } from "./hooks/useMeshSocket";
import { RoutingMode, SimState, TopologyName } from "./types/mesh";

export const App: React.FC = () => {
  const { state, connHealth, lastReceivedAt, errorText, apiCall, applyNewState } = useMeshSocket();
  const [activeTab, setActiveTab] = useState<AppTab>("operations");
  const [selection, setSelection] = useState<SelectionTarget>(null);
  const [actionBanner, setActionBanner] = useState<string>("");

  const handleToggleRun = async () => {
    try {
      const res = await apiCall<{ running: boolean }>("/api/control/toggle", { method: "POST" });
      if (state) {
        applyNewState({ ...state, running: res.running });
      }
    } catch {
      // error surfaced via hook
    }
  };

  const handleStep = async () => {
    try {
      const next = await apiCall<SimState>("/api/control/step", { method: "POST" });
      applyNewState(next);
    } catch {
      // error surfaced via hook
    }
  };

  const handleChangeTopology = async (topology: TopologyName) => {
    try {
      const next = await apiCall<SimState>("/api/topology", {
        method: "POST",
        body: JSON.stringify({ topology, seed: 42 }),
      });
      setSelection(null);
      setActionBanner("");
      applyNewState(next);
    } catch {
      // handled
    }
  };

  const handleChangeMode = async (mode: RoutingMode) => {
    try {
      const next = await apiCall<SimState>("/api/mode", {
        method: "POST",
        body: JSON.stringify({ mode }),
      });
      applyNewState(next);
    } catch {
      // handled
    }
  };

  const handleTriggerScenario = async (name: string) => {
    try {
      const res = await apiCall<{ result: { ok: boolean; message: string }; state: SimState }>(
        "/api/scenario",
        { method: "POST", body: JSON.stringify({ name }) }
      );
      applyNewState(res.state);
      if (res.result?.message) setActionBanner(res.result.message);
    } catch {
      // handled
    }
  };

  const handleKillNode = async (id: string) => {
    try {
      const next = await apiCall<SimState>(`/api/node/${encodeURIComponent(id)}/kill`, {
        method: "POST",
      });
      applyNewState(next);
    } catch {
      // handled
    }
  };

  const handleRestoreNode = async (id: string) => {
    try {
      const next = await apiCall<SimState>(`/api/node/${encodeURIComponent(id)}/restore`, {
        method: "POST",
      });
      applyNewState(next);
    } catch {
      // handled
    }
  };

  const handleToggleLink = async (a: string, b: string, action: "degrade" | "sever" | "heal") => {
    try {
      const next = await apiCall<SimState>("/api/link/toggle", {
        method: "POST",
        body: JSON.stringify({ a, b, action }),
      });
      applyNewState(next);
    } catch {
      // handled
    }
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "1") setActiveTab("operations");
      else if (e.key === "2") setActiveTab("ml");
      else if (e.key === "3") setActiveTab("playbook");
      else if (e.code === "Space") {
        e.preventDefault();
        void handleToggleRun();
      } else if (e.key.toLowerCase() === "s") {
        void handleStep();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  const connAlert =
    connHealth === "loading"
      ? { cls: "warn", msg: "Connecting to simulator telemetry stream (/api/state & /ws)..." }
      : connHealth === "stale"
        ? { cls: "warn", msg: "Telemetry stream is stale (>5s without update). Displayed figures may lag live state." }
        : connHealth === "disconnected"
          ? { cls: "crit", msg: "WebSocket disconnected — attempting automatic reconnect every 2s." }
          : connHealth === "error"
            ? { cls: "crit", msg: `Backend error: ${errorText || "Request failed"}` }
            : null;

  return (
    <div className="workbench">
      <a className="skip-link" href="#main-content">Skip to main content</a>
      <Sidebar activeTab={activeTab} onSelectTab={setActiveTab} state={state} />

      <div className="main-pane">
        <TopBar
          state={state}
          connHealth={connHealth}
          lastReceivedAt={lastReceivedAt}
          onToggleRun={() => void handleToggleRun()}
          onStep={() => void handleStep()}
          onChangeTopology={(t) => void handleChangeTopology(t)}
          onChangeMode={(m) => void handleChangeMode(m)}
        />

        <main className="pane-body" id="main-content">
          {connAlert && (
            <div className={`alert-strip ${connAlert.cls}`} role="status">
              <span>{connAlert.msg}</span>
            </div>
          )}

          {actionBanner && (
            <div className="alert-strip warn" role="status">
              <span>{actionBanner}</span>
              <button type="button" className="btn" onClick={() => setActionBanner("")}>
                Dismiss
              </button>
            </div>
          )}

          {activeTab === "operations" && (
            <>
              <div className="page-intro">
                <div>
                  <p className="eyebrow">NETWORK OPERATIONS</p>
                  <h1>Mesh operations</h1>
                  <p className="page-description">
                    Monitor network health, inspect faults, and follow recovery. All readings are generated;
                    no field equipment is connected.
                  </p>
                </div>
                <span className="prototype-badge">LOCAL-ONLY PROTOTYPE</span>
              </div>
              <OverviewStrip state={state} />
              <div className="mesh-workbench">
                <MeshCanvas
                  state={state}
                  selection={selection}
                  onSelect={setSelection}
                  onTriggerScenario={(name) => void handleTriggerScenario(name)}
                />
                <InspectorAndEvents
                  state={state}
                  selection={selection}
                  onKillNode={(id) => void handleKillNode(id)}
                  onRestoreNode={(id) => void handleRestoreNode(id)}
                  onToggleLink={(a, b, action) => void handleToggleLink(a, b, action)}
                />
              </div>
              <SensorTable
                state={state}
                selectedNodeId={selection?.kind === "node" ? selection.id : null}
                onSelectNode={(id) => setSelection({ kind: "node", id })}
              />
            </>
          )}

          {activeTab === "ml" && (
            <EvaluationView
              state={state}
              apiCall={apiCall}
              onRefreshState={async () => {
                const next = await apiCall<SimState>("/api/state");
                applyNewState(next);
              }}
            />
          )}

          {activeTab === "playbook" && <PlaybookView apiCall={apiCall} />}
        </main>
      </div>
    </div>
  );
};
