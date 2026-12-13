import React from "react";
import { Pause, Play, StepForward } from "lucide-react";
import {
  ConnectionHealth,
  RoutingMode,
  SimState,
  TopologyName,
  computeOverallHealth,
} from "../types/mesh";

interface TopBarProps {
  state: SimState | null;
  connHealth: ConnectionHealth;
  lastReceivedAt: number;
  onToggleRun: () => void;
  onStep: () => void;
  onChangeTopology: (topology: TopologyName) => void;
  onChangeMode: (mode: RoutingMode) => void;
}

const TOPOLOGY_OPTIONS: Array<{ value: TopologyName; label: string }> = [
  { value: "small_mesh", label: "Small Mesh (8 nodes · 3 levels)" },
  { value: "substation", label: "Substation (17 nodes · 4 levels)" },
  { value: "demo", label: "Demo Grid (17 nodes)" },
  { value: "medium", label: "Medium (30 nodes)" },
  { value: "scale60", label: "Scale 60 (60 nodes)" },
  { value: "scale100", label: "Scale 100 (100 nodes)" },
];

const MODE_OPTIONS: Array<{ value: RoutingMode; label: string }> = [
  { value: "flooding", label: "Flooding" },
  { value: "self_healing", label: "Self-Healing" },
  { value: "ml_assisted", label: "ML-Assisted" },
];

export const TopBar: React.FC<TopBarProps> = ({
  state,
  connHealth,
  lastReceivedAt,
  onToggleRun,
  onStep,
  onChangeTopology,
  onChangeMode,
}) => {
  const health = computeOverallHealth(state);
  const running = state?.running ?? false;

  const connLabelMap: Record<ConnectionHealth, { cls: string; text: string }> = {
    loading: { cls: "muted", text: "CONNECTING" },
    live: { cls: "ok", text: "LIVE WS" },
    stale: { cls: "warn", text: "STALE >5s" },
    disconnected: { cls: "crit", text: "DISCONNECTED" },
    error: { cls: "crit", text: "API ERROR" },
  };
  const conn = connLabelMap[connHealth];
  const simClock = state ? `t=${state.sim_time}s` : "t=—";
  const wallTime = lastReceivedAt ? new Date(lastReceivedAt).toLocaleTimeString() : "—";

  return (
    <header className="zed-topbar" aria-label="Simulation controls and connection status">
      <div className="topbar-group">
        <button
          type="button"
          className={`btn ${running ? "ok" : "primary"}`}
          onClick={onToggleRun}
          title="Pause or resume simulation (Space)"
        >
          {running ? <Pause size={12} /> : <Play size={12} />}
          {running ? "Pause" : "Resume"}
          <span className="kbd">Space</span>
        </button>

        <button
          type="button"
          className="btn"
          onClick={onStep}
          title="Advance simulation by 1 tick (S)"
        >
          <StepForward size={12} />
          Step +1
          <span className="kbd">S</span>
        </button>

        <label className="seg" style={{ gap: 6, padding: "2px 6px" }}>
          <span style={{ fontSize: 11, color: "var(--text-dim)", fontWeight: 600 }}>TOPOLOGY</span>
          <select
            aria-label="Select network topology"
            value={state?.topology ?? "small_mesh"}
            onChange={(e) => onChangeTopology(e.target.value as TopologyName)}
            style={{
              background: "transparent",
              color: "var(--text)",
              border: "none",
              fontSize: 12,
              fontFamily: "var(--sans)",
              cursor: "pointer",
            }}
          >
            {TOPOLOGY_OPTIONS.map((t) => (
              <option key={t.value} value={t.value} style={{ background: "#161b22", color: "#e6edf3" }}>
                {t.label}
              </option>
            ))}
          </select>
        </label>

        <div className="seg" role="group" aria-label="Routing mode">
          {MODE_OPTIONS.map((m) => (
            <button
              key={m.value}
              type="button"
              className={`btn ${state?.mode === m.value ? "active" : ""}`}
              onClick={() => onChangeMode(m.value)}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      <div className="topbar-group">
        <span className={`gh-label ${health.level}`}>{health.label.toUpperCase()}</span>
        <span className={`gh-label ${conn.cls}`}>{conn.text}</span>
        <span
          style={{
            fontFamily: "var(--mono)",
            fontSize: 11,
            color: "var(--text-muted)",
            whiteSpace: "nowrap",
          }}
        >
          {simClock} · {wallTime}
        </span>
      </div>
    </header>
  );
};
