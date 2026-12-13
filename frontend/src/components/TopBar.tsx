import React from "react";
import { Pause, Play, StepForward } from "lucide-react";
import {
  ConnectionHealth, RoutingMode, SimState, TopologyName,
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
  { value: "small_mesh", label: "Small mesh · 8 nodes (loop)" },
  { value: "espnow_mesh", label: "ESP-NOW loop · 5 nodes" },
  { value: "substation", label: "Substation · 17 nodes" },
  { value: "demo", label: "Demo grid · 10 nodes" },
  { value: "medium", label: "Medium · 24 nodes" },
  { value: "scale60", label: "Scale · 60 nodes" },
  { value: "scale100", label: "Scale · 100 nodes" },
];

const MODE_OPTIONS: Array<{ value: RoutingMode; label: string }> = [
  { value: "flooding", label: "Flooding" },
  { value: "self_healing", label: "Self-healing" },
  { value: "ml_assisted", label: "ML-assisted" },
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
  const running = state?.running ?? false;

  const connLabelMap: Record<ConnectionHealth, { cls: string; text: string }> = {
    loading: { cls: "muted", text: "CONNECTING" },
    live: { cls: "ok", text: "LIVE" },
    stale: { cls: "warn", text: "STALE" },
    disconnected: { cls: "crit", text: "DISCONNECTED" },
    error: { cls: "crit", text: "ERROR" },
  };
  const conn = connLabelMap[connHealth];
  const simClock = state ? `t = ${state.sim_time}s` : "t = —";
  const wallTime = lastReceivedAt
    ? new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" }).format(new Date(lastReceivedAt))
    : "Waiting";

  return (
    <header className="zed-topbar" aria-label="Simulation controls and connection status">
      <div className="topbar-group topbar-controls">
        <button
          type="button"
          className={`btn btn-primary ${running ? "ok" : "primary"}`}
          onClick={onToggleRun}
          title="Pause or resume simulation (Space)"
        >
          {running ? <Pause size={12} aria-hidden="true" /> : <Play size={12} aria-hidden="true" />}
          {running ? "Pause" : "Resume"}
          <span className="kbd">Space</span>
        </button>

        <button
          type="button"
          className="btn"
          onClick={onStep}
          title="Advance simulation by 1 tick (S)"
        >
          <StepForward size={12} aria-hidden="true" />
          Step +1
          <span className="kbd">S</span>
        </button>

        <label className="toolbar-field">
          <span>Network</span>
          <select
            className="toolbar-select"
            aria-label="Select network topology"
            value={state?.topology ?? "small_mesh"}
            onChange={(e) => onChangeTopology(e.target.value as TopologyName)}
          >
            {TOPOLOGY_OPTIONS.map((topology) => (
              <option key={topology.value} value={topology.value}>{topology.label}</option>
            ))}
          </select>
        </label>

        <label className="toolbar-field">
          <span>Routing</span>
          <select
            className="toolbar-select"
            aria-label="Select routing mode"
            value={state?.mode ?? "self_healing"}
            onChange={(e) => onChangeMode(e.target.value as RoutingMode)}
          >
            {MODE_OPTIONS.map((mode) => (
              <option key={mode.value} value={mode.value}>{mode.label}</option>
            ))}
          </select>
        </label>
      </div>

      <div className="topbar-group topbar-status">
        <span className={`connection-status ${conn.cls}`}>
          <span className="status-dot" aria-hidden="true" />
          {conn.text}
        </span>
        <span className="simulation-clock">
          {simClock} <span aria-hidden="true">·</span> Updated {wallTime}
        </span>
      </div>
    </header>
  );
};
