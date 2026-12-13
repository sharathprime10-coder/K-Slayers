import React from "react";
import { SimState } from "../types/mesh";

interface SensorTableProps {
  state: SimState | null;
  selectedNodeId: string | null;
  onSelectNode: (id: string) => void;
}

export const SensorTable: React.FC<SensorTableProps> = ({
  state,
  selectedNodeId,
  onSelectNode,
}) => {
  const nodes = state?.nodes ?? [];
  const onlineCount = nodes.filter((node) => node.alive).length;
  const offlineCount = nodes.length - onlineCount;

  return (
    <details className="zed-panel node-disclosure">
      <summary className="zed-panel-head node-table-summary">
        <span>
          <strong>Node inventory</strong>
          <small>{onlineCount} online{offlineCount ? ` · ${offlineCount} offline` : ""}</small>
        </span>
        <span className="node-table-hint">
          {nodes.length > 20 ? `Showing 20 of ${nodes.length} nodes` : `${nodes.length} nodes`}
          {" · "}select a node for details
        </span>
      </summary>
      <div style={{ overflowX: "auto" }}>
        <table className="gh-table">
          <caption className="visually-hidden">Simulated node status, readings, queues, and advisory risk</caption>
          <thead>
            <tr>
              <th>Node</th>
              <th>Role</th>
              <th>State</th>
              <th>Parent</th>
              <th>Temp / Volt / Current</th>
              <th>Queue</th>
              <th>Advisory Risk</th>
            </tr>
          </thead>
          <tbody>
            {!nodes.length ? (
              <tr>
                <td colSpan={7} style={{ color: "var(--text-dim)" }}>
                  Telemetry unavailable.
                </td>
              </tr>
            ) : (
            nodes.slice(0, 20).map((n) => {
                const stateCls = !n.alive
                  ? "crit"
                  : n.state === "HEALTHY"
                    ? "ok"
                    : "warn";
                const sensorVal =
                  n.alive && n.reading
                    ? `${n.reading.temp_c.toFixed(1)}°C · ${n.reading.voltage_v.toFixed(1)}V · ${n.reading.current_a.toFixed(1)}A`
                    : "Not measured";
                return (
                  <tr key={n.id} className={selectedNodeId === n.id ? "selected-row" : undefined}>
                    <td>
                      <button
                        type="button"
                        className="node-select-button"
                        aria-label={`Inspect node ${n.id}`}
                        aria-pressed={selectedNodeId === n.id}
                        onClick={() => onSelectNode(n.id)}
                      >
                        {n.id}
                      </button>
                    </td>
                    <td style={{ fontFamily: "var(--mono)", color: "var(--text-muted)" }}>
                      {n.role}
                    </td>
                    <td>
                      <span className={`gh-label ${stateCls}`}>{n.state}</span>
                    </td>
                    <td style={{ fontFamily: "var(--mono)" }}>{n.parent ?? "—"}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{sensorVal}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{n.buffer_len} pkts</td>
                    <td style={{ fontFamily: "var(--mono)" }}>
                      {(n.ml_risk * 100).toFixed(0)}%
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </details>
  );
};
