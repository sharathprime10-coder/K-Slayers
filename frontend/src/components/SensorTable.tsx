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

  return (
    <div className="zed-panel">
      <div className="zed-panel-head">
        <span>Node Telemetry &amp; Substation Readings</span>
        <span style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--text-muted)" }}>
          {nodes.length} nodes · advisory ML risk (non-authoritative)
        </span>
      </div>
      <div style={{ overflowX: "auto" }}>
        <table className="gh-table">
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
                  <tr
                    key={n.id}
                    onClick={() => onSelectNode(n.id)}
                    style={{
                      cursor: "pointer",
                      background:
                        selectedNodeId === n.id ? "var(--surface-active)" : undefined,
                    }}
                  >
                    <td style={{ fontFamily: "var(--mono)", fontWeight: 700 }}>{n.id}</td>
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
    </div>
  );
};
