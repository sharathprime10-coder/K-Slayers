import React from "react";
import { SimState, computeOverallHealth } from "../types/mesh";

interface OverviewStripProps {
  state: SimState | null;
}

export const OverviewStrip: React.FC<OverviewStripProps> = ({ state }) => {
  const health = computeOverallHealth(state);
  const nodes = state?.nodes ?? [];
  const links = state?.links ?? [];
  const m = state?.metrics;

  const aliveCount = nodes.filter((n) => n.alive).length;
  const totalCount = nodes.length;
  const deadCount = totalCount - aliveCount;
  const impairedCount = links.filter((l) => l.degraded || l.severed).length;
  const queuedNow = nodes.reduce((acc, n) => acc + n.buffer_len, 0);

  const pdrDisplay =
    !m || m.packets_generated === 0 ? "—" : `${m.pdr_pct}%`;
  const pdrCls =
    !m || m.packets_generated === 0
      ? ""
      : m.pdr_pct >= 90
        ? "status-ok"
        : m.pdr_pct >= 60
          ? "status-warn"
          : "status-crit";

  const latencyDisplay =
    !m || m.packets_delivered === 0 ? "—" : `${m.avg_latency_s}s`;

  const history = (state?.history ?? []).slice(-28);
  const sparkPoints = history.length
    ? history
        .map((pt, idx) => {
          const x = (idx / Math.max(1, history.length - 1)) * 78 + 1;
          const y = 20 - (Math.max(0, Math.min(100, pt.pdr)) / 100) * 18 + 1;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ")
    : "";

  return (
    <section className="overview-strip" aria-label="Network health and key performance indicators">
      <div className={`ov-cell ov-health status-${health.level}`}>
        <div className="ov-label">Network health</div>
        <div className="ov-value">
          {health.label.toUpperCase()}
        </div>
        <div className="ov-sub" title={health.reason}>
          {health.reason}
        </div>
      </div>

      <div className={`ov-cell ${!state ? "" : deadCount === 0 ? "status-ok" : "status-warn"}`}>
        <div className="ov-label">Nodes online</div>
        <div className="ov-value">{state ? `${aliveCount} / ${totalCount}` : "—"}</div>
        <div className="ov-sub">{state ? `${deadCount} offline` : "Waiting for telemetry"}</div>
      </div>

      <div className={`ov-cell ${pdrCls}`}>
        <div className="ov-label">Delivery success</div>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <div className="ov-value">{pdrDisplay}</div>
          {sparkPoints && (
            <svg width="80" height="22" viewBox="0 0 80 22" aria-hidden="true">
              <polyline
                fill="none"
                stroke={
                  !m || m.pdr_pct >= 90 ? "#3fb950" : m.pdr_pct >= 60 ? "#d29922" : "#f85149"
                }
                strokeWidth="1.5"
                points={sparkPoints}
              />
            </svg>
          )}
        </div>
        <div className="ov-sub">
          {!m || m.packets_generated === 0
            ? "No packets sent yet"
            : `${m.packets_delivered} of ${m.packets_generated} packets`}
        </div>
      </div>

      <div className={`ov-cell ${impairedCount > 0 ? "status-warn" : m ? "status-ok" : ""}`}>
        <div className="ov-label">Links needing attention</div>
        <div className="ov-value">{state ? impairedCount : "—"}</div>
        <div className="ov-sub">{m ? `${m.link_failures} failed transmissions this run` : "Unavailable"}</div>
      </div>

      <div className={`ov-cell ${queuedNow > 0 || (m?.packets_dropped ?? 0) > 0 ? "status-warn" : ""}`}>
        <div className="ov-label">Average delivery time</div>
        <div className="ov-value">{latencyDisplay}</div>
        <div className="ov-sub">
          {m ? `${queuedNow} waiting · ${m.packets_dropped} dropped` : "Unavailable"}
        </div>
      </div>
    </section>
  );
};
