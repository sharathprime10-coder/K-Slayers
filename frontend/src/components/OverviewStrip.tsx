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
    !m || m.packets_generated === 0 ? "Not measured" : `${m.pdr_pct}%`;
  const pdrCls =
    !m || m.packets_generated === 0
      ? ""
      : m.pdr_pct >= 90
        ? "status-ok"
        : m.pdr_pct >= 60
          ? "status-warn"
          : "status-crit";

  const latencyDisplay =
    !m || m.packets_delivered === 0 ? "Not measured" : `${m.avg_latency_s}s`;
  const hopsSub =
    !m || m.packets_delivered === 0 ? "No deliveries yet" : `avg ${m.avg_hops} hops`;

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
    <section className="overview-strip" aria-label="Central system overview">
      <div className={`ov-cell status-${health.level === "muted" ? "warn" : health.level}`}>
        <div className="ov-label">System Health</div>
        <div className="ov-value" style={{ fontSize: 17 }}>
          {health.label.toUpperCase()}
        </div>
        <div className="ov-sub" title={health.reason}>
          {health.reason}
        </div>
      </div>

      <div
        className={`ov-cell ${
          !state ? "" : deadCount === 0 ? "status-ok" : nodes.some((n) => n.role === "gateway" && !n.alive) ? "status-crit" : "status-warn"
        }`}
      >
        <div className="ov-label">Active Nodes</div>
        <div className="ov-value">{state ? `${aliveCount} / ${totalCount}` : "Unavailable"}</div>
        <div className="ov-sub">{state ? `${state.mode} · ${state.topology}` : "Waiting telemetry"}</div>
      </div>

      <div className={`ov-cell ${pdrCls}`}>
        <div className="ov-label">Packet Delivery</div>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <div className="ov-value">{pdrDisplay}</div>
          {sparkPoints && (
            <svg width="80" height="22" viewBox="0 0 80 22" aria-label="Recent PDR sparkline">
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
          {m ? `${m.packets_delivered} / ${m.packets_generated} delivered` : "No samples"}
        </div>
      </div>

      <div className={`ov-cell ${impairedCount > 0 ? "status-warn" : m ? "status-ok" : ""}`}>
        <div className="ov-label">Link Failures</div>
        <div className="ov-value">{m ? m.link_failures : "—"}</div>
        <div className="ov-sub">
          {state ? `${impairedCount} impaired now` : "Unavailable"}
        </div>
      </div>

      <div
        className={`ov-cell ${
          m && m.packets_dropped > 0 ? "status-warn" : queuedNow > 0 ? "status-warn" : ""
        }`}
      >
        <div className="ov-label">Latency &amp; Queue</div>
        <div className="ov-value">{latencyDisplay}</div>
        <div className="ov-sub">
          {m ? `${hopsSub} · ${queuedNow} q / ${m.packets_dropped} drop` : "Unavailable"}
        </div>
      </div>
    </section>
  );
};
