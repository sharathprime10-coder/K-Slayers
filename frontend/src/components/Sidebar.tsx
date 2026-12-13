import React from "react";
import { Activity, Cpu, FileCode2, Radio, Route, Server, ShieldAlert } from "lucide-react";
import { SimState } from "../types/mesh";

export type AppTab = "operations" | "ml" | "playbook";

interface SidebarProps {
  activeTab: AppTab;
  onSelectTab: (tab: AppTab) => void;
  state: SimState | null;
}

export const Sidebar: React.FC<SidebarProps> = ({ activeTab, onSelectTab, state }) => {
  const nodes = state?.nodes ?? [];
  const links = state?.links ?? [];
  const m = state?.metrics;
  const adv = state?.ml_advisory;

  const aliveCount = nodes.filter((n) => n.alive).length;
  const deadCount = nodes.length - aliveCount;
  const isolatedOrBuf = nodes.filter(
    (n) => n.alive && (n.state === "ISOLATED" || n.state === "BUFFERING")
  ).length;
  const recoveringCount = nodes.filter(
    (n) => n.alive && n.state === "RECOVERING"
  ).length;

  const meshStatus = !state
    ? { cls: "muted", label: "UNKNOWN" }
    : deadCount > 0 || isolatedOrBuf > 0
      ? { cls: nodes.some((n) => n.role === "gateway" && !n.alive) ? "crit" : "warn", label: "ATTN" }
      : recoveringCount > 0
        ? { cls: "warn", label: "RECOV" }
        : { cls: "ok", label: "OK" };

  const impairedLinks = links.filter((l) => l.degraded || l.severed).length;
  const meanQuality = links.length
    ? `${(links.reduce((acc, l) => acc + l.quality, 0) / links.length * 100).toFixed(1)}%`
    : "Not measured";
  const radioStatus = !state
    ? { cls: "muted", label: "UNKNOWN" }
    : impairedLinks > 0 || state.global_noise > 0
      ? { cls: impairedLinks >= Math.max(2, links.length / 2) ? "crit" : "warn", label: "IMPAIRED" }
      : { cls: "ok", label: "OK" };

  const queuedNow = nodes.reduce((acc, n) => acc + n.buffer_len, 0);
  const recoveryMeasured = m && m.avg_recovery_s > 0 ? `${m.avg_recovery_s}s` : "Not measured";
  const routingStatus = !state
    ? { cls: "muted", label: "UNKNOWN" }
    : state.mode === "flooding"
      ? { cls: "warn", label: "FLOOD" }
      : queuedNow > 0 || recoveringCount > 0
        ? { cls: "warn", label: "HEALING" }
        : { cls: "ok", label: "OK" };

  const mlInRoute = state?.mode === "ml_assisted";
  const mlAvailable = adv?.model_available ?? false;
  const mlBadge = !state || !adv
    ? { cls: "muted", label: "UNAVAIL" }
    : !mlAvailable
      ? { cls: "warn", label: "FALLBACK" }
      : mlInRoute
        ? { cls: "info", label: "ADVISORY" }
        : { cls: "muted", label: "STANDBY" };

  return (
    <aside className="zed-sidebar" aria-label="Workspace navigation and subsystem status">
      <div className="zed-brand">
        <div className="zed-brand-left">
          <div className="zed-repo-icon" aria-hidden="true">
            <Server size={14} />
          </div>
          <div>
            <div className="zed-title">k-slayers / mesh-ops</div>
            <div className="zed-subtitle">Substation Self-Healing Telemetry</div>
          </div>
        </div>
      </div>

      <div className="zed-section">
        <div className="zed-section-label">Workspace</div>
        <button
          type="button"
          className={`zed-nav-item ${activeTab === "operations" ? "active" : ""}`}
          onClick={() => onSelectTab("operations")}
        >
          <span className="zed-nav-left">
            <Activity size={14} />
            Operations Console
          </span>
          <span className="kbd">1</span>
        </button>
        <button
          type="button"
          className={`zed-nav-item ${activeTab === "ml" ? "active" : ""}`}
          onClick={() => onSelectTab("ml")}
        >
          <span className="zed-nav-left">
            <Cpu size={14} />
            ML &amp; Evaluation
          </span>
          <span className="kbd">2</span>
        </button>
        <button
          type="button"
          className={`zed-nav-item ${activeTab === "playbook" ? "active" : ""}`}
          onClick={() => onSelectTab("playbook")}
        >
          <span className="zed-nav-left">
            <FileCode2 size={14} />
            Playbook &amp; MCP
          </span>
          <span className="kbd">3</span>
        </button>
      </div>

      <div className="zed-section" style={{ flex: 1 }}>
        <div className="zed-section-label">Subsystem Health</div>
        <div className="sub-tree">
          <div className="sub-node">
            <div className="sub-node-head">
              <span className="sub-node-title">
                <Server size={12} style={{ marginRight: 5, verticalAlign: "-2px" }} />
                Mesh &amp; Nodes
              </span>
              <span className={`gh-label ${meshStatus.cls}`}>{meshStatus.label}</span>
            </div>
            <div className="sub-rows">
              <span className="sub-k">Active / Total</span>
              <span className="sub-v">{state ? `${aliveCount} / ${nodes.length}` : "Unavailable"}</span>
              <span className="sub-k">Offline</span>
              <span className="sub-v">{state ? deadCount : "—"}</span>
              <span className="sub-k">Isolated / Buffer</span>
              <span className="sub-v">{state ? isolatedOrBuf : "—"}</span>
              <span className="sub-k">Recovering</span>
              <span className="sub-v">{state ? recoveringCount : "—"}</span>
            </div>
          </div>

          <div className="sub-node">
            <div className="sub-node-head">
              <span className="sub-node-title">
                <Radio size={12} style={{ marginRight: 5, verticalAlign: "-2px" }} />
                Radio &amp; Links
              </span>
              <span className={`gh-label ${radioStatus.cls}`}>{radioStatus.label}</span>
            </div>
            <div className="sub-rows">
              <span className="sub-k">Degraded / Severed</span>
              <span className="sub-v">{state ? `${impairedLinks} / ${links.length}` : "Unavailable"}</span>
              <span className="sub-k">Mean Quality</span>
              <span className="sub-v">{meanQuality}</span>
              <span className="sub-k">RF Noise</span>
              <span className="sub-v">{state ? `${Math.round(state.global_noise * 100)}%` : "—"}</span>
              <span className="sub-k">Link Failures</span>
              <span className="sub-v">{m ? m.link_failures : "—"}</span>
            </div>
          </div>

          <div className="sub-node">
            <div className="sub-node-head">
              <span className="sub-node-title">
                <Route size={12} style={{ marginRight: 5, verticalAlign: "-2px" }} />
                Routing &amp; Recovery
              </span>
              <span className={`gh-label ${routingStatus.cls}`}>{routingStatus.label}</span>
            </div>
            <div className="sub-rows">
              <span className="sub-k">Mode</span>
              <span className="sub-v">{state ? state.mode : "Unavailable"}</span>
              <span className="sub-k">Reroutes / Rejoins</span>
              <span className="sub-v">{m ? `${m.reroutes} / ${m.rejoins}` : "—"}</span>
              <span className="sub-k">Queued / Replayed</span>
              <span className="sub-v">{m ? `${queuedNow} / ${m.packets_replayed}` : "—"}</span>
              <span className="sub-k">Avg Recovery</span>
              <span className="sub-v">{recoveryMeasured}</span>
            </div>
            <div className="sub-foot">ACK/timeout remains authoritative.</div>
          </div>

          <div className="sub-node">
            <div className="sub-node-head">
              <span className="sub-node-title">
                <ShieldAlert size={12} style={{ marginRight: 5, verticalAlign: "-2px" }} />
                ML Advisory
              </span>
              <span className={`gh-label ${mlBadge.cls}`}>{mlBadge.label}</span>
            </div>
            <div className="sub-rows">
              <span className="sub-k">Route Cost Bias</span>
              <span className="sub-v">{state ? (mlInRoute ? "Enabled" : "Disabled") : "Unavailable"}</span>
              <span className="sub-k">Model Status</span>
              <span className="sub-v">{adv ? (mlAvailable ? "Available" : "Unavailable") : "Unavailable"}</span>
              <span className="sub-k">Backend</span>
              <span className="sub-v">{adv ? adv.backend : state?.ml_backend ?? "—"}</span>
              <span className="sub-k">Fallback Triggers</span>
              <span className="sub-v">{adv ? adv.fallback_count : "—"}</span>
            </div>
            <div className="sub-foot">
              Advisory only — threshold fallback active if unavailable or inference errors.
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
};
