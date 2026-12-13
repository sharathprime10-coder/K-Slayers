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
      ? { cls: nodes.some((n) => n.role === "gateway" && !n.alive) ? "crit" : "warn", label: "Attention" }
      : recoveringCount > 0
        ? { cls: "warn", label: "Recovering" }
        : { cls: "ok", label: "Healthy" };

  const impairedLinks = links.filter((l) => l.degraded || l.severed).length;
  const meanQuality = links.length
    ? `${(links.reduce((acc, l) => acc + l.quality, 0) / links.length * 100).toFixed(1)}%`
    : "Not measured";
  const radioStatus = !state
    ? { cls: "muted", label: "UNKNOWN" }
    : impairedLinks > 0 || state.global_noise > 0
      ? { cls: impairedLinks >= Math.max(2, links.length / 2) ? "crit" : "warn", label: "Impaired" }
      : { cls: "ok", label: "Healthy" };

  const queuedNow = nodes.reduce((acc, n) => acc + n.buffer_len, 0);
  const recoveryMeasured = m && m.avg_recovery_s > 0 ? `${m.avg_recovery_s}s` : "Not measured";
  const routingStatus = !state
    ? { cls: "muted", label: "UNKNOWN" }
    : state.mode === "flooding"
      ? { cls: "warn", label: "Flooding" }
      : queuedNow > 0 || recoveringCount > 0
        ? { cls: "warn", label: "Healing" }
        : { cls: "ok", label: "Healthy" };

  const mlInRoute = state?.mode === "ml_assisted";
  const mlAvailable = adv?.model_available ?? false;
  const mlBadge = !state || !adv
    ? { cls: "muted", label: "UNAVAIL" }
    : !mlAvailable
      ? { cls: "warn", label: "FALLBACK" }
      : mlInRoute
        ? { cls: "info", label: "Advisory" }
        : { cls: "muted", label: "Standby" };

  return (
    <aside className="zed-sidebar" aria-label="Workspace navigation and subsystem status">
      <div className="zed-brand">
        <div className="zed-brand-left">
          <div className="zed-repo-icon" aria-hidden="true">
            <Server size={14} />
          </div>
          <div>
            <div className="zed-title">K-Slayers</div>
            <div className="zed-subtitle">Local mesh simulation</div>
          </div>
        </div>
      </div>

      <div className="zed-section">
        <h2 className="zed-section-label">Workspace</h2>
        <button
          type="button"
          className={`zed-nav-item ${activeTab === "operations" ? "active" : ""}`}
          onClick={() => onSelectTab("operations")}
        >
          <span className="zed-nav-left">
            <Activity size={14} aria-hidden="true" />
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
            <Cpu size={14} aria-hidden="true" />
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
            <FileCode2 size={14} aria-hidden="true" />
            Playbook &amp; MCP
          </span>
          <span className="kbd">3</span>
        </button>
      </div>

      <div className="zed-section" style={{ flex: 1 }}>
        <h2 className="zed-section-label">Subsystem status</h2>
        <div className="sub-tree">
          <details className="sub-node">
            <summary className="sub-node-summary">
              <span className="sub-node-copy">
                <span className="sub-node-title">
                  <Server size={13} aria-hidden="true" />
                  Mesh &amp; Nodes
                </span>
                <small className="sub-preview">
                  {state ? `${aliveCount}/${nodes.length} online · ${deadCount} offline` : "Waiting for telemetry"}
                </small>
              </span>
              <span className={`gh-label ${meshStatus.cls}`}>{meshStatus.label}</span>
            </summary>
            <div className="sub-node-details">
              <div className="sub-summary-line">
                {state ? `${aliveCount} of ${nodes.length} online · ${deadCount} offline` : "Waiting for telemetry"}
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
          </details>

          <details className="sub-node">
            <summary className="sub-node-summary">
              <span className="sub-node-copy">
                <span className="sub-node-title">
                  <Radio size={13} aria-hidden="true" />
                  Radio &amp; Links
                </span>
                <small className="sub-preview">
                  {state ? `${impairedLinks} impaired · ${Math.round(state.global_noise * 100)}% noise` : "Waiting for telemetry"}
                </small>
              </span>
              <span className={`gh-label ${radioStatus.cls}`}>{radioStatus.label}</span>
            </summary>
            <div className="sub-node-details">
              <div className="sub-summary-line">
                {state ? `${impairedLinks} links need attention · ${meanQuality} mean quality` : "Waiting for telemetry"}
              </div>
              <div className="sub-rows">
              <span className="sub-k">Degraded / Severed</span>
              <span className="sub-v">{state ? `${impairedLinks} / ${links.length}` : "Unavailable"}</span>
              <span className="sub-k">Mean Link Quality</span>
              <span className="sub-v">{meanQuality}</span>
              <span className="sub-k">RF Noise</span>
              <span className="sub-v">{state ? `${Math.round(state.global_noise * 100)}%` : "—"}</span>
              <span className="sub-k">Link Failures</span>
              <span className="sub-v">{m ? m.link_failures : "—"}</span>
              </div>
            </div>
          </details>

          <details className="sub-node">
            <summary className="sub-node-summary">
              <span className="sub-node-copy">
                <span className="sub-node-title">
                  <Route size={13} aria-hidden="true" />
                  Routing &amp; Recovery
                </span>
                <small className="sub-preview">
                  {state ? `${state.mode.replace("_", " ")} · ${queuedNow} waiting` : "Waiting for telemetry"}
                </small>
              </span>
              <span className={`gh-label ${routingStatus.cls}`}>{routingStatus.label}</span>
            </summary>
            <div className="sub-node-details">
              <div className="sub-summary-line">
                {state ? `${state.mode.replace("_", " ")} · ${queuedNow} packets waiting` : "Waiting for telemetry"}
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
              <div className="sub-foot">ACK/timeout detection remains authoritative.</div>
            </div>
          </details>

          <details className="sub-node">
            <summary className="sub-node-summary">
              <span className="sub-node-copy">
                <span className="sub-node-title">
                  <ShieldAlert size={13} aria-hidden="true" />
                  ML Advisory
                </span>
                <small className="sub-preview">
                  {adv ? mlAvailable ? "Model ready · advisory only" : "Threshold fallback active" : "Status unavailable"}
                </small>
              </span>
              <span className={`gh-label ${mlBadge.cls}`}>{mlBadge.label}</span>
            </summary>
            <div className="sub-node-details">
              <div className="sub-summary-line">
                {adv
                  ? mlAvailable ? `Model ready · ${adv.backend}` : "Threshold fallback active"
                  : "Model status unavailable"}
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
                Advisory only; ACK/timeout detection determines actual link failure.
              </div>
            </div>
          </details>
        </div>
      </div>
    </aside>
  );
};
