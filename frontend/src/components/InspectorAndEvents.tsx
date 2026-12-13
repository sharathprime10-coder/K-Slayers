import React, { useState } from "react";
import { Cpu, Link2, RotateCcw, ShieldOff, Skull, Wrench } from "lucide-react";
import { MetricEvent, SimState } from "../types/mesh";
import { SelectionTarget } from "./MeshCanvas";

interface InspectorAndEventsProps {
  state: SimState | null;
  selection: SelectionTarget;
  onKillNode: (id: string) => void;
  onRestoreNode: (id: string) => void;
  onToggleLink: (a: string, b: string, action: "degrade" | "sever" | "heal") => void;
}

const ROUTINE_EVENTS = new Set(["TX", "ACK", "PKT_GEN", "NEIGHBOR_PROBE"]);

function classifyEvent(ev: MetricEvent): { sev: "CRIT" | "WARN" | "OK" | "INFO"; rowCls: string; summary: string } {
  const d = ev.detail || {};
  switch (ev.event) {
    case "NODE_DEAD":
    case "NODE_KILLED":
    case "GW_OFFLINE":
      return {
        sev: "CRIT",
        rowCls: "crit",
        summary: `${ev.node_id} offline${d.reason ? ` (${String(d.reason)})` : ""}`,
      };
    case "LINK_SEVERED":
    case "PKT_DROPPED":
      return {
        sev: "CRIT",
        rowCls: "crit",
        summary:
          ev.event === "PKT_DROPPED"
            ? `${ev.node_id} dropped packet${d.reason ? `: ${String(d.reason)}` : ""}`
            : `Link ${ev.node_id}${d.peer ? ` ↔ ${String(d.peer)}` : ""} severed`,
      };
    case "LINK_FAIL":
    case "LINK_DEGRADED":
    case "GUARDIAN_ALERT":
    case "NOISE_CHANGE":
    case "BUFFER_ENQUEUE":
      return {
        sev: "WARN",
        rowCls: "warn",
        summary:
          ev.event === "LINK_FAIL"
            ? `${ev.node_id} → ${String(d.dst ?? d.neighbor ?? "?")} failed${d.streak ? ` (streak ${String(d.streak)})` : ""}`
            : ev.event === "GUARDIAN_ALERT"
              ? `Guardian alert on ${ev.node_id}: ${String(d.msg ?? d.target ?? "link fault")}`
              : ev.event === "BUFFER_ENQUEUE"
                ? `${ev.node_id} buffered packet locally (q=${String(d.q ?? "?")})`
                : `${ev.node_id} ${ev.event.toLowerCase().replace("_", " ")}`,
      };
    case "REROUTE":
    case "REJOIN":
      return {
        sev: "INFO",
        rowCls: "",
        summary: `${ev.node_id} ${ev.event.toLowerCase()} → parent ${String(d.new_parent ?? d.parent ?? "?")}`,
      };
    case "NODE_RECOVERED":
    case "NODE_RESTORED":
    case "GW_RESTORED":
    case "LINK_HEALED":
    case "REPLAY_OK":
      return {
        sev: "OK",
        rowCls: "",
        summary: `${ev.node_id} ${ev.event.toLowerCase().replace("_", " ")}`,
      };
    case "PKT_DELIVERED":
      return {
        sev: "OK",
        rowCls: "",
        summary: `GW delivered from ${String(d.origin ?? ev.node_id)} (${String(d.hops ?? "?")}h, ${String(d.latency ?? "?")}s)`,
      };
    default:
      return {
        sev: "INFO",
        rowCls: ROUTINE_EVENTS.has(ev.event) ? "routine" : "",
        summary: `${ev.event.toLowerCase().replace(/_/g, " ")} · ${ev.node_id}`,
      };
  }
}

export const InspectorAndEvents: React.FC<InspectorAndEventsProps> = ({
  state,
  selection,
  onKillNode,
  onRestoreNode,
  onToggleLink,
}) => {
  const [showRoutine, setShowRoutine] = useState(false);
  const [showAllEvents, setShowAllEvents] = useState(false);

  const selectedNode =
    selection?.kind === "node"
      ? state?.nodes.find((n) => n.id === selection.id) ?? null
      : null;

  const selectedLink =
    selection?.kind === "link"
      ? state?.links.find(
          (l) =>
            (l.a === selection.a && l.b === selection.b) ||
            (l.a === selection.b && l.b === selection.a)
        ) ?? null
      : null;

  const rawEvents = state?.events ?? [];
  const matchingEvents = [...rawEvents]
    .reverse()
    .filter((ev) => showRoutine || !ROUTINE_EVENTS.has(ev.event));
  const filteredEvents = matchingEvents.slice(0, showAllEvents ? 60 : 8);

  return (
    <div className="right-stack">
      <div className="zed-panel">
        <div className="zed-panel-head">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            {selectedLink ? <Link2 size={13} aria-hidden="true" /> : <Cpu size={13} aria-hidden="true" />}
            <strong>
              {selectedNode
                ? `Inspector · ${selectedNode.id}`
                : selectedLink
                  ? `Link Inspector · ${selectedLink.a} ↔ ${selectedLink.b}`
                  : "Selection details"}
            </strong>
          </span>
          {selectedNode && (
            <span
              className={`gh-label ${
                !selectedNode.alive
                  ? "crit"
                  : selectedNode.state === "HEALTHY"
                    ? "ok"
                    : "warn"
              }`}
            >
              {selectedNode.state}
            </span>
          )}
          {selectedLink && (
            <span
              className={`gh-label ${
                selectedLink.severed ? "crit" : selectedLink.degraded ? "warn" : "ok"
              }`}
            >
              {selectedLink.severed ? "SEVERED" : selectedLink.degraded ? "DEGRADED" : "NOMINAL"}
            </span>
          )}
        </div>

        <div className="inspector-box">
          {selectedNode ? (
            <>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ color: "var(--text-muted)", fontFamily: "var(--mono)", fontSize: 11 }}>
                  role: <strong style={{ color: "var(--text)" }}>{selectedNode.role}</strong> · parent:{" "}
                  <strong style={{ color: "var(--text)" }}>{selectedNode.parent ?? "None"}</strong>
                </span>
                {selectedNode.alive ? (
                  <button
                    type="button"
                    className="btn danger"
                    onClick={() => {
                      if (
                        selectedNode.role === "gateway" &&
                        !window.confirm("Kill Gateway node? All traffic will queue until restored.")
                      ) {
                        return;
                      }
                      onKillNode(selectedNode.id);
                    }}
                  >
                    <Skull size={12} aria-hidden="true" /> Take offline
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn ok"
                    onClick={() => onRestoreNode(selectedNode.id)}
                  >
                    <RotateCcw size={12} aria-hidden="true" /> Restore node
                  </button>
                )}
              </div>

              <div className="inspector-grid">
                <div className="insp-kv">
                  <span className="insp-k">Hop Distance</span>
                  <span className="insp-v">{selectedNode.hop ?? "Not measured"}</span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">Queue Buffer</span>
                  <span className="insp-v">{selectedNode.buffer_len} pkts</span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">Forwarded / Deliv</span>
                  <span className="insp-v">
                    {selectedNode.forwarded} / {selectedNode.delivered}
                  </span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">Reroutes / Drops</span>
                  <span className="insp-v">
                    {selectedNode.reroutes} / {selectedNode.dropped}
                  </span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">Advisory ML Risk</span>
                  <span className="insp-v">{(selectedNode.ml_risk * 100).toFixed(0)}%</span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">Substation Temp</span>
                  <span className="insp-v">
                    {selectedNode.alive && selectedNode.reading
                      ? `${selectedNode.reading.temp_c.toFixed(1)} °C`
                      : "Not measured"}
                  </span>
                </div>
              </div>
            </>
          ) : selectedLink ? (
            <>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", justifyContent: "flex-end" }}>
                <button
                  type="button"
                  className="btn warn"
                  onClick={() => onToggleLink(selectedLink.a, selectedLink.b, "degrade")}
                >
                  <Wrench size={12} aria-hidden="true" /> Degrade
                </button>
                <button
                  type="button"
                  className="btn danger"
                  onClick={() => onToggleLink(selectedLink.a, selectedLink.b, "sever")}
                >
                  <ShieldOff size={12} aria-hidden="true" /> Sever
                </button>
                <button
                  type="button"
                  className="btn ok"
                  onClick={() => onToggleLink(selectedLink.a, selectedLink.b, "heal")}
                >
                  <RotateCcw size={12} aria-hidden="true" /> Heal
                </button>
              </div>
              <div className="inspector-grid">
                <div className="insp-kv">
                  <span className="insp-k">RSSI</span>
                  <span className="insp-v">{selectedLink.rssi.toFixed(1)} dBm</span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">Packet Loss</span>
                  <span className="insp-v">{(selectedLink.loss * 100).toFixed(1)}%</span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">Link Quality</span>
                  <span className="insp-v">{(selectedLink.quality * 100).toFixed(0)}%</span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">Fail Streak</span>
                  <span className="insp-v">{selectedLink.fail_streak}</span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">TX Count</span>
                  <span className="insp-v">{selectedLink.tx_count}</span>
                </div>
                <div className="insp-kv">
                  <span className="insp-k">ACK Count</span>
                  <span className="insp-v">{selectedLink.ack_count}</span>
                </div>
              </div>
            </>
          ) : (
            <div style={{ color: "var(--text-muted)", fontSize: 11.5 }}>
              Select any node card or wireless link in the schematic to inspect telemetry or inject/heal faults.
            </div>
          )}
        </div>
      </div>

      <div className="zed-panel">
        <div className="zed-panel-head">
          <span>
            <h2 className="panel-title">Recent activity</h2>
            <small>{matchingEvents.length} events · newest first</small>
          </span>
          <div className="event-controls">
            <label className="event-filter">
              <input
                type="checkbox"
                checked={showRoutine}
                onChange={(e) => {
                  setShowRoutine(e.target.checked);
                  setShowAllEvents(false);
                }}
              />
              Include routine
            </label>
            {matchingEvents.length > 8 && (
              <button
                type="button"
                className="btn"
                aria-expanded={showAllEvents}
                onClick={() => setShowAllEvents((current) => !current)}
              >
                {showAllEvents ? "Show fewer" : `Show all ${Math.min(matchingEvents.length, 60)}`}
              </button>
            )}
          </div>
        </div>
        <div className="events-scroll" role="log" aria-live="polite">
          {filteredEvents.length === 0 ? (
            <div style={{ padding: 14, color: "var(--text-dim)", fontSize: 11.5 }}>
              {state
                ? "No events yet. Run the simulation or open fault controls to test recovery."
                : "Event stream unavailable until telemetry connects."}
            </div>
          ) : (
            filteredEvents.map((ev, i) => {
              const info = classifyEvent(ev);
              return (
                <div key={`${ev.time}-${ev.event}-${ev.node_id}-${i}`} className={`ev-row ${info.rowCls}`}>
                  <span className="ev-t">t={ev.time}s</span>
                  <span className={`ev-tag ${info.sev}`}>{info.sev}</span>
                  <span>{info.summary}</span>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
