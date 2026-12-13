import React, { useEffect, useState } from "react";
import { CheckCircle2, Copy } from "lucide-react";

interface McpConfigResp {
  server_name: string;
  command: string;
  args: string[];
  claude_desktop_config: Record<string, unknown>;
  tools: string[];
}

interface PhaseTask {
  id: string;
  window: string;
  title: string;
  owners: string;
}

const PHASES: PhaseTask[] = [
  { id: "p1", window: "8–9 PM", title: "Confirm wording, contracts & paper run", owners: "All" },
  { id: "p2", window: "9–10 PM", title: "Radio, packets, node states & flooding baseline", owners: "Shrish, Samarth, Sharath, Shreyas" },
  { id: "p3", window: "10:30–12 AM", title: "Sensor readings reach gateway", owners: "All" },
  { id: "p4", window: "12–2 AM", title: "Kill F1 & self-heal reroute + buffer", owners: "Sharath, Shrish" },
  { id: "p5", window: "2–4:30 AM", title: "Gateway-down buffering & failure injection", owners: "Sharath, Shreyas" },
  { id: "p6", window: "4:30–7 AM", title: "Guardians, 50–100 node scale & ML data", owners: "Shrish, Samarth" },
  { id: "p7", window: "7:30–9:30 AM", title: "Integrate guardians, train ML & first graphs", owners: "All" },
  { id: "p8", window: "9:30–12:30 PM", title: "Full test runs & live dashboard", owners: "Shreyas, Shrish" },
  { id: "p9", window: "1–4 PM", title: "Code freeze 2 PM, slides, rehearsal & submit", owners: "All" },
];

const STORAGE_KEY = "kslayers_playbook_done_v1";

interface PlaybookViewProps {
  apiCall: <T>(url: string, opts?: RequestInit) => Promise<T>;
}

export const PlaybookView: React.FC<PlaybookViewProps> = ({ apiCall }) => {
  const [mcp, setMcp] = useState<McpConfigResp | null>(null);
  const [hwFiles, setHwFiles] = useState<string[]>([]);
  const [err, setErr] = useState<string>("");
  const [copied, setCopied] = useState(false);
  const [doneMap, setDoneMap] = useState<Record<string, boolean>>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? (JSON.parse(raw) as Record<string, boolean>) : {};
    } catch {
      return {};
    }
  });

  useEffect(() => {
    let active = true;
    Promise.all([
      apiCall<McpConfigResp>("/api/mcp/config"),
      apiCall<{ files: string[] }>("/api/hardware/files"),
    ])
      .then(([m, h]) => {
        if (!active) return;
        setMcp(m);
        setHwFiles(h.files || []);
      })
      .catch((e) => {
        if (!active) return;
        setErr(e instanceof Error ? e.message : "Failed to load MCP/hardware metadata");
      });
    return () => {
      active = false;
    };
  }, [apiCall]);

  const toggleTask = (id: string) => {
    const next = { ...doneMap, [id]: !doneMap[id] };
    setDoneMap(next);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore quota errors
    }
  };

  const copyConfig = () => {
    if (!mcp) return;
    navigator.clipboard?.writeText(JSON.stringify(mcp.claude_desktop_config, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      {err && <div className="alert-strip warn">{err}</div>}

      <div className="two-col">
        <div className="zed-panel">
          <div className="zed-panel-head">
            <span>MCP Server Bridge (`mcp_server.py`)</span>
            <button type="button" className="btn" onClick={copyConfig} disabled={!mcp}>
              {copied ? <CheckCircle2 size={12} /> : <Copy size={12} />}
              {copied ? "Copied" : "Copy JSON"}
            </button>
          </div>
          <div className="inspector-box" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ color: "var(--text-muted)", fontSize: 11.5 }}>
              Connect Claude Desktop, Cursor, or Antigravity via stdio MCP so simulation and ML training run in one workspace:
            </div>
            <pre className="code-block">
              {mcp ? JSON.stringify(mcp.claude_desktop_config, null, 2) : "Loading MCP config..."}
            </pre>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {(mcp?.tools ?? []).map((t) => (
                <span key={t} className="gh-label info">
                  {t}
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="zed-panel">
          <div className="zed-panel-head">
            <span>Locked Contracts &amp; Firmware Sketches</span>
            <span className="gh-label ok">{hwFiles.length} firmware files</span>
          </div>
          <div className="inspector-box" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <pre className="code-block">
{`radio.send(src, dst, packet) -> True if ACKed
node.on_receive(packet)
node.on_link_failed(neighbour_id)
metrics.log(time, event, node_id)`}
            </pre>
            <div>
              <div className="zed-section-label" style={{ paddingLeft: 0 }}>
                ESP32 / Hardware Firmware (`hardware/`)
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {hwFiles.length ? (
                  hwFiles.map((f) => (
                    <span key={f} className="gh-label muted">
                      {f}
                    </span>
                  ))
                ) : (
                  <span style={{ color: "var(--text-dim)" }}>No firmware files listed.</span>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="zed-panel">
        <div className="zed-panel-head">
          <span>20-Hour Hackathon Execution Checklist</span>
          <span style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--text-muted)" }}>
            {Object.values(doneMap).filter(Boolean).length} / {PHASES.length} complete
          </span>
        </div>
        <table className="gh-table">
          <thead>
            <tr>
              <th style={{ width: 44 }}>Done</th>
              <th style={{ width: 120 }}>Window</th>
              <th>Milestone &amp; Cut-off Rules</th>
              <th>Owners</th>
            </tr>
          </thead>
          <tbody>
            {PHASES.map((p) => {
              const checked = Boolean(doneMap[p.id]);
              return (
                <tr key={p.id} onClick={() => toggleTask(p.id)} style={{ cursor: "pointer" }}>
                  <td>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleTask(p.id)}
                      onClick={(e) => e.stopPropagation()}
                    />
                  </td>
                  <td style={{ fontFamily: "var(--mono)" }}>{p.window}</td>
                  <td style={{ textDecoration: checked ? "line-through" : "none", color: checked ? "var(--text-dim)" : "var(--text)" }}>
                    {p.title}
                  </td>
                  <td style={{ color: "var(--text-muted)" }}>{p.owners}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
