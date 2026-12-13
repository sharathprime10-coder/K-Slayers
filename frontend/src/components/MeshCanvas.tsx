import React, { useEffect, useMemo, useRef, useState } from "react";
import { RotateCcw, ShieldAlert, Skull, WifiOff, Zap } from "lucide-react";
import { MeshLink, MeshNode, SimState } from "../types/mesh";

export type SelectionTarget =
  | { kind: "node"; id: string }
  | { kind: "link"; a: string; b: string }
  | null;

interface MeshCanvasProps {
  state: SimState | null;
  selection: SelectionTarget;
  onSelect: (target: SelectionTarget) => void;
  onTriggerScenario: (name: string) => void;
}

interface CanvasNodePos {
  node: MeshNode;
  cx: number;
  cy: number;
  w: number;
  h: number;
}

interface HoverTarget {
  kind: "node" | "link";
  id?: string;
  a?: string;
  b?: string;
}

const STATE_COLOR: Record<string, string> = {
  HEALTHY: "#3fb950",
  DEGRADED: "#d29922",
  RECOVERING: "#58a6ff",
  BUFFERING: "#d29922",
  ISOLATED: "#f85149",
  DEAD: "#6e7681",
};

const ROLE_COLOR: Record<string, string> = {
  gateway: "#58a6ff",
  guardian: "#a371f7",
  forwarder: "#a371f7",
  sensor: "#3fb950",
};

function distToSegment(px: number, py: number, x1: number, y1: number, x2: number, y2: number): number {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(px - x1, py - y1);
  let t = ((px - x1) * dx + (py - y1) * dy) / lenSq;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function getEdgeControlPoint(
  pa: CanvasNodePos,
  pb: CanvasNodePos,
  positions: CanvasNodePos[],
  dense: boolean,
): { cx: number; cy: number } | null {
  if (dense || Math.abs(pa.cy - pb.cy) >= 6) return null;
  const minX = Math.min(pa.cx, pb.cx);
  const maxX = Math.max(pa.cx, pb.cx);
  const blocked = positions.some(
    (p) =>
      p.node.id !== pa.node.id &&
      p.node.id !== pb.node.id &&
      Math.abs(p.cy - pa.cy) < 20 &&
      p.cx > minX &&
      p.cx < maxX,
  );
  if (!blocked) return null;
  return { cx: (pa.cx + pb.cx) / 2, cy: pa.cy + 88 };
}

function distToEdge(
  px: number,
  py: number,
  pa: CanvasNodePos,
  pb: CanvasNodePos,
  ctrl: { cx: number; cy: number } | null,
): number {
  if (!ctrl) return distToSegment(px, py, pa.cx, pa.cy, pb.cx, pb.cy);
  let minD = Infinity;
  let prevX = pa.cx;
  let prevY = pa.cy;
  for (let i = 1; i <= 12; i += 1) {
    const t = i / 12;
    const omt = 1 - t;
    const x = omt * omt * pa.cx + 2 * omt * t * ctrl.cx + t * t * pb.cx;
    const y = omt * omt * pa.cy + 2 * omt * t * ctrl.cy + t * t * pb.cy;
    minD = Math.min(minD, distToSegment(px, py, prevX, prevY, x, y));
    prevX = x;
    prevY = y;
  }
  return minD;
}

export const MeshCanvas: React.FC<MeshCanvasProps> = ({
  state,
  selection,
  onSelect,
  onTriggerScenario,
}) => {
  const boxRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stateRef = useRef<SimState | null>(state);
  const selectionRef = useRef<SelectionTarget>(selection);
  const hoverRef = useRef<HoverTarget | null>(null);
  const [showStandby, setShowStandby] = useState(true);
  const showStandbyRef = useRef(true);
  const [hoverLabel, setHoverLabel] = useState<string>("Select a node or link to inspect");

  stateRef.current = state;
  selectionRef.current = selection;
  showStandbyRef.current = showStandby;

  // Keep smooth interpolation timestamps for recent packets
  const packetAnimRef = useRef<Map<string, number>>(new Map());

  const layoutBounds = useMemo(() => {
    const nodes = state?.nodes ?? [];
    if (!nodes.length) return { minX: 0, maxX: 1, minY: 0, maxY: 1 };
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const n of nodes) {
      if (n.x < minX) minX = n.x;
      if (n.x > maxX) maxX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.y > maxY) maxY = n.y;
    }
    return {
      minX,
      maxX: maxX === minX ? minX + 1 : maxX,
      minY,
      maxY: maxY === minY ? minY + 1 : maxY,
    };
  }, [state?.nodes]);

  const boundsRef = useRef(layoutBounds);
  boundsRef.current = layoutBounds;

  const computePositions = (width: number, height: number, s: SimState): CanvasNodePos[] => {
    const nodes = s.nodes;
    const dense = nodes.length > 25;
    const padX = dense ? 46 : 74;
    const padTop = dense ? 34 : 58;
    const padBot = dense ? 34 : 68;
    const usableW = Math.max(120, width - padX * 2);
    const usableH = Math.max(120, height - padTop - padBot);

    const b = boundsRef.current;
    // Detect normalized vs pixel coords
    const isNormalized = b.maxX <= 1.5 && b.maxY <= 1.5;

    const cardW = dense ? 34 : nodes.length <= 9 ? 94 : 74;
    const cardH = dense ? 24 : nodes.length <= 9 ? 44 : 36;

    return nodes.map((node) => {
      const nx = isNormalized ? node.x : (node.x - b.minX) / (b.maxX - b.minX);
      const ny = isNormalized ? node.y : (node.y - b.minY) / (b.maxY - b.minY);
      return {
        node,
        cx: padX + nx * usableW,
        cy: padTop + ny * usableH,
        w: cardW,
        h: cardH,
      };
    });
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    const box = boxRef.current;
    if (!canvas || !box) return;

    let rafId = 0;
    let width = box.clientWidth || 760;
    let height = box.clientHeight || 400;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = box.clientWidth || 760;
      height = box.clientHeight || 400;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };

    const ro = new ResizeObserver(resize);
    ro.observe(box);
    resize();

    const draw = (nowMs: number) => {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Subtle architectural blueprint grid
      ctx.fillStyle = "#090c10";
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = "rgba(48, 54, 61, 0.28)";
      ctx.lineWidth = 1;
      const step = 28;
      ctx.beginPath();
      for (let gx = step; gx < width; gx += step) {
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, height);
      }
      for (let gy = step; gy < height; gy += step) {
        ctx.moveTo(0, gy);
        ctx.lineTo(width, gy);
      }
      ctx.stroke();

      const s = stateRef.current;
      if (!s || !s.nodes.length) {
        ctx.fillStyle = "#8b949e";
        ctx.font = '12px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText("Waiting for live mesh telemetry...", width / 2, height / 2);
        rafId = requestAnimationFrame(draw);
        return;
      }

      const positions = computePositions(width, height, s);
      const posMap = new Map<string, CanvasNodePos>();
      positions.forEach((p) => posMap.set(p.node.id, p));

      const dense = s.nodes.length > 25;

      // Subtle horizontal level guides for structured topologies
      if (!dense) {
        const yLevels = Array.from(new Set(positions.map((p) => Math.round(p.cy)))).sort((a, b) => a - b);
        const cardHalfH = positions[0] ? positions[0].h / 2 : 22;
        const tierNames = ["LEVEL 0 · GATEWAY", "LEVEL 1 · FORWARDERS / GUARDIANS", "LEVEL 2 · RELAYS", "EDGE SENSORS"];
        ctx.font = '600 9.5px "JetBrains Mono", monospace';
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        yLevels.forEach((yl, idx) => {
          const guideY = Math.max(18, yl - cardHalfH - 8);
          ctx.strokeStyle = "rgba(48, 54, 61, 0.45)";
          ctx.setLineDash([2, 4]);
          ctx.beginPath();
          ctx.moveTo(10, guideY);
          ctx.lineTo(width - 10, guideY);
          ctx.stroke();
          ctx.setLineDash([]);

          const label =
            s.topology === "espnow_mesh"
              ? ["LEVEL 0 · GATEWAY", "LEVEL 1 · SUBSTATION 1 & 2 (UPLINK + PEER)", "LEVEL 2 · SUBSTATION 3 & 4 (PEER LOOP)"][idx] ?? `TIER ${idx}`
              : yLevels.length === 3 && idx === 2
                ? "LEVEL 2 · SENSORS"
                : tierNames[idx] ?? `TIER ${idx}`;
          ctx.fillStyle = "rgba(139, 148, 158, 0.78)";
          ctx.fillText(label, 14, guideY - 5);
        });
      }

      const isActiveRoute = (l: MeshLink) => {
        const na = posMap.get(l.a)?.node;
        const nb = posMap.get(l.b)?.node;
        return Boolean((na && na.parent === l.b) || (nb && nb.parent === l.a));
      };

      const sel = selectionRef.current;
      const hov = hoverRef.current;

      // Draw standby links first, then active/impaired links on top
      const sortedLinks = [...s.links].sort((a, b) => Number(isActiveRoute(a)) - Number(isActiveRoute(b)));

      for (const link of sortedLinks) {
        const pa = posMap.get(link.a);
        const pb = posMap.get(link.b);
        if (!pa || !pb) continue;

        const active = isActiveRoute(link);
        const selected =
          sel?.kind === "link" &&
          ((sel.a === link.a && sel.b === link.b) || (sel.a === link.b && sel.b === link.a));
        const hovered =
          hov?.kind === "link" &&
          ((hov.a === link.a && hov.b === link.b) || (hov.a === link.b && hov.b === link.a));

        if (!active && !link.degraded && !link.severed && !selected && !hovered && !showStandbyRef.current) {
          continue;
        }

        let stroke = "rgba(72, 79, 88, 0.36)";
        let lw = 1;
        let dash: number[] = [];

        if (link.severed) {
          stroke = "rgba(248, 81, 73, 0.72)";
          lw = 1.6;
          dash = [5, 5];
        } else if (link.degraded) {
          stroke = "rgba(210, 153, 34, 0.88)";
          lw = active ? 2.4 : 1.7;
          dash = [4, 3];
        } else if (active) {
          stroke = s.mode === "ml_assisted" ? "#79c0ff" : "#58a6ff";
          lw = 2.2;
        }

        if (selected || hovered) {
          lw += 1.2;
          if (!link.severed && !link.degraded) stroke = "#e6edf3";
        }

        const ctrl = getEdgeControlPoint(pa, pb, positions, dense);

        ctx.save();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lw;
        ctx.setLineDash(dash);
        ctx.beginPath();
        ctx.moveTo(pa.cx, pa.cy);
        if (ctrl) {
          ctx.quadraticCurveTo(ctrl.cx, ctrl.cy, pb.cx, pb.cy);
        } else {
          ctx.lineTo(pb.cx, pb.cy);
        }
        ctx.stroke();
        ctx.restore();

        // Telemetry pill on active, degraded, severed, selected, or hovered links (non-dense)
        if (!dense && (active || link.degraded || link.severed || selected || hovered)) {
          const mx = ctrl ? 0.25 * pa.cx + 0.5 * ctrl.cx + 0.25 * pb.cx : (pa.cx + pb.cx) / 2;
          const my = ctrl ? 0.25 * pa.cy + 0.5 * ctrl.cy + 0.25 * pb.cy : (pa.cy + pb.cy) / 2;
          const txt = link.severed
            ? "SEVERED"
            : `${Math.round(link.rssi)}dBm · ${Math.round(link.loss * 100)}%`;
          ctx.font = '600 9.5px "JetBrains Mono", monospace';
          const tw = ctx.measureText(txt).width + 10;
          ctx.fillStyle = "#0d1117";
          ctx.strokeStyle = link.severed
            ? "#f85149"
            : link.degraded
              ? "#d29922"
              : selected
                ? "#e6edf3"
                : "#30363d";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(mx - tw / 2, my - 8, tw, 16, 3);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = link.severed ? "#ff7b72" : link.degraded ? "#e3b341" : "#8b949e";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(txt, mx, my + 0.5);
        }
      }

      // Draw in-flight packet pulses cleanly along links
      const activePkts = reduceMotion ? [] : s.in_flight.slice(-30);
      const seenKeys = new Set<string>();
      activePkts.forEach((pkt, idx) => {
        const pSrc = posMap.get(pkt.src);
        const pDst = posMap.get(pkt.dst);
        if (!pSrc || !pDst) return;
        const key = `${pkt.src}->${pkt.dst}:${pkt.type}:${pkt.t}:${idx}`;
        seenKeys.add(key);
        if (!packetAnimRef.current.has(key)) {
          packetAnimRef.current.set(key, nowMs);
        }
        const elapsed = (nowMs - (packetAnimRef.current.get(key) ?? nowMs)) % 900;
        const prog = Math.min(1, elapsed / 780);
        const px = pSrc.cx + (pDst.cx - pSrc.cx) * prog;
        const py = pSrc.cy + (pDst.cy - pSrc.cy) * prog;
        const tx = pSrc.cx + (pDst.cx - pSrc.cx) * Math.max(0, prog - 0.14);
        const ty = pSrc.cy + (pDst.cy - pSrc.cy) * Math.max(0, prog - 0.14);

        ctx.strokeStyle = pkt.ok ? "rgba(63, 185, 80, 0.8)" : "rgba(248, 81, 73, 0.85)";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(tx, ty);
        ctx.lineTo(px, py);
        ctx.stroke();

        ctx.fillStyle = pkt.ok ? "#3fb950" : "#f85149";
        ctx.beginPath();
        ctx.arc(px, py, 3.2, 0, Math.PI * 2);
        ctx.fill();
      });
      // Prevent unbounded growth
      if (packetAnimRef.current.size > 120) {
        packetAnimRef.current.clear();
      }

      // Draw schematic hardware node blocks
      for (const pos of positions) {
        const { node, cx, cy, w, h } = pos;
        const x0 = cx - w / 2;
        const y0 = cy - h / 2;
        const statusColor = STATE_COLOR[node.state] ?? "#8b949e";
        const roleColor = ROLE_COLOR[node.role] ?? "#58a6ff";
        const isSelected = sel?.kind === "node" && sel.id === node.id;
        const isHovered = hov?.kind === "node" && hov.id === node.id;

        ctx.save();

        // Card fill
        ctx.fillStyle = !node.alive ? "#111419" : isSelected ? "#1f2630" : "#161b22";
        ctx.strokeStyle = isSelected
          ? "#58a6ff"
          : isHovered
            ? "#8b949e"
            : !node.alive
              ? "#6e7681"
              : "#30363d";
        ctx.lineWidth = isSelected ? 1.8 : 1;
        ctx.beginPath();
        ctx.roundRect(x0, y0, w, h, 5);
        ctx.fill();
        ctx.stroke();

        // Top 3px hardware accent bar (role when healthy, status when impaired)
        ctx.fillStyle = node.alive && node.state === "HEALTHY" ? roleColor : statusColor;
        ctx.beginPath();
        ctx.roundRect(x0 + 1, y0 + 1, w - 2, 3, [4, 4, 0, 0]);
        ctx.fill();

        if (dense) {
          ctx.fillStyle = node.alive ? "#e6edf3" : "#6e7681";
          ctx.font = '700 10px "JetBrains Mono", monospace';
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(node.id, cx, cy + 1);
        } else {
          // Hardware status LED dot top-right
          ctx.fillStyle = statusColor;
          ctx.beginPath();
          ctx.arc(x0 + w - 9, y0 + 13, 3.2, 0, Math.PI * 2);
          ctx.fill();

          // Node ID + role tag top-left
          ctx.fillStyle = node.alive ? "#e6edf3" : "#8b949e";
          ctx.font = '700 11.5px "JetBrains Mono", monospace';
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(node.id, x0 + 7, y0 + 14);

          const roleTag =
            node.role === "gateway"
              ? "GW"
              : node.role === "guardian"
                ? "GRD"
                : node.role === "forwarder"
                  ? "FWD"
                  : "SNS";
          ctx.fillStyle = roleColor;
          ctx.font = '600 9px "JetBrains Mono", monospace';
          ctx.fillText(roleTag, x0 + 7 + ctx.measureText(node.id).width + 6, y0 + 14);

          // Bottom telemetry line
          let subText = "OFFLINE";
          if (node.alive) {
            if (node.buffer_len > 0) {
              subText = `BUF:${node.buffer_len} · H:${node.hop ?? "—"}`;
            } else if (node.reading) {
              subText = `${node.reading.temp_c.toFixed(1)}C · H:${node.hop ?? "—"}`;
            } else if (node.role === "gateway") {
              subText = `RX:${node.delivered} pkts`;
            } else {
              subText = `FWD:${node.forwarded} · H:${node.hop ?? "—"}`;
            }
          }
          ctx.fillStyle = !node.alive ? "#ff7b72" : node.buffer_len > 0 ? "#e3b341" : "#8b949e";
          ctx.font = '500 9.5px "JetBrains Mono", monospace';
          ctx.textAlign = "left";
          ctx.fillText(subText, x0 + 7, y0 + h - 10);

          // Dead X diagonal marker
          if (!node.alive) {
            ctx.strokeStyle = "rgba(248, 81, 73, 0.7)";
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.moveTo(x0 + w - 16, y0 + h - 14);
            ctx.lineTo(x0 + w - 7, y0 + h - 5);
            ctx.moveTo(x0 + w - 7, y0 + h - 14);
            ctx.lineTo(x0 + w - 16, y0 + h - 5);
            ctx.stroke();
          }
        }

        ctx.restore();
      }

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  const hitTest = (clientX: number, clientY: number): HoverTarget | null => {
    const canvas = canvasRef.current;
    const s = stateRef.current;
    if (!canvas || !s) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const positions = computePositions(rect.width, rect.height, s);

    for (const p of positions) {
      if (x >= p.cx - p.w / 2 && x <= p.cx + p.w / 2 && y >= p.cy - p.h / 2 && y <= p.cy + p.h / 2) {
        return { kind: "node", id: p.node.id };
      }
    }

    const posMap = new Map(positions.map((p) => [p.node.id, p]));
    let best: { d: number; link: MeshLink } | null = null;
    for (const link of s.links) {
      const pa = posMap.get(link.a);
      const pb = posMap.get(link.b);
      if (!pa || !pb) continue;
      const d = distToEdge(x, y, pa, pb, getEdgeControlPoint(pa, pb, positions, s.nodes.length > 25));
      if (d <= 8 && (!best || d < best.d)) {
        best = { d, link };
      }
    }
    if (best) return { kind: "link", a: best.link.a, b: best.link.b };
    return null;
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const hit = hitTest(e.clientX, e.clientY);
    hoverRef.current = hit;
    if (hit?.kind === "node" && hit.id) {
      const node = stateRef.current?.nodes.find((n) => n.id === hit.id);
      setHoverLabel(
        node
          ? `${node.id} (${node.role}, ${node.state}) — parent: ${node.parent ?? "none"} · ml_risk: ${(node.ml_risk * 100).toFixed(0)}%`
          : `Node ${hit.id}`
      );
    } else if (hit?.kind === "link" && hit.a && hit.b) {
      const link = stateRef.current?.links.find(
        (l) => (l.a === hit.a && l.b === hit.b) || (l.a === hit.b && l.b === hit.a)
      );
      setHoverLabel(
        link
          ? `Link ${link.a} ↔ ${link.b} · RSSI ${link.rssi.toFixed(1)} dBm · loss ${(link.loss * 100).toFixed(1)}% · quality ${(link.quality * 100).toFixed(0)}%`
          : "Mesh RF link"
      );
    } else {
      setHoverLabel("Select a node or link to inspect");
    }
  };

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const hit = hitTest(e.clientX, e.clientY);
    if (hit?.kind === "node" && hit.id) {
      onSelect({ kind: "node", id: hit.id });
    } else if (hit?.kind === "link" && hit.a && hit.b) {
      onSelect({ kind: "link", a: hit.a, b: hit.b });
    } else {
      onSelect(null);
    }
  };

  return (
    <div className="zed-panel">
      <div className="zed-panel-head">
        <div>
          <h2 className="zed-panel-title">Network topology</h2>
          <span
            style={{
              marginLeft: 10,
              fontFamily: "var(--mono)",
              fontSize: 11,
              color: "var(--text-dim)",
            }}
          >
            {hoverLabel}
          </span>
        </div>
        <div className="topbar-group">
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 5,
              fontSize: 11,
              color: "var(--text-muted)",
              cursor: "pointer",
            }}
          >
            <input
              type="checkbox"
              checked={showStandby}
              onChange={(e) => setShowStandby(e.target.checked)}
            />
            Standby RF links
          </label>
          <span className="gh-label info">
            {state ? `${state.topology} · ${state.mode}` : "offline"}
          </span>
        </div>
      </div>

      <div className="zed-panel-subbar scenario-bar">
        <details className="scenario-disclosure">
          <summary className="scenario-summary">
            <span className="scenario-title"><ShieldAlert size={14} aria-hidden="true" /> Test a network fault</span>
            <span className="scenario-active">
              {state?.active_scenario ? `Active: ${state.active_scenario.replace(/_/g, " ")}` : "No active scenario"}
            </span>
          </summary>
          <div className="scenario-actions" role="group" aria-label="Fault injection scenarios">
            <button type="button" className="btn danger" onClick={() => onTriggerScenario("kill_f1")}>
              <Skull size={13} aria-hidden="true" /> Take F1 offline
            </button>
            <button type="button" className="btn ok" onClick={() => onTriggerScenario("restore_f1")}>
              <RotateCcw size={13} aria-hidden="true" /> Restore F1
            </button>
            <button
              type="button"
              className="btn danger"
              onClick={() => {
                if (window.confirm("Take the gateway offline? Nodes will buffer packets until it is restored.")) {
                  onTriggerScenario("gateway_down");
                }
              }}
            >
              <WifiOff size={13} aria-hidden="true" /> Gateway down
            </button>
            <button type="button" className="btn ok" onClick={() => onTriggerScenario("restore_gateway")}>
              <RotateCcw size={13} aria-hidden="true" /> Restore gateway
            </button>
            <button type="button" className="btn warn" onClick={() => onTriggerScenario("storm")}>
              <Zap size={13} aria-hidden="true" /> Add RF interference
            </button>
            <button type="button" className="btn" onClick={() => onTriggerScenario("clear_storm")}>
              <ShieldAlert size={13} aria-hidden="true" /> Heal links / clear storm
            </button>
          </div>
        </details>
        <span className="noise-readout">
          Simulated RF noise <strong>{state ? `${Math.round(state.global_noise * 100)}%` : "—"}</strong>
        </span>
      </div>

      <div ref={boxRef} className="mesh-canvas-box">
        <canvas
          ref={canvasRef}
          aria-label="Network topology diagram. Click a node or link to inspect it; the node inventory below also supports keyboard selection."
          role="img"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => {
            hoverRef.current = null;
            setHoverLabel("Select a node or link to inspect");
          }}
          onClick={handleClick}
          style={{ display: "block", cursor: hoverRef.current ? "pointer" : "crosshair" }}
        />
      </div>

      <div className="mesh-footer">
        <div className="legend-row">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="legend-dot" style={{ background: "#58a6ff" }} /> Gateway / Active route
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="legend-dot" style={{ background: "#a371f7" }} /> Forwarder / Guardian
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="legend-dot" style={{ background: "#3fb950" }} /> Sensor / Healthy
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="legend-dot" style={{ background: "#d29922" }} /> Degraded / Buffering
          </span>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="legend-dot" style={{ background: "#f85149" }} /> Offline / Severed
          </span>
        </div>
        <span style={{ fontFamily: "var(--mono)" }}>
          {state?.active_scenario ? `active: ${state.active_scenario}` : "active: none"}
        </span>
      </div>
    </div>
  );
};
