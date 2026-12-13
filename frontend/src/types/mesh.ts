export type NodeRole = "gateway" | "forwarder" | "sensor" | "guardian";
export type NodeState = "HEALTHY" | "DEGRADED" | "RECOVERING" | "BUFFERING" | "ISOLATED" | "DEAD";
export type RoutingMode = "flooding" | "self_healing" | "ml_assisted";
export type TopologyName = "small_mesh" | "espnow_mesh" | "substation" | "demo" | "medium" | "scale60" | "scale100";

export interface SensorReading {
  temp_c: number;
  humidity_pct: number;
  vibration: number;
  voltage_v: number;
  current_a: number;
}

export interface MeshNode {
  id: string;
  role: NodeRole;
  x: number;
  y: number;
  alive: boolean;
  state: NodeState;
  parent: string | null;
  hop: number | null;
  battery: number;
  buffer_len: number;
  delivered: number;
  forwarded: number;
  dropped: number;
  reroutes: number;
  ml_risk: number;
  reading: SensorReading | null;
}

export interface MeshLink {
  a: string;
  b: string;
  rssi: number;
  loss: number;
  quality: number;
  degraded: boolean;
  severed: boolean;
  tx_count: number;
  ack_count: number;
  fail_streak: number;
}

export interface InFlightPacket {
  src: string;
  dst: string;
  type: string;
  ok: boolean;
  t: number;
}

export interface MetricSummary {
  packets_generated: number;
  packets_delivered: number;
  packets_dropped: number;
  packets_buffered: number;
  packets_replayed: number;
  transmissions: number;
  acks: number;
  link_failures: number;
  reroutes: number;
  rejoins: number;
  guardian_alerts: number;
  gateway_outages: number;
  flood_duplicates: number;
  pdr_pct: number;
  avg_latency_s: number;
  avg_hops: number;
  avg_recovery_s: number;
  tx_per_delivery: number;
}

export interface MetricEvent {
  time: number;
  event: string;
  node_id: string;
  detail: Record<string, unknown>;
}

export interface HistoryPoint {
  t: number;
  pdr: number;
  avg_latency: number;
  tx: number;
  delivered: number;
  dropped: number;
  reroutes: number;
  active_nodes: number;
  total_nodes: number;
}

export interface MlAdvisoryStatus {
  enabled: boolean;
  backend: string;
  model_name: string;
  model_available: boolean;
  load_error: string | null;
  fallback_count: number;
  authoritative_detection: string;
}

export interface LegacyMlEvalEntry {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface LegacyMlStatus {
  engine: string;
  gpu_required: boolean;
  samples_buffered: number;
  total_samples_seen: number;
  train_runs: number;
  weights: Record<string, number>;
  bias: number;
  evaluation: {
    threshold_baseline: LegacyMlEvalEntry | null;
    sgd_online: LegacyMlEvalEntry | null;
    decision_tree: LegacyMlEvalEntry | null;
    ml_beats_threshold: boolean;
    cutoff_recommendation: string;
  };
}

export interface SimState {
  sim_time: number;
  tick: number;
  running: boolean;
  mode: RoutingMode;
  ml_backend: string;
  ml_advisory?: MlAdvisoryStatus;
  topology: TopologyName;
  global_noise: number;
  active_scenario: string | null;
  nodes: MeshNode[];
  links: MeshLink[];
  in_flight: InFlightPacket[];
  metrics: MetricSummary;
  history: HistoryPoint[];
  events: MetricEvent[];
  ml: LegacyMlStatus;
}

export type ConnectionHealth = "loading" | "live" | "stale" | "disconnected" | "error";

export interface OverallHealth {
  level: "ok" | "warn" | "crit" | "muted";
  label: "Healthy" | "Degraded" | "Critical" | "Unavailable";
  reason: string;
}

export function computeOverallHealth(s: SimState | null): OverallHealth {
  if (!s || !Array.isArray(s.nodes) || !s.metrics) {
    return { level: "muted", label: "Unavailable", reason: "No telemetry received" };
  }
  const nodes = s.nodes;
  const links = s.links || [];
  const m = s.metrics;
  const gateways = nodes.filter((n) => n.role === "gateway");
  const deadGws = gateways.filter((n) => !n.alive);
  const deadNodes = nodes.filter((n) => !n.alive);
  const impairedNodes = nodes.filter(
    (n) => n.alive && (n.state === "ISOLATED" || n.state === "BUFFERING" || n.state === "DEGRADED" || n.state === "RECOVERING")
  );
  const impairedLinks = links.filter((l) => l.degraded || l.severed);

  if (deadGws.length > 0 && deadGws.length === gateways.length) {
    return { level: "crit", label: "Critical", reason: "Gateway offline — nodes buffering locally" };
  }
  if (m.packets_generated > 0 && m.pdr_pct < 60) {
    return { level: "crit", label: "Critical", reason: `Packet delivery dropped to ${m.pdr_pct}%` };
  }
  if (
    deadNodes.length > 0 ||
    impairedNodes.length > 0 ||
    impairedLinks.length > 0 ||
    s.global_noise > 0 ||
    (m.packets_generated > 0 && m.pdr_pct < 90)
  ) {
    const reasons: string[] = [];
    if (deadNodes.length) reasons.push(`${deadNodes.map((n) => n.id).join(", ")} offline`);
    if (impairedLinks.length) reasons.push(`${impairedLinks.length} impaired link(s)`);
    if (s.global_noise > 0) reasons.push(`RF noise ${Math.round(s.global_noise * 100)}%`);
    if (!reasons.length) reasons.push(`PDR ${m.pdr_pct}%`);
    return { level: "warn", label: "Degraded", reason: reasons.join(" · ") };
  }
  return { level: "ok", label: "Healthy", reason: "All nodes and links nominal" };
}
