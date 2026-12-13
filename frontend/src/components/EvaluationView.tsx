import React, { useEffect, useState } from "react";
import { Download, Play, RefreshCw } from "lucide-react";
import { MetricSummary, RoutingMode, SimState } from "../types/mesh";

interface EvalMetricsRow {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  pr_auc: number;
  roc_auc: number;
  fpr: number;
  lead_time?: { mean_s: number; median_s: number; pct_ge_3s: number };
}

interface Stage4Report {
  test_rows: number;
  test_positives: number;
  test_positive_rate_pct: number;
  test_runs: string[];
  models: Record<string, EvalMetricsRow>;
}

interface RealHardwareReport {
  track_a_iotlab_24h: {
    dataset: string;
    links_total: number;
    test_metrics: Record<string, EvalMetricsRow>;
  };
  track_b_industrial_wsn: {
    dataset: string;
    nodes_total: number;
    test_metrics: Record<string, EvalMetricsRow>;
  };
}

interface EvaluationViewProps {
  state: SimState | null;
  apiCall: <T>(url: string, opts?: RequestInit) => Promise<T>;
  onRefreshState: () => Promise<void>;
}

const PCT = (v: number) => `${(v * 100).toFixed(1)}%`;

export const EvaluationView: React.FC<EvaluationViewProps> = ({
  state,
  apiCall,
  onRefreshState,
}) => {
  const [stage4, setStage4] = useState<Stage4Report | null>(null);
  const [realHw, setRealHw] = useState<RealHardwareReport | null>(null);
  const [bench, setBench] = useState<Record<RoutingMode, MetricSummary> | null>(null);
  const [benchLoading, setBenchLoading] = useState(false);
  const [tinyHeader, setTinyHeader] = useState<string>("");
  const [err, setErr] = useState<string>("");

  useEffect(() => {
    let active = true;
    Promise.all([
      apiCall<Stage4Report>("/api/ml/stage4"),
      apiCall<RealHardwareReport>("/api/ml/real-hardware"),
    ])
      .then(([s4, rh]) => {
        if (!active) return;
        setStage4(s4);
        setRealHw(rh);
      })
      .catch((e) => {
        if (!active) return;
        setErr(e instanceof Error ? e.message : "Failed to load evaluation reports");
      });
    return () => {
      active = false;
    };
  }, [apiCall]);

  const handleBenchmark = async () => {
    setBenchLoading(true);
    setErr("");
    try {
      const res = await apiCall<{ comparison: Record<RoutingMode, MetricSummary> }>(
        "/api/benchmark?ticks=35",
        { method: "POST" }
      );
      setBench(res.comparison);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Benchmark failed");
    } finally {
      setBenchLoading(false);
    }
  };

  const handleTrainSgd = async () => {
    setErr("");
    try {
      await apiCall("/api/ml/train", { method: "POST" });
      await onRefreshState();
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Online SGD training failed");
    }
  };

  const handleExportTinyMl = async () => {
    setErr("");
    try {
      const res = await fetch("/api/ml/export-tinyml");
      if (!res.ok) throw new Error(`${res.status} export failed`);
      setTinyHeader(await res.text());
    } catch (e) {
      setErr(e instanceof Error ? e.message : "TinyML export failed");
    }
  };

  const adv = state?.ml_advisory;
  const legacyEval = state?.ml?.evaluation;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="alert-strip warn" style={{ marginBottom: 0 }}>
        <span>
          <strong>ML Advisory Contract:</strong>{" "}
          {adv?.authoritative_detection ??
            "ACK and timeout detection remain authoritative; ML provides routing link-risk bias only and falls back to threshold on unavailability or error."}
        </span>
        <span className={`gh-label ${adv?.model_available ? "ok" : "warn"}`}>
          {adv ? `${adv.backend} · ${adv.model_name}` : "Unknown"}
        </span>
      </div>

      {err && <div className="alert-strip crit">{err}</div>}

      <div className="zed-panel">
        <div className="zed-panel-head">
          <span>Held-Out Simulator Evaluation (`results/stage4_evaluation.json`)</span>
          <span style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--text-muted)" }}>
            {stage4
              ? `${stage4.test_rows} rows · ${stage4.test_runs.length} held-out runs · ${stage4.test_positive_rate_pct}% positive`
              : "Loading..."}
          </span>
        </div>
        <div style={{ overflowX: "auto" }}>
          <table className="gh-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>PR-AUC</th>
                <th>ROC-AUC</th>
                <th>FPR</th>
                <th>Mean Lead</th>
              </tr>
            </thead>
            <tbody>
              {stage4 ? (
                Object.entries(stage4.models).map(([name, m]) => (
                  <tr key={name}>
                    <td style={{ fontFamily: "var(--mono)", fontWeight: 700 }}>{name}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{PCT(m.accuracy)}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{PCT(m.precision)}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{PCT(m.recall)}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{m.f1.toFixed(4)}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{m.pr_auc.toFixed(4)}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{m.roc_auc.toFixed(4)}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{PCT(m.fpr)}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>
                      {m.lead_time ? `${m.lead_time.mean_s}s` : "Not measured"}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={9} style={{ color: "var(--text-dim)" }}>
                    Stage 4 report unavailable.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="two-col">
        <div className="zed-panel">
          <div className="zed-panel-head">
            <span>Track A: FIT IoT-Lab 24h Hardware</span>
            <span className="gh-label info">
              {realHw ? `${realHw.track_a_iotlab_24h.links_total} links` : "Loading"}
            </span>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="gh-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                  <th>PR-AUC</th>
                </tr>
              </thead>
              <tbody>
                {realHw ? (
                  Object.entries(realHw.track_a_iotlab_24h.test_metrics).map(([name, m]) => (
                    <tr key={name}>
                      <td style={{ fontFamily: "var(--mono)", fontWeight: 600 }}>{name}</td>
                      <td style={{ fontFamily: "var(--mono)" }}>{PCT(m.precision)}</td>
                      <td style={{ fontFamily: "var(--mono)" }}>{PCT(m.recall)}</td>
                      <td style={{ fontFamily: "var(--mono)" }}>{m.f1.toFixed(4)}</td>
                      <td style={{ fontFamily: "var(--mono)" }}>{m.pr_auc.toFixed(4)}</td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={5} style={{ color: "var(--text-dim)" }}>
                      Unavailable
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="zed-panel">
          <div className="zed-panel-head">
            <span>Track B: Industrial IEEE 802.15.4 WSN</span>
            <span className="gh-label info">
              {realHw ? `${realHw.track_b_industrial_wsn.nodes_total} motes` : "Loading"}
            </span>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="gh-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                  <th>PR-AUC</th>
                </tr>
              </thead>
              <tbody>
                {realHw ? (
                  Object.entries(realHw.track_b_industrial_wsn.test_metrics).map(([name, m]) => (
                    <tr key={name}>
                      <td style={{ fontFamily: "var(--mono)", fontWeight: 600 }}>{name}</td>
                      <td style={{ fontFamily: "var(--mono)" }}>{PCT(m.precision)}</td>
                      <td style={{ fontFamily: "var(--mono)" }}>{PCT(m.recall)}</td>
                      <td style={{ fontFamily: "var(--mono)" }}>{m.f1.toFixed(4)}</td>
                      <td style={{ fontFamily: "var(--mono)" }}>{m.pr_auc.toFixed(4)}</td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={5} style={{ color: "var(--text-dim)" }}>
                      Unavailable
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="two-col">
        <div className="zed-panel">
          <div className="zed-panel-head">
            <span>Live 3-Way Routing Benchmark ({state?.topology ?? "substation"} · Stage 5 RF)</span>
            <button
              type="button"
              className="btn primary"
              onClick={handleBenchmark}
              disabled={benchLoading}
            >
              <Play size={12} /> {benchLoading ? "Running..." : "Run 35-Tick Benchmark"}
            </button>
          </div>
          <table className="gh-table">
            <thead>
              <tr>
                <th>Mode</th>
                <th>PDR</th>
                <th>Latency</th>
                <th>Reroutes</th>
                <th>TX / Deliv</th>
                <th>Dropped</th>
              </tr>
            </thead>
            <tbody>
              {bench ? (
                (Object.entries(bench) as Array<[RoutingMode, MetricSummary]>).map(([mode, m]) => (
                  <tr key={mode}>
                    <td style={{ fontFamily: "var(--mono)", fontWeight: 700 }}>{mode}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{m.pdr_pct}%</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{m.avg_latency_s}s</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{m.reroutes}</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{m.tx_per_delivery}x</td>
                    <td style={{ fontFamily: "var(--mono)" }}>{m.packets_dropped}</td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={6} style={{ color: "var(--text-dim)" }}>
                    Click &ldquo;Run 35-Tick Benchmark&rdquo; to compare Flooding, Self-Healing, and ML-Assisted routing.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="zed-panel">
          <div className="zed-panel-head">
            <span>Legacy Online SGD &amp; TinyML Header Export</span>
            <div className="topbar-group">
              <button type="button" className="btn" onClick={handleTrainSgd}>
                <RefreshCw size={12} /> Train CPU SGD
              </button>
              <button type="button" className="btn" onClick={handleExportTinyMl}>
                <Download size={12} /> Export `.h`
              </button>
            </div>
          </div>
          <div className="inspector-box" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--text-muted)" }}>
              samples: {state?.ml?.samples_buffered ?? 0} · runs: {state?.ml?.train_runs ?? 0} ·
              sgd_f1: {legacyEval?.sgd_online ? legacyEval.sgd_online.f1 : "Not measured"} ·
              cutoff: {legacyEval?.cutoff_recommendation ?? "Unavailable"}
            </div>
            {tinyHeader ? (
              <pre className="code-block">{tinyHeader}</pre>
            ) : (
              <div style={{ color: "var(--text-dim)", fontSize: 11.5 }}>
                Click &ldquo;Export .h&rdquo; to inspect generated ESP32 fixed-point C scoring header.
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="two-col">
        {[
          { src: "/results/pr_curves.png", title: "Precision-Recall Curves (Held-Out)" },
          { src: "/results/lead_time_distribution.png", title: "Prediction Lead Time Distribution" },
          { src: "/results/feature_importance.png", title: "Random Forest Feature Importance" },
          { src: "/results/real_hardware_rf_comparison.png", title: "Real Hardware RF Evaluation" },
        ].map((img) => (
          <div key={img.src} className="zed-panel">
            <div className="zed-panel-head">
              <span>{img.title}</span>
            </div>
            <div style={{ padding: 10, background: "#ffffff" }}>
              <img
                src={img.src}
                alt={img.title}
                style={{ width: "100%", height: "auto", display: "block" }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
