"""10-seed Substation (17-node) benchmark comparing Flooding, Self-Healing, and ML-Assisted (Stage 5 RF).

Run from repository root:
    PYTHONPATH=. python benchmark_substation.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.predictor import AdvisoryLinkPredictor
from sim.engine import MeshSimulationEngine


def _attach_shared_rf(eng: MeshSimulationEngine, shared_predictor: AdvisoryLinkPredictor) -> None:
    eng.advisory_predictor = shared_predictor
    eng.ml_backend = "stage5_rf"
    for n in eng.nodes.values():
        n.ml_predict_fn = shared_predictor.simulator_risk_hook


def run_10_seed_substation_benchmark(
    seeds: List[int] | None = None,
    ticks: int = 36,
    shared_predictor: AdvisoryLinkPredictor | None = None,
) -> Dict[str, Any]:
    seeds = list(seeds) if seeds is not None else list(range(10))
    modes = ("flooding", "self_healing", "ml_assisted")
    per_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}
    pred = shared_predictor or AdvisoryLinkPredictor(model_name="random_forest")

    for seed in seeds:
        for mode in modes:
            eng = MeshSimulationEngine()
            eng.load_topology("substation", seed=seed)
            base_inf = pred.inference_count
            base_fb = pred.fallback_count
            if mode == "ml_assisted":
                _attach_shared_rf(eng, pred)
            eng.set_mode(mode)

            # Gradual degradation before hard fault so causal 5s features accumulate
            eng.schedule_link_degradation(
                "F1", "F3", start_tick=3, duration_ticks=5, target_loss=0.65, rssi_drop_dbm=20.0, recover_tick=21
            )
            for t in range(ticks):
                if t == 9:
                    eng.kill_node("F1")
                if t == 20:
                    eng.restore_node("F1")
                if t == 23:
                    eng.kill_node("GW")
                if t == 27:
                    eng.restore_node("GW")
                eng.step()

            summary = eng.metrics.summary()
            summary["rf_inferences"] = pred.inference_count - base_inf
            summary["rf_fallbacks"] = pred.fallback_count - base_fb
            per_mode[mode].append(summary)

    aggregate: Dict[str, Dict[str, float]] = {}
    for mode, rows in per_mode.items():
        n = max(1, len(rows))
        aggregate[mode] = {
            "pdr_pct": round(sum(r["pdr_pct"] for r in rows) / n, 2),
            "packets_generated": round(sum(r["packets_generated"] for r in rows) / n, 1),
            "packets_delivered": round(sum(r["packets_delivered"] for r in rows) / n, 1),
            "packets_buffered": round(sum(r["packets_buffered"] for r in rows) / n, 1),
            "packets_replayed": round(sum(r["packets_replayed"] for r in rows) / n, 1),
            "transmissions": round(sum(r["transmissions"] for r in rows) / n, 1),
            "tx_per_delivery": round(sum(r["tx_per_delivery"] for r in rows) / n, 2),
            "flood_duplicates": round(sum(r["flood_duplicates"] for r in rows) / n, 1),
            "reroutes": round(sum(r["reroutes"] for r in rows) / n, 1),
            "avg_latency_s": round(sum(r["avg_latency_s"] for r in rows) / n, 3),
            "rf_inferences": round(sum(r["rf_inferences"] for r in rows) / n, 1),
        }

    flood_tx = aggregate["flooding"]["transmissions"]
    sh_tx = max(1.0, aggregate["self_healing"]["transmissions"])
    ml_tx = max(1.0, aggregate["ml_assisted"]["transmissions"])
    return {
        "topology": "substation (17 nodes)",
        "seeds": seeds,
        "ticks": ticks,
        "aggregate": aggregate,
        "tx_reduction_vs_flooding": {
            "self_healing_x": round(flood_tx / sh_tx, 2),
            "ml_assisted_x": round(flood_tx / ml_tx, 2),
        },
        "note": (
            "Self-Healing and ML-Assisted achieve comparable delivery accuracy; "
            "the large radio-efficiency gain is fewer transmissions vs flooding, "
            "while ML provides causal early link-risk warning (Stage 4 held-out & FIT IoT-Lab)."
        ),
    }


def run_gradual_degradation_10_seed_study(
    seeds: List[int] | None = None,
    ticks: int = 30,
    shared_predictor: AdvisoryLinkPredictor | None = None,
) -> Dict[str, Any]:
    """Item 6: Test Self-Healing vs ML-Assisted over 10 seeds on a slowly weakening link."""
    seeds = list(seeds) if seeds is not None else list(range(10))
    pred = shared_predictor or AdvisoryLinkPredictor(model_name="random_forest")
    modes = ("self_healing", "ml_assisted")
    out: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}

    for seed in seeds:
        for mode in modes:
            eng = MeshSimulationEngine()
            eng.load_topology("substation", seed=seed)
            base_inf = pred.inference_count
            if mode == "ml_assisted":
                _attach_shared_rf(eng, pred)
            eng.set_mode(mode)
            eng.schedule_link_degradation(
                "F1", "F3", start_tick=4, duration_ticks=14, target_loss=0.85, rssi_drop_dbm=28.0
            )
            switch_tick = None
            for t in range(ticks):
                eng.step()
                if switch_tick is None and eng.nodes["F3"].parent == "F2":
                    switch_tick = t + 1
            s = eng.metrics.summary()
            s["switch_tick"] = float(switch_tick if switch_tick is not None else ticks)
            s["rf_inferences"] = pred.inference_count - base_inf
            out[mode].append(s)

    summary = {}
    for mode, rows in out.items():
        n = max(1, len(rows))
        summary[mode] = {
            "pdr_pct": round(sum(r["pdr_pct"] for r in rows) / n, 2),
            "link_failures": round(sum(r["link_failures"] for r in rows) / n, 1),
            "reroutes": round(sum(r["reroutes"] for r in rows) / n, 1),
            "tx_per_delivery": round(sum(r["tx_per_delivery"] for r in rows) / n, 2),
            "mean_f3_switch_tick": round(sum(r["switch_tick"] for r in rows) / n, 1),
            "rf_inferences": round(sum(r["rf_inferences"] for r in rows) / n, 1),
        }
    return summary


if __name__ == "__main__":
    shared = AdvisoryLinkPredictor(model_name="random_forest")
    report = run_10_seed_substation_benchmark(shared_predictor=shared)
    report["gradual_weakening_10_seed_study"] = run_gradual_degradation_10_seed_study(shared_predictor=shared)
    print(json.dumps(report, indent=2))
