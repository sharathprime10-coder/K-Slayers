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

from sim.engine import MeshSimulationEngine


def run_10_seed_substation_benchmark(
    seeds: List[int] | None = None,
    ticks: int = 36,
) -> Dict[str, Any]:
    seeds = list(seeds) if seeds is not None else list(range(10))
    modes = ("flooding", "self_healing", "ml_assisted")
    per_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}

    for seed in seeds:
        for mode in modes:
            eng = MeshSimulationEngine()
            eng.load_topology("substation", seed=seed)
            if mode == "ml_assisted":
                eng.enable_stage5_rf(True, model_name="random_forest")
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
            rf_diag = (
                eng.advisory_predictor.diagnostics()
                if eng.advisory_predictor is not None
                else {"inference_count": 0, "fallback_count": 0}
            )
            summary["rf_inferences"] = rf_diag["inference_count"]
            summary["rf_fallbacks"] = rf_diag["fallback_count"]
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


if __name__ == "__main__":
    report = run_10_seed_substation_benchmark()
    print(json.dumps(report, indent=2))
