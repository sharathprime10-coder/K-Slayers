"""Run-grouped dataset generator for 10-second predictive link-failure detection (Stage 2).

Generates independent seeded runs across 6 scenario families, extracts strictly causal
features at tick `t`, and derives `failure_within_10s` strictly from future ticks `(t, t+10s]`.
Splits strictly by `run_id` into train / val / test with zero run overlap.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sim.engine import MeshSimulationEngine
from .features import FEATURE_COLUMNS, extract_link_features

HORIZON_S = 10
WARMUP_TICKS = 5

def _build_run_specs() -> List[Dict[str, Any]]:
    """Generate 60 independent seeded runs across 6 families (6 train, 2 val, 2 test per family)."""
    families = [
        ("normal_operation", "norm", 100, 50),
        ("gradual_degradation", "grad", 200, 60),
        ("node_failure_f1", "f1fail", 300, 60),
        ("gateway_outage", "gwdown", 400, 55),
        ("interference_storm", "storm", 500, 60),
        ("random_failures", "rand", 600, 60),
    ]
    # Topologies distributed across train (_01.._06), val (_07.._08), test (_09.._10)
    topo_pattern = [
        "substation", "demo", "medium", "substation", "demo", "substation",
        "substation", "demo", "substation", "medium",
    ]
    specs: List[Dict[str, Any]] = []
    for fam, prefix, seed_base, ticks in families:
        for idx in range(1, 11):
            topo = topo_pattern[idx - 1]
            # For f1fail test/val avoid random medium topology where F1 isn't central
            if fam == "node_failure_f1" and topo == "medium":
                topo = "demo" if idx in (3, 10) else "substation"
            specs.append({
                "run_id": f"{prefix}_{topo[:4]}_{idx:02d}",
                "family": fam,
                "topology": topo,
                "seed": seed_base + idx,
                "ticks": ticks,
            })
    return specs


RUN_SPECS: List[Dict[str, Any]] = _build_run_specs()


# Deterministic run-grouped split assignment (indices 01..06 -> train; 07..08 -> val; 09..10 -> test)
def assign_split(run_id: str) -> str:
    if run_id.endswith("_07") or run_id.endswith("_08"):
        return "val"
    if run_id.endswith("_09") or run_id.endswith("_10"):
        return "test"
    return "train"


def _configure_run_events(eng: MeshSimulationEngine, spec: Dict[str, Any]) -> Dict[int, List[Any]]:
    """Configure scenario schedules & tick hooks cleanly for a single independent run."""
    family = spec["family"]
    topo = spec["topology"]
    rng = random.Random(spec["seed"] + 999)
    hooks: Dict[int, List[Any]] = {}

    def add_hook(tick: int, fn: Any) -> None:
        hooks.setdefault(tick, []).append(fn)

    all_links = list(eng.radio.links.values())

    if family == "normal_operation":
        # Mild ambient noise fluctuation on one run for realism
        if spec["seed"] % 2 == 0:
            add_hook(20, lambda e: e.set_noise(0.04))
            add_hook(35, lambda e: e.set_noise(0.0))

    elif family == "gradual_degradation":
        # Pick 2-3 active links (including primary forwarder/sensor links) and ramp gradually
        candidates = [l for l in all_links if "F1" in (l.a, l.b) or "F3" in (l.a, l.b) or "F4" in (l.a, l.b)]
        rng.shuffle(candidates)
        for idx, lk in enumerate(candidates[:3]):
            start_t = 12 + idx * 10
            eng.schedule_link_degradation(
                lk.a,
                lk.b,
                start_tick=start_t,
                duration_ticks=12,
                target_loss=0.74,
                rssi_drop_dbm=25.0,
                recover_tick=start_t + 18 if idx == 0 else None,
            )

    elif family == "node_failure_f1":
        # Pre-degrade F1's links briefly then kill F1, watch reroute, then restore F1
        for lk in all_links:
            if "F1" in (lk.a, lk.b):
                eng.schedule_link_degradation(lk.a, lk.b, start_tick=14, duration_ticks=8, target_loss=0.60, rssi_drop_dbm=18.0)
        add_hook(22, lambda e: e.kill_node("F1"))
        add_hook(38, lambda e: e.restore_node("F1"))

    elif family == "gateway_outage":
        gw_id = "GW" if "GW" in eng.nodes else "GW1"
        add_hook(18, lambda e, gid=gw_id: e.kill_node(gid))
        add_hook(30, lambda e, gid=gw_id: e.restore_node(gid))

    elif family == "interference_storm":
        add_hook(14, lambda e: e.set_noise(0.22))
        add_hook(20, lambda e: e.set_noise(0.42))
        add_hook(32, lambda e: e.set_noise(0.15))
        add_hook(38, lambda e: e.set_noise(0.0))

    elif family == "random_failures":
        rng.shuffle(all_links)
        for idx, lk in enumerate(all_links[:4]):
            start_t = rng.randint(10, 26)
            dur = rng.randint(6, 12)
            eng.schedule_link_degradation(
                lk.a,
                lk.b,
                start_tick=start_t,
                duration_ticks=dur,
                target_loss=rng.uniform(0.55, 0.85),
                rssi_drop_dbm=rng.uniform(16.0, 28.0),
                recover_tick=start_t + dur + 8,
            )

    return hooks


def simulate_run(spec: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Run one independent simulation and emit strictly leakage-free labeled rows."""
    eng = MeshSimulationEngine()
    eng.set_mode("self_healing")
    eng.load_topology(spec["topology"], seed=spec["seed"])
    hooks = _configure_run_events(eng, spec)

    total_ticks = int(spec["ticks"])
    # Snapshot per tick per link_id: (features_or_None, unreliable_now_or_None, cumulative_tx, a, b)
    snapshots: Dict[int, Dict[str, Tuple[Optional[Dict[str, float]], Optional[bool], int, str, str]]] = {}

    for t in range(1, total_ticks + 1):
        for fn in hooks.get(t, []):
            fn(eng)
        eng.step()

        cur_time = eng.sim_time
        tick_map: Dict[str, Tuple[Optional[Dict[str, float]], Optional[bool], int, str, str]] = {}
        for link in eng.radio.links.values():
            lid = f"{link.a}<->{link.b}"
            na = eng.nodes[link.a]
            nb = eng.nodes[link.b]
            feats = extract_link_features(link, na, nb, current_time=cur_time, min_tx_5s=2)
            unrel = link.is_unreliable(
                current_time=cur_time,
                window_s=5.0,
                min_tx=2,
                pdr_cutoff=0.60,
                streak_cutoff=3,
            )
            tick_map[lid] = (feats, unrel, int(link.tx_count), link.a, link.b)
        snapshots[t] = tick_map

    rows: List[Dict[str, Any]] = []
    counts = {
        "excluded_unobserved_past": 0,
        "excluded_unobserved_future": 0,
        "valid_rows": 0,
    }
    split = assign_split(spec["run_id"])

    # Only label ticks where a full 10s future horizon exists in the run
    max_label_t = total_ticks - HORIZON_S
    for t in range(WARMUP_TICKS, max_label_t + 1):
        for lid, (feats, _unrel_now, tx_at_t, a, b) in snapshots[t].items():
            if feats is None:
                counts["excluded_unobserved_past"] += 1
                continue

            # Require >= 2 NEW transmissions during (t, t + HORIZON_S] and ignore stale pre-horizon streaks
            tx_at_horizon = snapshots[t + HORIZON_S][lid][2]
            if (tx_at_horizon - tx_at_t) < 2:
                counts["excluded_unobserved_future"] += 1
                continue

            observed_future: List[Tuple[int, bool]] = []
            for offset in range(1, HORIZON_S + 1):
                u = t + offset
                _f_u, unrel_u, tx_at_u, _a_u, _b_u = snapshots[u][lid]
                if unrel_u is not None and tx_at_u > tx_at_t:
                    observed_future.append((offset, unrel_u))

            if not observed_future:
                counts["excluded_unobserved_future"] += 1
                continue

            first_fail_lead = next((lead for lead, val in observed_future if val is True), None)
            label = 1 if first_fail_lead is not None else 0

            row: Dict[str, Any] = {
                "run_id": spec["run_id"],
                "split": split,
                "scenario_family": spec["family"],
                "topology": spec["topology"],
                "seed": spec["seed"],
                "tick": t,
                "link_id": lid,
                "a": a,
                "b": b,
            }
            for col in FEATURE_COLUMNS:
                row[col] = feats[col]
            row["failure_within_10s"] = label
            row["lead_time_s"] = first_fail_lead if first_fail_lead is not None else -1
            rows.append(row)
            counts["valid_rows"] += 1

    return rows, counts


def generate_dataset(output_dir: Optional[Path] = None) -> Dict[str, Any]:
    root = output_dir or (Path(__file__).resolve().parent.parent / "datasets")
    root.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    totals = {"excluded_unobserved_past": 0, "excluded_unobserved_future": 0, "valid_rows": 0}

    for spec in RUN_SPECS:
        run_rows, run_counts = simulate_run(spec)
        all_rows.extend(run_rows)
        for k in totals:
            totals[k] += run_counts[k]

    csv_path = root / "link_failure_dataset.csv"
    fieldnames = [
        "run_id",
        "split",
        "scenario_family",
        "topology",
        "seed",
        "tick",
        "link_id",
        "a",
        "b",
        *FEATURE_COLUMNS,
        "failure_within_10s",
        "lead_time_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Summarize splits and scenario families honestly
    split_stats: Dict[str, Dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        sub = [r for r in all_rows if r["split"] == sp]
        pos = sum(int(r["failure_within_10s"]) for r in sub)
        runs = sorted({r["run_id"] for r in sub})
        split_stats[sp] = {
            "rows": len(sub),
            "positives": pos,
            "negatives": len(sub) - pos,
            "positive_rate_pct": round((pos / len(sub) * 100.0), 2) if sub else 0.0,
            "run_count": len(runs),
            "runs": runs,
        }

    family_stats: Dict[str, Dict[str, Any]] = {}
    for fam in sorted({s["family"] for s in RUN_SPECS}):
        sub = [r for r in all_rows if r["scenario_family"] == fam]
        pos = sum(int(r["failure_within_10s"]) for r in sub)
        family_stats[fam] = {
            "rows": len(sub),
            "positives": pos,
            "positive_rate_pct": round((pos / len(sub) * 100.0), 2) if sub else 0.0,
        }

    summary = {
        "csv_path": str(csv_path),
        "total_runs": len(RUN_SPECS),
        "total_rows": len(all_rows),
        "horizon_s": HORIZON_S,
        "feature_columns": FEATURE_COLUMNS,
        "exclusion_counts": totals,
        "splits": split_stats,
        "scenario_families": family_stats,
    }
    summary_path = root / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    info = generate_dataset()
    print(json.dumps(info, indent=2))
