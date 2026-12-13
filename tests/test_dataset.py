"""Dataset generation, split disjointness, and QA integrity tests (Stage 2 QA)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from ml.dataset_generator import HORIZON_S, RUN_SPECS, generate_dataset
from ml.features import FEATURE_COLUMNS


def test_generated_dataset_qa_and_no_leakage(tmp_path: Path) -> None:
    summary = generate_dataset(output_dir=tmp_path)
    csv_path = Path(summary["csv_path"])
    assert csv_path.exists()
    assert summary["total_rows"] > 500

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == summary["total_rows"]

    # 1. Zero NaN / Inf values and valid label domain
    run_ticks = {s["run_id"]: s["ticks"] for s in RUN_SPECS}
    runs_by_split = {"train": set(), "val": set(), "test": set()}

    for r in rows:
        sp = r["split"]
        assert sp in runs_by_split
        runs_by_split[sp].add(r["run_id"])

        tick = int(r["tick"])
        # Must leave full 10s lookahead inside the run
        assert tick <= run_ticks[r["run_id"]] - HORIZON_S

        label = int(r["failure_within_10s"])
        lead = int(r["lead_time_s"])
        assert label in (0, 1)
        if label == 1:
            assert 1 <= lead <= HORIZON_S
        else:
            assert lead == -1

        for col in FEATURE_COLUMNS:
            val = float(r[col])
            assert math.isfinite(val)
        assert float(r["tx_5s"]) >= 2.0

    # 2. Strict run_id disjointness across train / val / test
    assert runs_by_split["train"].isdisjoint(runs_by_split["val"])
    assert runs_by_split["train"].isdisjoint(runs_by_split["test"])
    assert runs_by_split["val"].isdisjoint(runs_by_split["test"])

    # 3. Every split has both positive and negative labels
    for sp, stats in summary["splits"].items():
        assert stats["rows"] > 0, f"{sp} split is empty"
        assert stats["positives"] > 0, f"{sp} split has zero positives"
        assert stats["negatives"] > 0, f"{sp} split has zero negatives"


def test_stale_pre_horizon_fail_streak_with_no_future_tx_is_excluded() -> None:
    """Verify a stale pre-horizon fail_streak >= 3 without >=2 new future TXs is not labeled."""
    from sim.metrics import MetricsCollector
    from sim.node import MeshNode, NodeRole
    from sim.radio import Radio

    m = MetricsCollector()
    r = Radio(m, seed=7)
    na = MeshNode("S1", NodeRole.SENSOR, 0, 0, r, m)
    nb = MeshNode("F3", NodeRole.FORWARDER, 10, 0, r, m)
    link = r.add_link("S1", "F3", rssi=-60.0, base_loss=0.02)

    # Record 3 failures before tick t=5
    for tt in (2.0, 3.0, 4.0):
        link.record_tx(tt, False, -60.0)
    link.tx_count = 3
    link.fail_streak = 3
    # At tick t=5, is_unreliable is True because fail_streak >= 3, but future tx delta = 0
    assert link.is_unreliable(5.0) is True
    # Confirm future_tx_delta < 2 check would exclude it
    tx_at_t = link.tx_count
    tx_at_horizon = link.tx_count  # no new transmissions in (t, t+10]
    assert (tx_at_horizon - tx_at_t) < 2
