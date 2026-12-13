"""Unit & integration tests for Dataset A (wisun_traces) preprocessing, evaluation, and predict.py."""
from __future__ import annotations

import json
import math
from pathlib import Path

from ml.predict import predict_link_degradation
from ml.preprocessing import MEASURED_FEATURES, DERIVED_FEATURES, WISUN_FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parent.parent


def test_wisun_feature_separation_and_processed_summary() -> None:
    assert set(MEASURED_FEATURES).isdisjoint(set(DERIVED_FEATURES))
    assert MEASURED_FEATURES + DERIVED_FEATURES == WISUN_FEATURE_COLUMNS

    summary_path = ROOT / "datasets" / "processed" / "wisun_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_rows"] > 500_000
    tr_nodes = set(summary["splits"]["train"]["nodes"])
    va_nodes = set(summary["splits"]["val"]["nodes"])
    te_nodes = set(summary["splits"]["test"]["nodes"])
    assert tr_nodes.isdisjoint(va_nodes)
    assert tr_nodes.isdisjoint(te_nodes)
    assert va_nodes.isdisjoint(te_nodes)


def test_predict_link_degradation_domain_separation_and_fallbacks(tmp_path: Path) -> None:
    # Unsupported domain must never silently transfer RSSI thresholds
    bad_dom = predict_link_degradation({"rolling_5s_PDR": 0.9}, domain="lorawan_868")
    assert bad_dom["available"] is False
    assert bad_dom["risk_level"] == "UNAVAILABLE"

    # Substation domain works cleanly
    sub_res = predict_link_degradation({"rolling_pdr_5s": 0.25, "fail_streak": 3}, domain="substation_10s")
    assert sub_res["domain"] == "substation_10s"
    assert sub_res["available"] is True

    # Wi-SUN domain missing model falls back safely without raising
    ws_fallback = predict_link_degradation(
        {"rolling_5burst_pdr": 0.40, "consec_failed_attempts": 1},
        domain="wisun_802154g",
        models_dir=tmp_path,
    )
    assert ws_fallback["fallback_used"] is True
    assert ws_fallback["prediction"] == 1
    assert math.isfinite(ws_fallback["failure_probability"])


def test_wisun_evaluation_and_live_model_inference() -> None:
    eval_path = ROOT / "results" / "wisun_evaluation.json"
    assert eval_path.exists()
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    assert ev["splits"]["test_rows"] > 100_000
    assert ev["test_metrics"]["random_forest"]["f1"] > ev["test_metrics"]["threshold_strict"]["f1"]
    assert (ROOT / "results" / "wisun_rf_comparison.png").exists()

    sample_feats = {c: 0.0 for c in WISUN_FEATURE_COLUMNS}
    sample_feats.update({
        "burst_rssi_mean": -96.0,
        "burst_cca_noise_mean": -118.0,
        "burst_snr_mean": 22.0,
        "burst_pdr": 1.0,
        "inter_burst_s": 61.0,
        "rolling_5burst_pdr": 1.0,
        "rolling_10burst_pdr": 1.0,
        "rolling_5burst_rssi_mean": -96.0,
        "rolling_5burst_snr_mean": 22.0,
        "wmewma_pdr_fast": 0.99,
        "wmewma_pdr_slow": 0.99,
        "etx_5burst": 1.0,
        "shannon_entropy_5burst": 0.01,
        "shannon_capacity_proxy": 7.3,
    })
    res = predict_link_degradation(sample_feats, domain="wisun_802154g", model_name="random_forest")
    assert res["available"] is True
    assert res["fallback_used"] is False
    assert 0.0 <= res["failure_probability"] <= 1.0
