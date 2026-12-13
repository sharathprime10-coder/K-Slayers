"""Comprehensive QA tests for Stages 3, 4, 5, and 6 (models, evaluation, predictor fallbacks)."""
from __future__ import annotations

import json
from pathlib import Path

from ml.features import FEATURE_COLUMNS
from ml.predictor import AdvisoryLinkPredictor, predict_link_failure
from sim.engine import MeshSimulationEngine

ROOT = Path(__file__).resolve().parent.parent


def test_stage3_artifacts_and_schema_integrity() -> None:
    manifest_path = ROOT / "models" / "model_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] in ("stage3-v1", "stage3-v2")
    assert manifest["feature_columns"] == FEATURE_COLUMNS
    assert (ROOT / "models" / "threshold_baseline.json").exists()
    assert (ROOT / "models" / "logistic_regression.joblib").exists()
    assert (ROOT / "models" / "random_forest.joblib").exists()


def test_stage4_evaluation_outputs_and_plots_exist() -> None:
    eval_path = ROOT / "results" / "stage4_evaluation.json"
    assert eval_path.exists()
    report = json.loads(eval_path.read_text(encoding="utf-8"))

    assert report["test_rows"] > 0
    assert report["test_positives"] > 0
    for plot_rel in report["plots"]:
        assert (ROOT / plot_rel).exists(), f"Missing plot: {plot_rel}"

    # Verify ML actually beat threshold baselines on held-out test split
    assert report["ml_beats_threshold_f1"] is True
    assert report["ml_beats_threshold_pr_auc"] is True


def test_stage5_predictor_valid_and_boundary_inputs() -> None:
    healthy_feats = {
        "tx_5s": 5.0,
        "ack_5s": 5.0,
        "missed_acks_5s": 0.0,
        "rolling_pdr_5s": 1.0,
        "rolling_pdr_10s": 1.0,
        "pdr_trend_5s_vs_10s": 0.0,
        "fail_streak": 0.0,
        "mean_rssi_5s": -52.0,
        "rssi_delta_5s": 0.0,
        "cum_pdr": 0.99,
        "max_endpoint_buffer": 0.0,
        "min_endpoint_battery": 95.0,
        "wmewma_pdr_fast": 0.99,
        "wmewma_pdr_slow": 0.99,
        "wmewma_divergence": 0.0,
        "etx_5s": 1.0,
        "shannon_entropy_5s": 0.01,
        "rssi_ewma_zscore": 0.0,
        "p_bad_given_good_10s": 0.0,
        "p_bad_given_bad_10s": 0.0,
    }
    degraded_feats = {
        "tx_5s": 5.0,
        "ack_5s": 1.0,
        "missed_acks_5s": 4.0,
        "rolling_pdr_5s": 0.20,
        "rolling_pdr_10s": 0.55,
        "pdr_trend_5s_vs_10s": -0.35,
        "fail_streak": 3.0,
        "mean_rssi_5s": -82.0,
        "rssi_delta_5s": -12.0,
        "cum_pdr": 0.60,
        "max_endpoint_buffer": 4.0,
        "min_endpoint_battery": 80.0,
        "wmewma_pdr_fast": 0.28,
        "wmewma_pdr_slow": 0.52,
        "wmewma_divergence": -0.24,
        "etx_5s": 5.0,
        "shannon_entropy_5s": 0.72,
        "rssi_ewma_zscore": -2.4,
        "p_bad_given_good_10s": 0.5,
        "p_bad_given_bad_10s": 0.75,
    }

    for model_name in ("random_forest", "logistic_regression"):
        res_ok = predict_link_failure(healthy_feats, model_name=model_name)
        res_bad = predict_link_failure(degraded_feats, model_name=model_name)
        assert res_ok["available"] is True
        assert res_ok["fallback_used"] is False
        assert 0.0 <= res_ok["failure_probability"] <= 1.0
        assert res_ok["risk_level"] in ("LOW", "MEDIUM", "HIGH")

        assert res_bad["available"] is True
        assert res_bad["failure_probability"] > res_ok["failure_probability"]
        assert res_bad["prediction"] == 1


def test_stage6_predictor_safe_fallbacks_never_crash(tmp_path: Path) -> None:
    # 1. Missing / empty features
    res_none = predict_link_failure(None)
    assert res_none["available"] is False
    assert res_none["risk_level"] == "UNAVAILABLE"
    assert res_none["fallback_used"] is True

    # 2. NaN / Inf values handled safely without raising
    nan_feats = {c: float("nan") for c in FEATURE_COLUMNS}
    nan_feats["rolling_pdr_5s"] = 0.25
    nan_feats["fail_streak"] = 3.0
    res_nan = predict_link_failure(nan_feats)
    assert res_nan["fallback_used"] is True
    assert res_nan["prediction"] == 1

    # 3. Missing models directory falls back gracefully
    res_missing_dir = predict_link_failure({"rolling_pdr_5s": 0.9, "fail_streak": 0}, models_dir=tmp_path)
    assert res_missing_dir["fallback_used"] is True
    assert res_missing_dir["prediction"] == 0

    # 4. Broken model exception inside predictor falls back safely
    pred = AdvisoryLinkPredictor()
    class Broken:
        def predict_proba(self, _x):
            raise RuntimeError("boom")
    pred.model = Broken()
    res_err = pred.predict_link_failure({"tx_5s": 4, "ack_5s": 1, "rolling_pdr_5s": 0.25, "fail_streak": 3})
    assert res_err["fallback_used"] is True
    assert res_err["prediction"] == 1


def test_stage6_substation_simulation_with_advisory_predictor_and_failure() -> None:
    pred = AdvisoryLinkPredictor(model_name="logistic_regression")
    eng = MeshSimulationEngine()
    eng.load_topology("substation", seed=55)
    eng.set_mode("ml_assisted")
    for n in eng.nodes.values():
        n.ml_predict_fn = pred.simulator_risk_hook

    # Run normal, F1 kill, gateway down, and recovery without crashing
    for _ in range(5):
        eng.step()
    assert eng.kill_node("F1") is True
    for _ in range(5):
        eng.step()
    assert eng.nodes["F3"].alive
    assert eng.kill_node("GW") is True
    for _ in range(4):
        eng.step()
    assert eng.restore_node("GW") is True
    for _ in range(5):
        eng.step()
    assert eng.metrics.packets_delivered > 0


def test_wireless_math_and_real_hardware_reports() -> None:
    from ml.wireless_math import (
        etx_from_pdr,
        ewma_zscore_and_volatility,
        gilbert_elliott_transitions,
        shannon_binary_entropy,
        shannon_hartley_capacity,
        wmewma_latest,
    )

    assert 0.0 <= wmewma_latest([1.0, 1.0, 0.0], alpha=0.5) <= 1.0
    assert etx_from_pdr(0.5) == 2.0
    assert abs(shannon_binary_entropy(0.5) - 1.0) < 1e-4
    assert shannon_hartley_capacity(10.0) > shannon_hartley_capacity(0.0)
    z, vol = ewma_zscore_and_volatility([-55.0, -56.0, -55.5, -78.0], alpha=0.7)
    assert z < -1.0 and vol > 0.0
    p_bg, p_bb = gilbert_elliott_transitions([True, True, False, False, True])
    assert 0.0 <= p_bg <= 1.0 and 0.0 <= p_bb <= 1.0

    hw_path = ROOT / "results" / "real_hardware_rf_evaluation.json"
    assert hw_path.exists()
    hw = json.loads(hw_path.read_text(encoding="utf-8"))
    assert hw["track_a_iotlab_24h"]["test_metrics"]["random_forest_calibrated"]["f1"] > 0.90
    assert (ROOT / "results" / "real_hardware_rf_comparison.png").exists()


def test_server_stage5_rf_and_substation_endpoints() -> None:
    from fastapi.testclient import TestClient
    from server import app

    client = TestClient(app, base_url="http://127.0.0.1")
    local_origin = {"origin": "http://127.0.0.1"}
    s = client.get("/api/state")
    assert s.status_code == 200
    assert s.json()["ml_backend"] == "stage5_rf"
    assert s.json()["topology"] == "substation"
    assert len(s.json()["nodes"]) == 17
    assert client.post("/api/topology", json={"topology": "substation", "seed": 42}, headers=local_origin).status_code == 200
    assert client.post("/api/topology", json={"topology": "small_mesh", "seed": 42}, headers=local_origin).status_code == 200
    assert client.get("/api/ml/stage4").status_code == 200
    assert client.get("/api/ml/real-hardware").status_code == 200
    assert client.get("/results/pr_curves.png").status_code == 200
    assert client.post("/api/ml/backend", json={"backend": "legacy_sgd"}, headers=local_origin).status_code == 200
    assert client.post("/api/ml/backend", json={"backend": "stage5_rf"}, headers=local_origin).status_code == 200


def test_rf_predictor_diagnostics_and_server_rf_status_endpoint() -> None:
    from fastapi.testclient import TestClient
    import server
    from ml.features import FEATURE_COLUMNS
    from ml.predictor import AdvisoryLinkPredictor

    pred = AdvisoryLinkPredictor(model_name="random_forest")
    d0 = pred.diagnostics()
    assert d0["inference_count"] == 0
    assert d0["fallback_count"] == 0
    assert d0["latest_probability"] is None
    assert d0["fallback_reason"] is None

    healthy = {c: 0.0 for c in FEATURE_COLUMNS}
    healthy.update({"rssi_mean_5s": -52.0, "rolling_pdr_5s": 0.99, "rolling_pdr_10s": 0.99, "tx_5s": 5.0, "ack_5s": 5.0})
    r_ok = pred.predict_link_failure(healthy)
    assert r_ok["fallback_used"] is False
    d1 = pred.diagnostics()
    assert d1["inference_count"] == 1
    assert d1["fallback_count"] == 0
    assert d1["latest_probability"] == r_ok["failure_probability"]
    assert d1["fallback_reason"] is None

    # Trigger fallback via broken model
    class Broken:
        def predict_proba(self, _x):
            raise RuntimeError("boom")

    pred.model = Broken()
    r_fb = pred.predict_link_failure({"tx_5s": 4, "ack_5s": 1, "rolling_pdr_5s": 0.25, "fail_streak": 3})
    assert r_fb["fallback_used"] is True
    d2 = pred.diagnostics()
    assert d2["inference_count"] == 1
    assert d2["fallback_count"] == 1
    assert d2["latest_probability"] == r_fb["failure_probability"]
    assert d2["fallback_reason"] == "inference_error:RuntimeError"

    # Trigger fallback via empty features
    pred.predict_link_failure({})
    d3 = pred.diagnostics()
    assert d3["fallback_count"] == 2
    assert d3["fallback_reason"] == "missing_or_empty_features"
    assert d3["latest_probability"] is None
    assert d3["latest_rf_probability"] == r_ok["failure_probability"]

    # Verify /api/ml/rf-status endpoint
    client = TestClient(server.app, base_url="http://127.0.0.1")
    resp = client.get("/api/ml/rf-status")
    assert resp.status_code == 200
    body = resp.json()
    for key in (
        "ml_backend",
        "active",
        "model_name",
        "model_available",
        "inference_count",
        "fallback_count",
        "latest_probability",
        "fallback_reason",
    ):
        assert key in body
    assert body["model_name"] == "random_forest"

    server.engine.advisory_predictor.predict_link_failure(healthy)
    resp2 = client.get("/api/ml/rf-status")
    assert resp2.status_code == 200
    assert resp2.json()["inference_count"] >= 1
    assert resp2.json()["latest_probability"] is not None
