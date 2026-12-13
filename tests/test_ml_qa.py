from types import SimpleNamespace

import numpy as np
import pytest

from sim.engine import MeshSimulationEngine
from sim.ml_engine import OnlineLinkMLEngine
from sim.radio import LinkState


def test_engine_initializes_and_runs_healthy_steps():
    engine = MeshSimulationEngine()
    engine.load_topology("demo", seed=42)

    for _ in range(20):
        state = engine.step()

    assert state["tick"] == 20
    assert state["metrics"]["packets_generated"] >= 0


@pytest.mark.parametrize(
    ("link_state", "expected_min"),
    [
        (LinkState("A", "B", rssi=-45.0, base_loss=0.02), 0.0),
        (LinkState("A", "B", rssi=-75.0, base_loss=0.50, degraded=True), 0.0),
        (LinkState("A", "B", rssi=-95.0, base_loss=1.0, severed=True), 0.0),
    ],
)
def test_predict_link_risk_returns_bounded_probability(link_state, expected_min):
    engine = OnlineLinkMLEngine()
    node = SimpleNamespace(
        battery_pct=100.0,
        hop_to_gw=2,
        radio=SimpleNamespace(nodes={"B": SimpleNamespace(hop_to_gw=1)}),
    )

    risk = engine.predict_link_risk(node, "B", link_state)

    assert expected_min <= risk <= 1.0


def test_predict_link_risk_handles_missing_link_features():
    engine = OnlineLinkMLEngine()
    node = SimpleNamespace(
        battery_pct=100.0,
        hop_to_gw=2,
        radio=SimpleNamespace(nodes={"B": SimpleNamespace(hop_to_gw=1)}),
    )

    risk = engine.predict_link_risk(node, "B", SimpleNamespace())

    assert risk == 0.0


def test_predict_link_risk_rejects_nan_and_infinite_feature_values():
    engine = OnlineLinkMLEngine()
    node = SimpleNamespace(
        battery_pct=float("nan"),
        hop_to_gw=2,
        radio=SimpleNamespace(nodes={"B": SimpleNamespace(hop_to_gw=1)}),
    )
    link = LinkState("A", "B", rssi=-999.0, base_loss=float("nan"), fail_streak=2)

    risk = engine.predict_link_risk(node, "B", link)

    assert np.isfinite(risk)
    assert risk == 1.0


def test_invalid_infinite_link_features_use_threshold_fallback():
    engine = OnlineLinkMLEngine()
    node = SimpleNamespace(
        battery_pct=100.0,
        hop_to_gw=2,
        radio=SimpleNamespace(nodes={"B": SimpleNamespace(hop_to_gw=1)}),
    )
    link = LinkState("A", "B", rssi=float("inf"), base_loss=float("inf"))

    risk = engine.predict_link_risk(node, "B", link)

    assert np.isfinite(risk)
    assert risk == 0.0


def test_unavailable_model_uses_threshold_fallback():
    engine = OnlineLinkMLEngine()
    engine.sgd = None
    engine.sgd_initialized = False

    risky_link = LinkState("A", "B", base_loss=0.5)
    healthy_link = LinkState("A", "C", base_loss=0.1, fail_streak=1)

    assert engine.predict_link_risk(None, "B", risky_link) == 1.0
    assert engine.predict_link_risk(None, "C", healthy_link) == 0.0
    assert "Model not trained" in engine.export_tinyml_header()


def test_model_prediction_exception_uses_threshold_fallback():
    class BrokenModel:
        def predict_proba(self, _features):
            raise RuntimeError("inference failed")

    engine = OnlineLinkMLEngine()
    engine.sgd = BrokenModel()
    engine.sgd_initialized = True
    node = SimpleNamespace(
        battery_pct=100.0,
        hop_to_gw=2,
        radio=SimpleNamespace(nodes={"B": SimpleNamespace(hop_to_gw=1)}),
    )

    risk = engine.predict_link_risk(node, "B", LinkState("A", "B", base_loss=0.5))

    assert risk == 1.0


def test_ml_callback_exception_falls_back_and_simulator_keeps_running():
    engine = MeshSimulationEngine()
    engine.load_topology("demo", seed=42)
    engine.set_mode("ml_assisted")
    sensor = engine.nodes["S1"]

    def broken_predictor(*args):
        raise RuntimeError("model unavailable")

    sensor.ml_predict_fn = broken_predictor

    assert sensor.select_best_parent(engine.sim_time, mode="ml_assisted") is not None
    assert any(
        event["event"] == "ML_PREDICTION_FALLBACK"
        for event in engine.metrics.recent_events()
    )
    for _ in range(5):
        engine.step()


def test_simulator_steps_when_ml_model_is_unavailable():
    engine = MeshSimulationEngine()
    engine.ml.sgd = None
    engine.ml.sgd_initialized = False
    engine.set_mode("ml_assisted")

    for _ in range(5):
        state = engine.step()

    assert state["tick"] == 5
    assert state["ml"]["weights"] == {}


def test_ml_disabled_routing_continues_with_callback_not_used():
    engine = MeshSimulationEngine()
    engine.load_topology("demo", seed=42)
    sensor = engine.nodes["S1"]
    sensor.ml_predict_fn = lambda *_: 1.0

    parent = sensor.select_best_parent(engine.sim_time, mode="self_healing")

    assert parent is not None
    assert sensor.reroute_count >= 0


def test_training_status_returns_only_seeded_historical_evaluation():
    engine = OnlineLinkMLEngine()
    status = engine.status()

    assert status["samples_buffered"] == 180
    assert status["total_samples_seen"] == 180
    assert status["train_runs"] >= 1
    assert set(status["weights"]) == set(engine.FEATURE_NAMES if hasattr(engine, "FEATURE_NAMES") else
                                           ["rssi_norm", "loss_rate", "fail_streak_norm", "min_battery_deficit", "hop_diff_norm"])


def test_tinyml_export_has_finite_weights_and_bias():
    engine = OnlineLinkMLEngine()
    header = engine.export_tinyml_header()

    assert "ML_WEIGHTS" in header
    assert "ML_BIAS" in header
    lines = [line.lower() for line in header.splitlines()]
    numeric_lines = [line for line in lines if "ml_weights" in line or "ml_bias" in line]
    assert numeric_lines
    assert all("nan" not in line and "inf" not in line for line in numeric_lines)

