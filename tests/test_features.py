"""Feature extraction, causality, and label-criterion unit tests (Stage 2 QA)."""
from __future__ import annotations

from sim.metrics import MetricsCollector
from sim.node import MeshNode, NodeRole
from sim.radio import LinkState, Radio
from ml.features import FEATURE_COLUMNS, extract_link_features


def _make_pair() -> tuple[LinkState, MeshNode, MeshNode]:
    m = MetricsCollector()
    r = Radio(m, seed=1)
    na = MeshNode("S1", NodeRole.SENSOR, 0, 0, r, m)
    nb = MeshNode("F3", NodeRole.FORWARDER, 10, 0, r, m)
    link = r.add_link("S1", "F3", rssi=-55.0, base_loss=0.02)
    return link, na, nb


def test_excludes_links_with_insufficient_transmissions() -> None:
    link, na, nb = _make_pair()
    # 0 TX -> excluded
    assert extract_link_features(link, na, nb, current_time=10.0) is None
    # 1 TX -> excluded (< min_tx_5s=2)
    link.record_tx(9.0, True, -55.0)
    link.tx_count = 1
    link.ack_count = 1
    assert extract_link_features(link, na, nb, current_time=10.0) is None
    # 2 TX -> included
    link.record_tx(10.0, False, -60.0)
    link.tx_count = 2
    link.ack_count = 1
    feats = extract_link_features(link, na, nb, current_time=10.0)
    assert feats is not None
    assert set(feats.keys()) == set(FEATURE_COLUMNS)
    assert feats["tx_5s"] == 2.0
    assert feats["rolling_pdr_5s"] == 0.5


def test_feature_causality_ignores_future_transmissions_and_oracle_flags() -> None:
    link, na, nb = _make_pair()
    link.record_tx(4.0, True, -54.0)
    link.record_tx(5.0, True, -55.0)
    link.tx_count = 2
    link.ack_count = 2

    feats_before = extract_link_features(link, na, nb, current_time=5.0)
    assert feats_before is not None
    assert feats_before["rolling_pdr_5s"] == 1.0

    # Inject future failures at t=6,7,8 and set oracle degraded/severed flags
    link.degraded = True
    link.severed = True
    link.record_tx(6.0, False, -85.0)
    link.record_tx(7.0, False, -88.0)

    feats_at_t5_again = extract_link_features(link, na, nb, current_time=5.0)
    assert feats_at_t5_again is not None
    # Rolling 5s window at t=5.0 must NOT see t=6.0 or t=7.0!
    assert feats_at_t5_again["rolling_pdr_5s"] == 1.0
    assert feats_at_t5_again["missed_acks_5s"] == 0.0
    assert feats_at_t5_again["mean_rssi_5s"] == -54.5


def test_stage1_unreliable_label_criterion() -> None:
    link, _na, _nb = _make_pair()
    # Insufficient tx in 5s and fail_streak < 3 -> None (unobserved)
    link.record_tx(5.0, False, -60.0)
    link.fail_streak = 1
    assert link.is_unreliable(5.0) is None

    # 3 consecutive failures -> True regardless of window count
    link.fail_streak = 3
    assert link.is_unreliable(5.0) is True

    # Reset streak, test rolling PDR < 0.60 with 4 TX (2/4 = 0.50 < 0.60)
    link.fail_streak = 0
    link.tx_history.clear()
    for t, ok in [(6.0, True), (7.0, False), (8.0, True), (9.0, False)]:
        link.record_tx(t, ok, -65.0)
    assert link.is_unreliable(9.0) is True

    # 4/5 = 0.80 >= 0.60 -> False (healthy)
    link.record_tx(10.0, True, -65.0)
    assert link.is_unreliable(10.0) is False
