"""Shared feature extraction for training and advisory inference (Stage 2+ / Textbook Math).

All features are strictly derived from observations at or before `current_time`:
- Zero future-window leakage.
- Zero oracle simulator flags (`effective_loss`, `global_noise`, `degraded`, `severed`).
- Excludes links with insufficient observed transmissions (`min_tx_5s < 2`).
- Incorporates textbook wireless link estimators (WMEWMA, ETX, Shannon entropy,
  causal EWMA RSSI Z-score, Gilbert-Elliott Markov transition rates).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .wireless_math import (
    etx_from_pdr,
    ewma_zscore_and_volatility,
    gilbert_elliott_transitions,
    shannon_binary_entropy,
    wmewma_latest,
)

FEATURE_COLUMNS: List[str] = [
    "tx_5s",
    "ack_5s",
    "missed_acks_5s",
    "rolling_pdr_5s",
    "rolling_pdr_10s",
    "pdr_trend_5s_vs_10s",
    "fail_streak",
    "mean_rssi_5s",
    "rssi_delta_5s",
    "cum_pdr",
    "max_endpoint_buffer",
    "min_endpoint_battery",
    "wmewma_pdr_fast",
    "wmewma_pdr_slow",
    "wmewma_divergence",
    "etx_5s",
    "shannon_entropy_5s",
    "rssi_ewma_zscore",
    "p_bad_given_good_10s",
    "p_bad_given_bad_10s",
]


def extract_link_features(
    link: Any,
    node_a: Any,
    node_b: Any,
    current_time: float,
    min_tx_5s: int = 2,
) -> Optional[Dict[str, float]]:
    """Extract strictly causal observable + textbook wireless features for one link."""
    stats_5 = link.window_stats(current_time, window_s=5.0)
    if stats_5["tx_count"] < min_tx_5s or stats_5["pdr"] is None:
        return None

    stats_10 = link.window_stats(current_time, window_s=10.0)
    pdr_5 = float(stats_5["pdr"])
    pdr_10 = float(stats_10["pdr"]) if stats_10["pdr"] is not None else pdr_5
    cum_pdr = (float(link.ack_count) / float(link.tx_count)) if link.tx_count > 0 else pdr_5

    # Strictly causal 10-second chronological transmission trace (<= current_time)
    cutoff_10 = float(current_time) - 10.0
    hist_10 = [
        e for e in getattr(link, "tx_history", [])
        if cutoff_10 < float(e[0]) <= float(current_time)
    ]
    ack_seq = [1.0 if bool(e[1]) else 0.0 for e in hist_10]
    bool_seq = [bool(e[1]) for e in hist_10]
    rssi_seq = [float(e[2]) for e in hist_10]

    w_fast = wmewma_latest(ack_seq, alpha=0.40) if ack_seq else pdr_5
    w_slow = wmewma_latest(ack_seq, alpha=0.80) if ack_seq else pdr_10
    etx_5 = etx_from_pdr(pdr_5)
    sh_ent = shannon_binary_entropy(pdr_5)
    rssi_z, _rssi_vol = ewma_zscore_and_volatility(rssi_seq, alpha=0.70)
    p_bg, p_bb = gilbert_elliott_transitions(bool_seq)

    buf_a = len(getattr(node_a, "buffer", []))
    buf_b = len(getattr(node_b, "buffer", []))
    batt_a = float(getattr(node_a, "battery_pct", 100.0))
    batt_b = float(getattr(node_b, "battery_pct", 100.0))

    return {
        "tx_5s": float(stats_5["tx_count"]),
        "ack_5s": float(stats_5["ack_count"]),
        "missed_acks_5s": float(stats_5["missed_acks"]),
        "rolling_pdr_5s": round(pdr_5, 4),
        "rolling_pdr_10s": round(pdr_10, 4),
        "pdr_trend_5s_vs_10s": round(pdr_5 - pdr_10, 4),
        "fail_streak": float(getattr(link, "fail_streak", 0)),
        "mean_rssi_5s": round(float(stats_5["mean_rssi"]), 3),
        "rssi_delta_5s": round(float(stats_5["rssi_delta"]), 3),
        "cum_pdr": round(cum_pdr, 4),
        "max_endpoint_buffer": float(max(buf_a, buf_b)),
        "min_endpoint_battery": round(min(batt_a, batt_b), 2),
        "wmewma_pdr_fast": round(w_fast, 4),
        "wmewma_pdr_slow": round(w_slow, 4),
        "wmewma_divergence": round(w_fast - w_slow, 4),
        "etx_5s": round(etx_5, 4),
        "shannon_entropy_5s": round(sh_ent, 4),
        "rssi_ewma_zscore": round(rssi_z, 4),
        "p_bad_given_good_10s": round(p_bg, 4),
        "p_bad_given_bad_10s": round(p_bb, 4),
    }
