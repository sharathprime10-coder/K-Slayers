"""Stage 2/3 Real-World Preprocessing & Feature Pipeline for Dataset A (IEEE 802.15.4g wisun_traces).

Transforms raw packet-attempt CSVs (`datasets/raw/wisun_traces/data_*.csv`) into
cleaned burst-level time series per (node, modulation) link with:
- Strict separation between measured signals and derived rolling/textbook features.
- Corrupted CCA filtering (`cca_rssi < -30.0 dBm`, matching authors' `04_cca.ipynb`).
- Zero future-data leakage: features use <= burst k; targets use bursts (k+1 .. k+3).
- Disjoint node-grouped train / val / test splits (no overlapping physical nodes or traces).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .wireless_math import (
    etx_from_pdr,
    shannon_binary_entropy,
    shannon_hartley_capacity,
)

# Measured vs Derived feature sets (documented explicitly in reports/feature_analysis.md)
MEASURED_FEATURES: List[str] = [
    "burst_rssi_mean",
    "burst_rssi_var",
    "burst_cca_noise_mean",
    "burst_snr_mean",
    "burst_cca_retries_mean",
    "burst_pkt_retry_mean",
    "burst_pdr",
    "inter_burst_s",
]

DERIVED_FEATURES: List[str] = [
    "rolling_5burst_pdr",
    "rolling_10burst_pdr",
    "pdr_trend_5_vs_10",
    "rolling_5burst_rssi_mean",
    "rolling_5burst_rssi_var",
    "rssi_trend_5_vs_10",
    "rolling_5burst_snr_mean",
    "rolling_5burst_missed_attempts",
    "consec_failed_attempts",
    "wmewma_pdr_fast",
    "wmewma_pdr_slow",
    "etx_5burst",
    "shannon_entropy_5burst",
    "shannon_capacity_proxy",
    "mod_id",
]

WISUN_FEATURE_COLUMNS: List[str] = MEASURED_FEATURES + DERIVED_FEATURES

# Node-grouped disjoint splits across the 6 downloaded physical warehouse nodes:
# Train: 5563, 5599, 55dd, 5632 (4 nodes); Val: 55ad (1 node); Test: 560b (1 node)
NODE_SPLIT_MAP: Dict[str, str] = {
    "5563": "train",
    "5599": "train",
    "55dd": "train",
    "5632": "train",
    "55ad": "val",
    "560b": "test",
}

MODULATIONS: Tuple[Tuple[str, int], ...] = (("fsk", 0), ("oqpsk", 1), ("ofdm", 2))
HORIZON_BURSTS = 3
PDR_CUTOFF = 0.60
STREAK_CUTOFF = 3


def _burst_dataframe_for_node(csv_path: Path, node_id: str) -> pd.DataFrame:
    """Clean one node CSV and aggregate into chronological per-(node, modulation, pkt_number) bursts."""
    df = pd.read_csv(csv_path, index_col=0)
    df["ts"] = pd.to_datetime(df["day"] + " " + df["hour"], errors="coerce")
    df = df.dropna(subset=["ts", "pkt_number"]).sort_values(["ts", "pkt_number", "pkt_retry"])

    # Clean corrupted CCA readouts (>= -30 dBm) per dataset authors' 04_cca.ipynb
    for mod, _mid in MODULATIONS:
        cca_col = f"{mod}_cca_rssi"
        df[cca_col] = df[cca_col].where(df[cca_col] < -30.0, np.nan)

    # Burst timestamp = earliest attempt timestamp per pkt_number
    burst_ts = df.groupby("pkt_number", sort=True)["ts"].min()
    inter_burst_s = burst_ts.diff().dt.total_seconds().fillna(61.0).clip(lower=1.0, upper=3600.0)

    frames: List[pd.DataFrame] = []
    for mod, mod_id in MODULATIONS:
        rssi_col = f"{mod}_rssi"
        cca_col = f"{mod}_cca_rssi"
        ccar_col = f"{mod}_cca_retries"

        sub = df[["pkt_number", "pkt_retry", rssi_col, cca_col, ccar_col]].copy()
        sub["rx_ok"] = sub[rssi_col].notna().astype(float)
        sub["snr"] = sub[rssi_col] - sub[cca_col]

        grp = sub.groupby("pkt_number", sort=True)
        bdf = pd.DataFrame({
            "node_id": node_id,
            "modulation": mod,
            "mod_id": float(mod_id),
            "split": NODE_SPLIT_MAP[node_id],
            "pkt_number": grp["rx_ok"].count().index.to_numpy(dtype=int),
            "ts": burst_ts.loc[grp["rx_ok"].count().index].to_numpy(),
            "inter_burst_s": inter_burst_s.loc[grp["rx_ok"].count().index].to_numpy(dtype=float),
            "attempts": grp["rx_ok"].count().to_numpy(dtype=float),
            "rx_count": grp["rx_ok"].sum().to_numpy(dtype=float),
            "burst_rssi_mean": grp[rssi_col].mean().to_numpy(dtype=float),
            "burst_rssi_var": grp[rssi_col].var(ddof=0).fillna(0.0).to_numpy(dtype=float),
            "burst_cca_noise_mean": grp[cca_col].mean().to_numpy(dtype=float),
            "burst_snr_mean": grp["snr"].mean().to_numpy(dtype=float),
            "burst_cca_retries_mean": grp[ccar_col].mean().to_numpy(dtype=float),
            "burst_pkt_retry_mean": grp["pkt_retry"].mean().to_numpy(dtype=float),
        })
        bdf["burst_pdr"] = (bdf["rx_count"] / bdf["attempts"].clip(lower=1.0)).clip(0.0, 1.0)
        bdf["missed_in_burst"] = (bdf["attempts"] - bdf["rx_count"]).clip(lower=0.0)

        # Forward-fill last known RSSI/SNR ONLY causally inside the node trace (never backward!)
        # If a burst had 0 RX across all retries, burst_rssi_mean is NaN -> causal ffill for rolling state
        bdf["burst_rssi_mean_causal"] = bdf["burst_rssi_mean"].ffill()
        bdf["burst_cca_noise_causal"] = bdf["burst_cca_noise_mean"].ffill()
        bdf["burst_snr_mean_causal"] = bdf["burst_snr_mean"].ffill()

        # Rolling strictly causal windows (past k bursts inclusive)
        rx_roll_5 = bdf["rx_count"].rolling(5, min_periods=2).sum()
        att_roll_5 = bdf["attempts"].rolling(5, min_periods=2).sum()
        bdf["rolling_5burst_pdr"] = (rx_roll_5 / att_roll_5).clip(0.0, 1.0)

        rx_roll_10 = bdf["rx_count"].rolling(10, min_periods=3).sum()
        att_roll_10 = bdf["attempts"].rolling(10, min_periods=3).sum()
        bdf["rolling_10burst_pdr"] = (rx_roll_10 / att_roll_10).clip(0.0, 1.0)
        bdf["pdr_trend_5_vs_10"] = bdf["rolling_5burst_pdr"] - bdf["rolling_10burst_pdr"]

        bdf["rolling_5burst_rssi_mean"] = bdf["burst_rssi_mean_causal"].rolling(5, min_periods=1).mean()
        bdf["rolling_5burst_rssi_var"] = bdf["burst_rssi_mean_causal"].rolling(5, min_periods=2).var(ddof=0).fillna(0.0)
        r10 = bdf["burst_rssi_mean_causal"].rolling(10, min_periods=2).mean()
        bdf["rssi_trend_5_vs_10"] = bdf["rolling_5burst_rssi_mean"] - r10
        bdf["rolling_5burst_snr_mean"] = bdf["burst_snr_mean_causal"].rolling(5, min_periods=1).mean()
        bdf["rolling_5burst_missed_attempts"] = bdf["missed_in_burst"].rolling(5, min_periods=1).sum()

        # Consecutive failed attempts across burst boundaries
        streaks = np.zeros(len(bdf), dtype=float)
        cur_streak = 0.0
        for idx, (rx_c, att_c) in enumerate(zip(bdf["rx_count"], bdf["attempts"])):
            if rx_c == 0:
                cur_streak += float(att_c)
            elif rx_c < att_c:
                cur_streak = float(att_c - rx_c)
            else:
                cur_streak = 0.0
            streaks[idx] = cur_streak
        bdf["consec_failed_attempts"] = streaks

        # Textbook WMEWMA, ETX, Shannon entropy, and capacity proxy
        bdf["wmewma_pdr_fast"] = bdf["burst_pdr"].ewm(alpha=0.60, adjust=False).mean()
        bdf["wmewma_pdr_slow"] = bdf["burst_pdr"].ewm(alpha=0.20, adjust=False).mean()
        bdf["etx_5burst"] = [etx_from_pdr(p if np.isfinite(p) else 0.5) for p in bdf["rolling_5burst_pdr"]]
        bdf["shannon_entropy_5burst"] = [shannon_binary_entropy(p if np.isfinite(p) else 0.5) for p in bdf["rolling_5burst_pdr"]]
        bdf["shannon_capacity_proxy"] = [
            shannon_hartley_capacity(s if np.isfinite(s) else 0.0) for s in bdf["rolling_5burst_snr_mean"]
        ]

        # Agreed unreliability state at burst u: rolling_5burst_pdr < 0.60 OR consec_failed_attempts >= 3
        unrel_u = ((bdf["rolling_5burst_pdr"] < PDR_CUTOFF) | (bdf["consec_failed_attempts"] >= STREAK_CUTOFF)).astype(int)

        # Future label strictly over (k+1 .. k+HORIZON_BURSTS), excluding tail rows
        # Only valid when next bursts occur within 10 minutes (no giant multi-hour outage gap masking reality)
        fut_fail = np.full(len(bdf), -1, dtype=int)
        fut_lead = np.full(len(bdf), -1, dtype=int)
        u_vals = unrel_u.to_numpy()
        pdr_5_vals = bdf["rolling_5burst_pdr"].to_numpy()
        ts_sec = (bdf["ts"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()

        for k in range(10, len(bdf) - HORIZON_BURSTS):
            if not np.isfinite(pdr_5_vals[k]) or not np.isfinite(bdf["burst_rssi_mean_causal"].iloc[k]):
                continue
            # Ensure future bursts actually exist continuously (max gap <= 600s over 3 bursts)
            if (ts_sec[k + HORIZON_BURSTS] - ts_sec[k]) > 600:
                continue
            lead_found = -1
            for off in range(1, HORIZON_BURSTS + 1):
                if u_vals[k + off] == 1:
                    lead_found = off
                    break
            fut_fail[k] = 1 if lead_found != -1 else 0
            fut_lead[k] = lead_found

        bdf["failure_within_horizon"] = fut_fail
        bdf["lead_bursts"] = fut_lead
        bdf["burst_rssi_mean"] = bdf["burst_rssi_mean_causal"]
        bdf["burst_cca_noise_mean"] = bdf["burst_cca_noise_causal"]
        bdf["burst_snr_mean"] = bdf["burst_snr_mean_causal"]

        valid = bdf[bdf["failure_within_horizon"] >= 0].copy()
        frames.append(valid)

    return pd.concat(frames, ignore_index=True)


def build_wisun_processed_dataset(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    r_dir = raw_dir or (root / "datasets" / "raw" / "wisun_traces")
    p_dir = processed_dir or (root / "datasets" / "processed")
    p_dir.mkdir(parents=True, exist_ok=True)

    all_frames: List[pd.DataFrame] = []
    per_node_stats: Dict[str, Any] = {}

    for node_id in sorted(NODE_SPLIT_MAP.keys()):
        csv_path = r_dir / f"data_{node_id}.csv"
        if not csv_path.exists():
            continue
        ndf = _burst_dataframe_for_node(csv_path, node_id)
        all_frames.append(ndf)
        per_node_stats[node_id] = {
            "split": NODE_SPLIT_MAP[node_id],
            "rows": int(len(ndf)),
            "positives": int(ndf["failure_within_horizon"].sum()),
            "pos_rate_pct": round(float(ndf["failure_within_horizon"].mean() * 100.0), 2),
        }

    if not all_frames:
        raise FileNotFoundError(f"No wisun_traces data_*.csv files found in {r_dir}")

    full_df = pd.concat(all_frames, ignore_index=True)
    keep_cols = [
        "node_id", "modulation", "split", "pkt_number", "ts",
        *WISUN_FEATURE_COLUMNS,
        "failure_within_horizon", "lead_bursts",
    ]
    full_df = full_df[keep_cols]

    out_csv = p_dir / "wisun_processed.csv"
    full_df.to_csv(out_csv, index=False)

    splits_summary: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        sub = full_df[full_df["split"] == sp]
        pos = int(sub["failure_within_horizon"].sum())
        splits_summary[sp] = {
            "nodes": sorted(sub["node_id"].unique().tolist()),
            "rows": int(len(sub)),
            "positives": pos,
            "negatives": int(len(sub) - pos),
            "pos_rate_pct": round(float(pos / len(sub) * 100.0), 2) if len(sub) else 0.0,
        }

    summary = {
        "source_dataset": "Dataset A: IEEE 802.15.4g Industrial Wireless (wine-uoc/wisun_traces)",
        "category": "B (Derived real-world burst features and causal future labels)",
        "out_csv": str(out_csv),
        "total_rows": int(len(full_df)),
        "horizon_bursts": HORIZON_BURSTS,
        "burst_cadence_s_median": 61.0,
        "measured_features": MEASURED_FEATURES,
        "derived_features": DERIVED_FEATURES,
        "per_node": per_node_stats,
        "splits": splits_summary,
    }
    (p_dir / "wisun_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_wisun_processed_dataset(), indent=2))
