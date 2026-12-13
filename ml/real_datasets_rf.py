"""Real-World Hardware WSN Training & Evaluation (Random Forest + Textbook Wireless Math).

Trains and evaluates strictly link-grouped / node-grouped Random Forest models against
classic textbook WMEWMA and Threshold baselines on two open-source hardware datasets:
  Track A: FIT IoT-Lab 24h M3 IEEE 802.15.4 Testbed (72 links, 124,416 points)
           Repo: SamirSim/Wireless-Link-Quality-Prediction
  Track B: Industrial Plant Multi-Hop WSN (10 AdvanticSyS nodes, 1,999 windows)
           Repo: apanouso/wsn-indfeat-dataset
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .wireless_math import (
    etx_from_pdr,
    ewma_zscore_and_volatility,
    gilbert_elliott_transitions,
    shannon_binary_entropy,
    shannon_hartley_capacity,
    wmewma_latest,
)

RANDOM_SEED = 42
PACKET_WINDOW_CAP = 50.0


def _eval_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else 0.0,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else 0.0,
        "fpr": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _best_val_threshold(y_val: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.50, -1.0
    for t in np.linspace(0.15, 0.85, 29):
        f1 = float(f1_score(y_val, (probs >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 3)


def run_track_a_iotlab(root: Path) -> Dict[str, Any]:
    """Track A: FIT IoT-Lab 24h testbed (72 links x 1,728 windows = 124,416 points)."""
    src_path = root / "datasets" / "external" / "iotlab_24h" / "series-iotj-24h.json"
    raw = json.loads(src_path.read_text(encoding="utf-8"))

    link_ids = sorted(raw.keys())
    rng = np.random.default_rng(RANDOM_SEED)
    perm = rng.permutation(len(link_ids))
    shuffled_links = [link_ids[i] for i in perm]

    # Strict link-grouped split (50 train / 11 val / 11 test) — zero link overlap
    train_links = set(shuffled_links[:50])
    val_links = set(shuffled_links[50:61])
    test_links = set(shuffled_links[61:])

    W = 8
    HORIZON = 2
    PRR_CUTOFF = 0.60

    feat_names = [
        "pdr_t",
        "pdr_lag1",
        "pdr_lag2",
        "wmewma_fast",
        "wmewma_slow",
        "wmewma_diff",
        "etx_t",
        "shannon_entropy_t",
        "pdr_ewma_zscore",
        "pdr_volatility",
        "p_bad_given_good",
        "p_bad_given_bad",
        "consec_unreliable",
    ]

    rows: List[List[float]] = []
    labels: List[int] = []
    splits: List[str] = []

    for lid in link_ids:
        pdr_series = [min(1.0, max(0.0, float(v) / PACKET_WINDOW_CAP)) for v in raw[lid]]
        sp = "train" if lid in train_links else ("val" if lid in val_links else "test")
        for t in range(W, len(pdr_series) - HORIZON):
            win = pdr_series[t - W + 1 : t + 1]
            p_t = win[-1]
            w_fast = wmewma_latest(win, alpha=0.40)
            w_slow = wmewma_latest(win, alpha=0.80)
            etx = etx_from_pdr(p_t)
            ent = shannon_binary_entropy(p_t)
            z_pdr, vol_pdr = ewma_zscore_and_volatility(win, alpha=0.70)
            ok_bools = [v >= PRR_CUTOFF for v in win]
            p_bg, p_bb = gilbert_elliott_transitions(ok_bools)
            consec = 0
            for v in reversed(win):
                if v < PRR_CUTOFF:
                    consec += 1
                else:
                    break

            fut_min = min(pdr_series[t + 1 : t + HORIZON + 1])
            y = 1 if fut_min < PRR_CUTOFF else 0
            rows.append([
                p_t,
                win[-2],
                win[-3],
                w_fast,
                w_slow,
                w_fast - w_slow,
                etx,
                ent,
                z_pdr,
                vol_pdr,
                p_bg,
                p_bb,
                float(consec),
            ])
            labels.append(y)
            splits.append(sp)

    X = np.array(rows, dtype=float)
    y_all = np.array(labels, dtype=int)
    sp_arr = np.array(splits)

    tr_m = sp_arr == "train"
    va_m = sp_arr == "val"
    te_m = sp_arr == "test"

    X_tr, y_tr = X[tr_m], y_all[tr_m]
    X_va, y_va = X[va_m], y_all[va_m]
    X_te, y_te = X[te_m], y_all[te_m]

    # Baselines: strict PDR < 0.60, and WMEWMA_fast < cutoff tuned on val
    wmewma_idx = feat_names.index("wmewma_fast")
    pdr_idx = feat_names.index("pdr_t")

    strict_scores_te = 1.0 - X_te[:, pdr_idx]
    wmewma_scores_va = 1.0 - X_va[:, wmewma_idx]
    wmewma_scores_te = 1.0 - X_te[:, wmewma_idx]
    wmewma_tau = _best_val_threshold(y_va, wmewma_scores_va)

    # Random Forest tuned strictly on val PR-AUC
    best_rf = None
    best_prauc = -1.0
    best_cfg: Dict[str, Any] = {}
    for max_d in (8, 12, 16):
        for min_leaf in (10, 25):
            rf = RandomForestClassifier(
                n_estimators=200,
                max_depth=max_d,
                min_samples_leaf=min_leaf,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
            rf.fit(X_tr, y_tr)
            p_va = rf.predict_proba(X_va)[:, 1]
            pa = float(average_precision_score(y_va, p_va))
            if pa > best_prauc:
                best_prauc = pa
                best_rf = rf
                best_cfg = {"n_estimators": 200, "max_depth": max_d, "min_samples_leaf": min_leaf}

    assert best_rf is not None
    # Calibrate Random Forest probabilities using isotonic calibration on validation or CV
    cal_rf = CalibratedClassifierCV(
        RandomForestClassifier(**best_cfg, random_state=RANDOM_SEED, n_jobs=-1),
        method="isotonic",
        cv=3,
    )
    cal_rf.fit(X_tr, y_tr)
    rf_va_prob = cal_rf.predict_proba(X_va)[:, 1]
    rf_tau = _best_val_threshold(y_va, rf_va_prob)
    rf_te_prob = cal_rf.predict_proba(X_te)[:, 1]

    joblib.dump(cal_rf, root / "models" / "real_iotlab_rf.joblib")

    importances = {
        feat_names[i]: round(float(best_rf.feature_importances_[i]), 4)
        for i in np.argsort(best_rf.feature_importances_)[::-1]
    }

    return {
        "dataset": "FIT IoT-Lab 24h Testbed (SamirSim/Wireless-Link-Quality-Prediction)",
        "links_total": len(link_ids),
        "splits": {
            "train": {"links": len(train_links), "rows": int(tr_m.sum()), "pos_rate_pct": round(float(y_tr.mean() * 100), 2)},
            "val": {"links": len(val_links), "rows": int(va_m.sum()), "pos_rate_pct": round(float(y_va.mean() * 100), 2)},
            "test": {"links": len(test_links), "rows": int(te_m.sum()), "pos_rate_pct": round(float(y_te.mean() * 100), 2)},
        },
        "rf_config": {**best_cfg, "calibration": "isotonic_cv3", "decision_threshold": rf_tau},
        "test_metrics": {
            "threshold_strict_pdr060": _eval_binary(y_te, strict_scores_te, threshold=0.40),
            "wmewma_val_tuned": _eval_binary(y_te, wmewma_scores_te, threshold=wmewma_tau),
            "random_forest_calibrated": _eval_binary(y_te, rf_te_prob, threshold=rf_tau),
        },
        "feature_importances": importances,
    }


def run_track_b_industrial(root: Path) -> Dict[str, Any]:
    """Track B: Industrial Plant Multi-Hop WSN (apanouso/wsn-indfeat-dataset, 10 nodes, 1,999 windows)."""
    base = root / "datasets" / "external" / "wsn_indfeat"
    raw_cols = [
        "rssi_mean", "rssi_std", "lqi_mean", "lqi_std",
        "nf_mean", "nf_std", "mac_tx_rate", "mac_rx_rate",
        "hop_mean", "hop_std", "wmewma_prr",
        "temp_mean", "temp_std", "hum_mean", "hum_std",
        "volt_mean", "volt_std", "recorded_prr",
    ]
    # Node-grouped split: train nodes 1..6, val nodes 7..8, test nodes 9..10 (zero node overlap)
    node_split = {i: ("train" if i <= 6 else ("val" if i <= 8 else "test")) for i in range(1, 11)}

    feat_cols = [
        "rssi_mean", "rssi_std", "lqi_mean", "lqi_std",
        "nf_mean", "nf_std", "mac_tx_rate", "mac_rx_rate",
        "hop_mean", "hop_std", "wmewma_prr",
        "temp_mean", "hum_mean", "volt_mean",
        "snr_db", "shannon_capacity", "mac_rx_tx_ratio",
        "etx_wmewma", "shannon_entropy_wmewma", "rssi_cv",
    ]

    X_list: List[List[float]] = []
    y_list: List[int] = []
    sp_list: List[str] = []
    PRR_CUTOFF = 0.60

    for nid in range(1, 11):
        df = pd.read_csv(base / f"node{nid}.csv", header=None, names=raw_cols)
        # Predict next-window unreliability (recorded_prr[t+1] < 0.60) from window t features
        for idx in range(len(df) - 1):
            row = df.iloc[idx]
            nxt = df.iloc[idx + 1]
            snr = float(row["rssi_mean"] - row["nf_mean"])
            cap = shannon_hartley_capacity(snr)
            mac_ratio = float(row["mac_rx_rate"]) / max(1.0, float(row["mac_tx_rate"]))
            etx = etx_from_pdr(float(row["wmewma_prr"]))
            ent = shannon_binary_entropy(float(row["wmewma_prr"]))
            rssi_cv = float(row["rssi_std"]) / max(1.0, abs(float(row["rssi_mean"])))

            X_list.append([
                float(row["rssi_mean"]), float(row["rssi_std"]),
                float(row["lqi_mean"]), float(row["lqi_std"]),
                float(row["nf_mean"]), float(row["nf_std"]),
                float(row["mac_tx_rate"]), float(row["mac_rx_rate"]),
                float(row["hop_mean"]), float(row["hop_std"]),
                float(row["wmewma_prr"]),
                float(row["temp_mean"]), float(row["hum_mean"]), float(row["volt_mean"]),
                snr, cap, mac_ratio, etx, ent, rssi_cv,
            ])
            y_list.append(1 if float(nxt["recorded_prr"]) < PRR_CUTOFF else 0)
            sp_list.append(node_split[nid])

    X = np.array(X_list, dtype=float)
    y_all = np.array(y_list, dtype=int)
    sp_arr = np.array(sp_list)

    tr_m = sp_arr == "train"
    va_m = sp_arr == "val"
    te_m = sp_arr == "test"

    X_tr, y_tr = X[tr_m], y_all[tr_m]
    X_va, y_va = X[va_m], y_all[va_m]
    X_te, y_te = X[te_m], y_all[te_m]

    w_idx = feat_cols.index("wmewma_prr")
    w_scores_va = 1.0 - np.clip(X_va[:, w_idx], 0.0, 1.0)
    w_scores_te = 1.0 - np.clip(X_te[:, w_idx], 0.0, 1.0)
    w_tau = _best_val_threshold(y_va, w_scores_va)

    best_pipe = None
    best_prauc = -1.0
    best_cfg: Dict[str, Any] = {}
    for max_d in (4, 6, 10, None):
        for min_leaf in (3, 8, 15):
            for cw in (None, "balanced"):
                pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clf", RandomForestClassifier(
                        n_estimators=240,
                        max_depth=max_d,
                        min_samples_leaf=min_leaf,
                        class_weight=cw,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    )),
                ])
                pipe.fit(X_tr, y_tr)
                p_va = pipe.predict_proba(X_va)[:, 1]
                pa = float(average_precision_score(y_va, p_va)) if len(np.unique(y_va)) > 1 else 0.0
                if pa > best_prauc:
                    best_prauc = pa
                    best_pipe = pipe
                    best_cfg = {"n_estimators": 240, "max_depth": max_d, "min_samples_leaf": min_leaf, "class_weight": cw}

    assert best_pipe is not None
    rf_va_prob = best_pipe.predict_proba(X_va)[:, 1]
    rf_tau = _best_val_threshold(y_va, rf_va_prob)
    rf_te_prob = best_pipe.predict_proba(X_te)[:, 1]

    joblib.dump(best_pipe, root / "models" / "real_industrial_rf.joblib")
    rf_clf = best_pipe.named_steps["clf"]
    importances = {
        feat_cols[i]: round(float(rf_clf.feature_importances_[i]), 4)
        for i in np.argsort(rf_clf.feature_importances_)[::-1]
    }

    return {
        "dataset": "Industrial Desalination Plant IEEE 802.15.4 WSN (apanouso/wsn-indfeat-dataset)",
        "nodes_total": 10,
        "splits": {
            "train": {"nodes": "node1..6", "rows": int(tr_m.sum()), "pos_rate_pct": round(float(y_tr.mean() * 100), 2)},
            "val": {"nodes": "node7..8", "rows": int(va_m.sum()), "pos_rate_pct": round(float(y_va.mean() * 100), 2)},
            "test": {"nodes": "node9..10", "rows": int(te_m.sum()), "pos_rate_pct": round(float(y_te.mean() * 100), 2)},
        },
        "rf_config": {**best_cfg, "decision_threshold": rf_tau},
        "test_metrics": {
            "wmewma_strict_060": _eval_binary(y_te, w_scores_te, threshold=0.40),
            "wmewma_val_tuned": _eval_binary(y_te, w_scores_te, threshold=w_tau),
            "random_forest": _eval_binary(y_te, rf_te_prob, threshold=rf_tau),
        },
        "feature_importances": importances,
    }


def run_all_real_benchmarks(root: Path | None = None) -> Dict[str, Any]:
    base = root or Path(__file__).resolve().parent.parent
    (base / "models").mkdir(parents=True, exist_ok=True)
    (base / "results").mkdir(parents=True, exist_ok=True)

    track_a = run_track_a_iotlab(base)
    track_b = run_track_b_industrial(base)
    out = {"track_a_iotlab_24h": track_a, "track_b_industrial_wsn": track_b}
    (base / "results" / "real_hardware_rf_evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Plot real-world Track A & Track B comparison
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, title, metrics_dict in [
        (
            axes[0],
            "Track A: FIT IoT-Lab 24h (72 M3 Links)",
            [
                ("Strict\nPDR<0.60", track_a["test_metrics"]["threshold_strict_pdr060"]),
                ("WMEWMA\n(Val-Tuned)", track_a["test_metrics"]["wmewma_val_tuned"]),
                ("Calibrated\nRandom Forest", track_a["test_metrics"]["random_forest_calibrated"]),
            ],
        ),
        (
            axes[1],
            "Track B: Industrial Plant WSN (10 Nodes)",
            [
                ("WMEWMA\nStrict", track_b["test_metrics"]["wmewma_strict_060"]),
                ("WMEWMA\n(Val-Tuned)", track_b["test_metrics"]["wmewma_val_tuned"]),
                ("Random\nForest", track_b["test_metrics"]["random_forest"]),
            ],
        ),
    ]:
        labels = [m[0] for m in metrics_dict]
        x = np.arange(len(labels))
        w = 0.25
        ax.bar(x - w, [m[1]["f1"] for m in metrics_dict], w, label="F1", color="#22c55e")
        ax.bar(x, [m[1]["pr_auc"] for m in metrics_dict], w, label="PR-AUC", color="#f59e0b")
        ax.bar(x + w, [m[1]["roc_auc"] for m in metrics_dict], w, label="ROC-AUC", color="#38bdf8")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10.5)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(base / "results" / "real_hardware_rf_comparison.png", dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    report = run_all_real_benchmarks()
    print(json.dumps(report, indent=2))
