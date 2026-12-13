"""Stage 3/4 Training & Evaluation on Real-World Dataset A (wisun_traces, 1.14M bursts)
and Auxiliary Dataset C (LoED LoRaWAN sample, 326k frames).

Models compared on Dataset A (strictly disjoint physical nodes):
  1. Threshold baseline (strict & val-tuned)
  2. Scaled Logistic Regression
  3. Random Forest
  4. HistGradientBoostingClassifier (Gradient Boosting)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .preprocessing import WISUN_FEATURE_COLUMNS

RANDOM_SEED = 42


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    leads: np.ndarray | None = None,
) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    out: Dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "false_alarm_rate": round(fpr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if leads is not None:
        tp_leads = leads[(y_true == 1) & (y_pred == 1) & (leads > 0)]
        if len(tp_leads) > 0:
            out["lead_time"] = {
                "tp_count": int(len(tp_leads)),
                "mean_bursts": round(float(np.mean(tp_leads)), 2),
                "mean_minutes": round(float(np.mean(tp_leads) * 61.0 / 60.0), 2),
                "median_bursts": round(float(np.median(tp_leads)), 1),
            }
        else:
            out["lead_time"] = {"tp_count": 0, "mean_bursts": 0.0, "mean_minutes": 0.0, "median_bursts": 0.0}
    return out


def _best_val_cutoff(y_val: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.50, -1.0
    for t in np.linspace(0.10, 0.85, 31):
        f1 = float(f1_score(y_val, (probs >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 3)


def _threshold_score(df: pd.DataFrame) -> np.ndarray:
    pdr_r = np.clip((0.85 - df["rolling_5burst_pdr"].to_numpy(dtype=float)) / 0.55, 0.0, 1.0)
    stk_r = np.clip(df["consec_failed_attempts"].to_numpy(dtype=float) / 3.0, 0.0, 1.0)
    return np.clip(0.65 * pdr_r + 0.35 * stk_r, 0.0, 1.0)


def train_and_eval_wisun(root: Path | None = None) -> Dict[str, Any]:
    base = root or Path(__file__).resolve().parent.parent
    csv_path = base / "datasets" / "processed" / "wisun_processed.csv"
    m_dir = base / "models"
    r_dir = base / "results"
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]

    X_tr = tr[WISUN_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_tr = tr["failure_within_horizon"].to_numpy(dtype=np.int32)
    X_va = va[WISUN_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_va = va["failure_within_horizon"].to_numpy(dtype=np.int32)
    X_te = te[WISUN_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_te = te["failure_within_horizon"].to_numpy(dtype=np.int32)
    leads_te = te["lead_bursts"].to_numpy(dtype=np.int32)

    # 1. Threshold Baselines (strict & val-tuned)
    th_va_score = _threshold_score(va)
    th_te_score = _threshold_score(te)

    strict_pred_te = ((te["rolling_5burst_pdr"] < 0.60) | (te["consec_failed_attempts"] >= 3)).to_numpy(dtype=int)
    best_th_rule: Dict[str, Any] = {}
    best_th_f1 = -1.0
    for pdr_c in (0.60, 0.68, 0.75, 0.82):
        for stk_c in (1, 2, 3):
            p = ((va["rolling_5burst_pdr"] < pdr_c) | (va["consec_failed_attempts"] >= stk_c)).to_numpy(dtype=int)
            f1 = float(f1_score(y_va, p, zero_division=0))
            if f1 > best_th_f1:
                best_th_f1 = f1
                best_th_rule = {"pdr_cutoff": pdr_c, "streak_cutoff": stk_c}
    tuned_pred_te = (
        (te["rolling_5burst_pdr"] < best_th_rule["pdr_cutoff"])
        | (te["consec_failed_attempts"] >= best_th_rule["streak_cutoff"])
    ).to_numpy(dtype=int)

    # 2. Scaled Logistic Regression
    lr_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=RANDOM_SEED)),
    ])
    lr_pipe.fit(X_tr, y_tr)
    lr_va_prob = lr_pipe.predict_proba(X_va)[:, 1]
    lr_tau = _best_val_cutoff(y_va, lr_va_prob)
    lr_te_prob = lr_pipe.predict_proba(X_te)[:, 1]
    joblib.dump(lr_pipe, m_dir / "wisun_lr.joblib")

    # 3. Random Forest (tuned on val PR-AUC; max_samples=250k for fast CPU bootstrapping)
    best_rf = None
    best_rf_prauc = -1.0
    best_rf_cfg: Dict[str, Any] = {}
    for max_d in (8, 12, 16):
        for min_leaf in (15, 40):
            rf = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(
                    n_estimators=120,
                    max_depth=max_d,
                    min_samples_leaf=min_leaf,
                    max_samples=250_000,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                )),
            ])
            rf.fit(X_tr, y_tr)
            p_va = rf.predict_proba(X_va)[:, 1]
            pa = float(average_precision_score(y_va, p_va))
            if pa > best_rf_prauc:
                best_rf_prauc = pa
                best_rf = rf
                best_rf_cfg = {"n_estimators": 120, "max_depth": max_d, "min_samples_leaf": min_leaf}

    assert best_rf is not None
    rf_va_prob = best_rf.predict_proba(X_va)[:, 1]
    rf_tau = _best_val_cutoff(y_va, rf_va_prob)
    rf_te_prob = best_rf.predict_proba(X_te)[:, 1]
    joblib.dump(best_rf, m_dir / "wisun_rf.joblib")

    # 4. Gradient Boosting (HistGradientBoostingClassifier)
    hgb = HistGradientBoostingClassifier(
        max_iter=180,
        max_depth=8,
        learning_rate=0.06,
        min_samples_leaf=50,
        random_state=RANDOM_SEED,
    )
    hgb.fit(X_tr, y_tr)
    hgb_va_prob = hgb.predict_proba(X_va)[:, 1]
    hgb_tau = _best_val_cutoff(y_va, hgb_va_prob)
    hgb_te_prob = hgb.predict_proba(X_te)[:, 1]
    joblib.dump(hgb, m_dir / "wisun_hgb.joblib")

    results_table = {
        "threshold_strict": _metrics(y_te, strict_pred_te, th_te_score, leads_te),
        "threshold_tuned": _metrics(y_te, tuned_pred_te, th_te_score, leads_te),
        "logistic_regression": _metrics(y_te, (lr_te_prob >= lr_tau).astype(int), lr_te_prob, leads_te),
        "random_forest": _metrics(y_te, (rf_te_prob >= rf_tau).astype(int), rf_te_prob, leads_te),
        "hist_gradient_boosting": _metrics(y_te, (hgb_te_prob >= hgb_tau).astype(int), hgb_te_prob, leads_te),
    }

    rf_clf = best_rf.named_steps["clf"]
    rf_imp = {
        WISUN_FEATURE_COLUMNS[i]: round(float(rf_clf.feature_importances_[i]), 4)
        for i in np.argsort(rf_clf.feature_importances_)[::-1]
    }

    # Auxiliary Dataset C (LoED LoRaWAN CRC-failure analysis — clearly separate from Dataset A!)
    aux_loed = run_auxiliary_loed_analysis(base)

    manifest = {
        "schema_version": "wisun-v1",
        "domain": "wisun_802154g",
        "feature_columns": WISUN_FEATURE_COLUMNS,
        "train_rows": int(len(tr)),
        "val_rows": int(len(va)),
        "test_rows": int(len(te)),
        "test_node": "560b",
        "models": {
            "threshold_tuned": best_th_rule,
            "logistic_regression": {"artifact": "wisun_lr.joblib", "decision_threshold": lr_tau},
            "random_forest": {"artifact": "wisun_rf.joblib", **best_rf_cfg, "decision_threshold": rf_tau},
            "hist_gradient_boosting": {"artifact": "wisun_hgb.joblib", "decision_threshold": hgb_tau},
        },
    }
    (m_dir / "wisun_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    report = {
        "dataset": "Dataset A: IEEE 802.15.4g Industrial Wireless (wine-uoc/wisun_traces)",
        "category": "B (Derived real-world features/labels) & D (Model predictions)",
        "splits": {
            "train_rows": int(len(tr)),
            "val_rows": int(len(va)),
            "test_rows": int(len(te)),
            "test_pos_rate_pct": round(float(y_te.mean() * 100.0), 2),
        },
        "test_metrics": results_table,
        "rf_feature_importances": rf_imp,
        "auxiliary_dataset_c_loed": aux_loed,
    }
    (r_dir / "wisun_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save plots
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for label, sc, col in [
        (f"Threshold Heuristic ({results_table['threshold_tuned']['pr_auc']:.3f})", th_te_score, "#f59e0b"),
        (f"Logistic Regression ({results_table['logistic_regression']['pr_auc']:.3f})", lr_te_prob, "#38bdf8"),
        (f"Random Forest ({results_table['random_forest']['pr_auc']:.3f})", rf_te_prob, "#22c55e"),
        (f"HistGB ({results_table['hist_gradient_boosting']['pr_auc']:.3f})", hgb_te_prob, "#c084fc"),
    ]:
        p, r, _ = precision_recall_curve(y_te, sc)
        axes[0].plot(r, p, label=label, lw=2.0, color=col)
    axes[0].set_title("Dataset A (wisun_traces) Test PR Curves (180,948 bursts)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(alpha=0.2)

    keys = ["threshold_strict", "threshold_tuned", "logistic_regression", "random_forest", "hist_gradient_boosting"]
    names = ["Strict\nThresh", "Tuned\nThresh", "Logistic\nReg", "Random\nForest", "HistGB"]
    x = np.arange(len(keys))
    w = 0.25
    axes[1].bar(x - w, [results_table[k]["recall"] for k in keys], w, label="Recall", color="#a855f7")
    axes[1].bar(x, [results_table[k]["f1"] for k in keys], w, label="F1", color="#22c55e")
    axes[1].bar(x + w, [results_table[k]["pr_auc"] for k in keys], w, label="PR-AUC", color="#f59e0b")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Unseen Test Node 560b Comparison")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(r_dir / "wisun_rf_comparison.png", dpi=150)
    plt.close(fig)
    return report


def run_auxiliary_loed_analysis(base: Path) -> Dict[str, Any]:
    """Auxiliary Dataset C (LoED LoRaWAN) CRC-error modeling (not 10s ACK target)."""
    loed_dir = base / "datasets" / "raw" / "loed_sample" / "LoED_LoRaWAN_at_edge_dataset-SAMPLE"
    files = sorted(loed_dir.glob("*.csv"))
    if not files:
        return {"available": False}
    dfs = []
    for f in files:
        d = pd.read_csv(f, usecols=["crc_status", "frequency", "spreading_factor", "bandwidth", "rssi", "snr", "size"])
        d["day_file"] = f.name
        dfs.append(d)
    all_d = pd.concat(dfs, ignore_index=True).dropna()
    all_d["crc_fail"] = (all_d["crc_status"] != 1).astype(int)

    # Chronological split: earlier 5 day-files -> train, latest day-file (03_08_2020.csv) -> test
    test_day = files[-1].name
    tr_d = all_d[all_d["day_file"] != test_day]
    te_d = all_d[all_d["day_file"] == test_day]
    cols = ["frequency", "spreading_factor", "bandwidth", "rssi", "snr", "size"]

    rf = RandomForestClassifier(n_estimators=80, max_depth=10, min_samples_leaf=20, max_samples=100_000, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(tr_d[cols].to_numpy(dtype=np.float32), tr_d["crc_fail"].to_numpy(dtype=np.int32))
    probs = rf.predict_proba(te_d[cols].to_numpy(dtype=np.float32))[:, 1]
    y_te = te_d["crc_fail"].to_numpy(dtype=np.int32)
    return {
        "available": True,
        "note": "Auxiliary LoRaWAN CRC-failure modeling only (passive sniffer lacks TX denominator/ACKs).",
        "total_frames": int(len(all_d)),
        "test_day_file": test_day,
        "test_frames": int(len(te_d)),
        "test_crc_fail_rate_pct": round(float(y_te.mean() * 100.0), 2),
        "rf_pr_auc": round(float(average_precision_score(y_te, probs)), 4),
        "rf_roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
    }


if __name__ == "__main__":
    print(json.dumps(train_and_eval_wisun(), indent=2))
