"""Stage 4 Held-Out Evaluation & Plot Generation (K-Slayers).

Evaluates saved Stage 3 models strictly on the untouched `test` split.
Computes Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC, Confusion Matrix,
FPR/FNR, Lead-Time stats, scenario-family breakdowns, and Matplotlib plots.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

from .features import FEATURE_COLUMNS
from .train import apply_threshold_rule, threshold_score_array


def _detailed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    lead_times: np.ndarray,
) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Lead time on True Positives (actual positives flagged early)
    tp_mask = (y_true == 1) & (y_pred == 1) & (lead_times > 0)
    tp_leads = lead_times[tp_mask]
    if len(tp_leads) > 0:
        lead_stats = {
            "tp_count": int(len(tp_leads)),
            "mean_s": round(float(np.mean(tp_leads)), 2),
            "median_s": round(float(np.median(tp_leads)), 2),
            "min_s": int(np.min(tp_leads)),
            "max_s": int(np.max(tp_leads)),
            "pct_ge_3s": round(float(np.mean(tp_leads >= 3) * 100.0), 2),
        }
    else:
        lead_stats = {"tp_count": 0, "mean_s": 0.0, "median_s": 0.0, "min_s": 0, "max_s": 0, "pct_ge_3s": 0.0}

    roc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    pr = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr, 4),
        "roc_auc": round(roc, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "lead_time": lead_stats,
    }


def evaluate_stage4(
    dataset_path: Path | None = None,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
) -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    csv_path = dataset_path or (root / "datasets" / "link_failure_dataset.csv")
    m_dir = models_dir or (root / "models")
    r_dir = results_dir or (root / "results")
    r_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((m_dir / "model_manifest.json").read_text(encoding="utf-8"))
    thresh_cfg = json.loads((m_dir / "threshold_baseline.json").read_text(encoding="utf-8"))
    lr_pipe = joblib.load(m_dir / "logistic_regression.joblib")
    rf_pipe = joblib.load(m_dir / "random_forest.joblib")

    df = pd.read_csv(csv_path)
    test_df = df[df["split"] == "test"].copy()
    if test_df.empty:
        raise RuntimeError("Test split is empty.")

    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["failure_within_10s"].to_numpy(dtype=int)
    leads = test_df["lead_time_s"].to_numpy(dtype=int)

    # Scores and predictions
    thresh_scores = threshold_score_array(test_df)
    strict_cfg = thresh_cfg["strict_rule"]
    tuned_cfg = thresh_cfg["tuned_rule"]

    pred_strict = apply_threshold_rule(
        test_df, strict_cfg["pdr_cutoff"], strict_cfg["streak_cutoff"], strict_cfg["rssi_cutoff"]
    )
    pred_tuned = apply_threshold_rule(
        test_df, tuned_cfg["pdr_cutoff"], tuned_cfg["streak_cutoff"], tuned_cfg["rssi_cutoff"]
    )

    lr_tau = float(manifest["models"]["logistic_regression"]["config"]["decision_threshold"])
    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    pred_lr = (lr_probs >= lr_tau).astype(int)

    rf_tau = float(manifest["models"]["random_forest"]["config"]["decision_threshold"])
    rf_probs = rf_pipe.predict_proba(X_test)[:, 1]
    pred_rf = (rf_probs >= rf_tau).astype(int)

    eval_table = {
        "threshold_strict": _detailed_metrics(y_test, pred_strict, thresh_scores, leads),
        "threshold_tuned": _detailed_metrics(y_test, pred_tuned, thresh_scores, leads),
        "logistic_regression": _detailed_metrics(y_test, pred_lr, lr_probs, leads),
        "random_forest": _detailed_metrics(y_test, pred_rf, rf_probs, leads),
    }

    # Per-scenario breakdown on test split
    by_family: Dict[str, Dict[str, Any]] = {}
    for fam, grp in test_df.groupby("scenario_family"):
        idx = grp.index
        mask = test_df.index.isin(idx)
        yf = y_test[mask]
        if len(np.unique(yf)) < 2:
            continue
        lf = leads[mask]
        by_family[str(fam)] = {
            "rows": int(len(yf)),
            "positives": int(yf.sum()),
            "threshold_tuned_f1": round(float(f1_score(yf, pred_tuned[mask], zero_division=0)), 4),
            "logistic_regression_f1": round(float(f1_score(yf, pred_lr[mask], zero_division=0)), 4),
            "random_forest_f1": round(float(f1_score(yf, pred_rf[mask], zero_division=0)), 4),
            "random_forest_pr_auc": round(float(average_precision_score(yf, rf_probs[mask])), 4),
            "random_forest_lead_mean_s": _detailed_metrics(yf, pred_rf[mask], rf_probs[mask], lf)["lead_time"]["mean_s"],
        }

    # Honest comparison decision
    best_thresh_f1 = max(eval_table["threshold_strict"]["f1"], eval_table["threshold_tuned"]["f1"])
    best_thresh_prauc = eval_table["threshold_tuned"]["pr_auc"]
    rf_f1 = eval_table["random_forest"]["f1"]
    rf_prauc = eval_table["random_forest"]["pr_auc"]
    lr_f1 = eval_table["logistic_regression"]["f1"]
    lr_prauc = eval_table["logistic_regression"]["pr_auc"]

    beats_f1 = max(rf_f1, lr_f1) > best_thresh_f1
    beats_prauc = max(rf_prauc, lr_prauc) > best_thresh_prauc

    # Generate Matplotlib plots
    plt.style.use("dark_background")

    # 1. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, scores, color in [
        (f"Threshold Heuristic (PR-AUC={best_thresh_prauc:.3f})", thresh_scores, "#f59e0b"),
        (f"Logistic Regression (PR-AUC={lr_prauc:.3f})", lr_probs, "#38bdf8"),
        (f"Random Forest (PR-AUC={rf_prauc:.3f})", rf_probs, "#22c55e"),
    ]:
        p, r, _ = precision_recall_curve(y_test, scores)
        ax.plot(r, p, label=label, linewidth=2.2, color=color)
    ax.axhline(y_test.mean(), linestyle="--", color="#64748b", label=f"No-Skill Baseline ({y_test.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Held-Out Test Precision-Recall Curves (10s Future Failure)")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(r_dir / "pr_curves.png", dpi=150)
    plt.close(fig)

    # 2. Model Metric Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(8, 4.8))
    names = ["Threshold\n(Strict)", "Threshold\n(Val-Tuned)", "Logistic\nRegression", "Random\nForest"]
    keys = ["threshold_strict", "threshold_tuned", "logistic_regression", "random_forest"]
    x = np.arange(len(names))
    w = 0.22
    ax.bar(x - 1.5 * w, [eval_table[k]["precision"] for k in keys], w, label="Precision", color="#38bdf8")
    ax.bar(x - 0.5 * w, [eval_table[k]["recall"] for k in keys], w, label="Recall", color="#a855f7")
    ax.bar(x + 0.5 * w, [eval_table[k]["f1"] for k in keys], w, label="F1 Score", color="#22c55e")
    ax.bar(x + 1.5 * w, [eval_table[k]["pr_auc"] for k in keys], w, label="PR-AUC", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Held-Out Test Performance vs Threshold Baselines")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(r_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Lead Time Distribution (True Positives)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rf_tp_leads = leads[(y_test == 1) & (pred_rf == 1) & (leads > 0)]
    th_tp_leads = leads[(y_test == 1) & (pred_tuned == 1) & (leads > 0)]
    bins = np.arange(0.5, 11.5, 1.0)
    if len(rf_tp_leads) > 0:
        ax.hist(rf_tp_leads, bins=bins, alpha=0.7, label=f"Random Forest (n={len(rf_tp_leads)})", color="#22c55e")
    if len(th_tp_leads) > 0:
        ax.hist(th_tp_leads, bins=bins, alpha=0.55, label=f"Tuned Threshold (n={len(th_tp_leads)})", color="#f59e0b")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Warning Lead Time Before Unreliable Event (seconds)")
    ax.set_ylabel("True Positive Count")
    ax.set_title("Early-Warning Lead Time Distribution on Held-Out Test Runs")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(r_dir / "lead_time_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Random Forest Feature Importances (handles raw RF or CalibratedClassifierCV)
    rf_clf = rf_pipe.named_steps["clf"]
    if hasattr(rf_clf, "feature_importances_"):
        importances = rf_clf.feature_importances_
    elif hasattr(rf_clf, "calibrated_classifiers_") and rf_clf.calibrated_classifiers_:
        importances = np.mean([cc.estimator.feature_importances_ for cc in rf_clf.calibrated_classifiers_], axis=0)
    else:
        importances = np.zeros(len(FEATURE_COLUMNS), dtype=float)
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh([FEATURE_COLUMNS[i] for i in order], importances[order], color="#38bdf8")
    ax.set_xlabel("Gini Importance")
    ax.set_title("Random Forest Feature Importances (10s Future-Failure Model)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(r_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    report = {
        "schema_version": manifest["schema_version"],
        "test_rows": int(len(test_df)),
        "test_positives": int(y_test.sum()),
        "test_positive_rate_pct": round(float(y_test.mean() * 100.0), 2),
        "test_runs": sorted(test_df["run_id"].unique().tolist()),
        "models": eval_table,
        "by_scenario_family": by_family,
        "ml_beats_threshold_f1": bool(beats_f1),
        "ml_beats_threshold_pr_auc": bool(beats_prauc),
        "plots": [
            "results/pr_curves.png",
            "results/model_comparison.png",
            "results/lead_time_distribution.png",
            "results/feature_importance.png",
        ],
    }
    (r_dir / "stage4_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    out = evaluate_stage4()
    print(json.dumps(out, indent=2))
