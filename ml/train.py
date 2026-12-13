"""Stage 3 Training Pipeline: Threshold Baseline, Scaled Logistic Regression, Random Forest.

Strictly uses `train` for fitting and `val` for hyperparameter + threshold selection.
`test` split is NEVER touched in this module.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS

RANDOM_SEED = 42
SCHEMA_VERSION = "stage3-v2"


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def threshold_score_array(df: pd.DataFrame) -> np.ndarray:
    """Continuous heuristic risk score from observable rolling PDR, streak, and RSSI."""
    pdr_risk = np.clip((0.85 - df["rolling_pdr_5s"].to_numpy(dtype=float)) / 0.55, 0.0, 1.0)
    streak_risk = np.clip(df["fail_streak"].to_numpy(dtype=float) / 3.0, 0.0, 1.0)
    rssi_risk = np.clip((-df["mean_rssi_5s"].to_numpy(dtype=float) - 62.0) / 22.0, 0.0, 1.0)
    return np.clip(0.50 * pdr_risk + 0.35 * streak_risk + 0.15 * rssi_risk, 0.0, 1.0)


def apply_threshold_rule(
    df: pd.DataFrame,
    pdr_cutoff: float,
    streak_cutoff: int,
    rssi_cutoff: float,
) -> np.ndarray:
    pdr = df["rolling_pdr_5s"].to_numpy(dtype=float)
    streak = df["fail_streak"].to_numpy(dtype=float)
    rssi = df["mean_rssi_5s"].to_numpy(dtype=float)
    return ((pdr < pdr_cutoff) | (streak >= streak_cutoff) | (rssi < rssi_cutoff)).astype(int)


def _select_best_prob_threshold(y_val: np.ndarray, y_val_prob: np.ndarray) -> Tuple[float, Dict[str, float]]:
    best_t = 0.50
    best_f1 = -1.0
    best_m: Dict[str, float] = {}
    for t in np.linspace(0.15, 0.85, 29):
        m = compute_binary_metrics(y_val, y_val_prob, float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = round(float(t), 3)
            best_m = m
    return best_t, best_m


def train_stage3(
    dataset_path: Path | None = None,
    models_dir: Path | None = None,
) -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    csv_path = dataset_path or (root / "datasets" / "link_failure_dataset.csv")
    out_dir = models_dir or (root / "models")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    if train_df.empty or val_df.empty:
        raise RuntimeError("Dataset must contain non-empty train and val splits.")

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df["failure_within_10s"].to_numpy(dtype=int)
    X_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_val = val_df["failure_within_10s"].to_numpy(dtype=int)

    # 1. Threshold baseline: tune simple rule strictly on val (and record strict criterion too)
    strict_pred = apply_threshold_rule(val_df, pdr_cutoff=0.60, streak_cutoff=3, rssi_cutoff=-999.0)
    val_thresh_scores = threshold_score_array(val_df)
    strict_metrics = {
        "accuracy": round(float(accuracy_score(y_val, strict_pred)), 4),
        "precision": round(float(precision_score(y_val, strict_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, strict_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_val, strict_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_val, val_thresh_scores)), 4),
    }

    best_rule: Dict[str, Any] = {}
    best_rule_f1 = -1.0
    for pdr_c in (0.60, 0.68, 0.75, 0.82):
        for strk_c in (1, 2, 3):
            for rssi_c in (-999.0, -74.0, -68.0):
                pred = apply_threshold_rule(val_df, pdr_c, strk_c, rssi_c)
                f1 = float(f1_score(y_val, pred, zero_division=0))
                if f1 > best_rule_f1:
                    best_rule_f1 = f1
                    best_rule = {
                        "pdr_cutoff": pdr_c,
                        "streak_cutoff": strk_c,
                        "rssi_cutoff": rssi_c,
                        "val_metrics": {
                            "accuracy": round(float(accuracy_score(y_val, pred)), 4),
                            "precision": round(float(precision_score(y_val, pred, zero_division=0)), 4),
                            "recall": round(float(recall_score(y_val, pred, zero_division=0)), 4),
                            "f1": round(f1, 4),
                            "pr_auc": strict_metrics["pr_auc"],
                        },
                    }

    thresh_artifact = {
        "schema_version": SCHEMA_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "strict_rule": {"pdr_cutoff": 0.60, "streak_cutoff": 3, "rssi_cutoff": -999.0, "val_metrics": strict_metrics},
        "tuned_rule": best_rule,
    }
    (out_dir / "threshold_baseline.json").write_text(json.dumps(thresh_artifact, indent=2), encoding="utf-8")

    # 2. Scaled Logistic Regression (tuned on val PR-AUC / F1)
    best_lr_pipe = None
    best_lr_cfg: Dict[str, Any] = {}
    best_lr_prauc = -1.0
    best_lr_thresh = 0.5
    best_lr_metrics: Dict[str, float] = {}

    for c_val in (0.05, 0.25, 1.0, 5.0):
        for cw in (None, "balanced"):
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_val, class_weight=cw, max_iter=1000, random_state=RANDOM_SEED)),
            ])
            pipe.fit(X_train, y_train)
            probs = pipe.predict_proba(X_val)[:, 1]
            prauc = float(average_precision_score(y_val, probs))
            thr, m = _select_best_prob_threshold(y_val, probs)
            if prauc > best_lr_prauc:
                best_lr_prauc = prauc
                best_lr_pipe = pipe
                best_lr_thresh = thr
                best_lr_metrics = m
                best_lr_cfg = {"C": c_val, "class_weight": cw, "decision_threshold": thr}

    assert best_lr_pipe is not None
    joblib.dump(best_lr_pipe, out_dir / "logistic_regression.joblib")

    # 3. Random Forest (tuned on val PR-AUC / F1, then compared with calibrated variant)
    from sklearn.calibration import CalibratedClassifierCV

    best_rf_pipe = None
    best_rf_cfg: Dict[str, Any] = {}
    best_rf_prauc = -1.0
    best_rf_thresh = 0.5
    best_rf_metrics: Dict[str, float] = {}

    for n_est in (150, 260):
        for max_d in (6, 10, 14):
            for min_leaf in (5, 12, 24):
                for max_feat in ("sqrt", 0.6):
                    pipe = Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("clf", RandomForestClassifier(
                            n_estimators=n_est,
                            max_depth=max_d,
                            min_samples_leaf=min_leaf,
                            max_features=max_feat,
                            random_state=RANDOM_SEED,
                            n_jobs=-1,
                        )),
                    ])
                    pipe.fit(X_train, y_train)
                    probs = pipe.predict_proba(X_val)[:, 1]
                    prauc = float(average_precision_score(y_val, probs))
                    thr, m = _select_best_prob_threshold(y_val, probs)
                    if prauc > best_rf_prauc:
                        best_rf_prauc = prauc
                        best_rf_pipe = pipe
                        best_rf_thresh = thr
                        best_rf_metrics = m
                        best_rf_cfg = {
                            "n_estimators": n_est,
                            "max_depth": max_d,
                            "min_samples_leaf": min_leaf,
                            "max_features": max_feat,
                            "decision_threshold": thr,
                            "calibrated": False,
                        }

    assert best_rf_pipe is not None
    # Also evaluate isotonic-calibrated Random Forest on val
    cal_rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", CalibratedClassifierCV(
            RandomForestClassifier(
                n_estimators=best_rf_cfg["n_estimators"],
                max_depth=best_rf_cfg["max_depth"],
                min_samples_leaf=best_rf_cfg["min_samples_leaf"],
                max_features=best_rf_cfg["max_features"],
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            method="sigmoid",
            cv=3,
        )),
    ])
    cal_rf.fit(X_train, y_train)
    cal_probs = cal_rf.predict_proba(X_val)[:, 1]
    cal_thr, cal_m = _select_best_prob_threshold(y_val, cal_probs)
    if cal_m["pr_auc"] >= best_rf_metrics["pr_auc"] and cal_m["f1"] >= best_rf_metrics["f1"]:
        best_rf_pipe = cal_rf
        best_rf_metrics = cal_m
        best_rf_cfg["decision_threshold"] = cal_thr
        best_rf_cfg["calibrated"] = True

    joblib.dump(best_rf_pipe, out_dir / "random_forest.joblib")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "random_seed": RANDOM_SEED,
        "dataset_path": str(csv_path),
        "feature_columns": FEATURE_COLUMNS,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "models": {
            "threshold_strict": thresh_artifact["strict_rule"],
            "threshold_tuned": best_rule,
            "logistic_regression": {
                "artifact": "logistic_regression.joblib",
                "config": best_lr_cfg,
                "val_metrics": best_lr_metrics,
            },
            "random_forest": {
                "artifact": "random_forest.joblib",
                "config": best_rf_cfg,
                "val_metrics": best_rf_metrics,
            },
        },
        "selected_model_by_val_pr_auc": (
            "random_forest" if best_rf_metrics["pr_auc"] >= best_lr_metrics["pr_auc"] else "logistic_regression"
        ),
    }
    (out_dir / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    res = train_stage3()
    print(json.dumps(res, indent=2))
