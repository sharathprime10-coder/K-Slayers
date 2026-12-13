"""Dedicated High-Accuracy Random Forest Pipeline for the 8-Node 3-Level Small Mesh."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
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

from .dataset_generator import _configure_run_events, simulate_run
from .features import FEATURE_COLUMNS

RANDOM_SEED = 42


def _small_mesh_specs() -> List[Dict[str, Any]]:
    families = [
        ("normal_operation", "sm_norm", 1100, 50),
        ("gradual_degradation", "sm_grad", 1200, 60),
        ("node_failure_f1", "sm_f1fail", 1300, 60),
        ("gateway_outage", "sm_gwdown", 1400, 55),
        ("interference_storm", "sm_storm", 1500, 60),
        ("random_failures", "sm_rand", 1600, 60),
    ]
    specs: List[Dict[str, Any]] = []
    for fam, prefix, sbase, ticks in families:
        for i in range(1, 5):  # 4 runs per family = 24 runs (2 train, 1 val, 1 test)
            specs.append({
                "run_id": f"{prefix}_{i:02d}",
                "family": fam,
                "topology": "small_mesh",
                "seed": sbase + i,
                "ticks": ticks,
            })
    return specs


def _assign_sm_split(run_id: str) -> str:
    if run_id.endswith("_03"):
        return "val"
    if run_id.endswith("_04"):
        return "test"
    return "train"


def run_small_mesh_pipeline(root: Path | None = None) -> Dict[str, Any]:
    base = root or Path(__file__).resolve().parent.parent
    d_dir = base / "datasets"
    m_dir = base / "models"
    r_dir = base / "results"
    d_dir.mkdir(parents=True, exist_ok=True)
    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    for spec in _small_mesh_specs():
        rows, _counts = simulate_run(spec)
        sp = _assign_sm_split(spec["run_id"])
        for r in rows:
            r["split"] = sp
        all_rows.extend(rows)

    csv_path = d_dir / "small_mesh_dataset.csv"
    fieldnames = [
        "run_id", "split", "scenario_family", "topology", "seed",
        "tick", "link_id", "a", "b", *FEATURE_COLUMNS,
        "failure_within_10s", "lead_time_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    df = pd.DataFrame(all_rows)
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]

    X_tr = tr[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_tr = tr["failure_within_10s"].to_numpy(dtype=int)
    X_va = va[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_va = va["failure_within_10s"].to_numpy(dtype=int)
    X_te = te[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_te = te["failure_within_10s"].to_numpy(dtype=int)
    leads_te = te["lead_time_s"].to_numpy(dtype=int)

    # Tune Random Forest strictly on val
    best_rf = None
    best_prauc = -1.0
    best_cfg: Dict[str, Any] = {}
    for max_d in (6, 10, 14):
        for min_leaf in (3, 8, 15):
            for cw in (None, "balanced"):
                pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("clf", RandomForestClassifier(
                        n_estimators=220,
                        max_depth=max_d,
                        min_samples_leaf=min_leaf,
                        class_weight=cw,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    )),
                ])
                pipe.fit(X_tr, y_tr)
                p_va = pipe.predict_proba(X_va)[:, 1]
                pa = float(average_precision_score(y_va, p_va))
                if pa > best_prauc:
                    best_prauc = pa
                    best_rf = pipe
                    best_cfg = {"n_estimators": 220, "max_depth": max_d, "min_samples_leaf": min_leaf, "class_weight": cw}

    assert best_rf is not None
    p_va = best_rf.predict_proba(X_va)[:, 1]
    best_tau, best_vf1 = 0.5, -1.0
    for tau in np.linspace(0.15, 0.80, 27):
        f1 = float(f1_score(y_va, (p_va >= tau).astype(int), zero_division=0))
        if f1 > best_vf1:
            best_vf1 = f1
            best_tau = round(float(tau), 3)

    joblib.dump(best_rf, m_dir / "small_mesh_rf.joblib")
    manifest = {
        "schema_version": "small-mesh-v1",
        "topology": "small_mesh",
        "feature_columns": FEATURE_COLUMNS,
        "decision_threshold": best_tau,
        "rf_config": best_cfg,
    }
    (m_dir / "small_mesh_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Held-out test evaluation
    p_te = best_rf.predict_proba(X_te)[:, 1]
    pred_rf = (p_te >= best_tau).astype(int)
    pred_strict = ((te["rolling_pdr_5s"] < 0.60) | (te["fail_streak"] >= 3)).to_numpy(dtype=int)

    def _m(y_p, y_s):
        tn, fp, fn, tp = confusion_matrix(y_te, y_p, labels=[0, 1]).ravel()
        tp_leads = leads_te[(y_te == 1) & (y_p == 1) & (leads_te > 0)]
        return {
            "accuracy": round(float(accuracy_score(y_te, y_p)), 4),
            "precision": round(float(precision_score(y_te, y_p, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, y_p, zero_division=0)), 4),
            "f1": round(float(f1_score(y_te, y_p, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_te, y_s)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, y_s)), 4),
            "fpr": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
            "mean_lead_s": round(float(np.mean(tp_leads)), 2) if len(tp_leads) else 0.0,
        }

    th_scores = np.clip((0.85 - te["rolling_pdr_5s"].to_numpy(dtype=float)) / 0.55, 0.0, 1.0)
    out = {
        "topology": "small_mesh (8 nodes, 3 levels)",
        "rows": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "test_pos_rate_pct": round(float(y_te.mean() * 100.0), 2),
        "threshold_strict": _m(pred_strict, th_scores),
        "random_forest": _m(pred_rf, p_te),
        "manifest": manifest,
    }
    (r_dir / "small_mesh_evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run_small_mesh_pipeline(), indent=2))
