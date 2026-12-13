"""Unified Stage 5 Advisory Prediction Interface (`ml/predict.py`).

Supports two explicitly separated domains (Section 7 Domain Constraint):
  1. `domain="substation_10s"` — K-Slayers 17-node mesh 10s predictor (`models/random_forest.joblib`).
  2. `domain="wisun_802154g"`  — Real IEEE 802.15.4g industrial burst predictor (`models/wisun_rf.joblib`).

Never transfers RSSI thresholds or models silently across radio technologies.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import joblib
import numpy as np

from .predictor import AdvisoryLinkPredictor
from .preprocessing import WISUN_FEATURE_COLUMNS

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def predict_link_degradation(
    link_features: Optional[Mapping[str, Any]],
    domain: str = "substation_10s",
    model_name: str = "random_forest",
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Predict link degradation risk within a specific, validated radio domain."""
    if domain == "substation_10s":
        pred = AdvisoryLinkPredictor(model_name=model_name, models_dir=models_dir)
        out = pred.predict_link_failure(link_features)
        out["domain"] = domain
        out["category"] = "D (Model prediction on Substation domain)"
        return out

    if domain == "wisun_802154g":
        m_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        if not isinstance(link_features, Mapping) or len(link_features) == 0:
            return {
                "failure_probability": None,
                "prediction": 0,
                "risk_level": "UNAVAILABLE",
                "available": False,
                "fallback_used": True,
                "domain": domain,
                "model_name": model_name,
                "reason": "missing_or_empty_features",
                "category": "D (Model prediction on IEEE 802.15.4g domain)",
            }
        try:
            manifest = json.loads((m_dir / "wisun_manifest.json").read_text(encoding="utf-8"))
            meta = manifest["models"][model_name]
            model = joblib.load(m_dir / meta["artifact"])
            tau = float(meta["decision_threshold"])
            row = [float(link_features.get(c, float("nan"))) for c in WISUN_FEATURE_COLUMNS]
            X = np.array([row], dtype=np.float32)
            prob = float(model.predict_proba(X)[0, 1])
            if not math.isfinite(prob):
                raise ValueError("non_finite_probability")
            prob = max(0.0, min(1.0, prob))
            risk = "HIGH" if prob >= 0.70 else ("MEDIUM" if prob >= 0.40 else "LOW")
            return {
                "failure_probability": round(prob, 4),
                "prediction": 1 if prob >= tau else 0,
                "risk_level": risk,
                "available": True,
                "fallback_used": False,
                "domain": domain,
                "model_name": model_name,
                "reason": "ok",
                "category": "D (Model prediction on IEEE 802.15.4g domain)",
            }
        except Exception as exc:
            # Safe burst threshold fallback without cross-domain RSSI leakage
            try:
                pdr = float(link_features.get("rolling_5burst_pdr", float("nan")))
            except (TypeError, ValueError):
                pdr = float("nan")
            try:
                stk = float(link_features.get("consec_failed_attempts", 0.0))
            except (TypeError, ValueError):
                stk = 0.0
            bad = (math.isfinite(pdr) and pdr < 0.60) or (math.isfinite(stk) and stk >= 3.0)
            return {
                "failure_probability": 0.85 if bad else 0.10,
                "prediction": 1 if bad else 0,
                "risk_level": "HIGH" if bad else "LOW",
                "available": math.isfinite(pdr) or math.isfinite(stk),
                "fallback_used": True,
                "domain": domain,
                "model_name": "wisun_threshold_fallback",
                "reason": f"fallback:{type(exc).__name__}",
                "category": "D (Fallback on IEEE 802.15.4g domain)",
            }

    return {
        "failure_probability": None,
        "prediction": 0,
        "risk_level": "UNAVAILABLE",
        "available": False,
        "fallback_used": True,
        "domain": domain,
        "model_name": model_name,
        "reason": f"unsupported_domain:{domain}",
        "category": "D (Unavailable)",
    }
