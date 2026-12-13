"""Stage 5 Advisory Link-Failure Predictor (Safe Fallback & Contract Enforcement).

Provides the pure advisory interface specified in docs/01_ml_architecture.md:
    predict_link_failure(link_features) -> {
        failure_probability, prediction, risk_level, available, fallback_used, model_name, reason
    }

Guarantees:
- Never raises on missing/corrupted models, missing features, NaNs, or Inf values.
- Never replaces authoritative ACK/timeout link failure detection.
- Keeps legacy `sim/ml_engine.py` untouched.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import joblib
import numpy as np

from .features import FEATURE_COLUMNS, extract_link_features

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _deterministic_threshold_fallback(
    features: Mapping[str, Any],
    reason: str,
) -> Dict[str, Any]:
    """Safe threshold-based fallback when ML artifact is unavailable or invalid."""
    try:
        pdr = float(features.get("rolling_pdr_5s", float("nan")))
    except (TypeError, ValueError):
        pdr = float("nan")
    try:
        streak = float(features.get("fail_streak", 0.0))
    except (TypeError, ValueError):
        streak = 0.0

    pdr_bad = math.isfinite(pdr) and 0.0 <= pdr <= 1.0 and pdr < 0.60
    streak_bad = math.isfinite(streak) and streak >= 3.0

    if not math.isfinite(pdr) and not math.isfinite(streak):
        return {
            "failure_probability": None,
            "prediction": 0,
            "risk_level": "UNAVAILABLE",
            "available": False,
            "fallback_used": True,
            "model_name": "unavailable",
            "reason": reason,
        }

    is_high = bool(pdr_bad or streak_bad)
    prob = 0.85 if is_high else 0.10
    return {
        "failure_probability": prob,
        "prediction": 1 if is_high else 0,
        "risk_level": "HIGH" if is_high else "LOW",
        "available": True,
        "fallback_used": True,
        "model_name": "threshold_fallback",
        "reason": reason,
    }


def _risk_level_from_prob(prob: float, medium_cutoff: float = 0.40, high_cutoff: float = 0.70) -> str:
    if prob >= high_cutoff:
        return "HIGH"
    if prob >= medium_cutoff:
        return "MEDIUM"
    return "LOW"


class AdvisoryLinkPredictor:
    """Loads persisted Stage 3 ML artifacts with schema checks and safe fallback."""

    def __init__(
        self,
        model_name: str = "random_forest",
        models_dir: Optional[Path] = None,
        medium_cutoff: float = 0.40,
        high_cutoff: float = 0.70,
    ) -> None:
        self.model_name = model_name
        self.models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        self.medium_cutoff = float(medium_cutoff)
        self.high_cutoff = float(high_cutoff)

        self.model: Any = None
        self.decision_threshold: float = 0.50
        self.feature_columns: list[str] = list(FEATURE_COLUMNS)
        self.load_error: Optional[str] = None

        self._lock = threading.Lock()
        self.inference_count: int = 0
        self.fallback_count: int = 0
        self.latest_probability: Optional[float] = None
        self.latest_rf_probability: Optional[float] = None
        self.latest_prediction: Optional[int] = None
        self.latest_risk_level: Optional[str] = None
        self.latest_reason: Optional[str] = None
        self.fallback_reason: Optional[str] = None

        self._load()

    def _load(self) -> None:
        try:
            manifest_path = self.models_dir / "model_manifest.json"
            if not manifest_path.exists():
                self.load_error = "manifest_missing"
                return
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            schema_cols = manifest.get("feature_columns", [])
            if list(schema_cols) != list(FEATURE_COLUMNS):
                self.load_error = "feature_schema_mismatch"
                return

            model_meta = manifest.get("models", {}).get(self.model_name)
            if not model_meta or "artifact" not in model_meta:
                self.load_error = f"unknown_model:{self.model_name}"
                return

            artifact_path = self.models_dir / model_meta["artifact"]
            if not artifact_path.exists():
                self.load_error = f"artifact_missing:{artifact_path.name}"
                return

            self.model = joblib.load(artifact_path)
            self.decision_threshold = float(model_meta.get("config", {}).get("decision_threshold", 0.50))
            self.load_error = None
        except Exception as exc:
            self.model = None
            self.load_error = f"load_error:{type(exc).__name__}"

    def _record_outcome(self, res: Dict[str, Any]) -> Dict[str, Any]:
        """Thread-safely record inference/fallback telemetry without changing return schema."""
        prob = res.get("failure_probability")
        prob_val = float(prob) if prob is not None and math.isfinite(float(prob)) else None
        fallback_used = bool(res.get("fallback_used", False))
        reason = str(res.get("reason") or ("fallback" if fallback_used else "ok"))

        with self._lock:
            if fallback_used:
                self.fallback_count += 1
                self.fallback_reason = reason
            else:
                self.inference_count += 1
                if prob_val is not None:
                    self.latest_rf_probability = prob_val
            if prob_val is not None:
                self.latest_probability = prob_val
            else:
                self.latest_probability = None
            self.latest_prediction = int(res.get("prediction", 0))
            self.latest_risk_level = str(res.get("risk_level", "UNAVAILABLE"))
            self.latest_reason = reason
        return res

    def diagnostics(self) -> Dict[str, Any]:
        """Return RF inference counts, fallback counts, latest probability, and fallback reason."""
        with self._lock:
            return {
                "model_name": self.model_name,
                "model_available": self.model is not None,
                "load_error": self.load_error,
                "decision_threshold": self.decision_threshold,
                "inference_count": self.inference_count,
                "fallback_count": self.fallback_count,
                "total_calls": self.inference_count + self.fallback_count,
                "latest_probability": self.latest_probability,
                "latest_rf_probability": self.latest_rf_probability,
                "latest_prediction": self.latest_prediction,
                "latest_risk_level": self.latest_risk_level,
                "latest_reason": self.latest_reason,
                "fallback_reason": self.fallback_reason,
            }

    def predict_link_failure(self, link_features: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        if not isinstance(link_features, Mapping) or len(link_features) == 0:
            return self._record_outcome({
                "failure_probability": None,
                "prediction": 0,
                "risk_level": "UNAVAILABLE",
                "available": False,
                "fallback_used": True,
                "model_name": self.model_name,
                "reason": "missing_or_empty_features",
            })

        if self.model is None:
            return self._record_outcome(
                _deterministic_threshold_fallback(link_features, reason=self.load_error or "model_unavailable")
            )

        # Validate & sanitize feature vector (NaN/Inf -> handled by SimpleImputer or fallback)
        row_vals = []
        valid_count = 0
        for col in self.feature_columns:
            raw = link_features.get(col, float("nan"))
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = float("nan")
            if math.isfinite(val):
                valid_count += 1
            else:
                val = float("nan")
            row_vals.append(val)

        if valid_count < 3:
            return self._record_outcome(
                _deterministic_threshold_fallback(link_features, reason="insufficient_finite_features")
            )

        try:
            X = np.array([row_vals], dtype=float)
            prob = float(self.model.predict_proba(X)[0, 1])
            if not math.isfinite(prob):
                return self._record_outcome(
                    _deterministic_threshold_fallback(link_features, reason="non_finite_model_output")
                )
            prob = max(0.0, min(1.0, prob))
            pred = 1 if prob >= self.decision_threshold else 0
            return self._record_outcome({
                "failure_probability": round(prob, 4),
                "prediction": pred,
                "risk_level": _risk_level_from_prob(prob, self.medium_cutoff, self.high_cutoff),
                "available": True,
                "fallback_used": False,
                "model_name": self.model_name,
                "reason": "ok",
            })
        except Exception as exc:
            return self._record_outcome(
                _deterministic_threshold_fallback(link_features, reason=f"inference_error:{type(exc).__name__}")
            )

    def simulator_risk_hook(self, node: Any, nb_id: str, link: Any) -> float:
        """Adapter matching MeshNode.ml_predict_fn(node, nb_id, link) -> float risk in [0, 1].

        Strictly advisory: returns 0.0 (no penalty) if link lacks >=2 observed TXs,
        and never raises into the simulator routing loop.
        """
        try:
            radio = getattr(node, "radio", None)
            nodes = getattr(radio, "nodes", {}) if radio is not None else {}
            nb_node = nodes.get(nb_id)
            sim_time = float(getattr(radio, "sim_time", 0.0)) if radio is not None else 0.0
            feats = extract_link_features(link, node, nb_node, current_time=sim_time, min_tx_5s=2)
            if feats is None:
                return 0.0
            res = self.predict_link_failure(feats)
            prob = res.get("failure_probability")
            if prob is None or not math.isfinite(float(prob)):
                return 0.0
            # Only apply meaningful routing nudge when advisory risk >= medium_cutoff
            return float(prob) if float(prob) >= self.medium_cutoff else 0.0
        except Exception:
            return 0.0


def predict_link_failure(
    link_features: Optional[Mapping[str, Any]],
    model_name: str = "random_forest",
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stateless convenience wrapper around AdvisoryLinkPredictor."""
    predictor = AdvisoryLinkPredictor(model_name=model_name, models_dir=models_dir)
    return predictor.predict_link_failure(link_features)
