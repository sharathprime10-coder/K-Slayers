"""Rule-based threshold baseline for link failure prediction.

This module provides a configurable threshold-based detector as a performance baseline.
The thresholds are configurable and can be tuned based on simulation scenarios.

Architecture follows:
- "failure_within_10s" prediction
- Configurable thresholds for loss rate, fail streak, and RSSI
- Risk level classification (low/medium/high)

Author: ML Implementation Engineer
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np


@dataclass
class ThresholdConfig:
    """Configurable thresholds for the baseline detector."""
    loss_rate_threshold: float = 0.40  # Effective loss rate triggers failure
    fail_streak_threshold: int = 2     # Consecutive failures trigger failure
    rssi_threshold: float = -85.0      # dBm threshold (worse = higher risk)
    pdr_threshold: float = 0.60        # Rolling PDR threshold

    # Risk level thresholds
    risk_low: float = 0.40
    risk_high: float = 0.70

    def to_dict(self) -> Dict[str, Any]:
        return {
            "loss_rate_threshold": self.loss_rate_threshold,
            "fail_streak_threshold": self.fail_streak_threshold,
            "rssi_threshold": self.rssi_threshold,
            "pdr_threshold": self.pdr_threshold,
            "risk_low": self.risk_low,
            "risk_high": self.risk_high,
        }


@dataclass
class PredictionResult:
    """Result from the threshold baseline detector."""
    failure_probability: float
    prediction: int  # 0 = no failure, 1 = failure
    risk_level: str  # "low", "medium", "high", or "unavailable"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "failure_probability": self.failure_probability,
            "prediction": self.prediction,
            "risk_level": self.risk_level,
        }


class ThresholdBaseline:
    """Rule-based threshold detector for link failure prediction."""

    def __init__(self, config: Optional[ThresholdConfig] = None):
        self.config = config or ThresholdConfig()
        self._feature_names = [
            "rssi",
            "effective_loss",
            "fail_streak",
            "fail_streak_norm",
            "pdr",
            "missed_acks",
            "link_utilization",
        ]

    @property
    def feature_names(self) -> list:
        return self._feature_names

    def predict(self, features: Dict[str, float]) -> PredictionResult:
        """Predict link failure using threshold rules.

        A link is predicted to fail if ANY of:
        - effective_loss >= loss_rate_threshold
        - fail_streak >= fail_streak_threshold
        - pdr < pdr_threshold
        - RSSI below threshold (worse quality)

        Args:
            features: Dictionary of link features

        Returns:
            PredictionResult with probability, prediction, and risk level
        """
        # Handle missing/invalid features
        if not features:
            return PredictionResult(
                failure_probability=0.0,
                prediction=0,
                risk_level="unavailable"
            )

        # Check for NaN or infinite values
        for key, val in features.items():
            if key in self._feature_names:
                if not isinstance(val, (int, float)) or np.isnan(val) or np.isinf(val):
                    return PredictionResult(
                        failure_probability=0.0,
                        prediction=0,
                        risk_level="unavailable"
                    )

        # Extract relevant features
        loss = features.get("effective_loss", 0.0)
        fail_streak = features.get("fail_streak", 0)
        pdr = features.get("pdr", 1.0)
        rssi = features.get("rssi", -65.0)

        # Calculate risk score based on multiple factors
        risk_score = 0.0

        # Loss contribution (normalized to 0-1)
        if loss >= self.config.loss_rate_threshold:
            risk_score += 1.0
        else:
            risk_score += loss / self.config.loss_rate_threshold * 0.5

        # Fail streak contribution
        streak_normalized = min(1.0, fail_streak / self.config.fail_streak_threshold)
        risk_score += streak_normalized * 0.3

        # PDR contribution (inverse - lower PDR = higher risk)
        if pdr < self.config.pdr_threshold:
            risk_score += (1.0 - pdr) * 0.8
        else:
            risk_score += (1.0 - pdr) * 0.2

        # RSSI contribution (worse RSSI = higher risk)
        if rssi < self.config.rssi_threshold:
            rssi_risk = min(1.0, (self.config.rssi_threshold - rssi) / 30.0)
            risk_score += rssi_risk * 0.5

        # Normalize risk score (sum of contributions can exceed 1.0)
        risk_score = min(1.0, risk_score)

        # Determine risk level based on thresholds
        if risk_score >= self.config.risk_high:
            risk_level = "high"
            prediction = 1
        elif risk_score >= self.config.risk_low:
            risk_level = "medium"
            prediction = 1 if risk_score >= 0.5 else 0
        else:
            risk_level = "low"
            prediction = 0

        # Apply primary threshold for binary prediction
        if loss >= self.config.loss_rate_threshold or fail_streak >= self.config.fail_streak_threshold:
            prediction = 1
            if risk_level == "low":
                risk_level = "medium"
            if risk_score < self.config.risk_high:
                risk_score = self.config.risk_high

        failure_probability = float(risk_score)

        return PredictionResult(
            failure_probability=failure_probability,
            prediction=prediction,
            risk_level=risk_level
        )

    def predict_batch(self, feature_dicts: list) -> list:
        """Batch prediction for multiple links."""
        return [self.predict(f) for f in feature_dicts]

    def update_thresholds(self, **kwargs) -> None:
        """Update threshold configuration."""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

    def get_config(self) -> ThresholdConfig:
        """Get current threshold configuration."""
        return self.config


# Convenience function for direct use
def predict_link_failure(link_features: Dict[str, float],
                         config: Optional[ThresholdConfig] = None) -> Dict[str, Any]:
    """Predict link failure using threshold baseline.

    This is the main entry point for the threshold baseline model.

    Args:
        link_features: Dictionary of extracted link features
        config: Optional custom threshold configuration

    Returns:
        Dictionary with failure_probability, prediction, and risk_level
    """
    baseline = ThresholdBaseline(config)
    result = baseline.predict(link_features)
    return result.to_dict()


def evaluate_threshold_baseline(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray
) -> Dict[str, float]:
    """Evaluate threshold baseline predictions.

    Args:
        y_true: True labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        y_prob: Prediction probabilities

    Returns:
        Dictionary of evaluation metrics
    """
    # Accuracy
    accuracy = np.mean(y_pred == y_true)

    # Confusion matrix elements
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))

    # Precision
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    # Recall
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # F1-score
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # False positive rate
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # False negative rate
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    # PR-AUC (simple approximation using trapezoidal rule on sorted probabilities)
    sorted_indices = np.argsort(y_prob)[::-1]
    y_sorted = y_true[sorted_indices]
    n_pos = np.sum(y_true)
    n_neg = np.sum(y_true == 0)

    if n_pos > 0 and n_neg > 0:
        precision_curve = np.cumsum(y_sorted == 1) / (np.arange(len(y_sorted)) + 1)
        recall_curve = np.cumsum(y_sorted == 1) / n_pos
        # PR-AUC using trapezoidal rule
        pr_auc = np.trapz(precision_curve, recall_curve)
    else:
        pr_auc = 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "pr_auc": float(pr_auc),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "confusion_matrix": {
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
        },
    }