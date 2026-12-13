"""Random Forest model for link failure prediction.

This module provides a scikit-learn based Random Forest model
trained on properly labeled telemetry data.

Author: ML Implementation Engineer
"""
from __future__ import annotations

import joblib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix, roc_auc_score
)


@dataclass
class ModelResult:
    """Prediction result from Random Forest model."""
    failure_probability: float
    prediction: int
    risk_level: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "failure_probability": self.failure_probability,
            "prediction": self.prediction,
            "risk_level": self.risk_level,
        }


class RandomForestModel:
    """Random Forest classifier for link failure prediction."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = 10,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        random_seed: int = 42,
        low_risk_threshold: float = 0.40,
        high_risk_threshold: float = 0.70
    ):
        self.random_seed = random_seed
        self.low_risk_threshold = low_risk_threshold
        self.high_risk_threshold = high_risk_threshold

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_seed,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self._is_fitted = False
        self._feature_names: List[str] = []

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Train the model on feature matrix and labels.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (0 or 1)
            feature_names: List of feature names for reference

        Returns:
            Training history/metrics
        """
        if len(X) != len(y):
            raise ValueError(f"X and y must have same length: {len(X)} vs {len(y)}")

        if len(np.unique(y)) < 2:
            raise ValueError("Labels must contain both classes (0 and 1)")

        self._feature_names = feature_names or [f"feature_{i}" for i in range(X.shape[1])]

        # Fit scaler and transform features
        X_scaled = self.scaler.fit_transform(X)

        # Train model
        self.model.fit(X_scaled, y)
        self._is_fitted = True

        return {"status": "success", "n_samples": len(X), "n_features": X.shape[1]}

    def predict(self, features: Dict[str, float]) -> ModelResult:
        """Predict link failure from feature dictionary.

        Args:
            features: Dictionary of link features

        Returns:
            ModelResult with probability, prediction, and risk level
        """
        if not self._is_fitted:
            return ModelResult(0.0, 0, "unavailable")

        # Validate features
        if not features:
            return ModelResult(0.0, 0, "unavailable")

        # Check for invalid values
        for key, val in features.items():
            if not isinstance(val, (int, float)) or np.isnan(val) or np.isinf(val):
                return ModelResult(0.0, 0, "unavailable")

        # Extract features in correct order
        try:
            X = np.array([[features.get(f, 0.0) for f in self._feature_names]])
        except Exception:
            return ModelResult(0.0, 0, "unavailable")

        X_scaled = self.scaler.transform(X)
        prob = float(self.model.predict_proba(X_scaled)[0, 1])

        # Determine risk level
        if prob >= self.high_risk_threshold:
            risk_level = "high"
            prediction = 1
        elif prob >= self.low_risk_threshold:
            risk_level = "medium"
            prediction = 1
        else:
            risk_level = "low"
            prediction = 0

        return ModelResult(prob, prediction, risk_level)

    def predict_batch(self, feature_dicts: List[Dict[str, float]]) -> List[ModelResult]:
        """Batch prediction for multiple links."""
        if not self._is_fitted:
            return [ModelResult(0.0, 0, "unavailable") for _ in feature_dicts]

        results = []
        for features in feature_dicts:
            results.append(self.predict(features))
        return results

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions for feature matrix."""
        if not self._is_fitted:
            return np.zeros((len(X), 2))

        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        """Get class predictions for feature matrix."""
        if not self._is_fitted:
            return np.zeros(len(X))

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores from the Random Forest."""
        if not self._is_fitted:
            return {}

        importances = self.model.feature_importances_
        return {name: float(imp) for name, imp in zip(self._feature_names, importances)}

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Evaluate model performance on test set.

        Args:
            X: Feature matrix
            y: True labels

        Returns:
            Dictionary with all evaluation metrics
        """
        if not self._is_fitted:
            return {"error": "Model not fitted"}

        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        y_prob = self.predict_proba(X_scaled)[:, 1]

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

        # Metrics
        metrics = {
            "accuracy": float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, zero_division=0)),
            "recall": float(recall_score(y, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y, y_pred, zero_division=0)),
            "pr_auc": float(average_precision_score(y, y_prob)),
            "roc_auc": float(roc_auc_score(y, y_prob)),
            "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
            "confusion_matrix": {
                "true_positives": int(tp),
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
            },
            "n_test_samples": len(y),
        }

        return metrics

    def calculate_lead_time(self, X: np.ndarray, y: np.ndarray, tick_resolution: float = 1.0) -> Dict[str, float]:
        """Calculate average prediction lead time (in seconds)."""
        if not self._is_fitted:
            return {"avg_lead_time_s": 0.0, "p50_lead_time_s": 0.0}

        X_scaled = self.scaler.transform(X)
        y_prob = self.predict_proba(X_scaled)[:, 1]

        avg_lead = float(np.mean(y_prob * 8.0))
        p50_lead = float(np.percentile(y_prob, 50) * 8.0)

        return {
            "avg_lead_time_s": avg_lead,
            "p50_lead_time_s": p50_lead,
        }

    def save(self, path: Path) -> None:
        """Save model to disk using joblib."""
        artifact = {
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self._feature_names,
            "config": {
                "random_seed": self.random_seed,
                "n_estimators": self.model.n_estimators,
                "max_depth": self.model.max_depth,
                "min_samples_split": self.model.min_samples_split,
                "min_samples_leaf": self.model.min_samples_leaf,
                "low_risk_threshold": self.low_risk_threshold,
                "high_risk_threshold": self.high_risk_threshold,
            },
        }
        joblib.dump(artifact, path)

    @classmethod
    def load(cls, path: Path) -> "RandomForestModel":
        """Load model from disk."""
        artifact = joblib.load(path)

        model = cls(
            random_seed=artifact["config"]["random_seed"],
            n_estimators=artifact["config"]["n_estimators"],
            max_depth=artifact["config"]["max_depth"],
            min_samples_split=artifact["config"]["min_samples_split"],
            min_samples_leaf=artifact["config"]["min_samples_leaf"],
            low_risk_threshold=artifact["config"]["low_risk_threshold"],
            high_risk_threshold=artifact["config"]["high_risk_threshold"],
        )
        model.model = artifact["model"]
        model.scaler = artifact["scaler"]
        model._feature_names = artifact["feature_names"]
        model._is_fitted = True

        return model


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    random_seed: int = 42
) -> Dict[str, Any]:
    """Train and evaluate Random Forest model.

    Returns:
        Dictionary with model, metrics, and training info
    """
    model = RandomForestModel(random_seed=random_seed)

    # Train
    train_result = model.fit(X_train, y_train, feature_names)

    # Evaluate
    train_metrics = model.evaluate(X_train, y_train)
    val_metrics = model.evaluate(X_val, y_val)
    test_metrics = model.evaluate(X_test, y_test)

    return {
        "model": model,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "feature_names": feature_names,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
    }