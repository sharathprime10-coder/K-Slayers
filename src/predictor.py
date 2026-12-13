"""Prediction interface for link failure prediction.

This module provides the main prediction API:
- predict_link_failure: Main entry point
- Risk assessment with configurable thresholds
- Safe handling of missing/invalid features
- Model ensemble support

Author: ML Implementation Engineer
"""
from __future__ import annotations

import joblib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import numpy as np

from .models.baseline import ThresholdBaseline, ThresholdConfig, PredictionResult as BaselineResult
from .models.logistic_regression import LogisticRegressionModel, ModelResult as LRResult
from .models.random_forest import RandomForestModel, ModelResult as RFResult


@dataclass
class PredictionOutput:
    """Standardized prediction output."""
    failure_probability: float
    prediction: int
    risk_level: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "failure_probability": self.failure_probability,
            "prediction": self.prediction,
            "risk_level": self.risk_level,
        }


class LinkFailurePredictor:
    """Main prediction engine for link failure forecasting.

    This class provides a unified interface for link failure prediction,
    supporting multiple models and fallback behavior.
    """

    def __init__(
        self,
        baseline_config: Optional[ThresholdConfig] = None,
        low_risk_threshold: float = 0.40,
        high_risk_threshold: float = 0.70,
        ensemble_mode: str = "equal"  # "equal", "baseline", "ml_only", or custom
    ):
        self.baseline = ThresholdBaseline(baseline_config)
        self.lr_model: Optional[LogisticRegressionModel] = None
        self.rf_model: Optional[RandomForestModel] = None

        # Set default ensemble weights based on mode
        # Default: equal weighting when all models available
        self.ensemble_weights = {"baseline": 0.0, "lr": 0.0, "rf": 0.0}
        self.low_risk_threshold = low_risk_threshold
        self.high_risk_threshold = high_risk_threshold
        self._feature_names: List[str] = []
        self._ensemble_mode = ensemble_mode

        # Auto-enable ML models with equal weights if they exist
        if ensemble_mode == "equal":
            self._auto_weight = True
        else:
            self._auto_weight = False

    def load_lr_model(self, path: Union[str, Path]) -> None:
        """Load Logistic Regression model from disk."""
        self.lr_model = LogisticRegressionModel.load(Path(path))
        self._feature_names = self.lr_model._feature_names

    def load_rf_model(self, path: Union[str, Path]) -> None:
        """Load Random Forest model from disk."""
        self.rf_model = RandomForestModel.load(Path(path))
        self._feature_names = self.rf_model._feature_names

    def load_baseline_config(self, config: ThresholdConfig) -> None:
        """Update baseline threshold configuration."""
        self.baseline = ThresholdBaseline(config)

    def set_ensemble_weights(self, baseline: float = 0.0, lr: float = 0.0, rf: float = 0.0) -> None:
        """Set ensemble weights for combining model predictions."""
        total = baseline + lr + rf
        if total > 0:
            self.ensemble_weights = {
                "baseline": baseline / total,
                "lr": lr / total,
                "rf": rf / total,
            }
        else:
            self.ensemble_weights = {"baseline": 1.0, "lr": 0.0, "rf": 0.0}

    def predict(self, link_features: Dict[str, float]) -> PredictionOutput:
        """Predict link failure risk.

        Args:
            link_features: Dictionary of extracted link features

        Returns:
            PredictionOutput with probability, prediction, and risk level
        """
        # Get predictions from all available models
        predictions = []

        # Baseline prediction
        baseline_result = self.baseline.predict(link_features)
        predictions.append(("baseline", baseline_result))

        # LogReg prediction
        if self.lr_model and self.lr_model.is_fitted:
            lr_result = self.lr_model.predict(link_features)
            predictions.append(("lr", lr_result))

        # Random Forest prediction
        if self.rf_model and self.rf_model.is_fitted:
            rf_result = self.rf_model.predict(link_features)
            predictions.append(("rf", rf_result))

        # Combine predictions using ensemble weights
        if len(predictions) == 1:
            # Only one model available
            _, result = predictions[0]
        else:
            # Auto-weight if using default equal mode
            if self._auto_weight:
                weight = 1.0 / len(predictions)
                weights = {name: weight for name, _ in predictions}
            else:
                weights = self.ensemble_weights

            # Ensemble: weighted average of probabilities
            weighted_prob = 0.0
            for model_name, result in predictions:
                weighted_prob += result.failure_probability * weights.get(model_name, 1.0 / len(predictions))

            weighted_prob = min(1.0, weighted_prob)

            # Determine risk level based on thresholds
            if weighted_prob >= self.high_risk_threshold:
                risk_level = "high"
                prediction = 1
            elif weighted_prob >= self.low_risk_threshold:
                risk_level = "medium"
                prediction = 1 if weighted_prob >= 0.5 else 0
            else:
                risk_level = "low"
                prediction = 0

            result = PredictionOutput(
                failure_probability=weighted_prob,
                prediction=prediction,
                risk_level=risk_level
            )

        return PredictionOutput(
            failure_probability=result.failure_probability,
            prediction=result.prediction,
            risk_level=result.risk_level
        )

    @property
    def available_models(self) -> List[str]:
        """List of currently available models."""
        models = ["baseline"]
        if self.lr_model:
            models.append("logistic_regression")
        if self.rf_model:
            models.append("random_forest")
        return models

    def get_feature_names(self) -> List[str]:
        """Get expected feature names for the models."""
        if self.lr_model:
            return self.lr_model._feature_names
        if self.rf_model:
            return self.rf_model._feature_names
        return self.baseline._feature_names

    def model_status(self) -> Dict[str, Any]:
        """Get status information for all models."""
        status = {
            "baseline": {
                "available": True,
                "config": self.baseline.get_config().to_dict(),
            },
            "logistic_regression": {
                "available": self.lr_model is not None,
                "fitted": self.lr_model.is_fitted if self.lr_model else False,
            },
            "random_forest": {
                "available": self.rf_model is not None,
                "fitted": self.rf_model.is_fitted if self.rf_model else False,
            },
        }
        return status


# Global predictor instance
_predictor: Optional[LinkFailurePredictor] = None


def get_predictor() -> LinkFailurePredictor:
    """Get or create the global predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = LinkFailurePredictor()
    return _predictor


def predict_link_failure(link_features: Dict[str, float]) -> Dict[str, Any]:
    """Predict link failure 10 seconds in advance.

    This is the main entry point for the prediction API.

    Args:
        link_features: Dictionary containing extracted link features:
            - rssi: Received Signal Strength Indicator (dBm)
            - pdr: Packet Delivery Ratio (0-1)
            - fail_streak: Consecutive failure count
            - missed_acks: Failed transmissions in window
            - effective_loss: Link loss probability
            - link_utilization: Transmission success ratio
            - avg_latency: Average delivery latency
            - latency_variation: Latency variance
            - tx_count: Total transmissions
            - ack_count: Successful ACKs
            - node_queue_length: Endpoint buffer occupancy

    Returns:
        Dictionary with:
            - failure_probability: Risk score (0-1)
            - prediction: Binary prediction (0=healthy, 1=failure)
            - risk_level: "low", "medium", "high", or "unavailable"

    Example:
        >>> features = {
        ...     "rssi": -75.0,
        ...     "pdr": 0.45,
        ...     "fail_streak": 3,
        ...     "effective_loss": 0.50,
        ... }
        >>> result = predict_link_failure(features)
        >>> print(result)
        {'failure_probability': 0.75, 'prediction': 1, 'risk_level': 'high'}
    """
    predictor = get_predictor()
    result = predictor.predict(link_features)
    return result.to_dict()


def load_models(lr_path: Optional[Union[str, Path]] = None,
                rf_path: Optional[Union[str, Path]] = None,
                predictor: Optional[LinkFailurePredictor] = None) -> LinkFailurePredictor:
    """Load trained models into the predictor.

    Args:
        lr_path: Path to Logistic Regression model pickle
        rf_path: Path to Random Forest model pickle
        predictor: Optional custom predictor instance

    Returns:
        Configured predictor with loaded models
    """
    pred = predictor or get_predictor()

    if lr_path:
        pred.load_lr_model(lr_path)

    if rf_path:
        pred.load_rf_model(rf_path)

    return pred


def reset_predictor() -> None:
    """Reset the global predictor (for testing)."""
    global _predictor
    _predictor = None