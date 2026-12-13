"""K-Slayers ML Prediction System.

This package provides:
- telemetry: Per-link transmission outcome recording
- dataset: Dataset generation and management
- models: ML models (baseline, logistic regression, random forest)
- predictor: Main prediction interface

Author: ML Implementation Engineer
"""
from .telemetry import (
    TelemetryRecorder,
    get_telemetry_recorder,
    reset_telemetry,
    extract_link_features,
)
from .dataset import (
    DatasetConfig,
    DatasetGenerator,
    generate_dataset_from_runs,
    save_dataset,
    load_dataset,
    get_feature_matrix,
)
from .models import (
    ThresholdBaseline,
    ThresholdConfig,
    predict_link_failure,
    LogisticRegressionModel,
    RandomForestModel,
)
from .predictor import (
    LinkFailurePredictor,
    predict_link_failure as predict_link_failure_api,
    get_predictor,
    load_models,
    reset_predictor,
)

__all__ = [
    # Telemetry
    "TelemetryRecorder",
    "get_telemetry_recorder",
    "reset_telemetry",
    "extract_link_features",
    # Dataset
    "DatasetConfig",
    "DatasetGenerator",
    "generate_dataset_from_runs",
    "save_dataset",
    "load_dataset",
    "get_feature_matrix",
    # Models
    "ThresholdBaseline",
    "ThresholdConfig",
    "predict_link_failure",
    "LogisticRegressionModel",
    "RandomForestModel",
    # Predictor
    "LinkFailurePredictor",
    "predict_link_failure_api",
    "get_predictor",
    "load_models",
    "reset_predictor",
]