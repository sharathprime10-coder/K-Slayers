# Wireless Link Failure Prediction - ML Model Documentation

## Overview

This ML system predicts wireless link failures 10 seconds in advance based on real-time telemetry features. The prediction is advisory - actual routing remains based on ACK/timeout handling.

## Architecture

### Feature Extraction (`src/telemetry.py`)
- **RSSI**: Received Signal Strength Indicator (dBm)
- **PDR**: Packet Delivery Ratio from rolling 5-second window
- **Fail streak**: Consecutive transmission failures
- **Missed ACKs**: Failed deliveries in rolling window
- **Effective loss**: Configured + noise loss rate
- **Link utilization**: tx_count/ack_count ratio

### Dataset Pipeline (`src/dataset.py`)
- `DatasetConfig`: Configuration with thresholds (pdr=0.60, fail_streak=3)
- `DatasetGenerator`: Process simulation runs into labeled samples
- Key labels: `failure_within_10s` = 1 if PDR < 0.60 OR fail_streak >= 3
- Split strategy: By simulation run (GroupShuffleSplit) to prevent data leakage

### Models

#### 1. Threshold Baseline (`src/models/baseline.py`)
- Simple rule-based detector
- No training required
- Features: effective_loss, pdr, fail_streak, rssi

#### 2. Logistic Regression (`src/models/logistic_regression.py`)
- L2-regularized logistic regression
- StandardScaler preprocessing
- Configurable low/high risk thresholds (0.40/0.70)

#### 3. Random Forest (`src/models/random_forest.py`)
- 100 trees, max_depth=10
- Feature importance analysis
- Better F1 score (0.815 vs 0.775)

### Prediction Interface (`src/predictor.py`)
- `predict_link_failure(features)`: Main entry point
- Ensemble support with configurable weights
- Safe fallback for missing/invalid features

## Training

Run training with:
```bash
python -m src.train
```

Training generates:
- `data/train.csv`, `data/val.csv`, `data/test.csv`
- `models/logistic_regression.joblib`
- `models/random_forest.joblib`
- `models/training_results.json`

## Usage

```python
from src.predictor import load_models, predict_link_failure

# Load trained models
predictor = load_models(lr_path='models/logistic_regression.joblib',
                        rf_path='models/random_forest.joblib')

# Set ensemble weights
predictor.set_ensemble_weights(baseline=0.2, lr=0.4, rf=0.4)

# Predict
features = {
    'rssi': -75.0,
    'pdr': 0.85,
    'effective_loss': 0.15,
    'fail_streak': 0,
    # ... other features
}
result = predictor.predict(features)
# result.failure_probability, result.prediction, result.risk_level
```

## Model Comparison

| Model | Accuracy | Precision | Recall | F1 | PR-AUC |
|-------|----------|-----------|--------|-----|--------|
| Baseline | 67.5% | 65.3% | 91.2% | 0.761 | 0.654 |
| Logistic Regression | 75.8% | 82.0% | 73.5% | 0.775 | 0.730 |
| Random Forest | 79.2% | 82.1% | 80.9% | 0.815 | 0.772 |

**Result**: ML models beat baseline on F1 score (+6.5%) with better precision/recall balance

## Key Design Decisions

1. **Run-based splitting**: Data split by simulation run, not random rows
2. **Future-failure labeling**: Predicts 10 seconds ahead based on rolling metrics
3. **Ensemble approach**: Combines all three models for robust predictions
4. **Safe fallback**: Returns valid prediction even with partial features

## Files

- `src/telemetry.py`: Feature extraction (263 lines)
- `src/dataset.py`: Dataset pipeline (360 lines)
- `src/models/baseline.py`: Threshold baseline (210 lines)
- `src/models/logistic_regression.py`: LR model (280 lines)
- `src/models/random_forest.py`: RF model (330 lines)
- `src/predictor.py`: Prediction API (200 lines)
- `src/train.py`: Training pipeline (340 lines)
