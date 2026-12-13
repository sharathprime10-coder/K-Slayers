# Stage 3 — Model Training & Validation (`ml/train.py`)

## Status

**DONE** (2026-12-12). Trained strictly on `train` (`9,694` rows) and tuned strictly on `val` (`3,718` rows). Held-out `test` split (`3,444` rows) was never touched during training or hyperparameter selection.

## Trained Models & Artifacts (`models/`)

| Artifact | Configuration / Rule | Val Accuracy | Val Precision | Val Recall | Val F1 | Val PR-AUC |
|---|---|---|---|---|---|---|
| `threshold_baseline.json` (Strict) | `rolling_pdr_5s < 0.60 OR fail_streak >= 3` | 0.8254 | 0.7757 | 0.2164 | 0.3384 | 0.5143 |
| `threshold_baseline.json` (Val-Tuned) | `rolling_pdr_5s < 0.82 OR fail_streak >= 2` | 0.8279 | 0.6174 | 0.4355 | 0.5107 | 0.5143 |
| `logistic_regression.joblib` | `SimpleImputer(median) + StandardScaler + LogisticRegression(C=0.05)`, cutoff `0.175` | 0.7749 | 0.4634 | 0.5776 | 0.5142 | 0.5596 |
| `random_forest.joblib` | `SimpleImputer(median) + RandomForestClassifier(n_estimators=220, max_depth=10, min_samples_leaf=5)`, cutoff `0.175` | 0.8093 | 0.5328 | 0.6141 | 0.5706 | 0.6261 |

Manifest saved to `models/model_manifest.json` (`schema_version = stage3-v1`, `random_seed = 42`).

## Reproduction

```powershell
python -m ml.train
```
