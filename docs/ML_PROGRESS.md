# ML Progress

**Updated:** 2026-12-12  
**Current stage:** **Stages 1–7 COMPLETE & INTEGRATED** (`29/29` pytest QA passed). Live dashboard (`server.py`) defaults to the 17-node `substation` topology with Stage 5 Random Forest (`ml/predictor.py`) active.

## Stage status

| Stage | Status | Evidence |
|---|---|---|
| 1. Environment and architecture | **DONE** | `docs/01_ml_architecture.md`, `ML_HANDOFF.md` |
| 2. Telemetry and dataset | **DONE** | `60` runs, `32,490` rows, `20` causal + textbook features (`ml/features.py`, `ml/wireless_math.py`, `ml/dataset_generator.py`) + 2 downloaded real GitHub hardware datasets (`datasets/external/`) |
| 3. ML development | **DONE** | `ml/train.py`, `ml/real_datasets_rf.py` -> `models/` (`random_forest.joblib`, `logistic_regression.joblib`, `threshold_baseline.json`, `real_iotlab_rf.joblib`, `real_industrial_rf.joblib`) |
| 4. Evaluation | **DONE** | `ml/evaluate.py`, `results/stage4_evaluation.json`, `results/real_hardware_rf_evaluation.json`, 5 plots in `results/`, `docs/04_model_evaluation.md` |
| 5. Integration | **DONE** | `ml/predictor.py` (`AdvisoryLinkPredictor`) wired via `engine.enable_stage5_rf(True)` in `server.py` + `static/` dashboard (legacy `sim/ml_engine.py` untouched) |
| 6. Final testing | **DONE** | `python -m pytest tests/ -v --basetemp .pytest-tmp -p no:cacheprovider` → **29 passed in 25.31s** |
| 7. Demonstration readiness | **DONE** | Real-world benchmarks, plots, limitations, and live Substation dashboard ready |

## Key Verified Metrics

- **Substation Simulator (`test`, `n=6,840`, `11` unseen runs):**
  - Random Forest (`260 trees, d=14`): Acc `0.8219`, Prec `0.6363`, Rec `0.5245`, **F1 `0.5750`**, **PR-AUC `0.6370`**, **ROC-AUC `0.8218`**, FPR `0.0894`, Mean Lead **`3.96s`** (beats Strict Threshold `0.3484` F1, Val-Tuned Threshold `0.5005` F1, and Logistic Regression `0.5231` F1).
- **Real FIT IoT-Lab 24h Testbed (`18,898` rows, `11` unseen physical links):**
  - Calibrated Random Forest: Acc **`0.9806`**, Prec **`0.9929`**, Rec `0.9774`, **F1 `0.9851`**, **PR-AUC `0.9981`**, FPR **`0.0134`** (beats WMEWMA & Strict Threshold, cutting FPR by 61%–70%).
- **Real Industrial Plant WSN (`398` rows, unseen `node9..10`):**
  - Random Forest: **PR-AUC `0.7828`**, **ROC-AUC `0.9376`**, FPR **`0.0026`** (beats WMEWMA `0.6468` PR-AUC / `0.9012` ROC-AUC).

## Reproduction

```powershell
python -m ml.real_datasets_rf
python -m ml.dataset_generator
python -m ml.train
python -m ml.evaluate
python -m pytest tests/ -v --basetemp .pytest-tmp -p no:cacheprovider
python server.py
```
