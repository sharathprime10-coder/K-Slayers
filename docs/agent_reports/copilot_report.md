# Copilot QA and Validation Report

## Scope

Independent review and follow-up reliability fix performed on 2026-12-12. The requested workspace is `ML_Workspace/`, but that directory was not present in the current folder. Review was performed against the available project root.

## Files Reviewed

- `ARCHITECTURE_AND_GUIDE.md`
- `ML_PROGRESS.md`
- `docs/01_ml_architecture.md`
- `requirements.txt`
- `sim/ml_engine.py`
- `sim/engine.py`
- `sim/node.py`
- `sim/radio.py`
- `sim/metrics.py`
- `server.py`
- `mcp_server.py`
- `tests/test_ml_qa.py`
- `agent_reports/copilot_report.md`

## Environment Validation

- Python: 3.14.3
- Virtual environment: not active; Python is running from `C:\Program Files\Python314`
- `pip check`: no broken requirements found
- Imports verified: FastAPI, Uvicorn, NumPy, scikit-learn, Pydantic, and MCP
- Installed versions: NumPy 2.5.2, scikit-learn 1.9.0, FastAPI 0.136.3, Pydantic 2.13.4, Uvicorn 0.49.0
- Pytest 9.1.1 available
- No existing test suite was present before this review
- `README.md`, `ML_HANDOFF.md`, `ML_WORKSPACE/`, and `TASK_BOARD.md` were not present

## Tests Executed

1. Python/dependency/import checks: Python 3.14.3, `pip check`, and required imports
2. `python -m pytest -q` — complete available QA suite
3. Deterministic 15-tick benchmark through `MeshSimulationEngine.run_benchmark()`
4. FastAPI TestClient smoke checks for state, noise, and ML mode
5. Storm and storm-clear scenario smoke checks

## Passed Tests

- Complete QA suite: **14 passed, 0 failed**
- Engine initializes and advances for 20 ticks
- Bounded probabilities for healthy, degraded, and severed links
- Missing, NaN, infinite, and out-of-range feature values use safe threshold fallback
- Missing model and model inference exceptions use threshold fallback
- Predictor callback exceptions are logged and do not interrupt parent selection or subsequent simulation steps
- Simulator steps successfully with the ML model unavailable
- ML-disabled routing, seeded status, and finite TinyML export
- API state, noise, and ML-mode endpoints respond successfully
- Temporary interference and storm-clear scenarios return to normal

## Failed Tests

None in the current QA suite. The previous NaN failure is fixed and covered by regression tests.

## Reliability Fix

- Added `threshold_link_failure_risk()` in `sim/radio.py`, using the established fallback rule: effective loss at least 0.40 or at least 2 consecutive failures. Invalid individual readings are ignored; the other valid signal can still trigger the baseline.
- `OnlineLinkMLEngine.predict_link_risk()` now validates feature finiteness/ranges and uses the threshold fallback when the model is absent, features are invalid/missing, inference throws, or output is non-finite.
- `MeshNode.select_best_parent()` keeps routing operational if the predictor is missing, raises, or returns an invalid probability. It logs `ML_PREDICTION_FALLBACK` and applies the threshold-based risk instead.
- Model ingestion, status, and export tolerate an unavailable SGD model so routine simulation steps do not fail.

## 15-Tick Benchmark Observations

- Flooding: PDR 94.67%, retransmission overhead 35.77 tx/delivery
- Self-healing: PDR 96.00%, retransmission overhead 4.46 tx/delivery
- ML-assisted: PDR 62.67%, retransmission overhead 9.00 tx/delivery

This result was reproduced after the reliability fix. It does not establish predictive model quality because the learner still uses the legacy synthetic prior and same-tick heuristic labels. It does demonstrate that enabling the current ML-assisted routing mode can substantially reduce delivery performance in a short deterministic run.

## Critical Issues

1. **The future-failure objective is not implemented or evaluated.** `ml_engine.py` seeds 180 synthetic samples and `_feed_online_ml()` creates same-tick labels from configured loss/state/heuristics. This is not evidence of 10-second link-failure prediction.

2. **Training and evaluation are contaminated.** Live samples mix synthetic prior data with live observations; evaluation uses a chronological 75/25 split that is not grouped by scenario/run and lacks a held-out run.

3. **Configured loss is mislabeled as observed PDR.** `_feed_online_ml()` combines `effective_loss` and global noise as `loss_rate`; no bounded empirical ACK history is recorded. The current signal is not evidence of rolling packet delivery.

4. **ML-assisted routing performed poorly in the short benchmark.** The 15-tick result was 62.67% PDR versus 96.00% for self-healing.
5. **Routing lacks alarm control.** ML probability directly adds `risk * 2.0` to neighbor cost, with no explicit risk levels, hysteresis, cooldown, or requirement that an alternate parent be demonstrably healthier.
6. **Reported ML risk is not bound to the selected parent.** `MeshNode.ml_risk_score` is overwritten while evaluating neighbors.
7. **Performance claims are unverified.** Export and architecture text claim microsecond inference and ESP32 suitability, but no ESP32 or timing validation was executed.
8. **Model serialization and reproducible artifact loading are absent.** The runtime model is not persisted and reloaded through a validated interface.

## Recommended Fixes

1. Do not promote the existing online learner as predictive evidence. Add actual per-link ACK outcome history and 10-second forward labels only after resolving the documented instrumentation scope.
2. Split data by simulation run/scenario family; reserve a run-held-out test set and report precision, recall, F1, PR-AUC, confusion matrix, false alarms, and lead time.
3. For any future inference API, retain strict finite/range validation and the tested threshold fallback.
4. Preserve the current exception-safe routing boundary; ML must never replace or preempt authoritative ACK/timeout failure detection.
5. Before enabling ML-driven route changes, add alternate-route checking, cooldown/hysteresis, and held-out evidence that the route decision improves delivery.
6. Use an explicit inference result containing probability, prediction, risk level, and availability, rather than a bare float.
7. Bind `ml_risk_score` to the selected route and expose which neighbor influenced the choice.
8. Add tiny, existing behavior tests for healthy, gradual degradation, sudden failure, interference, missing data, invalid data, unavailable model, repeated false alarms, and ML-disabled routing.
9. Persist and validate model/schema/feature-order metadata. Include schema version and reproducibility seed.
10. Remove or clearly label unverified speed and hardware claims until benchmarked on target hardware.

## Integration Readiness

**Prediction-failure reliability: ready.** The simulator now falls back to the threshold detector for unavailable models, invalid features, non-finite outputs, and prediction exceptions. The complete QA suite passes (14/14), including simulator-continues coverage.

**Predictive ML integration/promotion: not ready.** Existing ACK/timeout handling remains authoritative, but the model still lacks held-out future-failure evidence and the reproduced short benchmark showed lower PDR than self-healing. Keep ML-assisted route scoring as a non-production/demo mode until those issues are addressed.
