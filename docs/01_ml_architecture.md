# ML Architecture and Prediction Definition

## Status

Stage 1 **APPROVED** on 2026-12-12 by Sharath (ML Lead). Stage 2 implementation is present and under verification. See `ML_HANDOFF.md` for locked decisions.

## Prediction objective

For each existing radio link, estimate whether it will enter a sustained unreliable state in the next 10 simulation seconds (the simulator advances one second per tick). The output is advisory risk. Existing ACK/timeout handling remains authoritative for actual failure, and routing must work if inference raises an error or no model is available.

## Unreliable-state label

Proposed operational criterion: a link is unreliable when its rolling packet delivery ratio over the most recent 5 seconds is below 0.60, or it records at least 3 consecutive failed transmissions. A single failed packet does not qualify. `failure_within_10s=1` when the criterion first becomes true at any point in `(t, t+10s]`; otherwise it is 0. Links with no transmissions in the label window are unobserved and should be excluded, rather than assumed healthy. The criterion is configurable and should be reviewed against demo expectations before dataset work.

## Simulator facts and feature availability

Inspected `sim/radio.py`, `sim/engine.py`, `sim/node.py`, `sim/metrics.py`, and `sim/ml_engine.py`.

| Requested signal | Current source/status | Planned treatment |
|---|---|---|
| RSSI | `LinkState.rssi`; initialized from topology and changed only under explicit gradual degradation schedules | Use measured simulator value; scenario changes are explicit, not fabricated training rows |
| Recent RSSI mean/trend | Per-transmission RSSI samples are recorded in bounded link history | Shared extractor calculates 5s mean and recent change from observed samples |
| PDR | Per-transmission ACK outcomes in bounded link history; cumulative counters remain available | Use empirical 5s/10s rolling ratios, never configured loss probability as observed PDR |
| Retransmission count | No retry counter; node retries via alternate parent, not necessarily same link | Do not call all failed transmissions retries; add an explicit counter only if same-link retry behavior is implemented |
| Missed ACK count | ACK success/failure is recorded in `Radio.send`; cumulative streak exists | Derive windowed missed ACK count from actual outcomes; preserve current `fail_streak` as a separate observed feature |
| Average latency / variation | End-to-end DATA delivery latency exists in `MetricsCollector`, not attributed to individual links | Exclude from link features unless per-link timing is instrumented |
| Link utilization | No link airtime/capacity model | Exclude unless simulator supports it |
| Queue length/congestion | Node buffer length exists; it is node-level | Include only as endpoint queue context, clearly named and captured at observation time |
| Link identity/context | Endpoints, alive state, degraded/severed flags, radio noise available | IDs/context may be retained for grouped analysis; do not use explicit future state or injected scenario name as a predictive feature |

`effective_loss` and `global_noise` describe configured loss probability, rather than empirical rolling PDR. They must not be mislabeled as observed PDR. Existing `sim/ml_engine.py` seeds synthetic samples and learns from current-state labels; it is not a valid future-failure training/evaluation pipeline and must not be used to claim predictive performance. Canonical extraction and generation live in `ml/features.py` and `ml/dataset_generator.py`; see `docs/02_dataset_generation.md` for the remaining label-eligibility issue.

## Proposed model path

1. Threshold baseline over observable rolling signals (windowed PDR, missed ACKs/fail streak, RSSI trend when dynamic RSSI exists).
2. Scaled Logistic Regression.
3. Random Forest with modest parameter search.
4. Optional boosting only after the first three are honestly evaluated.

All training rows use identical feature extraction to inference. Split by entire simulation run/scenario, with a fixed seed. Report precision, recall, F1, confusion matrix, PR-AUC, false positive/negative rates, and lead time; preserve scenario/run IDs for grouping, not as inputs. No model is declared better without held-out evidence.

## Data and evaluation design

Generate independent seeded runs covering normal operation, gradual degradation (once supported by actual changing signal values), loss/latency/retransmission changes where modeled, hard failure, temporary interference and recovery, congestion where modeled, random failures, and varied topologies. Record link telemetry each tick; derive labels strictly from later outcomes. Use train/validation/test partitions by run or scenario family, never adjacent random rows. Document missing/unmodeled phenomena explicitly.

## Integration contract

Proposed pure inference boundary: `predict_link_failure(link_features) -> {failure_probability, prediction, risk_level}` with configurable 0.40/0.70 risk cutoffs. Missing/invalid model or features returns an unavailable/low-impact advisory state without interrupting routing. A high-risk warning may inform alternate-parent scoring/preparation; it cannot override ACK/timeout failure detection or cause a blind switch where no better healthy route exists.

Current integration is `MeshNode.select_best_parent()` calling `ml_predict_fn(self, neighbor_id, link)` only in `ml_assisted` mode. It adds an ML penalty to parent cost, but there is no explicit high-risk alternate-route warning contract. Any future integration must preserve the existing radio and node contracts documented in `ARCHITECTURE_AND_GUIDE.md`.

## Architecture flow

```text
Radio.send outcomes + LinkState + endpoint buffer state
                 |
        rolling per-link observations
                 |
  shared feature extraction (train = inference)
                 |
   run/scenario-grouped labeled dataset
                 |
 threshold -> Logistic Regression -> Random Forest
                 |
 held-out evaluation + lead-time/false-alarm review
                 |
 optional advisory risk API -> parent scoring/preparation
                 |
       ACK/timeout remains authoritative
```

## Files reviewed

- `sim/radio.py`: fixed RSSI, configured loss, per-send ACK/failure, cumulative link counters.
- `sim/engine.py`: topology and scenarios; current online learner is fed same-tick heuristic labels.
- `sim/node.py`: parent selection, alternate-parent retry, endpoint packet buffer.
- `sim/metrics.py`: end-to-end delivery/latency, not per-link latency.
- `sim/ml_engine.py`: synthetic seeded prior, online SGD and decision tree; unsuitable as evidence for the requested 10-second objective.
- `ARCHITECTURE_AND_GUIDE.md`: established contracts and project-specific online/TinyML proposal, which conflicts with the requested held-out future-failure evaluation and needs reconciliation before replacing its existing behavior.

## Approved Review Decisions (Stage 1 Sign-off)

- **Workspace:** Unified `K-Slayers/` root (no separate `ML_Workspace/`).
- **Label Criterion (Approved):** A link is unreliable at tick `u` when rolling 5-second PDR `< 0.60` (requires `>= 2` observed transmissions in window) OR `fail_streak >= 3`. `failure_within_10s = 1` if unreliable at any `u in (t, t + 10s]`, else `0`. Links without sufficient observed transmissions in either the feature window or future label window are excluded.
- **Topology & Scenarios (Approved):** Instrument rolling link telemetry in `sim/radio.py`, add the exact 17-node substation topology (`GW`, `F1/F2` guardians, `F3/F4` forwarders, `S1–S12` across Branches 1–4), and add gradual RSSI/loss degradation scenarios in `sim/engine.py`.
- **Legacy ML (Approved):** `sim/ml_engine.py` and existing dashboard ML integration remain untouched until the held-out Stage 3–4 predictor beats the threshold baseline.
