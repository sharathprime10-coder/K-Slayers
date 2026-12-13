# K-Slayers — ML Handoff & File Ownership Rules

**MANDATORY:** Every agent must read this file and `TASK_BOARD.md` before modifying any file.

## Unified Workspace
- Root workspace: `K-Slayers/`
- Do **not** create a separate `ML_Workspace/` directory.
- Do **not** modify `sim/ml_engine.py` or dashboard ML wiring (`server.py`, `static/`) until Stage 4 proves a held-out improvement over the threshold baseline and Sharath/Samarth approve Stage 5 integration.

## Locked Simulator Contracts (Must Never Break)
1. `radio.send(src, dst, packet) -> bool`
2. `node.on_receive(packet)`
3. `node.on_link_failed(neighbour_id)`
4. `metrics.log(time, event, node_id, **detail)`

All modifications to `sim/` must pass `tests/test_contracts.py` before and after edits.

## Approved Prediction Objective & Label Criterion (Stage 1 Lock)
- **Objective:** Predict whether an active link `(a, b)` will enter a sustained unreliable state within the next **10 simulation seconds** `(t, t + 10s]`.
- **Advisory Only:** Existing ACK/timeout failure detection (`on_link_failed`) remains authoritative.
- **Unreliable state at tick `u`:**
  - Rolling 5-second empirical link PDR `< 0.60` (computed only when observed transmissions in the 5s window `>= 2`), **OR**
  - Consecutive failed transmissions `fail_streak >= 3`.
- **Observation & Leakage Guards:**
  - Features at tick `t` must only use observations from `<= t` (never `effective_loss`, `global_noise`, `degraded`/`severed` oracle flags, or future ticks).
  - Exclude rows where the link has `< 2` transmissions in the past 5s feature window **or** insufficient observed transmissions in the future `(t, t + 10s]` label horizon (do not label silent links as healthy).
  - Exclude the tail horizon `t > max_t - 10` of each run so labels always have a full 10s lookahead window.
  - Split strictly by `run_id` across `train` / `val` / `test` (zero run overlap across splits).

## Exclusive File Ownership Matrix
| Agent / Role | Owned Files / Directories | Forbidden Zones |
|---|---|---|
| **Antigravity (Coordinator)** | `README.md`, `TASK_BOARD.md`, `ML_HANDOFF.md`, `ML_PROGRESS.md`, `docs/` | Direct edits to `ml/` training code without board assignment |
| **Codex** | `sim/radio.py` (rolling outcome buffer & dynamic RSSI), `sim/engine.py` (17-node substation topology & gradual degradation scenarios) | `sim/ml_engine.py`, `ml/`, `tests/` |
| **Claude CLI** | `ml/__init__.py`, `ml/features.py`, `ml/dataset_generator.py`, `datasets/`, `models/` | `sim/`, `server.py`, `static/`, `tests/` |
| **GitHub Copilot** | `tests/test_contracts.py`, `tests/test_features.py`, `tests/test_dataset.py` | `sim/`, `ml/` implementation files |
| **Sharath (ML Lead)** | Final stage approvals & label/cutoff sign-offs | — |
| **Samarth (Arch/Integ Lead)** | Final simulator/integration sign-offs | — |

## Stage Gate Rules
- No stage may be marked `DONE` without verified files on disk and passing `pytest` + QA outputs.
- Preserve exact observed numbers; never fabricate metrics.

## Current Central Coordination State (2026-12-12)
- Codex reached usage limit; Antigravity assumed Master Agent coordination and completed Stages 2–7 with full verification.
- Canonical pipeline: `ml/features.py` -> `ml/dataset_generator.py` -> `ml/train.py` -> `ml/evaluate.py` -> `ml/predictor.py`.
- `src/` remains quarantined and excluded from training, evaluation, and performance claims.
- Stage 2 stale pre-horizon `fail_streak` bug was fixed (`tx_at_horizon - tx_at_t >= 2` and `tx_at_u > tx_at_t` required); canonical dataset regenerated (`16,856` rows across `30` runs).
- Stage 3 & Stage 4 verified: Logistic Regression (`F1=0.4352`, `PR-AUC=0.4669`, `3.89s` lead) and Random Forest (`F1=0.4145`, `PR-AUC=0.4839`, `3.83s` lead) beat both Strict and Val-Tuned threshold baselines on the held-out `test` split.
- Stage 5 & 6 verified: `ml/predictor.py` (`predict_link_failure` + `AdvisoryLinkPredictor`) passes all 27 `pytest` tests including missing-model, NaN/Inf, exception fallback, and substation failure scenarios.
- `sim/ml_engine.py`, `server.py`, and `static/` remain untouched per Rule 11 until Sharath and Samarth explicitly approve dashboard/live-routing cutover.
