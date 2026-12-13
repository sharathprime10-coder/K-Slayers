# Codex Workspace Audit

**Date:** 2026-12-12  
**Scope:** Workspace inventory, coordination state, simulator interfaces, ML pipeline inventory, Python environment and current Stage 2 tests. Read-only audit of implementation files.

## Findings

- Stage 1 is approved in `docs/01_ml_architecture.md`; prior `ML_PROGRESS.md` was stale and described it as pending.
- Stage 2 implementation exists in `sim/radio.py`, `sim/engine.py`, `ml/features.py`, `ml/dataset_generator.py`, and `tests/`. A provisional CSV and JSON summary appeared in `datasets/` during the audit; no generating-agent report/provenance is present.
- The approved 17-node topology, scenario schedules, rolling observed link history and causal feature extractor are present.
- `ml/dataset_generator.py` excludes rows with no observed future status; the approved handoff does not define a numeric aggregate future-horizon minimum. The `fail_streak >= 3` branch can remain true without new future transmissions, so clarify whether a pre-horizon streak qualifies as future evidence before Stage 2 sign-off.
- A second `src/` pipeline overlaps the canonical simulator-based path. `src/train.py` generates synthetic sample distributions, noisy labels, and proxy latency/utilization features. It is excluded from approved training/evaluation.
- `sim/ml_engine.py` remains the older synthetic-prior/same-tick learner. Its training/evaluation and ML-assisted route results are not predictive evidence.
- Existing saved agent report: `agent_reports/copilot_report.md`. No Claude deliverable exists despite the CLI being installed. Antigravity and Copilot CLI commands were not found. No private agent activity is assumed.
- The earlier Copilot report's 14-test result predates the current 21-test suite and its statement that coordination files/workspace are missing is stale.

## Environment

- Python 3.14.3.
- NumPy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0, joblib 1.6.0, pytest 9.1.1 import successfully.
- Matplotlib and Seaborn are unavailable; plotting work has not started.
- Claude CLI command is available. No other queried agent CLI command was found.

## Verification

- `python -m pytest tests/ -q --basetemp .pytest-tmp-codex -p no:cacheprovider` — **21 passed in 25.06s**.
- Independently inspected the now-present dataset: 18,468 rows, 30 runs, finite features, disjoint run IDs across splits; metadata totals and row count agree. This verifies file consistency, not label correctness.
- A preceding default-temp run had a Windows pytest temp-directory permission error and one substation reroute assertion failure. The workspace-local temp rerun passed. Preserve this as a transient/flakiness observation until repeated reliably.
- Dataset QA test writes to its temporary output directory. The separate root-level artifact was present after tests and is treated as a shared-workspace deliverable of unknown provenance.

## Coordination decisions recorded

- `ml/features.py` + `ml/dataset_generator.py` are the canonical data-generation path.
- The overlapping `src/` implementation is preserved but marked prototype/quarantined; its synthetic generator is forbidden for future-failure performance claims.
- No changes were made to simulator runtime, tests, `src/`, or `sim/ml_engine.py` during this coordination audit.

## Recommended next work

1. Confirm the future-horizon evidence rule, particularly whether a fail streak carried from before the horizon counts; add a regression test and code guard as needed.
2. Regenerate the provisional dataset as a distinct experiment and quality-check it.
3. Record replacement split/family counts and generating-agent provenance in `docs/02_dataset_generation.md`.
4. Start Stage 3 only from the corrected canonical simulator-generated dataset.
