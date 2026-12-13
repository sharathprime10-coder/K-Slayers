# Stage 2 — Dataset Generation

## Status

**DONE** (2026-12-12). Stale pre-horizon `fail_streak` guard fixed and verified; provisional v1 summary archived as `datasets/provisional_v1_summary.json`; canonical dataset regenerated and validated.

## Future-Horizon Observation & Leakage Guards

- Past feature window (`ml/features.py`): requires `tx_5s >= 2` observed transmissions strictly from `(t - 5s, t]`. Zero oracle simulator flags (`effective_loss`, `global_noise`, `degraded`, `severed`) are exposed.
- Future label horizon (`ml/dataset_generator.py`):
  - Excludes tail ticks `t > total_ticks - 10` so every labeled row has a full 10-second horizon `(t, t + 10s]`.
  - Requires at least `2` **new** transmissions on the link across `(t, t + 10s]` (`tx_at_horizon - tx_at_t >= 2`).
  - Ignores carried-over pre-horizon streaks unless `tx_at_u > tx_at_t` (a new transmission actually occurred after tick `t`).

## Canonical Dataset Summary (`datasets/link_failure_dataset.csv`)

- **Total independent runs:** `30` (18 train, 6 val, 6 test — 100% disjoint `run_id`s across splits)
- **Valid labeled rows:** `16,856`
- **Excluded rows:** `35,415` past-unobserved (`tx_5s < 2`), `1,930` future-unobserved (`future_tx < 2` or no new future evidence)
- **Splits:**
  - `train`: `18` runs, `9,694` rows (`1,789` positives / `7,905` negatives, `18.45%`)
  - `val`: `6` runs, `3,718` rows (`767` positives / `2,951` negatives, `20.63%`)
  - `test`: `6` runs, `3,444` rows (`455` positives / `2,989` negatives, `13.21%`)
- **Scenario families:** `normal_operation` (`2,455` rows, `11.04%` pos), `gradual_degradation` (`3,019`, `10.20%`), `node_failure_f1` (`2,853`, `9.78%`), `gateway_outage` (`2,165`, `11.18%`), `interference_storm` (`2,968`, `50.30%`), `random_failures` (`3,396`, `12.31%`).

## Reproduction

```powershell
python -m ml.dataset_generator
python -m pytest tests/test_dataset.py tests/test_features.py -v --basetemp .pytest-tmp -p no:cacheprovider
```
