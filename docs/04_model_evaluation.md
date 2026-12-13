# Stage 4 — Held-Out Evaluation & Real-World Hardware Validation

## Status

**DONE** (2026-12-12, `schema_version = stage3-v2`). Evaluated on:
1. **K-Slayers Substation Simulator (`ml/evaluate.py`):** `60` independent seeded runs (`32,490` valid rows, `20` causal + textbook wireless features), evaluated once on the untouched `test` split (`6,840` rows across `11` unseen runs, `1,571` positives / `22.97%`).
2. **Real Hardware Track A (`ml/real_datasets_rf.py`):** **FIT IoT-Lab 24h Physical Testbed** (`SamirSim/Wireless-Link-Quality-Prediction` — `72` real M3 IEEE 802.15.4 links, `123,696` windowed samples; `50 train / 11 val / 11 test` disjoint link IDs).
3. **Real Hardware Track B (`ml/real_datasets_rf.py`):** **Industrial Desalination Plant Multi-Hop WSN** (`apanouso/wsn-indfeat-dataset` — `10` physical AdvanticSyS XM1000/CM5000-SMA nodes, `1,989` next-window samples; `node1..6` train / `node7..8` val / `node9..10` test).

---

## 1. K-Slayers Substation Simulator Held-Out Test Results (`n = 6,840`)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | Mean Lead |
|---|---|---|---|---|---|---|---|---|
| Threshold (Strict `0.60 / 3`) | 0.8058 | 0.7602 | 0.2260 | 0.3484 | 0.5225 | 0.7593 | 0.0213 | 2.85s (`35.77%` >= 3s) |
| Threshold (Val-Tuned `0.82 / 1`) | 0.7943 | 0.5658 | 0.4488 | 0.5005 | 0.5225 | 0.7593 | 0.1027 | 3.45s (`49.93%` >= 3s) |
| Scaled Logistic Regression (`tau=0.30`) | 0.7892 | 0.5444 | 0.5035 | 0.5231 | 0.5613 | 0.7845 | 0.1256 | 3.95s (`57.14%` >= 3s) |
| **Random Forest (`260 trees, d=14, tau=0.30`)** | **0.8219** | **0.6363** | **0.5245** | **0.5750** | **0.6370** | **0.8218** | **0.0894** | **3.96s** (`58.01%` >= 3s) |

**Random Forest Confusion Matrix (`test`):** `TN=4,798, FP=471, FN=747, TP=824`.

---

## 2. Real-World Open-Source Hardware Benchmarks (`results/real_hardware_rf_evaluation.json`)

### Track A: FIT IoT-Lab 24h Physical Testbed (`18,898` test rows across `11` unseen links, `65.58%` pos)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
|---|---|---|---|---|---|---|---|
| Threshold Strict (`PDR < 0.60`) | 0.9731 | 0.9818 | 0.9770 | 0.9794 | 0.9971 | 0.9940 | 0.0344 |
| WMEWMA (Val-Tuned) | 0.9720 | 0.9766 | 0.9807 | 0.9787 | 0.9978 | 0.9951 | 0.0447 |
| **Calibrated Random Forest (200 trees + Isotonic CV=3)** | **0.9806** | **0.9929** | **0.9774** | **0.9851** | **0.9981** | **0.9958** | **0.0134** |

- **Top textbook features:** `wmewma_slow` (0.2319), `wmewma_fast` (0.1647), Gilbert-Elliott `p_bad_given_bad` (0.1401), `consec_unreliable` (0.1195), `etx_t` (0.1081).
- False Positive Rate dropped by **61%–70%** compared to reactive threshold and WMEWMA!

### Track B: Industrial Plant WSN (`398` test rows on unseen `node9..10`, `2.26%` pos = `9` events)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
|---|---|---|---|---|---|---|---|
| WMEWMA Strict (`< 0.60`) | 0.9874 | 0.6667 | 0.8889 | 0.7619 | 0.6468 | 0.9012 | 0.0103 |
| WMEWMA (Val-Tuned) | 0.9849 | 0.6364 | 0.7778 | 0.7000 | 0.6468 | 0.9012 | 0.0103 |
| Random Forest (`240 trees, d=4`) | 0.9849 | **0.8000** | 0.4444 | 0.5714 | **0.7828** | **0.9376** | **0.0026** |

- Random Forest beats WMEWMA on ranking (`PR-AUC 0.7828 vs 0.6468`, `ROC-AUC 0.9376 vs 0.9012`) and cuts FPR `4x` (`0.26%` vs `1.03%`); at the `val`-tuned cutoff (`0.425`), WMEWMA strict captures more of the `9` rare positive windows (`8/9` vs `4/9`).

---

## 3. Textbook Algorithms Implemented (`ml/wireless_math.py`)

1. **WMEWMA** (`alpha = 0.4` fast / `0.8` slow + divergence) — *Woo, Tong, Culler (ACM SenSys '03)*
2. **ETX** (`1 / max(0.10, pdr)`) — *De Couto et al. (ACM MobiCom '03)*
3. **Binary Shannon Entropy** (`H(p)` transitional zone detector) — *Baccour et al. (ACM TOSN '12)*
4. **Shannon-Hartley Capacity Proxy** (`log2(1 + 10^(SNR/10))`)
5. **Gilbert-Elliott 2-State Markov Channel Transitions** (`P(B|G)`, `P(B|B)`)
6. **Causal EWMA Innovation Z-Score & Volatility** over RSSI / PDR streams.

Plots saved in `results/`: `pr_curves.png`, `model_comparison.png`, `lead_time_distribution.png`, `feature_importance.png`, `real_hardware_rf_comparison.png`.
