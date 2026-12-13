# Model Evaluation, Domain Transfer & Technical Handoff Report

**Date:** 2026-12-13  
**Strict Result Separation:** Categories A, B, C, and D are reported in separate tables and never blended.

---

## 1. Category A & B — Real-World Measured & Derived Data Inventory

- **Dataset A (`wine-uoc/wisun_traces`, IEEE 802.15.4g SUN Industrial Warehouse):**
  - Category A raw downloaded: `6` physical nodes (`2,288,070` rows across `103` days).
  - Category B processed (`datasets/processed/wisun_processed.csv`): **`1,144,740` burst windows** (`train = 772,977` on nodes `5563, 5599, 55dd, 5632`; `val = 190,815` on node `55ad`; `test = 180,948` on unseen node `560b`, `17.52%` positive).
- **Dataset C (`LoED`, Zenodo `4121430`, Urban LoRaWAN Sample):**
  - Category A raw sample downloaded: `326,870` frames (`6` days); **Auxiliary only** (passive sniffer lacks TX denominators/ACKs).

---

## 2. Category D — Model Predictions on Real-World Unseen Hardware Node (`560b`, `n = 180,948`)

Target: `failure_within_horizon` (`rolling_5burst_pdr < 0.60 OR consec_failed_attempts >= 3` within next 3 bursts, ~3 minutes).

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | False Alarm Rate | Mean Lead Time |
|---|---|---|---|---|---|---|---|---|
| **Threshold Strict** (`0.60 / 3`) | 93.11% | **89.98%** | 68.30% | 0.7765 | 0.8877 | 0.9595 | **1.62%** | 1.11 bursts (`1.13m`) |
| **Threshold Val-Tuned** | 89.02% | 64.92% | 81.28% | 0.7218 | 0.8877 | 0.9595 | 9.33% | 1.21 bursts (`1.23m`) |
| **Scaled Logistic Regression** | 88.83% | 62.16% | **92.77%** | 0.7444 | 0.9202 | 0.9765 | 12.00% | **1.29 bursts (`1.31m`)** |
| **Random Forest (`120 trees`)** | 94.16% | 81.88% | 85.62% | **0.8371** | 0.9212 | 0.9768 | 4.03% | 1.24 bursts (`1.26m`) |
| **HistGradientBoosting** | **94.31%** | 84.27% | 83.01% | 0.8364 | **0.9239** | **0.9781** | 3.29% | 1.22 bursts (`1.24m`) |

- **Random Forest Confusion Matrix (`test` node `560b`):** `TN=143,231, FP=6,007, FN=4,560, TP=27,150`.
- **Takeaway:** Random Forest delivers the highest F1 (`0.8371`, `+6.06` pts over strict threshold) and lifts recall from `68.30%` to `85.62%` while keeping false alarms low (`4.03%`). HistGradientBoosting reaches highest PR-AUC (`0.9239`) and lowest tree false alarm rate (`3.29%`).

### Auxiliary Category D — Dataset C (`LoED` LoRaWAN CRC-Failure Analysis, `n = 26,588` on `03_08_2020.csv`)
- **Random Forest CRC failure predictor** (`frequency, spreading_factor, bandwidth, rssi, snr, size`): **`PR-AUC = 0.8964`**, **`ROC-AUC = 0.9496`** (`23.66%` CRC fail rate). Clearly separated as auxiliary LoRaWAN link quality modeling.

---

## 3. Category C & D — K-Slayers 17-Node Substation Simulator (10-Second Horizon)

Separated strictly from real-world data (`datasets/link_failure_dataset.csv`, `60` runs, `32,490` rows, `11` unseen test runs `n = 6,840`):
- **Random Forest (`260 trees, d=14`):** Acc `82.19%`, Prec `63.63%`, Rec `52.45%`, **F1 `0.5750`**, **PR-AUC `0.6370`**, **ROC-AUC `0.8218`**, FPR `8.94%`, Mean Lead **`3.96s`** (vs Val-Tuned Threshold `0.5005` F1, `0.5225` PR-AUC, `3.45s` lead).

---

## 4. Technology Differences & Domain-Transfer Constraints (Section 7)

| Dimension | Dataset A (`wisun_traces`) | Dataset C (`LoED`) | K-Slayers Mesh (`ESP32` / Sim) |
|---|---|---|---|
| **PHY / Band** | IEEE 802.15.4g SUN (sub-GHz FSK/OQPSK/OFDM) | LoRaWAN 868 MHz CSS (SF7–SF12) | 2.4 GHz ESP-NOW / Wi-Fi Mesh / Simulated |
| **RSSI Operating Floor** | `-113` to `-88` dBm (CCA floor `-125` dBm) | `-124` to `-64` dBm (negative SNR down to `-24` dB) | `-95` to `-40` dBm |
| **Sampling Interval** | ~61s burst cadence | Irregular (minutes–hours, 1% duty cycle) | 1 Hz (1s ticks) |
| **Topology** | Single-hop star | Multi-gateway passive uplink | Multi-hop self-healing tree/DAG (17 nodes) |

**Transfer Rule (Enforced in `ml/predict.py`):**
1. **Never transfer raw RSSI thresholds across radios:** `-98 dBm` is healthy in IEEE 802.15.4g SUN / LoRaWAN, but near link death in 2.4 GHz ESP32/Wi-Fi.
2. **What transfers across domains:** **Dimensionless / scale-invariant dynamics** — rolling PDR, WMEWMA fast/slow divergence, ETX, Shannon entropy, RSSI EWMA Z-score, and consecutive failure streaks.
3. **Deployment architecture:** `ml/predict.py` strictly gates `domain="substation_10s"` vs `domain="wisun_802154g"` and refuses unsupported domains rather than silently applying mismatched RSSI weights.

---

## 5. Technical Handoff

- **Inference entrypoints:** `ml/predict.py` (`predict_link_degradation(features, domain=...)`) and `ml/predictor.py` (`AdvisoryLinkPredictor`).
- **Artifacts saved (`models/`):** `wisun_rf.joblib`, `wisun_hgb.joblib`, `wisun_lr.joblib`, `wisun_manifest.json` (Dataset A); `random_forest.joblib`, `logistic_regression.joblib`, `threshold_baseline.json`, `model_manifest.json` (Substation 10s).
- **Plots (`results/`):** `wisun_rf_comparison.png`, `pr_curves.png`, `model_comparison.png`, `lead_time_distribution.png`, `feature_importance.png`, `real_hardware_rf_comparison.png`.
