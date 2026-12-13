# K-Slayers Datasets — Source, Provenance & Licence Register

All data sources are strictly categorized to prevent mixing real hardware telemetry with synthetic simulation outputs:

- **Category A:** Real-world measured raw telemetry.
- **Category B:** Derived real-world features and causal window labels.
- **Category C:** Synthetic / simulator-generated telemetry (`K-Slayers` mesh simulator).
- **Category D:** Model predictions and held-out evaluation outputs.

## Registered Datasets

| ID | Dataset Name & Origin | Category | Radio / Domain | Location in Repo | Licence & Citation | Direct 10s ACK Target Suitable? |
|---|---|---|---|---|---|---|
| **A** | **IEEE 802.15.4g Industrial Wireless** (`wine-uoc/wisun_traces`, MDPI *Data* 2020, 5(3), 64) | A (raw) / B (processed) | IEEE 802.15.4g SUN (FSK, OQPSK, OFDM), 110,044 m² industrial warehouse | `datasets/raw/wisun_traces/` (6 nodes, 2,288,070 rows) → `datasets/processed/wisun_processed.csv` | Open research dataset (DOI: `10.3390/data5030064`). Cite Tuset-Peiró et al., *Data* 2020, 5(3), 64. | **Burst-aligned (60s cadence):** Has exact `pkt_number`, `pkt_retry` (0–2), RSSI, CCA RSSI, CCA retries; cannot measure literal 10s window because burst cadence is ~61s. Used for **next-burst (1–3 min) reliability prediction**. |
| **B** | **Wireless Underground Sensor Network** (`UNICLab-Data/WUSN-Dataset`, *npj Wireless Tech* 2026) | Code / Sim only | Underground STM32 + NS-3.33 | Not downloaded (no raw CSV traces in repo) | GitHub (`UNICLab-Data/WUSN-Dataset`), DOI `10.1038/s44459-026-00098-z`. | **No:** Repository contains firmware/NS-3 simulation scripts rather than empirical trace CSVs; soil attenuation physics differs from substation air RF. |
| **C** | **LoED: LoRaWAN at the Edge** (Zenodo `4121430`, DATA '20) | A (raw sample) | Urban 868 MHz LoRaWAN passive gateways | `datasets/raw/loed_sample/` (326,870 frames across 6 sample days) | **CC-BY-4.0**. Cite Bhatia et al., *Proc. DATA '20*, 2020. | **Auxiliary only:** Passive gateway sniffer lacks total TX denominators and ACKs; cannot compute true PDR without fabricating missing packets. |
| **D** | **UVA LoRaWAN Link-Graph Compression** (`olha-bond/lorawan-link-graph-compression`, MDPI *Sensors* 2026) | Code / Summary tables | Urban LoRaWAN gateway coverage | Not downloaded (Zenodo `23199019` / GitHub) | **MIT License**. Cite Osadchyi et al., *Sensors* 2026, 26(20), 6562. | **No:** Contains graph-compression coverage optimization tables, not high-frequency packet/ACK time series. |
| **E1** | **FIT IoT-Lab 24h M3 Testbed** (`SamirSim/Wireless-Link-Quality-Prediction`, MSWiM '25) | A (raw) / B (derived) | IEEE 802.15.4 (72 M3 links, 124,416 windows) | `datasets/external/iotlab_24h/` | Open research repo (`LICENSE` in repo). Cite Si-Mohammed & Théoleyre, *MSWiM* 2025. | **Windowed PRR (<0.60):** Predicts next-window PDR < 0.60 (`1.34%` FPR, `0.9851` F1 with Calibrated RF). |
| **E2** | **Industrial Desalination Plant WSN** (`apanouso/wsn-indfeat-dataset`, FP7 HYDROBIONETS) | A (raw) / B (derived) | IEEE 802.15.4 Contiki OS + RPL (10 nodes, 1,999 windows) | `datasets/external/wsn_indfeat/` | Open academic dataset (`LICENCE` in `datasets/external/wsn_indfeat/LICENCE`). | **Windowed PRR (<0.60):** Next-window PRR < 0.60 (`0.7828` PR-AUC with RF). |
| **S1** | **K-Slayers 17-Node Substation Simulator** (`ml/dataset_generator.py`) | **C (Synthetic Sim)** | Simulated 17-node Substation / Demo / Medium mesh | `datasets/link_failure_dataset.csv` (60 runs, 32,490 rows) | Internal K-Slayers MIT/project code. | **Exact 10s target:** `rolling_5s_PDR < 0.60 OR fail_streak >= 3` over `(t, t+10s]`. |
