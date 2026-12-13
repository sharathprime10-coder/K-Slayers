# Real-World Dataset Audit Report (Datasets A, B, C, D)

**Date:** 2026-12-13  
**Auditor:** Senior ML Engineer (K-Slayers Self-Healing Mesh)  
**Policy:** Every dataset was located and inspected directly via its original source before bulk downloading. No synthetic data is labeled as real-world data.

---

## 1. Summary Selection Verdict

| Dataset | Access Status | Selected for Modeling? | Role in K-Slayers |
|---|---|---|---|
| **A. IEEE 802.15.4g Industrial Wireless** (`wine-uoc/wisun_traces`) | Downloaded 6 physical nodes (`2,288,070` rows, `182.4 MB`) | **YES — Primary Real Dataset** | Next-burst link degradation (`Random Forest`, `HistGB`, `LR` vs `Threshold`) |
| **B. Wireless Underground Sensor Network** (`UNICLab-Data/WUSN-Dataset`) | Inspected via GitHub API (`WUSN-STM32`, `WUSN-NS3.33`, `TCPClient`) | **NO** | Firmware & NS-3 simulator repo; no raw measurement CSVs hosted |
| **C. LoRaWAN at the Edge (LoED)** (`Zenodo 4121430`) | Downloaded `SAMPLE.zip` (`11.6 MB`, `326,870` frames) | **Auxiliary Only** | Real urban LoRaWAN SNR/RSSI/CRC distribution reference; unsuitable for PDR/ACK target |
| **D. UVA LoRaWAN** (`olha-bond/lorawan-link-graph-compression`) | Inspected via GitHub & Zenodo (`23199019`) | **NO** | Graph-compression tables (`paper_results/`), not per-packet link-failure telemetry |

---

## 2. Detailed Dataset Inspections

### Dataset A — IEEE 802.15.4g Industrial Wireless (`wine-uoc/wisun_traces`, MDPI *Data* 2020, 5(3), 64)
- **Original Files:** 11 node CSVs (`data_*.csv`, ~28–33 MB each) at `https://github.com/wine-uoc/wisun_traces` (`DOI: 10.3390/data5030064`).
- **Downloaded Subset (`datasets/raw/wisun_traces/`):** 6 nodes (`5563`, `5599`, `55ad`, `55dd`, `560b`, `5632`) totaling **`2,288,070` rows** across **`2019-07-31 00:00:20` to `2019-11-10 23:59:54`** (103 days).
- **Exact Columns Inspected:**
  `day, hour, pkt_number, pkt_retry (0,1,2), fsk_rssi, fsk_cca_rssi, fsk_cca_retries, oqpsk_rssi, oqpsk_cca_rssi, oqpsk_cca_retries, ofdm_rssi, ofdm_cca_rssi, ofdm_cca_retries`
- **Sampling Frequency:** 1 burst every **61.0s median** (`62.0s` p95); each burst attempts `pkt_retry = 0, 1, 2` across 3 PHY modulations (`FSK`, `OQPSK`, `OFDM`).
- **Data Quality & Missingness Observed:**
  - Missing RSSI (`NaN`) represents unreceived packet attempts (`FSK` miss `1.8%–10.4%`, `OQPSK` `5.3%–17.2%`, `OFDM` `8.9%–39.0%`).
  - `fsk_cca_rssi` reached **`+64.0 dBm`** in raw logs (corrupted CCA SPI readings); requires filtering `cca_rssi < -30 dBm` (confirmed in authors' `04_cca.ipynb`).
  - Completely missed bursts across all 3 modulations skip `pkt_number` (`~65,200` unique `pkt_number`s observed per node out of ~148k minutes).
- **Limitations & Target Alignment:**
  - Single-hop industrial warehouse star topology (no multi-hop forwarding buffers or explicit ACKs).
  - **60-second burst cadence** cannot directly observe a 10-second horizon (`t + 10s`). Therefore, we define a **burst-aligned target** (`next_3burst_unreliable`: rolling 5-burst PDR `< 0.60` or `consec_failed_attempts >= 3` within the next 3 bursts, ~3 min) without fabricating 10s timestamps.

### Dataset B — Wireless Underground Sensor Network (`UNICLab-Data/WUSN-Dataset`, *npj Wireless Tech* 2026)
- **Inspected Structure:** `TCPClient/` (Python UI/client), `WUSN-NS3.33/` (`runsim.cc`), `WUSN-STM32/` (`Core/` firmware).
- **Verdict:** No empirical measurement trace CSVs exist in the repository; additionally, underground soil dielectric attenuation differs fundamentally from K-Slayers' above-ground substation wireless mesh.

### Dataset C — LoED: LoRaWAN at the Edge (`Zenodo 4121430`, `CC-BY-4.0`)
- **Downloaded Sample (`datasets/raw/loed_sample/`):** `326,870` frames across 6 daily CSVs (`02_04_2019.csv` .. `03_08_2020.csv`).
- **Exact Columns:** `time, device_address, physical_payload, gateway, crc_status, frequency, spreading_factor, bandwidth, code_rate, rssi, snr, size, mtype, fcnt, fport`.
- **Quality & Ranges (`02_04_2019.csv`):** `rssi` `-124` to `-64` dBm; `snr` `-24.2` to `+15.0` dB; `35,218` null `physical_payload`, `36` null `fport`.
- **Why Unsuitable for Direct Target:** Passive LoRaWAN gateway sniffers lack total device transmission counts and ACKs, and irregular multi-minute LoRaWAN intervals cannot compute a causal `rolling_5s_PDR < 0.60` without fabricating denominators. Retained as auxiliary LoRaWAN reference only.

### Dataset D — UVA LoRaWAN Link-Graph Compression (`olha-bond/lorawan-link-graph-compression`, `MIT`)
- **Inspected Structure:** `paper_results/` contains 20+ optimization/coverage comparison CSVs and `src/lgc/` dynamic-program graph selectors, not time-series packet/ACK traces. Not selected.
