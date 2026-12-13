# Feature Analysis — Measured vs. Derived Signals (Strict Category Separation)

**Pipeline:** `ml/preprocessing.py` (Dataset A: IEEE 802.15.4g `wisun_traces`) & `ml/features.py` (K-Slayers Simulator)

---

## 1. Dataset A Feature Taxonomy (`wisun_traces`, 23 Features)

### Category A / Direct Burst Measurements (`MEASURED_FEATURES`)
| Feature | Source Column(s) | Cleaning Applied | Physical Meaning |
|---|---|---|---|
| `burst_rssi_mean` | `fsk_rssi` / `oqpsk_rssi` / `ofdm_rssi` | Causal `ffill` only when all 3 retries missed | Received signal power (dBm) |
| `burst_rssi_var` | Same | `0.0` for single-RX burst | Short-term multipath fading jitter |
| `burst_cca_noise_mean` | `*_cca_rssi` | Filtered `< -30.0 dBm` (removes `+64 dBm` SPI glitches) | Background RF noise floor (dBm) |
| `burst_snr_mean` | `*_rssi - *_cca_rssi` | Computed from cleaned CCA | Signal-to-Noise Ratio (dB) |
| `burst_cca_retries_mean` | `*_cca_retries` | None | CSMA-CA Clear Channel Assessment backoffs (channel contention proxy) |
| `burst_pkt_retry_mean` | `pkt_retry` (`0,1,2`) | None | MAC-layer retransmission index |
| `burst_pdr` | `rx_ok / attempts` | Clipped `[0, 1]` | Empirical packet delivery ratio inside the 3-attempt burst |
| `inter_burst_s` | `ts.diff()` | Clipped `[1s, 3600s]` | Inter-burst arrival interval (~61s median) |

### Category B / Derived Causal Rolling & Textbook Features (`DERIVED_FEATURES`)
| Feature | Formula / Origin | Top RF Importance (Dataset A) |
|---|---|---|
| `wmewma_pdr_slow` | EWMA $\alpha=0.20$ over `burst_pdr` (Woo et al., SenSys '03) | **`0.2136`** (#1) |
| `rolling_5burst_pdr` | Trailing 5-burst empirical RX / attempts | **`0.1489`** (#2) |
| `rolling_10burst_pdr` | Trailing 10-burst empirical RX / attempts | **`0.1256`** (#3) |
| `rolling_5burst_missed_attempts` | Trailing 5-burst missed attempts count | **`0.1201`** (#4) |
| `etx_5burst` | $1 / \max(0.10, \text{rolling\_5burst\_pdr})$ (De Couto et al., MobiCom '03) | **`0.1086`** (#5) |
| `shannon_entropy_5burst` | Binary entropy $H(p)$ (Baccour et al., TOSN '12) | **`0.0810`** (#6) |
| `wmewma_pdr_fast` | EWMA $\alpha=0.60$ over `burst_pdr` | **`0.0568`** (#7) |
| `consec_failed_attempts` | Causal consecutive dropped attempts streak | `0.0422` (#8) |
| `pdr_trend_5_vs_10`, `rssi_trend_5_vs_10` | Short vs long window divergence | `0.0067` / `0.0046` |
| `rolling_5burst_rssi_mean`, `rolling_5burst_rssi_var`, `rolling_5burst_snr_mean` | Trailing 5-burst RSSI/SNR stats | `0.0047`–`0.0092` |
| `shannon_capacity_proxy` | $\log_2(1 + 10^{\text{SNR}/10})$ | `0.0080` |
| `mod_id` | Modulation index (`0=FSK, 1=OQPSK, 2=OFDM`) | `0.0107` |

**Unusable / Absent Signals Not Fabricated:**
- Explicit queue depth (`buffer_len`) is not present in single-hop `wisun_traces` -> omitted rather than guessed.
- Transmission delay / per-packet RTT is absent -> omitted.
- Channel utilization is represented only via observed `*_cca_retries` (CSMA-CA backoffs), not fabricated airtime percentages.
