# Stage 5–7 — Advisory Integration, Limitations & Real-World Data Plan

## 1. Advisory Inference Interface (`ml/predictor.py`)

- Pure API: `predict_link_failure(link_features, model_name="random_forest")` returning `{failure_probability, prediction, risk_level, available, fallback_used, model_name, reason}`.
- Risk levels: `LOW` (`<0.40`), `MEDIUM` (`0.40–0.69`), `HIGH` (`>=0.70`), or `UNAVAILABLE`.
- Safety guarantees verified in `tests/test_stage3_to_6.py`:
  - Missing/empty features -> `UNAVAILABLE`, zero crash.
  - `NaN`/`Inf`/missing keys -> sanitized or deterministic threshold fallback (`fallback_used=True`).
  - Missing/corrupted model artifact or exception inside `predict_proba` -> safe fallback, simulator continues normally.
  - Legacy `sim/ml_engine.py` and `server.py` dashboard wiring remain untouched until explicit Sharath/Samarth promotion approval.

## 2. Honest Limitations

1. **Simulator-trained evidence only:** All current metrics (`0.4352` LR F1, `0.4839` RF PR-AUC, `~3.85s` lead time) come from our Python wireless mesh simulator, not physical RF hardware.
2. **Sudden unannounced crashes & random drops:** Instant node power-off without prior RSSI/loss ramp has no causal precursor (`F1` moderate; ~55% FN rate overall).
3. **Unmodeled physical-layer signals:** Per-link MAC airtime utilization, exact same-link retry count, and per-link propagation latency are not yet modeled in `sim/radio.py`.
4. **Small test run count:** 6 unseen test runs (1 per family) give solid directional evidence; expand to 30+ test seeds for tighter confidence intervals.

## 3. What Real Data Is Needed & Where/How to Train for Physical ESP32 Deployment

When moving from simulator validation to physical **ESP32 DevKit v1** substation nodes (ESP-NOW / Wi-Fi Mesh / LoRa):

1. **What real telemetry to log per link `(src -> dst)` every 1 second:**
   - **PHY/MAC link signals:** `WiFi.RSSI()` / ESP-NOW `rx_ctrl->rssi` (dBm), noise floor (if driver exposes it), `tx_attempts`, `ack_received` (from `esp_now_send_cb` status `ESP_NOW_SEND_SUCCESS` vs `FAIL`), consecutive `fail_streak`, MAC retransmission count, and link round-trip ACK latency (`micros()` delta).
   - **Node context:** FreeRTOS TX queue depth (`uxQueueMessagesWaiting`), supply voltage / battery ADC (`PIN_VOLT` D34), ambient temperature (`PIN_DHT` D4), and reboot/watchdog flags.
2. **From where to collect it:**
   - **Gateway Serial / MQTT / CSV Telemetry Collector:** Forwarders attach compact link-health summaries (`src, dst, tx, ack, streak, rssi_dbm, queue_len, uptime_ms`) to the Gateway (`ROLE=3`), which logs timestamped CSV lines over USB Serial (`115200` baud) or Wi-Fi/MQTT to a laptop/edge logger.
   - **Controlled physical fault experiments:** Run 15–30 minute sessions covering (a) normal line-of-sight, (b) gradual RF attenuation (walk forwarder behind concrete wall / RF shield box / increase distance), (c) co-channel Wi-Fi interference, and (d) sudden `PIN_KILL` (D14) node power-off.
3. **Where & how to train and deploy:**
   - **Train offline on laptop CPU** (`python -m ml.train` on the collected physical CSVs — takes `<5 seconds` for 20k–100k rows, **no GPU needed**).
   - **Deploy two ways:**
     - **Gateway / Edge Server inference:** Run `ml/predictor.py` (`LogisticRegression` or `RandomForest`) on the gateway host/Raspberry Pi/laptop for live substation monitoring & advisory alerts.
     - **On-device ESP32 inference:** Export `LogisticRegression` weights (12 floats + bias) or a shallow `DecisionTree` to a pure-C header (`<10 µs` on ESP32, zero heap, no TFLite Micro needed).
