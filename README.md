# K-Slayers — Self-Healing Substation Mesh & Predictive Link-Failure ML

[![CI Pipeline](https://github.com/sharathprime10-coder/K-Slayers/actions/workflows/ci.yml/badge.svg)](https://github.com/sharathprime10-coder/K-Slayers/actions/workflows/ci.yml)

K-Slayers is a distributed self-healing wireless substation monitoring system built with a **React 19 + TypeScript + Vite** operations console, a **FastAPI** real-time WebSocket backend, a **DSDV sequence-numbered mesh engine**, **Model Context Protocol (MCP)** integration, and a **Random Forest** predictive link-failure advisor.

## Architecture

K-Slayers separates deterministic wireless fault recovery from advisory machine learning so that packet routing never depends on ML availability while operators gain early warning on degrading RF links.

```mermaid
flowchart TB
    subgraph UI["Frontend · TypeScript + React 19 + Vite"]
        OPS["Operations Console (Schematic Mesh, Inspector, Events)"]
        EVAL["ML & Benchmark View (Stage 4 + Real Hardware)"]
        PLAY["Playbook & MCP Bridge Panel"]
    end

    subgraph API["Control Plane · Python + FastAPI"]
        HTTP["REST API & Auth Guard (/api/state, /api/scenario, /api/ml/rf-status)"]
        WS["Live WebSocket Stream (/ws)"]
        MCP["MCP Server Bridge (mcp_server.py)"]
    end

    subgraph CORE["Distributed Mesh & ML Engine"]
        SIM["Mesh Engine (sim/engine.py, node.py, radio.py, packet.py)"]
        RF["Advisory Predictor (ml/predictor.py · Random Forest + Threshold Fallback)"]
        HW["ESP32 / Wokwi Sketches (hardware/)"]
    end

    OPS <-->|"REST + WS"| HTTP
    OPS <-->|"Real-time Telemetry"| WS
    EVAL --> HTTP
    PLAY --> MCP
    HTTP --> SIM
    MCP --> SIM
    SIM -->|"Rolling 5s Causal Features (min_tx >= 2)"| RF
    RF -.->|"Advisory Risk Bias (ACK/Timeout Authoritative)"| SIM
    SIM -.->|"Target Hardware Wiring"| HW
```

## Core Algorithms & Flowcharts

### 1. Distributed Self-Healing, `gw_seq` Loop Freedom & Alert-First Replay

```mermaid
flowchart TD
    A["Sensor / Forwarder sends DATA (is_alert flagged on anomaly)"] --> B{"radio.send(src, parent, pkt) ACKed?"}
    B -- "Yes (True)" --> C["Reset neighbor_failures[parent] = 0"]
    C --> D{"At Gateway (GW)?"}
    D -- "Yes" --> E["Log PKT_DELIVERED (hops, latency)"]
    D -- "No" --> F["Next hop node.on_receive -> forward_packet()"]

    B -- "No (False)" --> G["Increment fail_streak; node.on_link_failed(parent)"]
    G --> H{"neighbor_failures >= 2?"}
    H -- "Yes" --> I["State = DEGRADED; blacklist parent 6s; poison hop = 99"]
    H -- "No" --> J["Retry once via select_best_parent()"]
    I --> J

    J --> K{"Valid fresher gw_seq or lower hop neighbor?"}
    K -- "Yes & ACKed" --> L["Log REROUTE / REJOIN without routing loops"]
    K -- "No / GW Unreachable" --> M{"pkt.is_alert?"}
    M -- "Yes" --> N["Insert at FRONT of self.buffer (preempt tail routine if full)"]
    M -- "No" --> O["Append to BACK of self.buffer"]

    N --> P["On recovery beacon (higher gw_seq): flush_buffer() replays alerts FIRST"]
    O --> P
    Q["Guardian missed-beacon timer (sim_time - last_heard >= 6.0s)"] --> R["Emit GUARDIAN_ALERT (beacon_timeout); broadcast to peers"]
```

### 2. Advisory ML Link-Failure Prediction & Safe Fallback

```mermaid
flowchart TD
    S["select_best_parent() in ml_assisted mode"] --> T["extract_link_features(link, min_tx_5s=2)"]
    T --> U{"At least 2 TXs in rolling 5s window?"}
    U -- "No" --> V["Return risk = 0.0 (no ML route bias)"]
    U -- "Yes" --> W{"Random Forest loaded & >= 3 finite features?"}
    W -- "Yes" --> X["Random Forest predict_proba(X)[1] (10s failure risk)"]
    X --> Y{"Finite probability?"}
    Y -- "Yes" --> Z["Record inference_count & latest_probability (/api/ml/rf-status)"]
    Y -- "No / Exception" --> FB["_deterministic_threshold_fallback(): PDR < 0.60 or fail_streak >= 3"]
    W -- "No" --> FB
    FB --> FC["Record fallback_count & fallback_reason (0.85 HIGH / 0.10 LOW)"]
    Z --> AD{"prob >= 0.40?"}
    FC --> AD
    AD -- "Yes" --> PE["Apply advisory bias: ml_penalty = prob * 2.0"]
    AD -- "No" --> NP["ml_penalty = 0.0"]
```

## Verified Benchmarks

- **10-Seed 17-Node Substation Stress Benchmark** (`$env:PYTHONPATH="."; python benchmark_substation.py` — `F1` failure + `GW` outage & recovery):
  - **Flooding**: `88.33%` PDR · `18,300.6` avg TX (`47.96x` TX/delivery) · `10,512.3` duplicate packets
  - **Self-Healing**: **`97.78%` PDR** · **`1,324.5` avg TX (`3.14x` TX/delivery)** · `0.0` duplicate packets
  - **ML-Assisted (`stage5_rf`)**: **`97.78%` PDR** · **`1,324.3` avg TX (`3.14x` TX/delivery)** · **13.82× fewer transmissions than flooding**
- **Offline & Real Hardware ML Evaluation**:
  - Held-out simulator test runs (`results/stage4_evaluation.json`): Random Forest **0.5750 F1** (`0.6370` PR-AUC, `3.96s` mean lead time) vs `0.5005` F1 for validation-tuned threshold.
  - FIT IoT-Lab 24h hardware testbed (`results/real_hardware_rf_evaluation.json`): calibrated Random Forest **0.9851 F1** (`0.9981` PR-AUC).

## Repository Structure

```text
K-Slayers/
├── .github/workflows/ci.yml   # Automated pytest + TypeScript CI pipeline
├── frontend/                  # TypeScript + React 19 + Vite operations dashboard
├── static/                    # Compiled frontend bundle served by FastAPI
├── sim/                       # Distributed mesh simulator (engine, node, radio, packet, metrics)
├── ml/                        # Causal 5s feature extraction, Random Forest trainer & predictor
├── models/                    # Trained RF & Logistic Regression artifacts + manifests
├── datasets/                  # Scenario-grouped simulator & benchmark datasets
├── results/                   # Stage 4 & real-hardware JSON reports and plots
├── hardware/                  # ESP32 / Wokwi sketches & wiring schematics
├── docs/                      # Architecture specs, evaluation notes & historical reports
├── archive/                   # Preserved legacy v1 prototype
├── tests/                     # 43 contract, leakage, auth, and integration tests
├── server.py                  # FastAPI + WebSocket operations server (defaults to substation)
├── mcp_server.py              # MCP stdio tool bridge for simulation & ML
└── benchmark_substation.py    # 10-seed substation & gradual link-weakening study script
```

## Quick Start

```powershell
# 1. Install pinned Python dependencies
pip install -r requirements.txt

# 2. Run all 43 tests
python -m pytest tests/ -v --basetemp .pytest-tmp -p no:cacheprovider

# 3. Run the 10-seed substation & gradual-weakening benchmark
$env:PYTHONPATH="."; python benchmark_substation.py

# 4. Launch the dashboard (starts on 17-node substation at http://127.0.0.1:8000)
python server.py
```

To rebuild the **TypeScript + React** frontend after UI changes:

```powershell
cd frontend
npm install
npm run build
```

## Prototype Scope

`server.py` binds to `127.0.0.1` as an unauthenticated local simulation prototype displaying synthetic substation telemetry (`sim/`). See [SECURITY.md](SECURITY.md) before any non-loopback deployment.
