# K-Slayers — Self-Healing Substation Mesh & Predictive Link-Failure ML

Unified project workspace for the K-Slayers Self-Healing Wireless Mesh Simulator, ESP32/Wokwi hardware definitions, live operations dashboard, MCP server, and predictive link-failure ML pipeline.

## Leadership & Roles
- **ML Lead:** Sharath
- **Overall Architecture & Integration Lead:** Samarth
- **Coordination & Architecture Supervision:** Antigravity Coordinator
- **Team Contracts:** Shrish (`sim/radio.py`), Samarth (`sim/packet.py`), Sharath (`sim/node.py`), Shreyas (`sim/metrics.py`)

## Locked Simulator Contracts
```python
radio.send(src, dst, packet) -> bool   # True if ACKed
node.on_receive(packet)
node.on_link_failed(neighbour_id)
metrics.log(time, event, node_id)
```

## Core Algorithms & Flowcharts

### 1. Self-Healing Routing, Failure Detection, Buffering & Replay (`sim/node.py`, `sim/radio.py`)

```mermaid
flowchart TD
    A["Sensor / Forwarder sends DATA packet"] --> B{"radio.send(node, parent, pkt) ACKed?"}
    B -- "Yes (True)" --> C["Reset neighbor_failures[parent] = 0; forward upstream"]
    C --> D{"Reached Gateway (GW)?"}
    D -- "Yes" --> E["Log PKT_DELIVERED (hops, latency)"]
    D -- "No" --> F["Next-hop node.on_receive -> forward_packet()"]

    B -- "No (False)" --> G["Increment link.fail_streak; log LINK_FAIL; node.on_link_failed(parent)"]
    G --> H{"neighbor_failures[parent] >= fail_threshold (2)?"}
    H -- "Yes" --> I["Set state = DEGRADED; blacklist parent 6.0s; select_best_parent()"]
    H -- "No" --> J["Retry once via select_best_parent() alternate"]
    I --> J

    J --> K{"Alternate parent TX ACKed?"}
    K -- "Yes" --> L["Log REROUTE / REJOIN; deliver via alternate"]
    K -- "No" --> M{"Local buffer < maxlen (32)?"}
    M -- "Yes" --> N["Enqueue pkt in self.buffer; state = BUFFERING; log PKT_BUFFERED"]
    M -- "No" --> O["Drop packet; log PKT_DROPPED (buffer_full)"]

    N --> P["On recovery / next tick: flush_buffer() replays queued pkts (PKT_REPLAYED)"]
    Q["Guardian patrol detects dead neighbor"] --> R["Log GUARDIAN_ALERT; blacklist failed_node 8.0s; trigger reroute"]
```

### 2. Advisory ML Link-Failure Prediction & Threshold Fallback (`ml/predictor.py`, `ml/features.py`)

```mermaid
flowchart TD
    S["select_best_parent() in ml_assisted mode"] --> T["extract_link_features(link, min_tx_5s=2)"]
    T --> U{"At least 2 TXs in last 5s?"}
    U -- "No" --> V["Return risk = 0.0 (no ML route bias)"]
    U -- "Yes" --> W{"Model loaded & >= 3 finite features?"}
    W -- "Yes" --> X["Random Forest predict_proba(X)[1] (10s failure prob)"]
    X --> Y{"Output finite?"}
    Y -- "Yes" --> Z["Record inference_count & latest_probability"]
    Y -- "No / Exception" --> FB["_deterministic_threshold_fallback(): PDR < 0.60 or fail_streak >= 3"]
    W -- "No" --> FB
    FB --> FC["Record fallback_count & fallback_reason (returns 0.85 HIGH or 0.10 LOW)"]
    Z --> AD{"prob >= medium_cutoff (0.40)?"}
    FC --> AD
    AD -- "Yes" --> PE["Apply advisory bias: ml_penalty = prob * 2.0 (ACK/timeout stays authoritative)"]
    AD -- "No" --> NP["ml_penalty = 0.0 (no bias)"]
```

## Directory Layout
- `sim/` — Core mesh simulation engine (`packet.py`, `radio.py`, `node.py`, `metrics.py`, `engine.py`, `ml_engine.py` [legacy])
- `ml/` — Canonical Stage 2 causal features and simulator-based 10-second labeled dataset (`features.py`, `dataset_generator.py`)
- `src/` — Preserved prototype; `src/train.py` uses synthetic samples and proxy features, so it is not valid for the approved prediction objective or performance claims
- `datasets/` — Generated scenario/run-grouped datasets and split manifests
- `models/` — Trained artifacts (Stage 3+)
- `tests/` — Contract, feature, leakage, and dataset QA tests (`pytest`)
- `docs/` — Architecture and stage documentation (`01_ml_architecture.md`, `02_dataset_generation.md`)
- `hardware/` — Wokwi/ESP32 schematics and `node_test.ino`
- `static/`, `server.py`, `mcp_server.py` — Dashboard UI, FastAPI backend, and MCP server

## Quick Commands
```powershell
# Run unit & dataset QA tests
python -m pytest tests/ -v

# Start live dashboard & FastAPI WebSocket backend
python server.py
```

## Dashboard prototype safety

The dashboard is an unauthenticated prototype and displays simulated readings,
not telemetry from physical equipment. `python server.py` binds to
`127.0.0.1`, so it is intended for a local demo only. Do not bind it to
`0.0.0.0`, forward the port, or place it behind a public proxy. A network
deployment must add authentication, HTTPS, and an explicit host allowlist
before it is exposed to other users. Local same-origin checks are not a
replacement for authentication.

Read `ML_HANDOFF.md`, `TASK_BOARD.md`, and `ML_PROGRESS.md` before starting any task. `sim/ml_engine.py` remains a legacy path until the new held-out predictor is validated and approved.
