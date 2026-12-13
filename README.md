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

Read `ML_HANDOFF.md`, `TASK_BOARD.md`, and `ML_PROGRESS.md` before starting any task. `sim/ml_engine.py` remains a legacy path until the new held-out predictor is validated and approved.
