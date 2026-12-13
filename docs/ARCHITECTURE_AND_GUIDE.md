# K-Slayers — Self-Healing IoT Mesh & TinyML Architecture Guide

## 1. Quick Start (Zero GPU, Zero npm Build)

```powershell
cd "c:\Users\Sharath Chandra S\OneDrive\Desktop\K-Slayers"
python server.py
```
Open **http://127.0.0.1:8000** in your browser.

---

## 2. The 4 Locked Interface Contracts (Do Not Rename)

Every module in `sim/` implements the exact team contract agreed before coding:

| Contract | File | Owner |
|---|---|---|
| `radio.send(src, dst, packet) -> True if ACKed` | `sim/radio.py` | Shrish |
| `node.on_receive(packet)` | `sim/node.py` | Sharath |
| `node.on_link_failed(neighbour_id)` | `sim/node.py` | Sharath |
| `metrics.log(time, event, node_id)` | `sim/metrics.py` | Shreyas |
| Packet schemas (matches ESP32 sensors) | `sim/packet.py` | Samarth |

---

## 3. Senior AI Engineer Verdict: PyTorch vs scikit-learn vs TinyML (No GPU)

For **5 tabular link features** (`rssi_norm`, `loss_rate`, `fail_streak_norm`, `min_battery_deficit`, `hop_diff_norm`) targeting **ESP32 DevKit v1** in a **20-hour hackathon**:

1. **Skip PyTorch** — Overkill for low-dimensional tabular telemetry. Adds heavy runtime, slow debugging, and higher overfitting risk with zero accuracy benefit over linear/tree models here. Only use PyTorch for raw audio, vision, or spectrogram CNNs.
2. **Simple Threshold Baseline (Mandatory First)** — `loss >= 0.40 OR fail_streak >= 2`. Zero heap, deterministic, explainable. This is the bar ML *must* beat by **9:30 AM**.
3. **scikit-learn `SGDClassifier(loss="log_loss")` with `partial_fit()`** — True **CPU-only online learning** (`<1 ms/tick`, zero GPU). Continuously updates link failure risk from live simulator outcomes in `sim/ml_engine.py`.
4. **scikit-learn `DecisionTreeClassifier(max_depth=4)`** — Fast, interpretable benchmark that maps directly to nested C `if/else` rules.
5. **TinyML Pure-C Header (`tinyml_model.h`)** — Generated from the trained `SGDClassifier` weights. Runs in **`<5 µs`** on ESP32 DevKit v1 with **0 KB heap** and **no TensorFlow Lite Micro dependency** (~120 KB flash saved). Click **ML & TinyML Lab → Download .h** to get it.
6. **Optional later:** `river` (if you want ADWIN/DDM concept-drift detection on streaming RF data). Not needed to win the 20h build.

---

## 4. Connecting the Unified MCP Server (`mcp_server.py`)

`mcp_server.py` uses `FastMCP` (`mcp` Python SDK) so your AI assistant can drive **simulation, failure injection, benchmarking, online ML training, and TinyML export** from one place.

Add to your MCP config (Antigravity, Claude Desktop, or Cursor):

```json
{
  "mcpServers": {
    "kslayers-mesh-sim": {
      "command": "python",
      "args": ["c:/Users/Sharath Chandra S/OneDrive/Desktop/K-Slayers/mcp_server.py"]
    }
  }
}
```

### Exposed MCP Tools
- `sim_status` — Live metrics, topology health, and ML cut-off report
- `sim_load_topology(topology, seed)` — `demo` (10), `medium` (24), `scale60`, `scale100`
- `sim_step(ticks, mode)` — Advance simulation (`flooding` | `self_healing` | `ml_assisted`)
- `sim_kill_node(node_id)` / `sim_restore_node(node_id)` — Live failure injection & rejoin
- `sim_run_benchmark(ticks)` — Deterministic 3-way head-to-head comparison
- `ml_train_and_compare()` — CPU-only online ML vs Simple Threshold (9:30 AM rule)
- `ml_export_tinyml_header()` — Pure C ESP32 TinyML header

---

## 5. Phase-Wise Execution Plan (20 Hours)

| Time | Phase / Goal | Team | Verify in Dashboard |
|---|---|---|---|
| **8–9 PM** | Lock wording, repo, 4 contracts, paper run | All | Playbook tab |
| **9–10 PM** | Radio, packets, node states, flooding baseline | Shrish, Samarth, Sharath, Shreyas | `Mode: Flooding` |
| **10–10:30 PM** | Dinner + push 3-line standup | All | `main` runnable |
| **10:30 PM–12 AM** | Readings reach gateway | All | `PDR > 90%` |
| **12–2 AM** | Detect, switch parent, rejoin, buffer — **Kill F1** | Sharath, Shrish | `Scenario: Kill F1` |
| **2–4:30 AM** | Gateway-down, failure injection, metrics | Sharath, Shreyas | `Scenario: GW1 Down` |
| **4:30–7 AM** | Guardians, 50–100 nodes, ML data | Shrish, Samarth | `Scale 60 / Scale 100` |
| **7–7:30 AM** | Breakfast & full sync | All | 3-line standup |
| **7:30–9:30 AM** | Train ML, check **9:30 AM cut-off rule** | All | `ML & TinyML Lab` |
| **9:30 AM–12:30 PM** | Full tests & live view | Shreyas, Shrish | `Run 3-Way Benchmark` |
| **12:30–1 PM** | Lunch | All | `main` runnable |
| **1–2 PM** | Plots & demo script | All | Capture PDR + table |
| **2 PM** | **CODE FREEZE** | All | Tag commit |
| **2–3:30 PM** | Slides, rehearsal, judge Q&A | All | Honest ML ablation |
| **3:30–4 PM** | Buffer & submit | All | Submit |

**Cut-off rules:**
- No rerouting by **2 AM** → drop ML immediately.
- ML doesn't beat Simple Threshold by **9:30 AM** → drop ML and explain why honestly.

**Before every break:** push code + post 3 lines: *what works · what's broken · what's next*.
