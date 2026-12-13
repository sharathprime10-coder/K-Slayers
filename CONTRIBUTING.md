# Contributing to K-Slayers

## Architecture Rules

1. **Preserve Locked Simulator Contracts**:
   ```python
   radio.send(src, dst, packet) -> bool   # True if ACKed
   node.on_receive(packet)
   node.on_link_failed(neighbour_id)
   metrics.log(time, event, node_id)
   ```
2. **Distributed Self-Healing First**:
   - Do not recalculate routes centrally inside `kill_node()`, `restore_node()`, or `toggle_link()`.
   - Node failure recovery must happen via missed ACKs, `beacon_timeout_s`, and `gw_seq` beacons.
3. **ML Remains Strictly Advisory**:
   - Deterministic ACKs and timeouts remain authoritative.
   - Any ML inference failure or unavailable model must fall back cleanly to threshold risk scoring without crashing the simulation loop.

## Local Development Checks

Run before opening a pull request:

```powershell
python -m pytest tests/ -v --basetemp .pytest-tmp -p no:cacheprovider
cd frontend
npx tsc --noEmit
npm run build
```
