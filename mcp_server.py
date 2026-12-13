"""Working MCP server for K-Slayers Self-Healing Mesh Simulator + Online ML.

Connect this MCP server to Antigravity, Claude Desktop, or Cursor so your AI coding
assistant can run simulations, inject failures, evaluate ML vs threshold baseline,
and generate the ESP32 TinyML C header directly in the same workflow.

Run standalone check:
    python mcp_server.py
"""
from __future__ import annotations

import json
from typing import Any, Dict

from mcp.server.fastmcp import FastMCP

from sim.engine import MeshSimulationEngine

mcp = FastMCP("kslayers-mesh-sim")
_engine = MeshSimulationEngine()


@mcp.tool()
def sim_status() -> str:
    """Return current mesh topology, node health summary, metrics, and online ML report."""
    s = _engine.get_state()
    summary = {
        "sim_time": s["sim_time"],
        "mode": s["mode"],
        "topology": s["topology"],
        "alive_nodes": sum(1 for n in s["nodes"] if n["alive"]),
        "total_nodes": len(s["nodes"]),
        "metrics": s["metrics"],
        "ml_evaluation": s["ml"]["evaluation"],
    }
    return json.dumps(summary, indent=2)


@mcp.tool()
def sim_load_topology(topology: str = "demo", seed: int = 42) -> str:
    """Load a mesh topology: 'demo' (10 nodes), 'medium' (24), 'scale60' (60), or 'scale100' (100)."""
    if topology not in ("demo", "medium", "scale60", "scale100"):
        return json.dumps({"error": "Invalid topology. Use demo, medium, scale60, or scale100."})
    _engine.load_topology(topology, seed=seed)
    return sim_status()


@mcp.tool()
def sim_step(ticks: int = 5, mode: str = "") -> str:
    """Advance simulation by N ticks (optionally switching mode: flooding|self_healing|ml_assisted)."""
    if mode in ("flooding", "self_healing", "ml_assisted"):
        _engine.set_mode(mode)
    ticks = max(1, min(100, int(ticks)))
    for _ in range(ticks):
        _engine.step()
    return sim_status()


@mcp.tool()
def sim_kill_node(node_id: str) -> str:
    """Kill a node (e.g. 'F1' or 'GW1') to test failure detection, buffering, and rerouting."""
    ok = _engine.kill_node(node_id)
    if not ok:
        return json.dumps({"ok": False, "error": f"Node {node_id} not found."})
    for _ in range(4):
        _engine.step()
    return sim_status()


@mcp.tool()
def sim_restore_node(node_id: str) -> str:
    """Restore a killed node and step forward so it rejoins and replays buffered readings."""
    ok = _engine.restore_node(node_id)
    if not ok:
        return json.dumps({"ok": False, "error": f"Node {node_id} not found."})
    for _ in range(4):
        _engine.step()
    return sim_status()


@mcp.tool()
def sim_run_benchmark(ticks: int = 35) -> str:
    """Run head-to-head benchmark: flooding vs self_healing vs ml_assisted with F1 kill & recovery."""
    res = _engine.run_benchmark(ticks=max(15, min(120, int(ticks))))
    return json.dumps(res, indent=2)


@mcp.tool()
def ml_train_and_compare() -> str:
    """Train CPU-only scikit-learn online models and compare honestly vs Simple Threshold (9:30 AM rule)."""
    return json.dumps(_engine.ml.train_and_compare(), indent=2)


@mcp.tool()
def ml_export_tinyml_header() -> str:
    """Export the trained online logistic model as a zero-dependency C header for ESP32 DevKit v1."""
    return _engine.ml.export_tinyml_header()


if __name__ == "__main__":
    mcp.run()
