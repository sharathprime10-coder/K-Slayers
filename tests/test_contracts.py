"""Contract, rolling telemetry, and 17-node substation topology tests (Stage 2 QA)."""
from __future__ import annotations

import inspect

from sim.engine import MeshSimulationEngine
from sim.metrics import MetricsCollector
from sim.node import MeshNode, NodeRole
from sim.packet import Packet, PacketType
from sim.radio import Radio


def test_locked_simulator_contracts_signatures() -> None:
    send_params = list(inspect.signature(Radio.send).parameters)
    recv_params = list(inspect.signature(MeshNode.on_receive).parameters)
    fail_params = list(inspect.signature(MeshNode.on_link_failed).parameters)
    log_params = list(inspect.signature(MetricsCollector.log).parameters)

    assert send_params[:4] == ["self", "src", "dst", "packet"]
    assert recv_params[:2] == ["self", "packet"]
    assert fail_params[:2] == ["self", "neighbour_id"]
    assert log_params[:4] == ["self", "time", "event", "node_id"]


def test_substation_17_node_topology_and_scenarios() -> None:
    eng = MeshSimulationEngine()
    eng.load_topology("substation", seed=42)

    assert len(eng.nodes) == 17
    assert eng.nodes["GW"].role == NodeRole.GATEWAY
    assert eng.nodes["F1"].role == NodeRole.GUARDIAN
    assert eng.nodes["F2"].role == NodeRole.GUARDIAN
    assert eng.nodes["F3"].role == NodeRole.FORWARDER
    assert eng.nodes["F4"].role == NodeRole.FORWARDER
    for i in range(1, 13):
        assert eng.nodes[f"S{i}"].role == NodeRole.SENSOR

    # Scenario A: Normal operation reaches gateway
    for _ in range(5):
        eng.step()
    assert eng.metrics.packets_delivered > 0

    # Scenario B: Kill F1 -> F3/sensors reroute via F2
    assert eng.kill_node("F1") is True
    for _ in range(5):
        eng.step()
    assert eng.nodes["F3"].alive
    assert eng.nodes["F3"].parent == "F2"
    assert eng.metrics.reroutes >= 1

    # Scenario C: Gateway offline -> local buffering -> restore replays
    assert eng.kill_node("GW") is True
    for _ in range(4):
        eng.step()
    total_buffered = sum(len(n.buffer) for n in eng.nodes.values())
    assert total_buffered > 0
    assert eng.restore_node("GW") is True
    for _ in range(5):
        eng.step()
    assert eng.metrics.packets_replayed > 0


def test_radio_rolling_telemetry_and_gradual_degradation() -> None:
    eng = MeshSimulationEngine()
    eng.load_topology("substation", seed=11)
    link = eng.radio.get_link("F1", "F3")
    assert link is not None
    initial_rssi = link.rssi

    eng.schedule_link_degradation("F1", "F3", start_tick=3, duration_ticks=6, target_loss=0.80, rssi_drop_dbm=24.0)
    for _ in range(10):
        eng.step()

    assert link.rssi < initial_rssi - 15.0
    assert link.effective_loss >= 0.75
    assert len(link.tx_history) > 0
    stats = link.window_stats(eng.sim_time, window_s=5.0)
    assert stats["tx_count"] >= 0
    if stats["tx_count"] > 0:
        assert 0.0 <= stats["pdr"] <= 1.0


def test_small_mesh_level_by_level_accuracy_and_reroute() -> None:
    eng = MeshSimulationEngine()
    eng.load_topology("small_mesh", seed=42)
    assert len(eng.nodes) == 8
    assert eng.nodes["GW"].hop_to_gw == 0
    assert eng.nodes["F1"].hop_to_gw == 1
    assert eng.nodes["F2"].hop_to_gw == 1
    for i in range(1, 6):
        assert eng.nodes[f"S{i}"].hop_to_gw == 2

    for _ in range(8):
        eng.step()
    assert eng.metrics.pdr >= 90.0

    # Kill F1 -> S1, S2, S3 reroute cleanly to F2 and keep high delivery accuracy
    assert eng.kill_node("F1") is True
    for _ in range(6):
        eng.step()
    for i in range(1, 6):
        assert eng.nodes[f"S{i}"].parent == "F2"
        assert eng.nodes[f"S{i}"].last_reading is not None
    assert eng.metrics.pdr >= 85.0

    # Sever both guardian links to S1 -> S1 heals peer-to-peer through S2
    eng.toggle_link("S1", "F1", action="sever")
    eng.toggle_link("S1", "F2", action="sever")
    for _ in range(5):
        eng.step()
    assert eng.nodes["S1"].parent in ("S2", "S5")
    assert eng.nodes["S1"].hop_to_gw < 99


def test_espnow_mesh_5_node_loop_and_peer_reroute() -> None:
    eng = MeshSimulationEngine()
    eng.load_topology("espnow_mesh", seed=42)
    assert len(eng.nodes) == 5
    for a, b in (("GW", "S1"), ("GW", "S2"), ("S1", "S2"), ("S1", "S3"), ("S2", "S4"), ("S3", "S4"), ("S1", "S4"), ("S2", "S3")):
        assert eng.radio.get_link(a, b) is not None

    for _ in range(6):
        eng.step()
    assert eng.metrics.packets_delivered > 0

    # Lose S1 direct uplink to GW -> S1 self-heals peer-to-peer through S2
    eng.toggle_link("GW", "S1", action="sever")
    for _ in range(6):
        eng.step()
    assert eng.nodes["S1"].parent == "S2"
    assert eng.nodes["S1"].hop_to_gw == 2


def test_guardian_detects_failure_via_missed_beacon_timeout() -> None:
    eng = MeshSimulationEngine()
    eng.load_topology("small_mesh", seed=42)
    # Suppress beacons briefly by killing F1; F2 must wait for missed-beacon timeout (not instant tick 1)
    assert eng.kill_node("F1") is True
    eng.step()
    assert eng.metrics.guardian_alerts == 0
    for _ in range(5):
        eng.step()
    alerts = [e for e in eng.metrics.events if e.event == "GUARDIAN_ALERT" and e.detail.get("detected") == "F1"]
    assert len(alerts) >= 1
    assert alerts[0].detail.get("reason") == "beacon_timeout"


def test_gateway_down_has_no_routing_loops_and_recovers_via_gw_seq() -> None:
    eng = MeshSimulationEngine()
    eng.load_topology("substation", seed=42)
    for _ in range(4):
        eng.step()

    assert eng.kill_node("GW") is True
    for _ in range(6):
        eng.step()

    # Check zero cycles in parent pointers across all alive nodes
    for nid, node in eng.nodes.items():
        if not node.alive or node.role == NodeRole.GATEWAY:
            continue
        seen = {nid}
        cur = node.parent
        while cur is not None:
            assert cur not in seen, f"Routing loop detected involving {nid} -> {cur}"
            seen.add(cur)
            cur = eng.nodes[cur].parent if cur in eng.nodes else None

    assert eng.restore_node("GW") is True
    before_replayed = eng.metrics.packets_replayed
    for _ in range(6):
        eng.step()
    assert eng.metrics.packets_replayed > before_replayed
    assert eng.nodes["GW"].gw_seq >= 2


def test_anomaly_alerts_replay_from_front_of_buffer() -> None:
    eng = MeshSimulationEngine()
    eng.load_topology("small_mesh", seed=42)
    f1 = eng.nodes["F1"]
    assert eng.kill_node("GW") is True

    routine = Packet(pkt_id="R-1", pkt_type=PacketType.DATA, src="S1", dst="F1", origin="S1", seq=1, is_alert=False)
    alert = Packet(pkt_id="A-1", pkt_type=PacketType.DATA, src="S1", dst="F1", origin="S1", seq=2, is_alert=True)
    f1.forward_packet(routine, sim_time=1.0)
    f1.forward_packet(alert, sim_time=2.0)

    assert len(f1.buffer) == 2
    assert f1.buffer[0].pkt_id == "A-1"
    assert f1.buffer[1].pkt_id == "R-1"
