"""Simulation engine & topology generator for K-Slayers Self-Healing Mesh."""
from __future__ import annotations

import math
import random
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .metrics import MetricsCollector
from .node import MeshNode, NodeRole
from .radio import Radio
from .ml_engine import OnlineLinkMLEngine


class MeshSimulationEngine:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.metrics = MetricsCollector()
        self.radio = Radio(self.metrics, seed=42, radio_range=260.0)
        self.ml = OnlineLinkMLEngine()
        self.nodes: Dict[str, MeshNode] = {}

        self.mode: str = "self_healing"   # flooding | self_healing | ml_assisted
        self.topology: str = "demo"       # small_mesh | espnow_mesh | demo | substation | medium | scale60 | scale100
        self.ml_backend: str = "legacy_sgd"
        self.advisory_predictor: Any = None
        self.running: bool = True
        self.sim_time: float = 0.0
        self.tick_count: int = 0
        self.tick_interval_s: float = 0.75
        self.active_scenario: Optional[str] = None
        self.link_ramps: List[Dict[str, Any]] = []

        self.load_topology("demo")

    def _add_node(
        self,
        node_id: str,
        role: NodeRole,
        x: float,
        y: float,
        seed: int = 0,
        can_relay: Optional[bool] = None,
    ) -> MeshNode:
        node = MeshNode(
            node_id=node_id,
            role=role,
            x=x,
            y=y,
            radio=self.radio,
            metrics=self.metrics,
            seed=seed,
            can_relay=can_relay,
        )
        if self.ml_backend == "stage5_rf" and self.advisory_predictor is not None:
            node.ml_predict_fn = self.advisory_predictor.simulator_risk_hook
        else:
            node.ml_predict_fn = self.ml.predict_link_risk
        self.nodes[node_id] = node
        self.radio.register_node(node)
        return node

    def load_topology(self, topology: str = "demo", seed: int = 42) -> None:
        with self.lock:
            self.topology = topology
            self.sim_time = 0.0
            self.tick_count = 0
            self.active_scenario = None
            self.nodes.clear()
            self.radio.clear()
            self.metrics.reset()
            self.radio.rng = random.Random(seed)
            self.radio.sim_time = 0.0
            self.radio.global_noise = 0.0
            self.link_ramps.clear()

            if topology == "demo":
                self.radio.radio_range = 285.0
                # Matches the hackathon demo: kill F1 and watch S1/S2/S3 reroute via F2/F3/G1!
                self._add_node("GW1", NodeRole.GATEWAY, 830, 260, seed=1)
                self._add_node("F1", NodeRole.FORWARDER, 580, 145, seed=2)
                self._add_node("F2", NodeRole.FORWARDER, 580, 375, seed=3)
                self._add_node("F3", NodeRole.FORWARDER, 350, 260, seed=4)
                self._add_node("G1", NodeRole.GUARDIAN, 470, 260, seed=5)
                self._add_node("S1", NodeRole.SENSOR, 145, 115, seed=6)
                self._add_node("S2", NodeRole.SENSOR, 120, 260, seed=7)
                self._add_node("S3", NodeRole.SENSOR, 145, 405, seed=8)
                self._add_node("S4", NodeRole.SENSOR, 350, 95, seed=9)
                self._add_node("S5", NodeRole.SENSOR, 350, 425, seed=10)
                self.radio.build_links_from_positions()
            elif topology == "small_mesh":
                # Hackathon-focused 8-node, 3-level mesh with peer loop links for self-healing redundancy:
                # Level 0: GW | Level 1: F1 <-> F2 | Level 2: S1 <-> S2 <-> S3 <-> S4 <-> S5 <-> S1 loop
                self.radio.radio_range = 460.0
                self._add_node("GW", NodeRole.GATEWAY, 480, 80, seed=1)
                self._add_node("F1", NodeRole.GUARDIAN, 300, 235, seed=2)
                self._add_node("F2", NodeRole.GUARDIAN, 660, 235, seed=3)

                for idx, (sid, sx) in enumerate([("S1", 140), ("S2", 310), ("S3", 480), ("S4", 650), ("S5", 820)], start=4):
                    self._add_node(sid, NodeRole.SENSOR, sx, 405, seed=idx, can_relay=True)

                self.radio.add_link("GW", "F1", rssi=-48.0, base_loss=0.01)
                self.radio.add_link("GW", "F2", rssi=-48.0, base_loss=0.01)
                self.radio.add_link("F1", "F2", rssi=-54.0, base_loss=0.01)

                for sid in ("S1", "S2", "S3"):
                    self.radio.add_link(sid, "F1", rssi=-52.0, base_loss=0.01)
                    self.radio.add_link(sid, "F2", rssi=-62.0, base_loss=0.02)
                for sid in ("S4", "S5"):
                    self.radio.add_link(sid, "F2", rssi=-52.0, base_loss=0.01)
                    self.radio.add_link(sid, "F1", rssi=-62.0, base_loss=0.02)

                # Closed peer-to-peer sensor loop (S1 <-> S2 <-> S3 <-> S4 <-> S5 <-> S1)
                for a, b in (("S1", "S2"), ("S2", "S3"), ("S3", "S4"), ("S4", "S5"), ("S5", "S1")):
                    self.radio.add_link(a, b, rssi=-56.0, base_loss=0.01)
            elif topology == "espnow_mesh":
                # 5-node ESP-NOW substation peer loop (GW + S1..S4 full loop + diagonals)
                self.radio.radio_range = 520.0
                self._add_node("GW", NodeRole.GATEWAY, 480, 75, seed=1)
                self._add_node("S1", NodeRole.SENSOR, 260, 210, seed=2, can_relay=True)
                self._add_node("S2", NodeRole.SENSOR, 700, 210, seed=3, can_relay=True)
                self._add_node("S3", NodeRole.SENSOR, 260, 395, seed=4, can_relay=True)
                self._add_node("S4", NodeRole.SENSOR, 700, 395, seed=5, can_relay=True)

                # Direct gateway uplinks
                self.radio.add_link("GW", "S1", rssi=-48.0, base_loss=0.01)
                self.radio.add_link("GW", "S2", rssi=-48.0, base_loss=0.01)
                # Inter-substation square ring loop
                for a, b in (("S1", "S2"), ("S1", "S3"), ("S2", "S4"), ("S3", "S4")):
                    self.radio.add_link(a, b, rssi=-52.0, base_loss=0.01)
                # Diagonal alternate forwarding paths
                for a, b in (("S1", "S4"), ("S2", "S3")):
                    self.radio.add_link(a, b, rssi=-60.0, base_loss=0.02)
            elif topology == "substation":
                # Exact 17-node Substation Monitoring topology from architecture diagram:
                # GW; F1 & F2 (Guardian Nodes); F3 & F4 (Regular Forwarders);
                # Branch 1 (S1-S3), Branch 2 (S4-S6), Branch 3 (S7-S9), Branch 4 (S10-S12).
                self.radio.radio_range = 420.0
                self._add_node("GW", NodeRole.GATEWAY, 480, 55, seed=1)
                self._add_node("F1", NodeRole.GUARDIAN, 300, 145, seed=2)
                self._add_node("F2", NodeRole.GUARDIAN, 660, 145, seed=3)
                self._add_node("F3", NodeRole.FORWARDER, 300, 275, seed=4)
                self._add_node("F4", NodeRole.FORWARDER, 660, 275, seed=5)

                sensor_positions = [
                    ("S1", 95, 425), ("S2", 155, 425), ("S3", 215, 425),
                    ("S4", 310, 425), ("S5", 370, 425), ("S6", 430, 425),
                    ("S7", 530, 425), ("S8", 590, 425), ("S9", 650, 425),
                    ("S10", 745, 425), ("S11", 805, 425), ("S12", 865, 425),
                ]
                for idx, (sid, sx, sy) in enumerate(sensor_positions, start=6):
                    self._add_node(sid, NodeRole.SENSOR, sx, sy, seed=idx)

                # Explicit diagram links (primary + backup cross-links)
                self.radio.add_link("GW", "F1", rssi=-52.0, base_loss=0.02)
                self.radio.add_link("GW", "F2", rssi=-52.0, base_loss=0.02)
                self.radio.add_link("F1", "F3", rssi=-54.0, base_loss=0.02)
                self.radio.add_link("F2", "F4", rssi=-54.0, base_loss=0.02)
                # Alternate cross-links between F1/F2 and F3/F4
                self.radio.add_link("F1", "F4", rssi=-64.0, base_loss=0.04)
                self.radio.add_link("F2", "F3", rssi=-64.0, base_loss=0.04)

                # Branches 1 & 2 -> primary F3, backup F4
                for sid in ("S1", "S2", "S3", "S4", "S5", "S6"):
                    self.radio.add_link(sid, "F3", rssi=-56.0, base_loss=0.02)
                    self.radio.add_link(sid, "F4", rssi=-68.0, base_loss=0.05)

                # Branches 3 & 4 -> primary F4, backup F3
                for sid in ("S7", "S8", "S9", "S10", "S11", "S12"):
                    self.radio.add_link(sid, "F4", rssi=-56.0, base_loss=0.02)
                    self.radio.add_link(sid, "F3", rssi=-68.0, base_loss=0.05)
            else:
                rng = random.Random(seed)
                count = 24 if topology == "medium" else (60 if topology == "scale60" else 100)
                self.radio.radio_range = 225.0 if count <= 24 else (190.0 if count <= 60 else 185.0)
                # Place 2 gateways on the right for redundancy (gateway-down resilience)
                self._add_node("GW1", NodeRole.GATEWAY, 870, 185, seed=1)
                self._add_node("GW2", NodeRole.GATEWAY, 870, 345, seed=2)

                fwd_count = max(4, count // 5)
                grd_count = max(2, count // 14)

                for i in range(1, fwd_count + 1):
                    x = rng.uniform(320, 760)
                    y = rng.uniform(70, 455)
                    self._add_node(f"F{i}", NodeRole.FORWARDER, x, y, seed=10 + i)

                for i in range(1, grd_count + 1):
                    x = rng.uniform(280, 720)
                    y = rng.uniform(90, 435)
                    self._add_node(f"G{i}", NodeRole.GUARDIAN, x, y, seed=100 + i)

                sensor_count = count - 2 - fwd_count - grd_count
                for i in range(1, sensor_count + 1):
                    x = rng.uniform(60, 620)
                    y = rng.uniform(55, 470)
                    self._add_node(f"S{i}", NodeRole.SENSOR, x, y, seed=200 + i)
                self.radio.build_links_from_positions()

            self._converge_routes(rounds=6)
            for node in self.nodes.values():
                if node.alive:
                    node.advertise_route(self.sim_time)

    def _converge_routes(self, rounds: int = 4) -> None:
        """Bootstrap initial t=0 topology neighbor tables (never called on runtime failures)."""
        from collections import deque
        q = deque()
        for node in self.nodes.values():
            node.neighbor_hops.clear()
            node.neighbor_gw_seq.clear()
            node.neighbor_parents.clear()
            if node.alive and node.role == NodeRole.GATEWAY:
                node.hop_to_gw = 0
                node.gw_seq = max(1, node.gw_seq)
                node.min_hop_at_seq = 0
                node.parent = None
                q.append(node.node_id)
            else:
                node.hop_to_gw = 99
                node.min_hop_at_seq = 99

        while q:
            cur_id = q.popleft()
            cur = self.nodes[cur_id]
            for nb_id in self.radio.neighbors(cur_id):
                nb = self.nodes.get(nb_id)
                link = self.radio.get_link(cur_id, nb_id)
                if not nb or not nb.alive or not link or link.severed:
                    continue
                nb.neighbor_hops[cur_id] = cur.hop_to_gw
                nb.neighbor_gw_seq[cur_id] = cur.gw_seq
                nb.neighbor_roles[cur_id] = cur.role.value
                nb.neighbor_can_relay[cur_id] = cur.can_relay
                nb.neighbor_parents[cur_id] = cur.parent
                nb.last_heard[cur_id] = self.sim_time
                if cur.hop_to_gw + 1 < nb.hop_to_gw:
                    nb.hop_to_gw = cur.hop_to_gw + 1
                    nb.gw_seq = cur.gw_seq
                    nb.min_hop_at_seq = nb.hop_to_gw
                    if nb.can_relay:
                        q.append(nb_id)

        for node in self.nodes.values():
            if node.alive and node.role != NodeRole.GATEWAY:
                node.select_best_parent(self.sim_time, mode=self.mode)

    def enable_stage5_rf(self, enabled: bool = True, model_name: str = "random_forest") -> str:
        """Toggle Stage 5 held-out Random Forest advisory predictor safely."""
        with self.lock:
            if enabled:
                try:
                    from ml.predictor import AdvisoryLinkPredictor
                    self.advisory_predictor = AdvisoryLinkPredictor(model_name=model_name)
                    self.ml_backend = "stage5_rf"
                    fn = self.advisory_predictor.simulator_risk_hook
                except Exception:
                    self.ml_backend = "legacy_sgd"
                    fn = self.ml.predict_link_risk
            else:
                self.ml_backend = "legacy_sgd"
                fn = self.ml.predict_link_risk
            for n in self.nodes.values():
                n.ml_predict_fn = fn
            return self.ml_backend

    def set_mode(self, mode: str) -> None:
        if mode not in ("flooding", "self_healing", "ml_assisted"):
            raise ValueError(f"Unknown mode: {mode}")
        with self.lock:
            self.mode = mode
            self.metrics.log(self.sim_time, "MODE_SWITCH", "SYSTEM", mode=mode)

    def set_noise(self, noise: float) -> None:
        with self.lock:
            self.radio.global_noise = max(0.0, min(0.7, float(noise)))

    def kill_node(self, node_id: str) -> bool:
        with self.lock:
            node = self.nodes.get(node_id)
            if not node:
                return False
            # Distributed detection only: missed ACKs + beacon timeout heal routes organically
            node.kill(self.sim_time)
            return True

    def restore_node(self, node_id: str) -> bool:
        with self.lock:
            node = self.nodes.get(node_id)
            if not node:
                return False
            # Node recovers organically on incoming beacons without central route recalculation
            node.restore(self.sim_time)
            return True

    def toggle_link(self, a: str, b: str, action: str = "degrade") -> bool:
        with self.lock:
            link = self.radio.get_link(a, b)
            if not link:
                return False
            if action == "degrade":
                link.degraded = not link.degraded
                if link.degraded:
                    link.severed = False
            elif action == "sever":
                link.severed = not link.severed
            elif action == "heal":
                link.degraded = False
                link.severed = False
                link.fail_streak = 0
            self.metrics.log(self.sim_time, "LINK_INJECT", f"{a}-{b}", action=action, degraded=link.degraded, severed=link.severed)
            return True

    def run_scenario(self, name: str) -> Dict[str, Any]:
        with self.lock:
            self.active_scenario = name
            if name == "kill_f1":
                self.kill_node("F1")
                return {"ok": True, "message": "Killed F1 — watch sensors detect, switch parent & reroute via F2/G1"}
            elif name == "restore_f1":
                self.restore_node("F1")
                return {"ok": True, "message": "Restored F1 — node rejoining mesh & replaying buffered readings"}
            elif name == "gateway_down":
                gw_id = "GW" if "GW" in self.nodes else "GW1"
                self.kill_node(gw_id)
                return {"ok": True, "message": f"{gw_id} downed — nodes buffer packets locally until restored"}
            elif name == "restore_gateway":
                gw_id = "GW" if "GW" in self.nodes else "GW1"
                self.restore_node(gw_id)
                return {"ok": True, "message": f"{gw_id} restored — mesh converging and draining buffered queues"}
            elif name == "storm":
                self.radio.global_noise = 0.28
                self.metrics.log(self.sim_time, "LINK_INJECT", "RF_ENV", action="interference_storm", noise=0.28)
                return {"ok": True, "message": "Injected RF interference storm (+28% global loss)"}
            elif name == "clear_storm":
                self.radio.global_noise = 0.0
                for link in self.radio.links.values():
                    link.degraded = False
                    link.severed = False
                return {"ok": True, "message": "Cleared RF interference & healed all links"}
            return {"ok": False, "message": f"Unknown scenario: {name}"}

    def schedule_link_degradation(
        self,
        a: str,
        b: str,
        start_tick: int,
        duration_ticks: int,
        target_loss: float = 0.72,
        rssi_drop_dbm: float = 26.0,
        recover_tick: Optional[int] = None,
    ) -> bool:
        """Schedule a gradual link degradation (and optional recovery) over simulation ticks."""
        link = self.radio.get_link(a, b)
        if not link:
            return False
        self.link_ramps.append({
            "a": a,
            "b": b,
            "start_tick": int(start_tick),
            "duration_ticks": max(1, int(duration_ticks)),
            "target_loss": max(0.0, min(0.95, float(target_loss))),
            "rssi_drop_dbm": max(0.0, float(rssi_drop_dbm)),
            "recover_tick": int(recover_tick) if recover_tick is not None else None,
        })
        return True

    def _apply_link_ramps(self) -> None:
        for ramp in self.link_ramps:
            link = self.radio.get_link(ramp["a"], ramp["b"])
            if not link:
                continue
            t = self.tick_count
            start = ramp["start_tick"]
            dur = ramp["duration_ticks"]
            rec = ramp["recover_tick"]
            base_rssi = link.base_rssi if link.base_rssi is not None else link.rssi

            if t < start:
                continue
            if rec is not None and t >= rec:
                # Smooth recovery over 4 ticks
                rec_prog = min(1.0, (t - rec + 1) / 4.0)
                factor = 1.0 - rec_prog
            else:
                factor = min(1.0, (t - start + 1) / dur)

            link.extra_loss = round(ramp["target_loss"] * factor, 4)
            link.rssi = round(base_rssi - ramp["rssi_drop_dbm"] * factor, 2)

    def step(self) -> Dict[str, Any]:
        with self.lock:
            self.tick_count += 1
            self.sim_time = round(self.sim_time + 1.0, 2)
            self.radio.sim_time = self.sim_time
            self.radio.prune_traces(max_age=1.6)
            self._apply_link_ramps()

            # Periodic beacons & guardian patrol
            if self.tick_count % 2 == 0:
                for node in self.nodes.values():
                    node.advertise_route(self.sim_time)
            for node in self.nodes.values():
                if node.alive and node.role == NodeRole.GUARDIAN:
                    node.guardian_patrol(self.sim_time)

            # Flush any buffered packets first
            for node in self.nodes.values():
                if node.alive and node.buffer:
                    node.flush_buffer(self.sim_time, max_per_tick=2, mode=self.mode)

            # Generate sensor readings (subsample on large topologies for readability & speed)
            sensors = [n for n in self.nodes.values() if n.alive and n.role == NodeRole.SENSOR]
            if len(sensors) > 16:
                sensors = self.radio.rng.sample(sensors, 12)
            for s in sensors:
                s.send_sensor_data(self.sim_time, mode=self.mode)

            # Online ML learning update from real link outcomes in this tick
            self._feed_online_ml()

            alive_count = sum(1 for n in self.nodes.values() if n.alive)
            self.metrics.snapshot_history(self.sim_time, alive_count, len(self.nodes))
            return self.get_state()

    def _feed_online_ml(self) -> None:
        """Feed observed link telemetry directly into the CPU-only online ML engine."""
        samples = []
        for link in self.radio.links.values():
            n_a = self.nodes.get(link.a)
            n_b = self.nodes.get(link.b)
            if not n_a or not n_b:
                continue
            rssi_norm = max(0.0, min(1.0, (-link.rssi - 40.0) / 55.0))
            loss = link.effective_loss + self.radio.global_noise
            streak = min(1.0, link.fail_streak / 5.0)
            batt_low = 1.0 - (min(n_a.battery_pct, n_b.battery_pct) / 100.0)
            hop_diff = min(1.0, abs((n_a.hop_to_gw if n_a.hop_to_gw < 99 else 6) - (n_b.hop_to_gw if n_b.hop_to_gw < 99 else 6)) / 5.0)
            failed = 1 if (not n_a.alive or not n_b.alive or link.severed or link.degraded or link.fail_streak >= 2 or loss >= 0.40) else 0
            samples.append(([rssi_norm, min(1.0, loss), streak, batt_low, hop_diff], failed))
        if samples:
            self.ml.ingest_batch(samples)

    def run_benchmark(self, ticks: int = 35) -> Dict[str, Any]:
        """Run deterministic head-to-head benchmark: Flooding vs Self-Healing vs ML-Assisted."""
        results = {}
        saved_topo = self.topology
        saved_mode = self.mode
        bench_topo = saved_topo if saved_topo in ("substation", "small_mesh", "espnow_mesh", "demo") else "substation"
        for test_mode in ("flooding", "self_healing", "ml_assisted"):
            bench = MeshSimulationEngine()
            bench.ml = self.ml
            bench.load_topology(bench_topo, seed=77)
            if test_mode == "ml_assisted":
                bench.enable_stage5_rf(True, model_name="random_forest")
            bench.set_mode(test_mode)
            fault_node = "F1" if "F1" in bench.nodes else ("S1" if "S1" in bench.nodes else None)
            if "F1" in bench.nodes and "F3" in bench.nodes:
                bench.schedule_link_degradation("F1", "F3", start_tick=3, duration_ticks=5, target_loss=0.65, rssi_drop_dbm=20.0, recover_tick=24)
            elif "S2" in bench.nodes and "F2" in bench.nodes:
                bench.schedule_link_degradation("S2", "F2", start_tick=3, duration_ticks=5, target_loss=0.65, rssi_drop_dbm=20.0, recover_tick=24)
            for t in range(ticks):
                if t == 10 and fault_node:
                    bench.kill_node(fault_node)
                if t == 24 and fault_node:
                    bench.restore_node(fault_node)
                bench.step()
            results[test_mode] = bench.metrics.summary()
        return {"topology": bench_topo, "previous_mode": saved_mode, "ticks": ticks, "comparison": results}

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            if self.ml_backend == "stage5_rf" and self.advisory_predictor is not None:
                adv_available = self.advisory_predictor.model is not None
                adv_model = self.advisory_predictor.model_name
                adv_err = self.advisory_predictor.load_error
            else:
                adv_available = bool(self.ml.sgd_initialized)
                adv_model = "legacy_sgd"
                adv_err = None if adv_available else "sgd_uninitialized"

            fallback_count = sum(1 for e in self.metrics.events if e.event == "ML_PREDICTION_FALLBACK")
            return {
                "sim_time": self.sim_time,
                "tick": self.tick_count,
                "running": self.running,
                "mode": self.mode,
                "ml_backend": self.ml_backend,
                "ml_advisory": {
                    "enabled": self.mode == "ml_assisted",
                    "backend": self.ml_backend,
                    "model_name": adv_model,
                    "model_available": adv_available,
                    "load_error": adv_err,
                    "fallback_count": fallback_count,
                    "authoritative_detection": "ACK/timeout (on_link_failed)",
                },
                "topology": self.topology,
                "global_noise": round(self.radio.global_noise, 2),
                "active_scenario": self.active_scenario,
                "nodes": [n.to_dict() for n in self.nodes.values()],
                "links": self.radio.export_links(),
                "in_flight": list(self.radio.in_flight[-45:]),
                "metrics": self.metrics.summary(),
                "history": list(self.metrics.history)[-60:],
                "events": self.metrics.recent_events(120),
                "ml": self.ml.status(),
            }
