"""Node state machine & self-healing logic (Owner: Sharath).

Implements the agreed team contracts:
    node.on_receive(packet)
    node.on_link_failed(neighbour_id)
"""
from __future__ import annotations

from collections import deque
from enum import Enum
import math
import random
from typing import Any, Deque, Dict, List, Optional, Set

from .packet import Packet, PacketType, SensorReading
from .metrics import MetricsCollector
from .radio import threshold_link_failure_risk


class NodeRole(str, Enum):
    GATEWAY = "gateway"
    FORWARDER = "forwarder"
    SENSOR = "sensor"
    GUARDIAN = "guardian"


class NodeState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    RECOVERING = "RECOVERING"
    BUFFERING = "BUFFERING"
    ISOLATED = "ISOLATED"
    DEAD = "DEAD"


class MeshNode:
    """Self-healing IoT mesh node with buffering, parent switching, rejoin & guardian watch."""

    def __init__(
        self,
        node_id: str,
        role: NodeRole,
        x: float,
        y: float,
        radio: Any,
        metrics: MetricsCollector,
        buffer_capacity: int = 32,
        fail_threshold: int = 2,
        seed: int = 0,
        can_relay: Optional[bool] = None,
    ) -> None:
        self.node_id = node_id
        self.role = role
        self.can_relay: bool = (
            role in (NodeRole.FORWARDER, NodeRole.GUARDIAN)
            if can_relay is None
            else bool(can_relay)
        )
        self.x = x
        self.y = y
        self.radio = radio
        self.metrics = metrics
        self.rng = random.Random(seed)

        self.alive: bool = True
        self.state: NodeState = NodeState.HEALTHY
        self.battery_pct: float = 100.0 if role == NodeRole.GATEWAY else round(self.rng.uniform(72.0, 99.0), 1)
        self.parent: Optional[str] = None
        self.hop_to_gw: int = 0 if role == NodeRole.GATEWAY else 99
        self.gateway_id: Optional[str] = node_id if role == NodeRole.GATEWAY else None

        self.fail_threshold = fail_threshold
        self.neighbor_failures: Dict[str, int] = {}
        self.neighbor_scores: Dict[str, float] = {}
        self.neighbor_hops: Dict[str, int] = {}
        self.blacklist_until: Dict[str, float] = {}
        self.last_heard: Dict[str, float] = {}
        self.alerted_silent: Set[str] = set()
        self.beacon_timeout_s: float = 3.5
        self.seen_flood_ids: Deque[str] = deque(maxlen=250)

        self.buffer: Deque[Packet] = deque(maxlen=buffer_capacity)
        self.seq: int = 0
        self.delivered_count: int = 0
        self.forwarded_count: int = 0
        self.dropped_count: int = 0
        self.reroute_count: int = 0
        self.last_reading: Optional[SensorReading] = None
        self.last_ack_time: float = 0.0
        self.temp_trend: float = 26.0 + self.rng.uniform(-2.0, 3.0)

        # ML hook (optional callback set by engine when ML predictor is active)
        self.ml_risk_score: float = 0.0
        self.ml_predict_fn = None

    def kill(self, sim_time: float) -> None:
        if not self.alive:
            return
        self.alive = False
        self.state = NodeState.DEAD
        self.parent = None
        self.hop_to_gw = 99
        event = "GATEWAY_DOWN" if self.role == NodeRole.GATEWAY else "NODE_KILL"
        self.metrics.log(sim_time, event, self.node_id, role=self.role.value)

    def restore(self, sim_time: float) -> None:
        if self.alive:
            return
        self.alive = True
        self.state = NodeState.RECOVERING if self.role != NodeRole.GATEWAY else NodeState.HEALTHY
        self.neighbor_failures.clear()
        self.blacklist_until.clear()
        self.alerted_silent.clear()
        self.last_heard.clear()
        self.hop_to_gw = 0 if self.role == NodeRole.GATEWAY else 99
        self.metrics.log(sim_time, "REJOIN", self.node_id, role=self.role.value)

    def generate_reading(self, anomaly: bool = False) -> SensorReading:
        self.temp_trend += self.rng.uniform(-0.35, 0.4)
        self.temp_trend = max(18.0, min(42.0, self.temp_trend))
        temp = self.temp_trend + (12.0 if anomaly else 0.0)
        vib = 1 if (anomaly or self.rng.random() < 0.04) else 0
        volt = max(2.9, round(3.3 + (self.battery_pct / 100.0) * 0.9 - (0.6 if anomaly else 0.0), 2))
        curr = round(0.18 + self.rng.uniform(0.0, 0.14) + (0.45 if anomaly else 0.0), 2)
        hum = round(max(25.0, min(90.0, 52.0 + self.rng.uniform(-4.0, 4.0))), 1)
        reading = SensorReading(temp_c=round(temp, 1), humidity_pct=hum, vibration=vib, voltage_v=volt, current_a=curr)
        self.last_reading = reading
        return reading

    def advertise_route(self, sim_time: float) -> None:
        """Broadcast routing beacon to immediate neighbors."""
        if not self.alive or self.hop_to_gw >= 99:
            return
        for nb in self.radio.neighbors(self.node_id):
            nb_node = self.radio.nodes.get(nb)
            if nb_node and nb_node.alive:
                pkt = Packet(
                    pkt_id=f"{self.node_id}-B-{int(sim_time*10)}-{nb}",
                    pkt_type=PacketType.BEACON,
                    src=self.node_id,
                    dst=nb,
                    origin=self.node_id,
                    seq=0,
                    created_at=sim_time,
                    payload={"hop_to_gw": self.hop_to_gw, "battery": self.battery_pct, "role": self.role.value},
                )
                # Beacons update routing table directly without polluting DATA metrics
                nb_node.on_receive(pkt)

    def select_best_parent(self, sim_time: float, mode: str = "self_healing") -> Optional[str]:
        """Choose best alive neighbor closer to gateway, avoiding blacklisted/failing links."""
        if self.role == NodeRole.GATEWAY:
            return None

        best_id: Optional[str] = None
        best_cost: float = 1e9

        for ignore_blacklist in (False, True):
            for nb in self.radio.neighbors(self.node_id):
                nb_node = self.radio.nodes.get(nb)
                link = self.radio.get_link(self.node_id, nb)
                if not nb_node or not nb_node.alive or not link or link.severed:
                    continue
                # Leaf sensors only act as transit routers when explicitly relay-enabled
                if nb_node.role != NodeRole.GATEWAY and not getattr(nb_node, "can_relay", False):
                    continue
                nb_hop = self.neighbor_hops.get(nb, nb_node.hop_to_gw)
                if nb_hop >= 99:
                    continue
                # Prevent routing cycles of any length
                cur = nb_node
                seen_ids = {self.node_id}
                has_cycle = False
                while cur is not None:
                    if cur.node_id in seen_ids:
                        has_cycle = True
                        break
                    seen_ids.add(cur.node_id)
                    cur = self.radio.nodes.get(cur.parent) if cur.parent else None
                if has_cycle:
                    continue
                if not ignore_blacklist:
                    if self.hop_to_gw < 99 and nb_hop >= self.hop_to_gw and self.parent is not None:
                        continue
                    if self.blacklist_until.get(nb, 0.0) > sim_time:
                        continue

                loss = link.effective_loss
                rssi_penalty = max(0.0, (-link.rssi - 45.0) / 50.0)
                fail_penalty = self.neighbor_failures.get(nb, 0) * 1.4
                ml_penalty = 0.0

                if mode == "ml_assisted":
                    risk = threshold_link_failure_risk(link)
                    try:
                        if self.ml_predict_fn is None:
                            raise RuntimeError("ML predictor unavailable")
                        ml_risk = float(self.ml_predict_fn(self, nb, link))
                        if math.isfinite(ml_risk) and 0.0 <= ml_risk <= 1.0:
                            risk = ml_risk
                        else:
                            self.metrics.log(
                                sim_time, "ML_PREDICTION_FALLBACK", self.node_id,
                                neighbour=nb, reason="invalid_probability",
                            )
                    except Exception as exc:
                        self.metrics.log(
                            sim_time, "ML_PREDICTION_FALLBACK", self.node_id,
                            neighbour=nb, reason=type(exc).__name__,
                        )
                    self.ml_risk_score = risk
                    ml_penalty = risk * 2.0

                cost = (nb_hop + 1) * 1.8 + loss * 6.0 + rssi_penalty + fail_penalty + ml_penalty
                if nb_node.role == NodeRole.GUARDIAN:
                    cost -= 0.35
                elif nb_node.role == NodeRole.SENSOR:
                    cost += 1.2

                if cost < best_cost:
                    best_cost = cost
                    best_id = nb

            if best_id is not None:
                break

        old_parent = self.parent
        self.parent = best_id

        if best_id is not None:
            self.hop_to_gw = self.neighbor_hops.get(best_id, self.radio.nodes[best_id].hop_to_gw) + 1
            if old_parent is not None and old_parent != best_id:
                self.reroute_count += 1
                self.state = NodeState.RECOVERING
                self.metrics.log(sim_time, "REROUTE", self.node_id, old_parent=old_parent, new_parent=best_id, hop=self.hop_to_gw)
            elif old_parent is None:
                self.state = NodeState.HEALTHY
                self.metrics.log(sim_time, "REJOIN", self.node_id, parent=best_id, hop=self.hop_to_gw)
            else:
                self.state = NodeState.HEALTHY if not self.buffer else NodeState.RECOVERING
        else:
            self.hop_to_gw = 99
            self.state = NodeState.BUFFERING if self.buffer else NodeState.ISOLATED

        return best_id

    def on_receive(self, packet: Packet) -> None:
        """Agreed contract: node.on_receive(packet)."""
        if not self.alive:
            return
        sim_time = self.radio.sim_time
        self.last_heard[packet.src] = sim_time
        self.alerted_silent.discard(packet.src)

        if packet.pkt_type == PacketType.BEACON:
            hops = int(packet.payload.get("hop_to_gw", 99))
            self.neighbor_hops[packet.src] = hops
            return

        if packet.pkt_type == PacketType.GUARDIAN_ALERT:
            failed_id = packet.payload.get("failed_node")
            if failed_id and failed_id == self.parent:
                self.blacklist_until[failed_id] = sim_time + 8.0
                self.select_best_parent(sim_time)
            return

        if packet.pkt_type == PacketType.FLOOD_DATA:
            if packet.pkt_id in self.seen_flood_ids:
                self.metrics.log(sim_time, "FLOOD_DUP", self.node_id, pkt_id=packet.pkt_id)
                return
            self.seen_flood_ids.append(packet.pkt_id)
            if self.role == NodeRole.GATEWAY:
                self.delivered_count += 1
                self.metrics.log(
                    sim_time,
                    "PKT_DELIVERED",
                    self.node_id,
                    origin=packet.origin,
                    hops=packet.hop_count,
                    latency=round(max(0.0, sim_time - packet.created_at) + packet.hop_count * 0.08, 3),
                )
                return
            if not packet.is_expired:
                self.forwarded_count += 1
                for nb in self.radio.neighbors(self.node_id):
                    if nb != packet.src:
                        self.radio.send(self.node_id, nb, packet)
            return

        # Standard self-healing DATA / replay handling
        if packet.pkt_type == PacketType.DATA:
            if self.role == NodeRole.GATEWAY:
                self.delivered_count += 1
                self.metrics.log(
                    sim_time,
                    "PKT_DELIVERED",
                    self.node_id,
                    origin=packet.origin,
                    hops=packet.hop_count,
                    latency=round(max(0.0, sim_time - packet.created_at) + packet.hop_count * 0.08, 3),
                    buffered=packet.buffered,
                )
                return

            # Loop protection & TTL check
            if packet.is_expired or packet.origin == self.node_id:
                self.dropped_count += 1
                self.metrics.log(sim_time, "PKT_DROPPED", self.node_id, reason="ttl_expired")
                return

            self.forwarded_count += 1
            self.forward_packet(packet, sim_time)

    def on_link_failed(self, neighbour_id: str) -> None:
        """Agreed contract: node.on_link_failed(neighbour_id)."""
        if not self.alive:
            return
        sim_time = self.radio.sim_time
        count = self.neighbor_failures.get(neighbour_id, 0) + 1
        self.neighbor_failures[neighbour_id] = count

        if count >= self.fail_threshold:
            self.state = NodeState.DEGRADED
            self.blacklist_until[neighbour_id] = sim_time + 6.0
            if self.parent == neighbour_id:
                self.select_best_parent(sim_time)

    def send_sensor_data(self, sim_time: float, mode: str = "self_healing") -> bool:
        if not self.alive or self.role == NodeRole.GATEWAY:
            return False

        self.seq += 1
        reading = self.generate_reading()
        pkt = Packet(
            pkt_id=f"{self.node_id}-{self.seq}",
            pkt_type=PacketType.FLOOD_DATA if mode == "flooding" else PacketType.DATA,
            src=self.node_id,
            dst=self.parent or "BROADCAST",
            origin=self.node_id,
            seq=self.seq,
            created_at=sim_time,
            payload=reading.to_dict(),
        )
        self.metrics.log(sim_time, "PKT_GEN", self.node_id, seq=self.seq, mode=mode)
        self.battery_pct = max(5.0, round(self.battery_pct - (0.04 if mode == "flooding" else 0.015), 2))

        if mode == "flooding":
            self.seen_flood_ids.append(pkt.pkt_id)
            any_ok = False
            for nb in self.radio.neighbors(self.node_id):
                if self.radio.send(self.node_id, nb, pkt):
                    any_ok = True
            if not any_ok:
                self.dropped_count += 1
                self.metrics.log(sim_time, "PKT_DROPPED", self.node_id, reason="flood_no_ack")
            return any_ok

        # Self-healing or ML-assisted mode
        if self.parent is None:
            self.select_best_parent(sim_time, mode=mode)

        return self.forward_packet(pkt, sim_time, mode=mode)

    def forward_packet(self, pkt: Packet, sim_time: float, mode: str = "self_healing") -> bool:
        if self.parent and self.radio.send(self.node_id, self.parent, pkt):
            self.neighbor_failures[self.parent] = 0
            self.last_ack_time = sim_time
            if self.state in (NodeState.RECOVERING, NodeState.DEGRADED, NodeState.BUFFERING):
                self.state = NodeState.HEALTHY
            return True

        # Retry once on an alternate parent immediately
        alt = self.select_best_parent(sim_time, mode=mode)
        if alt and self.radio.send(self.node_id, alt, pkt):
            self.last_ack_time = sim_time
            return True

        # Buffer packet during outage instead of losing it
        if len(self.buffer) < self.buffer.maxlen:  # type: ignore[arg-type]
            pkt.buffered = True
            self.buffer.append(pkt)
            self.state = NodeState.BUFFERING
            self.metrics.log(sim_time, "PKT_BUFFERED", self.node_id, buf_len=len(self.buffer))
            return False

        self.dropped_count += 1
        self.metrics.log(sim_time, "PKT_DROPPED", self.node_id, reason="buffer_full")
        return False

    def flush_buffer(self, sim_time: float, max_per_tick: int = 3, mode: str = "self_healing") -> int:
        if not self.alive or not self.buffer or self.parent is None:
            return 0
        replayed = 0
        for _ in range(min(max_per_tick, len(self.buffer))):
            if self.parent is None:
                break
            pkt = self.buffer.popleft()
            if self.radio.send(self.node_id, self.parent, pkt):
                replayed += 1
                self.metrics.log(sim_time, "PKT_REPLAYED", self.node_id, remaining=len(self.buffer))
            else:
                self.buffer.appendleft(pkt)
                break
        if not self.buffer and self.state == NodeState.BUFFERING:
            self.state = NodeState.HEALTHY
        return replayed

    def guardian_patrol(self, sim_time: float) -> None:
        """Guardian watches neighbors via missed-beacon timeout (no direct alive oracle)."""
        if not self.alive or self.role != NodeRole.GUARDIAN:
            return
        for nb in self.radio.neighbors(self.node_id):
            last_seen = self.last_heard.get(nb)
            if last_seen is None:
                continue
            missed_s = sim_time - last_seen
            if missed_s >= self.beacon_timeout_s:
                if nb in self.alerted_silent:
                    continue
                self.alerted_silent.add(nb)
                # Alert peers that rely on this silent node
                self.metrics.log(
                    sim_time,
                    "GUARDIAN_ALERT",
                    self.node_id,
                    detected=nb,
                    reason="beacon_timeout",
                    missed_s=round(missed_s, 1),
                )
                for peer in self.radio.neighbors(self.node_id):
                    peer_node = self.radio.nodes.get(peer)
                    if peer_node and peer_node.alive and peer_node.parent == nb:
                        alert = Packet(
                            pkt_id=f"{self.node_id}-G-{int(sim_time*10)}-{nb}",
                            pkt_type=PacketType.GUARDIAN_ALERT,
                            src=self.node_id,
                            dst=peer,
                            origin=self.node_id,
                            seq=0,
                            created_at=sim_time,
                            payload={"failed_node": nb},
                        )
                        peer_node.on_receive(alert)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.node_id,
            "role": self.role.value,
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "alive": self.alive,
            "state": self.state.value,
            "parent": self.parent,
            "hop": self.hop_to_gw if self.hop_to_gw < 99 else None,
            "battery": round(self.battery_pct, 1),
            "buffer_len": len(self.buffer),
            "delivered": self.delivered_count,
            "forwarded": self.forwarded_count,
            "dropped": self.dropped_count,
            "reroutes": self.reroute_count,
            "ml_risk": round(self.ml_risk_score, 3),
            "reading": self.last_reading.to_dict() if self.last_reading else None,
        }
