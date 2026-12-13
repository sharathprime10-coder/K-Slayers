"""Radio & link layer simulator (Owner: Shrish).

Implements the agreed team contract:
    radio.send(src, dst, packet) -> True if ACKed
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from .packet import Packet
from .metrics import MetricsCollector


def threshold_link_failure_risk(link: object) -> float:
    """Return the deterministic link-failure baseline from available telemetry."""
    if getattr(link, "severed", False):
        return 1.0

    try:
        loss = float(link.effective_loss)  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError, OverflowError):
        loss = float("nan")

    try:
        fail_streak = float(link.fail_streak)  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError, OverflowError):
        fail_streak = float("nan")

    loss_failed = math.isfinite(loss) and 0.0 <= loss <= 1.0 and loss >= 0.40
    streak_failed = math.isfinite(fail_streak) and fail_streak >= 2.0
    return 1.0 if loss_failed or streak_failed else 0.0


@dataclass
class LinkState:
    a: str
    b: str
    rssi: float = -65.0           # dBm (dynamic observed RSSI, closer to 0 is better)
    base_loss: float = 0.03       # 0..1 baseline packet drop probability
    degraded: bool = False        # manual failure injection
    severed: bool = False         # hard link break
    tx_count: int = 0
    ack_count: int = 0
    fail_streak: int = 0
    base_rssi: Optional[float] = None
    extra_loss: float = 0.0       # continuous gradual degradation loss [0..0.95]
    tx_history: Deque[Tuple[float, bool, float]] = field(default_factory=lambda: deque(maxlen=256))

    def __post_init__(self) -> None:
        if self.base_rssi is None:
            self.base_rssi = self.rssi

    @property
    def effective_loss(self) -> float:
        if self.severed:
            return 1.0
        if not math.isfinite(self.base_loss):
            return self.base_loss
        extra = max(0.0, self.extra_loss)
        if self.degraded:
            extra = max(extra, 0.55)
        return min(0.95, self.base_loss + extra)

    @property
    def quality(self) -> float:
        if self.severed:
            return 0.0
        return max(0.0, min(1.0, 1.0 - self.effective_loss))

    def record_tx(self, sim_time: float, acked: bool, measured_rssi: float) -> None:
        self.tx_history.append((float(sim_time), bool(acked), float(measured_rssi)))

    def window_stats(self, current_time: float, window_s: float = 5.0) -> Dict[str, Any]:
        """Return bounded empirical telemetry strictly from (current_time - window_s, current_time]."""
        cutoff = float(current_time) - float(window_s)
        entries = [e for e in self.tx_history if cutoff < e[0] <= current_time]
        tx = len(entries)
        acks = sum(1 for _, ok, _ in entries if ok)
        missed = tx - acks
        pdr = (acks / tx) if tx > 0 else None
        mean_rssi = (sum(r for _, _, r in entries) / tx) if tx > 0 else float(self.rssi)
        if tx >= 2:
            mid = tx // 2
            early_mean = sum(r for _, _, r in entries[:mid]) / max(1, mid)
            late_mean = sum(r for _, _, r in entries[mid:]) / max(1, tx - mid)
            rssi_delta = late_mean - early_mean
        else:
            rssi_delta = 0.0
        return {
            "tx_count": tx,
            "ack_count": acks,
            "missed_acks": missed,
            "pdr": pdr,
            "mean_rssi": mean_rssi,
            "rssi_delta": rssi_delta,
        }

    def is_unreliable(
        self,
        current_time: float,
        window_s: float = 5.0,
        min_tx: int = 2,
        pdr_cutoff: float = 0.60,
        streak_cutoff: int = 3,
    ) -> Optional[bool]:
        """Stage-1 approved criterion: rolling 5s PDR < 0.60 (min_tx >= 2) OR fail_streak >= 3."""
        if self.fail_streak >= streak_cutoff:
            return True
        stats = self.window_stats(current_time, window_s=window_s)
        if stats["tx_count"] < min_tx or stats["pdr"] is None:
            return None
        return bool(stats["pdr"] < pdr_cutoff)

    def to_dict(self) -> Dict:
        return {
            "a": self.a,
            "b": self.b,
            "rssi": round(self.rssi, 1),
            "loss": round(self.effective_loss, 3),
            "quality": round(self.quality, 3),
            "degraded": self.degraded,
            "severed": self.severed,
            "tx_count": self.tx_count,
            "ack_count": self.ack_count,
            "fail_streak": self.fail_streak,
        }


class Radio:
    """Simulates wireless links, RSSI, stochastic loss, ACKs, and live packet traces."""

    def __init__(self, metrics: MetricsCollector, seed: int = 42, radio_range: float = 280.0) -> None:
        self.metrics = metrics
        self.rng = random.Random(seed)
        self.radio_range = radio_range
        self.links: Dict[Tuple[str, str], LinkState] = {}
        self.nodes: Dict[str, object] = {}
        self.sim_time: float = 0.0
        self.global_noise: float = 0.0
        self.in_flight: List[Dict] = []  # visual trace for UI canvas
        self._on_tx_callback: Optional[Callable[[str, str, str, bool], None]] = None

    @staticmethod
    def _key(a: str, b: str) -> Tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def register_node(self, node: object) -> None:
        self.nodes[node.node_id] = node  # type: ignore[attr-defined]

    def clear(self) -> None:
        self.links.clear()
        self.nodes.clear()
        self.in_flight.clear()

    def build_links_from_positions(self) -> None:
        self.links.clear()
        ids = list(self.nodes.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                n1 = self.nodes[ids[i]]
                n2 = self.nodes[ids[j]]
                dist = math.hypot(n1.x - n2.x, n1.y - n2.y)  # type: ignore[attr-defined]
                if dist <= self.radio_range:
                    # Realistic log-distance path loss estimate
                    ratio = dist / max(1.0, self.radio_range)
                    rssi = -42.0 - 48.0 * ratio
                    base_loss = min(0.18, 0.01 + 0.14 * (ratio ** 2))
                    self.links[self._key(ids[i], ids[j])] = LinkState(
                        a=ids[i], b=ids[j], rssi=rssi, base_loss=base_loss
                    )

    def neighbors(self, node_id: str) -> List[str]:
        out = []
        for (a, b), link in self.links.items():
            if a == node_id:
                out.append(b)
            elif b == node_id:
                out.append(a)
        return out

    def add_link(self, a: str, b: str, rssi: float = -60.0, base_loss: float = 0.03) -> LinkState:
        k = self._key(a, b)
        link = LinkState(a=k[0], b=k[1], rssi=rssi, base_rssi=rssi, base_loss=base_loss)
        self.links[k] = link
        return link

    def get_link(self, a: Optional[str], b: Optional[str]) -> Optional[LinkState]:
        if not a or not b:
            return None
        return self.links.get(self._key(a, b))

    def set_link_state(self, a: str, b: str, degraded: Optional[bool] = None, severed: Optional[bool] = None) -> bool:
        link = self.get_link(a, b)
        if not link:
            return False
        if degraded is not None:
            link.degraded = degraded
        if severed is not None:
            link.severed = severed
        return True

    def send(self, src: str, dst: str, packet: Packet) -> bool:
        """Agreed contract: radio.send(src, dst, packet) -> True if ACKed."""
        src_node = self.nodes.get(src)
        dst_node = self.nodes.get(dst)
        link = self.get_link(src, dst)

        if src_node is None or not src_node.alive:  # type: ignore[attr-defined]
            return False

        self.metrics.log(self.sim_time, "TX", src, dst=dst, pkt_type=packet.pkt_type.value, seq=packet.seq)

        # Fail if destination dead, out of range, or link severed
        if dst_node is None or not dst_node.alive or link is None or link.severed:  # type: ignore[attr-defined]
            if link is not None:
                link.tx_count += 1
                link.fail_streak += 1
                measured_rssi = round(link.rssi - 22.0 - self.global_noise * 18.0, 2)
                link.record_tx(self.sim_time, False, measured_rssi)
            self.in_flight.append({"src": src, "dst": dst, "type": packet.pkt_type.value, "ok": False, "t": self.sim_time})
            self.metrics.log(self.sim_time, "LINK_FAIL", src, dst=dst, reason="unreachable")
            src_node.on_link_failed(dst)  # type: ignore[attr-defined]
            return False

        link.tx_count += 1
        loss_prob = min(0.98, link.effective_loss + self.global_noise)
        acked = self.rng.random() >= loss_prob
        measured_rssi = round(link.rssi + self.rng.gauss(0.0, 1.1) - self.global_noise * 18.0, 2)
        link.record_tx(self.sim_time, acked, measured_rssi)

        self.in_flight.append({"src": src, "dst": dst, "type": packet.pkt_type.value, "ok": acked, "t": self.sim_time})

        if acked:
            link.ack_count += 1
            link.fail_streak = 0
            self.metrics.log(self.sim_time, "ACK", src, dst=dst, pkt_type=packet.pkt_type.value)
            # Deliver packet to receiver contract: node.on_receive(packet)
            dst_node.on_receive(packet.clone_for_hop(src, dst))  # type: ignore[attr-defined]
            return True

        link.fail_streak += 1
        self.metrics.log(self.sim_time, "LINK_FAIL", src, dst=dst, reason="loss")
        src_node.on_link_failed(dst)  # type: ignore[attr-defined]
        return False

    def prune_traces(self, max_age: float = 1.2) -> None:
        cutoff = self.sim_time - max_age
        self.in_flight = [f for f in self.in_flight if f["t"] >= cutoff]

    def export_links(self) -> List[Dict]:
        return [l.to_dict() for l in self.links.values()]
