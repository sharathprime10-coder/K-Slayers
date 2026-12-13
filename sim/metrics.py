"""Metrics & event logger (Owner: Shreyas).

Implements the agreed team contract:
    metrics.log(time, event, node_id, **extra)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from typing import Any, Deque, Dict, List, Optional


@dataclass
class MetricEvent:
    time: float
    event: str
    node_id: str
    detail: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MetricsCollector:
    """Thread-safe-enough in-process metrics store for fast simulation & UI streaming."""

    def __init__(self, max_events: int = 400) -> None:
        self.events: Deque[MetricEvent] = deque(maxlen=max_events)
        self.reset()

    def reset(self) -> None:
        self.events.clear()
        self.packets_generated = 0
        self.packets_delivered = 0
        self.packets_dropped = 0
        self.packets_buffered = 0
        self.packets_replayed = 0
        self.transmissions = 0
        self.acks = 0
        self.link_failures = 0
        self.reroutes = 0
        self.rejoins = 0
        self.guardian_alerts = 0
        self.gateway_outages = 0
        self.flood_duplicates = 0

        self.latencies: Deque[float] = deque(maxlen=500)
        self.hop_counts: Deque[int] = deque(maxlen=500)
        self.recovery_times: Deque[float] = deque(maxlen=100)
        self.history: Deque[Dict[str, Any]] = deque(maxlen=180)
        self._last_failure_time: Optional[float] = None
        self._awaiting_recovery = False

    def log(self, time: float, event: str, node_id: str, **detail: Any) -> None:
        """Agreed contract: metrics.log(time, event, node_id)."""
        self.events.appendleft(MetricEvent(time=round(time, 2), event=event, node_id=node_id, detail=detail))

        if event == "PKT_GEN":
            self.packets_generated += 1
        elif event == "PKT_DELIVERED":
            self.packets_delivered += 1
            if "latency" in detail:
                self.latencies.append(float(detail["latency"]))
            if "hops" in detail:
                self.hop_counts.append(int(detail["hops"]))
            if self._awaiting_recovery and self._last_failure_time is not None:
                self.recovery_times.append(round(max(0.0, time - self._last_failure_time), 2))
                self._awaiting_recovery = False
        elif event == "PKT_DROPPED":
            self.packets_dropped += 1
        elif event == "PKT_BUFFERED":
            self.packets_buffered += 1
        elif event == "PKT_REPLAYED":
            self.packets_replayed += 1
        elif event == "TX":
            self.transmissions += 1
        elif event == "ACK":
            self.acks += 1
        elif event == "LINK_FAIL":
            self.link_failures += 1
        elif event == "NODE_KILL":
            self._last_failure_time = time
            self._awaiting_recovery = True
        elif event == "REROUTE":
            self.reroutes += 1
        elif event == "REJOIN":
            self.rejoins += 1
        elif event == "GUARDIAN_ALERT":
            self.guardian_alerts += 1
        elif event == "GATEWAY_DOWN":
            self.gateway_outages += 1
        elif event == "FLOOD_DUP":
            self.flood_duplicates += 1

    def snapshot_history(self, sim_time: float, active_nodes: int, total_nodes: int) -> None:
        pdr = self.pdr
        avg_lat = self.avg_latency
        self.history.append(
            {
                "t": round(sim_time, 1),
                "pdr": round(pdr, 1),
                "avg_latency": round(avg_lat, 2),
                "tx": self.transmissions,
                "delivered": self.packets_delivered,
                "dropped": self.packets_dropped,
                "reroutes": self.reroutes,
                "active_nodes": active_nodes,
                "total_nodes": total_nodes,
            }
        )

    @property
    def pdr(self) -> float:
        if self.packets_generated == 0:
            return 100.0
        return min(100.0, (self.packets_delivered / self.packets_generated) * 100.0)

    @property
    def avg_latency(self) -> float:
        if not self.latencies:
            return 0.0
        return sum(self.latencies) / len(self.latencies)

    @property
    def avg_hops(self) -> float:
        if not self.hop_counts:
            return 0.0
        return sum(self.hop_counts) / len(self.hop_counts)

    @property
    def avg_recovery_s(self) -> float:
        if not self.recovery_times:
            return 0.0
        return sum(self.recovery_times) / len(self.recovery_times)

    @property
    def overhead_ratio(self) -> float:
        if self.packets_delivered == 0:
            return 0.0
        return self.transmissions / self.packets_delivered

    def summary(self) -> Dict[str, Any]:
        return {
            "packets_generated": self.packets_generated,
            "packets_delivered": self.packets_delivered,
            "packets_dropped": self.packets_dropped,
            "packets_buffered": self.packets_buffered,
            "packets_replayed": self.packets_replayed,
            "transmissions": self.transmissions,
            "acks": self.acks,
            "link_failures": self.link_failures,
            "reroutes": self.reroutes,
            "rejoins": self.rejoins,
            "guardian_alerts": self.guardian_alerts,
            "gateway_outages": self.gateway_outages,
            "flood_duplicates": self.flood_duplicates,
            "pdr_pct": round(self.pdr, 2),
            "avg_latency_s": round(self.avg_latency, 3),
            "avg_hops": round(self.avg_hops, 2),
            "avg_recovery_s": round(self.avg_recovery_s, 2),
            "tx_per_delivery": round(self.overhead_ratio, 2),
        }

    def recent_events(self, limit: int = 40) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in list(self.events)[:limit]]
