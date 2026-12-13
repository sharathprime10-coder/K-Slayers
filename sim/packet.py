"""Packet definitions and sensor payload schemas (Owner: Samarth).

Matches the Wokwi ESP32 sensor payload from hardware/node_test.ino:
  temp (DHT22/11), vibration (SW-420), voltage (divider /5), current (analog pin).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, Optional
import json


class PacketType(str, Enum):
    DATA = "DATA"
    HEARTBEAT = "HEARTBEAT"
    BEACON = "BEACON"
    JOIN_REQ = "JOIN_REQ"
    JOIN_ACK = "JOIN_ACK"
    ROUTE_ERR = "ROUTE_ERR"
    GUARDIAN_ALERT = "GUARDIAN_ALERT"
    FLOOD_DATA = "FLOOD_DATA"


@dataclass
class SensorReading:
    temp_c: float = 26.0
    humidity_pct: float = 55.0
    vibration: int = 0
    voltage_v: float = 3.9
    current_a: float = 0.25

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Packet:
    pkt_id: str
    pkt_type: PacketType
    src: str
    dst: str
    origin: str
    seq: int
    hop_count: int = 0
    ttl: int = 8
    created_at: float = 0.0
    buffered: bool = False
    is_alert: bool = False
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["pkt_type"] = self.pkt_type.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def clone_for_hop(self, new_src: str, new_dst: str) -> "Packet":
        return Packet(
            pkt_id=self.pkt_id,
            pkt_type=self.pkt_type,
            src=new_src,
            dst=new_dst,
            origin=self.origin,
            seq=self.seq,
            hop_count=self.hop_count + 1,
            ttl=self.ttl - 1,
            created_at=self.created_at,
            buffered=self.buffered,
            is_alert=self.is_alert,
            payload=dict(self.payload),
        )

    @property
    def is_expired(self) -> bool:
        return self.ttl <= 0
