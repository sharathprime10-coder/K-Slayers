"""Per-link telemetry recorder for feature extraction and label generation.

This module provides the foundation for proper dataset generation by recording
actual per-link transmission outcomes over time, enabling:
- Rolling PDR calculations
- Future-failure label generation (10-second lookahead)
- Feature history for trend analysis

Author: ML Implementation Engineer
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple, Any
import numpy as np


@dataclass
class TxRecord:
    """Single transmission outcome record."""
    tick: int
    src: str
    dst: str
    success: bool
    latency_s: float = 0.0
    timestamp: float = 0.0  # Simulation time in seconds


@dataclass
class LinkTelemetry:
    """Rolling telemetry history for a single link (src-dst pair)."""

    link_key: Tuple[str, str]
    window_size: int = 10  # seconds / ticks for rolling window
    tx_history: Deque[TxRecord] = field(default_factory=lambda: deque(maxlen=1000))
    _current_tick: int = 0

    def set_current_tick(self, tick: int):
        """Set the current simulation tick for window calculations."""
        self._current_tick = tick

    @property
    def rolling_pdr(self) -> float:
        """Packet delivery ratio over the window (0.0 to 1.0)."""
        if not self.tx_history:
            return 1.0  # No data in window = assume healthy
        window = [tx for tx in self.tx_history if tx.tick >= self._current_tick - self.window_size]
        if not window:
            return 1.0
        successful = sum(1 for tx in window if tx.success)
        return successful / len(window)

    @property
    def recent_fail_streak(self) -> int:
        """Count of consecutive failures from most recent transmission."""
        if not self.tx_history:
            return 0
        streak = 0
        for tx in reversed(list(self.tx_history)):
            if not tx.success:
                streak += 1
            else:
                break
        return streak

    @property
    def recent_missed_acks(self) -> int:
        """Count of failures in the rolling window."""
        if not self.tx_history:
            return 0
        recent = [tx for tx in self.tx_history if tx.tick >= self._current_tick - self.window_size]
        return sum(1 for tx in recent if not tx.success) if recent else 0

    def add_tx(self, tick: int, success: bool, latency: float = 0.0, timestamp: float = 0.0):
        """Record a transmission outcome."""
        self.tx_history.append(TxRecord(
            tick=tick,
            src="",
            dst="",
            success=success,
            latency_s=latency,
            timestamp=timestamp
        ))

    def get_feature_vector(self) -> Dict[str, float]:
        """Extract features from telemetry history."""
        return {
            "rolling_pdr": self.rolling_pdr,
            "recent_fail_streak": float(self.recent_fail_streak),
            "recent_missed_acks": float(self.recent_missed_acks),
        }


class TelemetryRecorder:
    """Global telemetry recorder for all links in the simulation."""

    def __init__(self, window_size: int = 10, max_history: int = 1000):
        self.window_size = window_size
        self.max_history = max_history
        self._telemetry: Dict[Tuple[str, str], LinkTelemetry] = {}
        self._current_tick: int = 0
        self._tick_to_state: Dict[int, Dict[Tuple[str, str], Dict]] = {}  # Store link states per tick

    def _link_key(self, a: str, b: str) -> Tuple[str, str]:
        """Create canonical link key."""
        return (a, b) if a < b else (b, a)

    def record_tx(self, src: str, dst: str, tick: int, success: bool,
                  latency: float = 0.0, timestamp: float = 0.0):
        """Record a transmission outcome between two nodes."""
        key = self._link_key(src, dst)
        if key not in self._telemetry:
            self._telemetry[key] = LinkTelemetry(link_key=key, window_size=self.window_size)
        link_tel = self._telemetry[key]
        link_tel.set_current_tick(tick)
        record = TxRecord(tick=tick, src=src, dst=dst, success=success, latency_s=latency, timestamp=timestamp)
        link_tel.tx_history.append(record)

    def advance_tick(self, tick: int, link_states: Optional[Dict[Tuple[str, str], Any]] = None):
        """Update current simulation time and store link states."""
        self._current_tick = tick
        if link_states:
            self._tick_to_state[tick] = {}
            for key, state in link_states.items():
                self._tick_to_state[tick][self._link_key(*key)] = {
                    "rssi": state.rssi,
                    "effective_loss": state.effective_loss,
                    "fail_streak": state.fail_streak,
                    "tx_count": state.tx_count,
                    "ack_count": state.ack_count,
                    "degraded": state.degraded,
                    "severed": state.severed,
                }

    def get_link_telemetry(self, src: str, dst: str) -> Optional[LinkTelemetry]:
        """Get telemetry for a specific link."""
        key = self._link_key(src, dst)
        tel = self._telemetry.get(key)
        if tel:
            tel.set_current_tick(self._current_tick)
        return tel

    def get_all_telemetry(self) -> Dict[Tuple[str, str], LinkTelemetry]:
        """Get all telemetry records."""
        # Update current tick for all link telemetry
        for tel in self._telemetry.values():
            tel.set_current_tick(self._current_tick)
        return dict(self._telemetry)

    def get_link_state_at_tick(self, src: str, dst: str, tick: int) -> Optional[Dict]:
        """Get stored link state at a specific tick."""
        key = self._link_key(src, dst)
        if tick in self._tick_to_state and key in self._tick_to_state[tick]:
            return self._tick_to_state[tick][key]
        return None

    def calculate_failure_label(self, src: str, dst: str, prediction_time: int,
                                lookahead: int = 10,
                                pdr_threshold: float = 0.60,
                                fail_streak_threshold: int = 3) -> int:
        """Calculate future-failure label for a link at a given time.

        Label = 1 if link becomes unreliable within lookahead seconds after prediction_time.

        Unreliable is defined as:
        - Rolling PDR < pdr_threshold over 5 seconds, OR
        - At least fail_streak_threshold consecutive failures
        """
        key = self._link_key(src, dst)
        link_tel = self._telemetry.get(key)
        if link_tel is None:
            return -1  # No telemetry for this link

        # Look at observations in the lookahead window
        window_start = prediction_time + 1
        window_end = prediction_time + lookahead

        # Collect telemetry in the window
        window_records = [tx for tx in link_tel.tx_history
                         if window_start <= tx.tick <= window_end]

        if not window_records:
            # No transmissions in window - exclude this observation
            return -1  # -1 means unobserved, should be filtered from dataset

        # Calculate PDR in window
        successes = sum(1 for tx in window_records if tx.success)
        window_pdr = successes / len(window_records)

        # Check fail streak in window
        max_streak_in_window = 0
        current_streak = 0
        for tx in window_records:
            if not tx.success:
                current_streak += 1
                max_streak_in_window = max(max_streak_in_window, current_streak)
            else:
                current_streak = 0

        # Apply failure criterion
        if window_pdr < pdr_threshold:
            return 1
        if max_streak_in_window >= fail_streak_threshold:
            return 1

        return 0

    def clear(self):
        """Clear all recorded telemetry."""
        self._telemetry.clear()
        self._tick_to_state.clear()
        self._current_tick = 0


# Global telemetry recorder instance
_global_recorder: Optional[TelemetryRecorder] = None

def get_telemetry_recorder() -> TelemetryRecorder:
    """Get or create the global telemetry recorder."""
    global _global_recorder
    if _global_recorder is None:
        _global_recorder = TelemetryRecorder()
    return _global_recorder

def reset_telemetry():
    """Reset the global telemetry recorder (for new simulation runs)."""
    global _global_recorder
    if _global_recorder is not None:
        _global_recorder.clear()
    _global_recorder = None


def extract_link_features(
    src: str,
    dst: str,
    tick: int,
    link_state: Any,  # LinkState type
    telemetry: TelemetryRecorder,
    min_battery: float = 0.0
) -> Dict[str, float]:
    """Extract feature vector for a link at a specific tick.

    Features based on architecture doc:
    - RSSI (raw dBm)
    - RSSI normalized
    - PDR (rolling from telemetry history)
    - Fail streak
    - Missed ACKs (failures in rolling window)
    - Link utilization (proxy from tx counts)
    - Queue length context (passed in)

    Note: Some features like latency variation and utilization are not available
    in current simulator and will be set to reasonable defaults.
    """
    tel = telemetry.get_link_telemetry(src, dst)

    # Basic link state features
    rssi = link_state.rssi
    rssi_norm = max(0.0, min(1.0, (-rssi - 40.0) / 55.0))  # Normalized: worse RSSI = higher value

    # Effective loss from simulator (configured + noise)
    effective_loss = link_state.effective_loss

    # Rolling PDR from telemetry
    if tel and tel.tx_history:
        window_records = [tx for tx in tel.tx_history
                         if abs(tx.tick - tick) <= 5]
        if window_records:
            successes = sum(1 for tx in window_records if tx.success)
            rolling_pdr = successes / len(window_records)
        else:
            rolling_pdr = 1.0
    else:
        rolling_pdr = 1.0

    # Recent fail streak
    fail_streak = link_state.fail_streak
    fail_streak_norm = min(1.0, fail_streak / 5.0)

    # Missed ACKs in rolling window
    if tel:
        missed_acks = sum(1 for tx in tel.tx_history
                         if not tx.success and abs(tx.tick - tick) <= 5)
    else:
        missed_acks = 0.0

    # Link utilization proxy (ratio of tx to ack)
    total_tx = link_state.tx_count
    total_ack = link_state.ack_count
    if total_tx > 0:
        utilization = total_ack / total_tx
        avg_latency = 0.0  # Not available per-link in current simulator
    else:
        utilization = 0.0
        avg_latency = 0.0

    # Latency variation (not available, set to 0)
    latency_variation = 0.0

    return {
        "rssi": rssi,
        "rssi_norm": rssi_norm,
        "pdr": rolling_pdr,
        "effective_loss": effective_loss,
        "fail_streak": float(fail_streak),
        "fail_streak_norm": fail_streak_norm,
        "missed_acks": float(missed_acks),
        "avg_latency": avg_latency,
        "latency_variation": latency_variation,
        "link_utilization": utilization,
        "tx_count": float(total_tx),
        "ack_count": float(total_ack),
        "node_queue_length": 0.0,  # Will be filled by caller
    }