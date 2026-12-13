"""Textbook Wireless Link-Quality Math & Statistical Signal Processing (K-Slayers).

Grounded in classic WSN & Information Theory literature:
1. WMEWMA (Window Mean with Exponentially Weighted Moving Average):
   Woo, Tong, Culler (ACM SenSys 2003) — Taming the underlying challenges of reliable multihop routing.
2. ETX & RNP (Expected Transmission Count / Required Number of Packets):
   De Couto et al. (ACM MobiCom 2003) & Cerpa et al. (ACM SenSys 2005).
3. Binary Shannon Entropy (Transitional Region Detector):
   Baccour et al. (ACM TOSN 2012) — Radio Link Quality Estimation in WSNs.
4. Gilbert-Elliott 2-State Markov Channel Burstiness P(B|G), P(B|B):
   Gilbert (1960) & Elliott (1963) — Burst-noise binary symmetric channel transitions.
5. EWMA Innovation Z-Score & Volatility + Shannon-Hartley Capacity Proxy:
   Adaptive shadow-fading anomaly detection over RSSI & PDR streams.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple


def wmewma_latest(values: Sequence[float], alpha: float = 0.6) -> float:
    """Compute causal WMEWMA over chronological values: x_hat = alpha*prev + (1-alpha)*curr."""
    if not values:
        return 0.0
    est = float(values[0])
    a = max(0.0, min(0.99, float(alpha)))
    for v in values[1:]:
        est = a * est + (1.0 - a) * float(v)
    return est


def etx_from_pdr(pdr: float, eps: float = 0.10, cap: float = 10.0) -> float:
    """Expected Transmission Count ETX = 1 / max(eps, pdr), capped for numerical stability."""
    p = max(eps, min(1.0, float(pdr)))
    return min(cap, 1.0 / p)


def shannon_binary_entropy(p: float) -> float:
    """Binary entropy H(p) in [0, 1] bits; peaks at p=0.5 (transitional channel zone)."""
    p_clamped = max(1e-6, min(1.0 - 1e-6, float(p)))
    return -(p_clamped * math.log2(p_clamped) + (1.0 - p_clamped) * math.log2(1.0 - p_clamped))


def shannon_hartley_capacity(snr_db: float) -> float:
    """Normalized spectral efficiency log2(1 + 10^(SNR_dB / 10))."""
    snr_clamped = max(-30.0, min(40.0, float(snr_db)))
    snr_linear = 10.0 ** (snr_clamped / 10.0)
    return math.log2(1.0 + snr_linear)


def ewma_zscore_and_volatility(values: Sequence[float], alpha: float = 0.7) -> Tuple[float, float]:
    """Return (z_score_of_latest, ewma_std) strictly causally from chronological sequence."""
    if len(values) < 2:
        return 0.0, 0.0
    mean = float(values[0])
    var = 0.0
    a = max(0.05, min(0.95, float(alpha)))
    for v in values[1:-1]:
        x = float(v)
        diff = x - mean
        mean = a * mean + (1.0 - a) * x
        var = a * var + (1.0 - a) * (diff * diff)
    latest = float(values[-1])
    std = math.sqrt(max(1e-6, var))
    z = (latest - mean) / std
    # Clip extreme single-sample spikes to prevent numerical instability
    return max(-6.0, min(6.0, z)), std


def gilbert_elliott_transitions(outcomes: Sequence[bool]) -> Tuple[float, float]:
    """Estimate P(Bad | Good) and P(Bad | Bad) Markov transition probabilities from ACK bools."""
    if len(outcomes) < 2:
        return 0.0, 0.0
    g_total = 0
    g_to_b = 0
    b_total = 0
    b_to_b = 0
    for prev_ok, curr_ok in zip(outcomes[:-1], outcomes[1:]):
        if prev_ok:
            g_total += 1
            if not curr_ok:
                g_to_b += 1
        else:
            b_total += 1
            if not curr_ok:
                b_to_b += 1
    p_bg = (g_to_b / g_total) if g_total > 0 else 0.0
    p_bb = (b_to_b / b_total) if b_total > 0 else 0.0
    return p_bg, p_bb
