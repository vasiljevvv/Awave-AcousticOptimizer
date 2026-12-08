"""Frequency-band sensitivity diagnostics for complex-FRF delay searches.

These diagnostics quantify how the best tested delay changes when the usable
frequency support is divided into broad sub-bands. They are not confidence
intervals and do not replace measurement-quality validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .alignment import delay_phase_transfer


@dataclass(frozen=True)
class DelayBandSensitivity:
    """Delay optima over full, low, middle and high log-frequency bands."""

    full_band_delay_ms: float
    low_band_delay_ms: float
    middle_band_delay_ms: float
    high_band_delay_ms: float
    spread_ms: float
    band_edges_hz: tuple[float, float]


def _log_trapezoid_weights(frequency_hz: np.ndarray) -> np.ndarray:
    x = np.log2(frequency_hz)
    weights = np.empty_like(x)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


def _best_delay(
    frequency_hz: np.ndarray,
    reference: np.ndarray,
    target: np.ndarray,
    delays_ms: np.ndarray,
) -> float:
    weights = _log_trapezoid_weights(frequency_hz)
    scale = float(max(np.max(np.abs(reference)), np.max(np.abs(target))))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("frequency band has no usable complex-FRF energy")
    a = reference / scale
    b = target / scale
    denominator = float(np.sum(weights * (np.abs(a) + np.abs(b)) ** 2))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("frequency band has no usable complex-FRF energy")
    best_score = -np.inf
    best_delay = 0.0
    for delay in delays_ms:
        shifted = b * delay_phase_transfer(frequency_hz, float(delay))
        score = max(
            float(np.sum(weights * np.abs(a + shifted) ** 2)),
            float(np.sum(weights * np.abs(a - shifted) ** 2)),
        ) / denominator
        if not np.isfinite(score):
            raise ValueError("Delay sensitivity score is not numerically representable")
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12
            and abs(float(delay)) < abs(best_delay)
        ):
            best_score = score
            best_delay = float(delay)
    return best_delay


def analyze_delay_band_sensitivity(
    frequency_hz: np.ndarray,
    reference_complex: np.ndarray,
    target_complex: np.ndarray,
    delay_candidates_ms: np.ndarray,
) -> DelayBandSensitivity:
    """Compare tested Delay optima in full and three log-frequency bands.

    The low/middle/high regions are equal-width in log2(frequency), not equal
    width in hertz. At least three samples are required in each region. The
    caller must provide one contiguous, already-qualified common frequency
    band; this function never interpolates or bridges gaps.
    """
    raw_f = np.asarray(frequency_hz)
    raw_a = np.asarray(reference_complex)
    raw_b = np.asarray(target_complex)
    raw_delays = np.asarray(delay_candidates_ms)
    if raw_f.dtype.kind not in "iuf" or raw_delays.dtype.kind not in "iuf":
        raise ValueError("frequency and Delay grids must contain real numeric values")
    if raw_a.dtype.kind not in "iufc" or raw_b.dtype.kind not in "iufc":
        raise ValueError("complex FRFs must contain numeric values")
    f = np.asarray(raw_f, dtype=np.float64)
    a = np.asarray(raw_a, dtype=np.complex128)
    b = np.asarray(raw_b, dtype=np.complex128)
    delays = np.asarray(raw_delays, dtype=np.float64)
    if (f.ndim != 1 or len(f) < 9 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency grid must be finite, increasing and contain at least 9 bins")
    if a.shape != f.shape or b.shape != f.shape:
        raise ValueError("complex FRFs must match the frequency grid")
    if (not np.all(np.isfinite(a.real)) or not np.all(np.isfinite(a.imag))
            or not np.all(np.isfinite(b.real)) or not np.all(np.isfinite(b.imag))
            or np.any(np.abs(a) == 0.0) or np.any(np.abs(b) == 0.0)):
        raise ValueError("complex FRFs must be finite and non-zero")
    if (delays.ndim != 1 or len(delays) < 2 or not np.all(np.isfinite(delays))
            or np.any(np.diff(delays) <= 0.0) or not np.any(np.isclose(delays, 0.0, atol=1e-12, rtol=0.0))):
        raise ValueError("Delay candidates must be finite, increasing and include zero")

    log_f = np.log2(f)
    edges = np.linspace(log_f[0], log_f[-1], 4)
    masks = (
        np.ones(len(f), dtype=bool),
        (log_f >= edges[0]) & (log_f <= edges[1]),
        (log_f >= edges[1]) & (log_f <= edges[2]),
        (log_f >= edges[2]) & (log_f <= edges[3]),
    )
    if any(np.count_nonzero(mask) < 3 for mask in masks):
        raise ValueError("each log-frequency band must contain at least three bins")
    optima = tuple(
        _best_delay(f[mask], a[mask], b[mask], delays) for mask in masks
    )
    spread = max(optima) - min(optima)
    return DelayBandSensitivity(
        full_band_delay_ms=optima[0],
        low_band_delay_ms=optima[1],
        middle_band_delay_ms=optima[2],
        high_band_delay_ms=optima[3],
        spread_ms=float(spread),
        band_edges_hz=(float(2.0 ** edges[1]), float(2.0 ** edges[2])),
    )
