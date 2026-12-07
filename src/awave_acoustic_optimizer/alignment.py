"""Pairwise complex-FRF alignment search; no audio I/O or DSP writes."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .models import FrequencyResponse


@dataclass(frozen=True)
class PairAlignmentResult:
    delay_correction_ms: float
    polarity_deg: int
    phase_rotation_deg: int
    score: float
    overlap_bins: int
    evaluated_candidates: int
    phase_model_verified: bool = False
    optimization_method: str = "exhaustive_pair_grid"


def _log_frequency_weights(frequency_hz: np.ndarray) -> np.ndarray:
    """Trapezoidal integration weights in log2-frequency."""
    x = np.log2(frequency_hz)
    weights = np.empty_like(x)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    if len(x) > 2:
        weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


def optimize_pair(
    reference: FrequencyResponse,
    target: FrequencyResponse,
    *,
    delay_candidates_ms: np.ndarray,
) -> PairAlignmentResult:
    """Find a delay and A10D phase state maximizing pairwise summation efficiency.

    Both FRFs must share an identical frequency grid and contain phase. The
    supplied delay grid is explicit: this function does not assume an
    undocumented A10D delay increment. Phase Rotation is modeled as a
    frequency-independent phase offset; that provisional model is flagged
    unverified in every result.
    """
    if not reference.has_phase or not target.has_phase:
        raise ValueError("both REW exports must contain phase; magnitude-only data cannot be aligned")
    f = reference.frequency_hz
    if not np.array_equal(f, target.frequency_hz):
        raise ValueError("pair FRFs must use the same frequency grid; resampling is not implicit")
    raw = np.asarray(delay_candidates_ms)
    if raw.dtype.kind not in "iuf":
        raise ValueError("delay candidates must be numeric")
    delays = np.asarray(raw, dtype=np.float64)
    if (delays.ndim != 1 or len(delays) == 0 or not np.all(np.isfinite(delays))
            or np.any(np.diff(delays) <= 0.0)):
        raise ValueError("delay candidates must be finite and strictly increasing")
    if not np.any(np.isclose(delays, 0.0, atol=1e-12, rtol=0.0)):
        raise ValueError("delay candidate grid must include zero")
    h_ref = reference.complex_response
    h_target = target.complex_response
    usable = (
        np.isfinite(h_ref.real) & np.isfinite(h_ref.imag)
        & np.isfinite(h_target.real) & np.isfinite(h_target.imag)
        & (np.abs(h_ref) > 0.0) & (np.abs(h_target) > 0.0)
    )
    if np.count_nonzero(usable) < 3:
        raise ValueError("pair has fewer than three common non-zero complex FRF bins")
    indices = np.flatnonzero(usable)
    if np.any(np.diff(indices) != 1):
        raise ValueError("pair overlap contains gaps; split or explicitly qualify valid bands first")
    f = f[usable]
    a = h_ref[usable]
    b = h_target[usable]
    weights = _log_frequency_weights(f)
    denominator = float(np.sum(weights * np.square(np.abs(a) + np.abs(b))))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("pair overlap has no usable energy")

    best_score = -1.0
    best_delay = 0.0
    best_phase = 0
    evaluated = 0
    for delay_ms in delays:
        delayed = b * np.exp(-2j * np.pi * f * delay_ms / 1000.0)
        for phase_deg in range(0, 360, 6):
            adjusted = delayed * np.exp(1j * np.deg2rad(phase_deg))
            score = float(
                np.sum(weights * np.square(np.abs(a + adjusted))) / denominator
            )
            score = min(1.0, max(0.0, score))
            evaluated += 1
            if score > best_score + 1e-12:
                best_score = score
                best_delay = float(delay_ms)
                best_phase = phase_deg

    polarity = 180 if best_phase >= 180 else 0
    rotation = best_phase - 180 if polarity else best_phase
    return PairAlignmentResult(
        delay_correction_ms=best_delay,
        polarity_deg=polarity,
        phase_rotation_deg=rotation,
        score=best_score,
        overlap_bins=int(len(f)),
        evaluated_candidates=evaluated,
    )
