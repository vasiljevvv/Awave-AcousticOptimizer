"""Frequency-band sensitivity diagnostics for complex-FRF delay searches.

These diagnostics quantify how the best tested delay changes when the usable
frequency support is divided into broad sub-bands. They are not confidence
intervals and do not replace measurement-quality validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numeric import (finite_real_float, real_float_array, scale_complex_arrays, score_drop_exceeds_tolerance)
from .alignment import (
    _log2_frequency_ratio,
    _log_frequency_weights,
    crossover_weighted_log_frequency_weights,
    delay_phase_transfer,
)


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
    """Use the shared cancellation-resistant log-frequency quadrature."""
    return _log_frequency_weights(frequency_hz)


def _best_delay(
    frequency_hz: np.ndarray,
    reference: np.ndarray,
    target: np.ndarray,
    delays_ms: np.ndarray,
    *,
    crossover_priority_hz: float | None = None,
    crossover_priority_multiplier: float = 8.0,
) -> float:
    anchors = () if crossover_priority_hz is None else (float(crossover_priority_hz),)
    weights = crossover_weighted_log_frequency_weights(
        frequency_hz, anchors, multiplier=float(crossover_priority_multiplier),
        allow_outside_support=True,
    )
    scale, (a, b) = scale_complex_arrays(
        (reference, target), "Delay sensitivity responses"
    )
    if scale <= 0.0:
        raise ValueError("frequency band has no usable complex-FRF energy")
    denominator = float(np.sum(weights * (np.abs(a) + np.abs(b)) ** 2))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("frequency band has no usable complex-FRF energy")
    best_score = -np.inf
    maximum_score = -np.inf
    best_delay = 0.0
    for delay in delays_ms:
        shifted = b * delay_phase_transfer(frequency_hz, float(delay))
        score = max(
            float(np.sum(weights * np.abs(a + shifted) ** 2)),
            float(np.sum(weights * np.abs(a - shifted) ** 2)),
        ) / denominator
        if not np.isfinite(score):
            raise ValueError("Delay sensitivity score is not numerically representable")
        maximum_score = max(maximum_score, score)
        candidate_delay = float(delay)
        candidate_preference = (abs(candidate_delay), 0 if candidate_delay >= 0.0 else 1)
        best_preference = (abs(best_delay), 0 if best_delay >= 0.0 else 1)
        eligible = not score_drop_exceeds_tolerance(maximum_score, score, 1e-12)
        selected_outside_tolerance = score_drop_exceeds_tolerance(maximum_score, best_score, 1e-12)
        if eligible and (selected_outside_tolerance or candidate_preference < best_preference):
            best_score = score
            best_delay = candidate_delay
    return best_delay



def _log_frequency_band_slices(
    frequency_hz: np.ndarray,
) -> tuple[tuple[slice, slice, slice], tuple[float, float]]:
    """Partition support into disjoint equal-width log-frequency bands.

    A sample exactly on a boundary belongs to the higher-frequency band.
    Geometric boundary frequencies are evaluated in log space to avoid
    overflow from exponentiating absolute log2 frequencies.
    """
    try:
        f = real_float_array(frequency_hz, "Delay sensitivity frequency grid")
    except (TypeError, ValueError) as exc:
        raise ValueError("frequency grid must contain real numeric values") from exc
    if (f.ndim != 1 or len(f) < 9 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency grid must be finite, increasing and contain at least 9 bins")
    log_f = _log2_frequency_ratio(f, float(f[0]))
    span = float(log_f[-1])
    if not np.isfinite(span) or span <= 0.0:
        raise ValueError("log-frequency support is not numerically resolvable")
    edges = (span / 3.0, 2.0 * span / 3.0)
    first = int(np.searchsorted(log_f, edges[0], side="right"))
    second = int(np.searchsorted(log_f, edges[1], side="right"))
    if first < 3 or second - first < 3 or len(f) - second < 3:
        raise ValueError("each log-frequency band must contain at least three bins")
    # Report the actual discrete split locations. Reconstructing an absolute
    # frequency with exp(log(f[0]) + delta) loses adjacent float64 bins when
    # log(f[0]) is large and the measured span is narrower than one log ULP.
    def geometric_midpoint(left: float, right: float) -> float:
        relative = (right - left) / left
        if np.isfinite(relative):
            midpoint = left * float(np.exp(0.5 * np.log1p(relative)))
        else:
            midpoint = float(np.exp(0.5 * (np.log(left) + np.log(right))))
        if not np.isfinite(midpoint) or midpoint <= 0.0:
            raise ValueError("log-frequency band edges are not numerically representable")
        return midpoint

    hz_edges = (
        geometric_midpoint(float(f[first - 1]), float(f[first])),
        geometric_midpoint(float(f[second - 1]), float(f[second])),
    )
    if not f[0] <= hz_edges[0] < hz_edges[1] <= f[-1]:
        raise ValueError("log-frequency band edges are not numerically representable")
    return (
        (slice(0, first), slice(first, second), slice(second, len(f))),
        (hz_edges[0], hz_edges[1]),
    )



def analyze_delay_band_sensitivity(
    frequency_hz: np.ndarray,
    reference_complex: np.ndarray,
    target_complex: np.ndarray,
    delay_candidates_ms: np.ndarray,
    *,
    crossover_priority_hz: float | None = None,
    crossover_priority_multiplier: float = 8.0,
) -> DelayBandSensitivity:
    """Compare tested Delay optima in full and three log-frequency bands.

    The low/middle/high regions are equal-width in log2(frequency), not equal
    width in hertz. At least three samples are required in each region. The
    caller must provide one contiguous, already-qualified common frequency
    band; this function never interpolates or bridges gaps.
    """
    from .numeric import complex_float_array, real_float_array

    try:
        f = real_float_array(frequency_hz, "frequency grid")
        delays = real_float_array(delay_candidates_ms, "Delay candidate grid")
        a = complex_float_array(reference_complex, "reference complex FRF")
        b = complex_float_array(target_complex, "target complex FRF")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "frequency and Delay grids must contain real numeric values; "
            "complex FRFs must contain numeric values"
        ) from exc
    if (f.ndim != 1 or len(f) < 9 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency grid must be finite, increasing and contain at least 9 bins")
    if a.shape != f.shape or b.shape != f.shape:
        raise ValueError("complex FRFs must match the frequency grid")
    if (not np.all(np.isfinite(a.real)) or not np.all(np.isfinite(a.imag))
            or not np.all(np.isfinite(b.real)) or not np.all(np.isfinite(b.imag))
            or np.any((a.real == 0.0) & (a.imag == 0.0))
            or np.any((b.real == 0.0) & (b.imag == 0.0))):
        raise ValueError("complex FRFs must be finite and non-zero")
    if (delays.ndim != 1 or len(delays) < 2 or not np.all(np.isfinite(delays))
            or np.any(np.diff(delays) <= 0.0) or not np.any(delays == 0.0)):
        raise ValueError("Delay candidates must be finite, increasing and include zero")

    if crossover_priority_hz is not None:
        try:
            crossover_priority_hz = finite_real_float(
                crossover_priority_hz, "crossover priority frequency"
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("crossover priority must be a finite positive real number") from exc
        if crossover_priority_hz <= 0.0 or not f[0] <= crossover_priority_hz <= f[-1]:
            raise ValueError("crossover priority must lie inside the measured frequency support")
    try:
        crossover_priority_multiplier = finite_real_float(
            crossover_priority_multiplier, "crossover priority multiplier"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("crossover priority multiplier must be finite and non-negative") from exc
    if crossover_priority_multiplier < 0.0:
        raise ValueError("crossover priority multiplier must be finite and non-negative")
    band_slices, band_edges_hz = _log_frequency_band_slices(f)
    optima = (
        _best_delay(
            f, a, b, delays,
            crossover_priority_hz=crossover_priority_hz,
            crossover_priority_multiplier=crossover_priority_multiplier,
        ),
        *(
            _best_delay(
                f[band], a[band], b[band], delays,
                crossover_priority_hz=crossover_priority_hz,
                crossover_priority_multiplier=crossover_priority_multiplier,
            )
            for band in band_slices
        ),
    )
    spread = float(max(optima) - min(optima))
    if not np.isfinite(spread):
        raise ValueError("frequency-band Delay spread is not numerically representable")
    return DelayBandSensitivity(
        full_band_delay_ms=optima[0],
        low_band_delay_ms=optima[1],
        middle_band_delay_ms=optima[2],
        high_band_delay_ms=optima[3],
        spread_ms=float(spread),
        band_edges_hz=band_edges_hz,
    )
