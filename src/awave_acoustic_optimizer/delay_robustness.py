"""Deterministic robustness checks for complex-FRF Delay recommendations."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

from .numeric import finite_real_float, scale_complex_arrays, score_drop_exceeds_tolerance
from .alignment import crossover_weighted_log_frequency_weights, delay_phase_transfer


@dataclass(frozen=True)
class DelayNoiseLevelResult:
    """Monte-Carlo Delay distribution for one assumed phase-noise level."""

    phase_noise_rms_deg: float
    median_delay_ms: float
    percentile_05_delay_ms: float
    percentile_95_delay_ms: float
    unique_delay_fraction: float


@dataclass(frozen=True)
class DelayRobustnessResult:
    """Sensitivity to phase perturbations and to delay-grid refinement."""

    baseline_delay_ms: float
    refined_grid_delay_ms: float
    grid_refinement_delta_ms: float
    trials_per_noise_level: int
    seed: int
    noise_results: tuple[DelayNoiseLevelResult, ...]


def _validate_inputs(
    frequency_hz: np.ndarray,
    reference_complex: np.ndarray,
    target_complex: np.ndarray,
    delay_candidates_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    if (f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency grid must be finite, positive, increasing and contain at least 3 bins")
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
    return f, a, b, delays


def _best_delay(
    f: np.ndarray, a: np.ndarray, b: np.ndarray, delays: np.ndarray,
    *, crossover_priority_hz: float | None = None,
    crossover_priority_multiplier: float = 8.0,
) -> float:
    anchors = () if crossover_priority_hz is None else (float(crossover_priority_hz),)
    weights = crossover_weighted_log_frequency_weights(
        f, anchors, multiplier=float(crossover_priority_multiplier)
    )
    scale, (normalized_a, normalized_b) = scale_complex_arrays(
        (a, b), "Delay robustness responses"
    )
    if scale <= 0.0:
        raise ValueError("FRFs have no usable energy")
    denominator = float(np.sum(
        weights * (np.abs(normalized_a) + np.abs(normalized_b)) ** 2
    ))
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("FRFs have no usable energy")
    best_score = -np.inf
    maximum_score = -np.inf
    best_delay = 0.0
    for delay in delays:
        shifted = normalized_b * delay_phase_transfer(f, float(delay))
        score = max(
            float(np.sum(weights * np.abs(normalized_a + shifted) ** 2)),
            float(np.sum(weights * np.abs(normalized_a - shifted) ** 2)),
        ) / denominator
        if not np.isfinite(score):
            raise ValueError("Delay robustness score is not numerically representable")
        maximum_score = max(maximum_score, score)
        candidate_preference = (abs(float(delay)), 0 if float(delay) >= 0.0 else 1)
        best_preference = (abs(best_delay), 0 if best_delay >= 0.0 else 1)
        eligible = not score_drop_exceeds_tolerance(maximum_score, score, 1e-12)
        selected_outside_tolerance = score_drop_exceeds_tolerance(maximum_score, best_score, 1e-12)
        if eligible and (selected_outside_tolerance or candidate_preference < best_preference):
            best_score = score
            best_delay = float(delay)
    return best_delay



def _linear_percentiles(values: np.ndarray, quantiles: tuple[float, ...]) -> tuple[float, ...]:
    """Compute NumPy-style linear quantiles without opposite-sign overflow."""
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if ordered.ndim != 1 or len(ordered) == 0 or not np.all(np.isfinite(ordered)):
        raise ValueError("quantile samples must be a non-empty finite one-dimensional array")
    results = []
    for quantile in quantiles:
        if not np.isfinite(quantile) or not 0.0 <= quantile <= 1.0:
            raise ValueError("quantiles must be finite values in [0, 1]")
        rank = (len(ordered) - 1) * float(quantile)
        lower_index = int(np.floor(rank))
        upper_index = min(lower_index + 1, len(ordered) - 1)
        fraction = rank - lower_index
        lower = float(ordered[lower_index])
        upper = float(ordered[upper_index])
        if (lower < 0.0 < upper) or (upper < 0.0 < lower):
            value = lower * (1.0 - fraction) + upper * fraction
        else:
            value = lower + (upper - lower) * fraction
        if not np.isfinite(value):
            raise ValueError("linear quantile is not numerically representable")
        results.append(float(value))
    return tuple(results)


def _noise_level_rng(seed: int, level_deg: float) -> np.random.Generator:
    """Create an order-independent deterministic RNG stream for one noise level."""
    payload = f"{seed}:{float(level_deg).hex()}".encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=16).digest()
    words = np.frombuffer(digest, dtype="<u4").astype(np.uint64).tolist()
    return np.random.default_rng(np.random.SeedSequence([seed, *words]))



def analyze_delay_robustness(
    frequency_hz: np.ndarray,
    reference_complex: np.ndarray,
    target_complex: np.ndarray,
    delay_candidates_ms: np.ndarray,
    *,
    phase_noise_rms_levels_deg: tuple[float, ...] | list[float] = (0.25, 0.5, 1.0, 2.0),
    trials_per_level: int = 100,
    seed: int = 0,
    crossover_priority_hz: float | None = None,
    crossover_priority_multiplier: float = 8.0,
) -> DelayRobustnessResult:
    """Estimate Delay sensitivity to phase noise and candidate-grid spacing.

    Independent zero-mean Gaussian phase perturbations are applied to the
    target FRF at each frequency bin. This is a controlled sensitivity
    experiment, not a model of every REW/microphone/room error source.
    The RNG is seeded so identical inputs produce identical results.

    Grid refinement inserts every adjacent candidate midpoint. It reports
    only the change in the optimum; it does not claim that the refined grid
    is closer to the physical delay without adequate frequency support.
    """
    f, a, b, delays = _validate_inputs(
        frequency_hz, reference_complex, target_complex, delay_candidates_ms
    )
    if type(trials_per_level) is not int or trials_per_level < 10:
        raise ValueError("trials_per_level must be an integer of at least 10")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    levels = tuple(phase_noise_rms_levels_deg)
    if (not levels or any(
        isinstance(level, bool) or not isinstance(level, (int, float))
        or not np.isfinite(level) or level < 0.0
        for level in levels
    )):
        raise ValueError("phase-noise levels must be finite non-negative numbers")
    if len(set(float(level) for level in levels)) != len(levels):
        raise ValueError("phase-noise levels must be unique")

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
    sigma_radians_by_level = {
        float(level): float(np.deg2rad(float(level))) for level in levels
    }
    if any(
        not np.isfinite(sigma) or sigma <= 0.0
        for sigma in sigma_radians_by_level.values()
        if sigma != 0.0
    ):
        raise ValueError(
            "positive phase-noise levels must remain finite and non-zero "
            "when converted to radians"
        )
    minimum_resolvable_sigma = 4.0 * np.finfo(np.float64).eps
    if any(
        float(level) > 0.0
        and sigma_radians_by_level[float(level)] < minimum_resolvable_sigma
        for level in levels
    ):
        raise ValueError(
            "positive phase-noise level is below the resolvable float64 "
            "phase-rotation scale"
        )

    objective = {
        "crossover_priority_hz": crossover_priority_hz,
        "crossover_priority_multiplier": crossover_priority_multiplier,
    }
    baseline = _best_delay(f, a, b, delays, **objective)
    midpoints = delays[:-1] + 0.5 * (delays[1:] - delays[:-1])
    refined = np.sort(np.concatenate((delays, midpoints)))
    refined_delay = _best_delay(f, a, b, refined, **objective)
    refinement_delta = float(refined_delay - baseline)
    if not np.isfinite(refinement_delta):
        raise ValueError("Delay-grid refinement delta is not numerically representable")
    results = []
    for level in levels:
        rng = _noise_level_rng(seed, float(level))
        estimates = np.empty(trials_per_level, dtype=np.float64)
        sigma_rad = sigma_radians_by_level[float(level)]
        for trial in range(trials_per_level):
            if sigma_rad >= 20.0:
                # For a wrapped normal, all non-zero Fourier coefficients are
                # below exp(-200) at this threshold. Uniform circular noise is
                # therefore indistinguishable at float64 precision and avoids
                # unreliable argument reduction of enormous Gaussian angles.
                phase_error = rng.uniform(-np.pi, np.pi, size=len(f))
            else:
                phase_error = rng.normal(0.0, sigma_rad, size=len(f))
            noisy_target = b * np.exp(1j * phase_error)
            if sigma_rad > 0.0 and np.any(noisy_target == b):
                raise ValueError(
                    "phase-noise perturbation is lost at one or more complex FRF bins "
                    "at float64 resolution"
                )
            estimates[trial] = _best_delay(f, a, noisy_target, delays, **objective)
        unique_fraction = len(np.unique(estimates)) / trials_per_level
        p05, median, p95 = _linear_percentiles(estimates, (0.05, 0.50, 0.95))
        results.append(DelayNoiseLevelResult(
            phase_noise_rms_deg=float(level),
            median_delay_ms=float(median),
            percentile_05_delay_ms=float(p05),
            percentile_95_delay_ms=float(p95),
            unique_delay_fraction=float(unique_fraction),
        ))
    return DelayRobustnessResult(
        baseline_delay_ms=baseline,
        refined_grid_delay_ms=refined_delay,
        grid_refinement_delta_ms=refinement_delta,
        trials_per_noise_level=trials_per_level,
        seed=seed,
        noise_results=tuple(results),
    )
