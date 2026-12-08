"""Explainable, fail-closed synthesis of Delay recommendation diagnostics."""
from __future__ import annotations

import math
from numbers import Real
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .alignment import PairAlignmentResult
from .delay_robustness import (
    DelayRobustnessResult,
    analyze_delay_robustness,
)
from .delay_sensitivity import (
    DelayBandSensitivity,
    analyze_delay_band_sensitivity,
)
from .numeric import real_float_array


ReliabilityStatus = Literal["supported", "caution", "insufficient_evidence"]


def _is_real_number(value: object) -> bool:
    """Accept real numeric scalars, but never bools or numeric-looking text."""
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_))


def _quantile_is_attainable_on_delay_grid(
    value: float, delays: np.ndarray, trial_count: int, quantile: float,
) -> bool:
    """Check NumPy's linear sample quantile can arise from grid-valued trials."""
    rank = (trial_count - 1) * quantile
    lower_rank = math.floor(rank)
    fraction = rank - lower_rank
    grid = np.unique(delays)
    if fraction == 0.0:
        nearest = int(np.searchsorted(grid, value))
        candidates = grid[max(0, nearest - 1):min(len(grid), nearest + 1)]
        return any(
            abs(float(candidate) - value)
            <= 4.0 * max(math.ulp(float(candidate)), math.ulp(value))
            for candidate in candidates
        )
    for lower in grid:
        start = int(np.searchsorted(grid, lower, side="left"))
        upper_values = grid[start:]
        lower_value = float(lower)
        opposite_sign = (lower_value < 0.0) & (upper_values > 0.0)
        expected = np.empty_like(upper_values)
        # Difference-based interpolation is accurate for same-sign endpoints,
        # but upper-lower can overflow when the interval spans large opposite
        # signs. A convex weighted sum is bounded by the finite endpoints.
        expected[opposite_sign] = (
            lower_value * (1.0 - fraction)
            + upper_values[opposite_sign] * fraction
        )
        expected[~opposite_sign] = (
            lower_value
            + (upper_values[~opposite_sign] - lower_value) * fraction
        )
        if not np.all(np.isfinite(expected)):
            continue
        tolerance = 8.0 * max(
            math.ulp(value), math.ulp(lower_value),
            float(np.max(np.spacing(np.abs(expected)))) if len(expected) else 0.0,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            differences = np.abs(expected - value)
        if np.any(differences <= tolerance):
            return True
    return False


@dataclass(frozen=True)
class DelayReliabilityPolicy:
    """Explicit tolerances; time tolerances scale from measured bandwidth/grid.

    No combined confidence score is calculated. The defaults compare band
    disagreement and noise spread with the first-null delay-resolution scale,
    and grid refinement with half the coarsest candidate interval.
    """

    max_band_spread_resolution_factor: float = 1.0
    max_noise_interval_resolution_factor: float = 1.0
    max_grid_refinement_step_factor: float = 0.5
    minimum_nonlocal_margin_fraction: float = 0.05
    minimum_competing_peak_margin_fraction: float = 0.05
    minimum_frequency_span_octaves: float = 1.0
    minimum_bins_per_octave: float = 3.0
    maximum_gap_to_median_ratio: float = 3.0
    maximum_resolution_to_delay_step_ratio: float = 1.0
    maximum_search_span_alias_fraction: float = 1.0

    def __post_init__(self) -> None:
        values = (
            self.max_band_spread_resolution_factor,
            self.max_noise_interval_resolution_factor,
            self.max_grid_refinement_step_factor,
            self.minimum_nonlocal_margin_fraction,
            self.minimum_competing_peak_margin_fraction,
            self.minimum_frequency_span_octaves,
            self.minimum_bins_per_octave,
            self.maximum_gap_to_median_ratio,
            self.maximum_resolution_to_delay_step_ratio,
            self.maximum_search_span_alias_fraction,
        )
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or v < 0.0 for v in values):
            raise ValueError("policy thresholds must be finite non-negative numbers")
        if self.minimum_nonlocal_margin_fraction > 1.0:
            raise ValueError("minimum_nonlocal_margin_fraction cannot exceed 1")
        if self.minimum_competing_peak_margin_fraction > 1.0:
            raise ValueError("minimum_competing_peak_margin_fraction cannot exceed 1")
        if self.maximum_search_span_alias_fraction > 1.0:
            raise ValueError("maximum_search_span_alias_fraction cannot exceed 1")


@dataclass(frozen=True)
class DelayReliabilityAssessment:
    """Evidence and conservative disposition for one Delay candidate."""

    status: ReliabilityStatus
    candidate_delay_ms: float
    reasons: tuple[str, ...]
    delay_resolution_ms: float | None
    nonlocal_margin_fraction: float | None
    band_spread_ms: float | None
    worst_noise_interval_ms: float | None
    grid_refinement_delta_ms: float | None
    delay_alias_period_ms: float | None
    search_span_alias_fraction: float | None
    diagnostics_complete: bool
    delay_boundary_peak: bool
    delay_local_peak_count: int
    competing_local_peak_margin_fraction: float | None
    frequency_span_octaves: float | None
    bins_per_octave: float | None
    maximum_gap_to_median_ratio: float | None


def assess_delay_reliability(
    pair_result: PairAlignmentResult,
    band_sensitivity: DelayBandSensitivity | None,
    robustness: DelayRobustnessResult | None,
    delay_candidates_ms: np.ndarray,
    *,
    policy: DelayReliabilityPolicy = DelayReliabilityPolicy(),
) -> DelayReliabilityAssessment:
    """Combine independent diagnostics without averaging unlike quantities.

    Missing diagnostics, a flat objective, absent nonlocal alternative, or
    inconsistent baseline optima withhold support. Caution is returned when
    supplied evidence exceeds explicit policy tolerances. This is a decision
    aid, not a probability that the delay is physically correct.
    """
    try:
        delays = real_float_array(delay_candidates_ms, "delay candidates")
    except (TypeError, ValueError) as exc:
        raise ValueError("delay candidates must contain real numeric values") from exc
    if (delays.ndim != 1 or len(delays) < 2 or not np.all(np.isfinite(delays))
            or np.any(np.diff(delays) <= 0.0) or not np.any(delays == 0.0)):
        raise ValueError("delay candidates must be finite, increasing and include zero")

    try:
        if not all(_is_real_number(value) for value in (
            pair_result.delay_resolution_ms, pair_result.delay_correction_ms,
        )):
            raise ValueError("Delay values must be real numeric scalars")
        resolution = float(pair_result.delay_resolution_ms)
        candidate = float(pair_result.delay_correction_ms)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("pair result must contain numeric Delay and resolution values") from exc
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("pair result must contain a positive delay resolution")
    step = float(np.min(np.diff(delays)))
    if not math.isfinite(candidate) or not np.any(delays == candidate):
        raise ValueError("pair result Delay must be present in the supplied candidate grid")
    reasons: list[str] = []
    blockers: list[str] = []
    cautions: list[str] = []

    # PairAlignmentResult is a public data object and may be reconstructed or
    # loaded from external data. Validate its internal evidence before use.
    try:
        if not all(_is_real_number(value) for value in (
            pair_result.score, pair_result.delay_score_spread,
            pair_result.nonlocal_delay_margin, pair_result.alternative_delay_ms,
            pair_result.competing_local_peak_margin,
            pair_result.crossover_priority_multiplier,
            pair_result.crossover_priority_hz,
        ) if value is not None):
            raise ValueError("pair diagnostic values must be real numeric scalars")
        score = float(pair_result.score)
        spread = float(pair_result.delay_score_spread)
        overlap_bins = pair_result.overlap_bins
        evaluated = pair_result.evaluated_candidates
        polarity = pair_result.polarity_deg
        boundary_peak = pair_result.delay_boundary_peak
        local_peak_count = pair_result.delay_local_peak_count
        margin_value = (
            None if pair_result.nonlocal_delay_margin is None
            else float(pair_result.nonlocal_delay_margin)
        )
        alternative_value = (
            None if pair_result.alternative_delay_ms is None
            else float(pair_result.alternative_delay_ms)
        )
        peak_margin_value = (
            None if pair_result.competing_local_peak_margin is None
            else float(pair_result.competing_local_peak_margin)
        )
        pair_valid = (
            not any(isinstance(value, (bool, np.bool_)) for value in (
                pair_result.score, pair_result.delay_score_spread,
                pair_result.overlap_bins, pair_result.evaluated_candidates,
                pair_result.polarity_deg,
                pair_result.delay_local_peak_count, pair_result.nonlocal_delay_margin,
                pair_result.alternative_delay_ms,
                pair_result.competing_local_peak_margin,
            ))
            and math.isfinite(score) and 0.0 <= score <= 1.0
            and math.isfinite(spread) and spread >= 0.0
            and type(overlap_bins) is int and overlap_bins >= 3
            and type(evaluated) is int and evaluated > 0
            and type(polarity) is int and polarity in (0, 180)
            and type(boundary_peak) is bool
            and type(local_peak_count) is int and local_peak_count >= 0
            and (margin_value is None or (
                math.isfinite(margin_value) and margin_value >= 0.0
            ))
            and (alternative_value is None or (
                math.isfinite(alternative_value)
                and np.any(delays == alternative_value)
                and alternative_value != candidate
            ))
            and (peak_margin_value is None or (
                math.isfinite(peak_margin_value) and peak_margin_value >= 0.0
            ))
            and (margin_value is None or margin_value <= spread)
            and (peak_margin_value is None or peak_margin_value <= spread)
            and math.isfinite(float(pair_result.crossover_priority_multiplier))
            and float(pair_result.crossover_priority_multiplier) >= 0.0
            and (pair_result.crossover_priority_hz is None or (
                math.isfinite(float(pair_result.crossover_priority_hz))
                and float(pair_result.crossover_priority_hz) > 0.0
            ))
        )
    except (AttributeError, TypeError, ValueError, OverflowError):
        pair_valid = False
        score = spread = math.nan
        overlap_bins = evaluated = 0
        polarity = None
        boundary_peak = False
        local_peak_count = -1
        margin_value = alternative_value = peak_margin_value = None
    if not pair_valid:
        blockers.append("Pair alignment result contains invalid or inconsistent diagnostics")

    span_octaves = bins_per_octave = gap_ratio = None
    median_step_hz = maximum_gap_hz = None
    try:
        span_octaves = pair_result.frequency_span_octaves
        bins_per_octave = pair_result.bins_per_octave
        gap_ratio = pair_result.maximum_gap_to_median_ratio
        raw_support_values = (
            span_octaves, bins_per_octave, gap_ratio,
            pair_result.median_frequency_step_hz,
            pair_result.maximum_frequency_gap_hz,
            pair_result.median_log_frequency_step_octaves,
            pair_result.maximum_log_frequency_gap_octaves,
        )
        if not all(_is_real_number(value) for value in raw_support_values):
            raise ValueError("frequency-support evidence must use real numeric scalars")
        support_values = tuple(float(value) for value in raw_support_values)
        support_valid = (
            all(math.isfinite(value) for value in support_values)
            and all(value > 0.0 for value in support_values)
            and support_values[3] <= support_values[4] + 1e-12
            and support_values[5] <= support_values[6] + 1e-12
            and math.isclose(
                support_values[2], support_values[6] / support_values[5],
                rel_tol=1e-6, abs_tol=1e-9,
            )
            and support_values[2] >= 1.0 - 1e-12
        )
    except (TypeError, ValueError, OverflowError):
        support_valid = False
    if not support_valid:
        blockers.append("Frequency-support diagnostics are missing, invalid or internally inconsistent")
        span_octaves = bins_per_octave = gap_ratio = None
    else:
        (span_octaves, bins_per_octave, gap_ratio, median_step_hz,
         maximum_gap_hz, median_log_step_octaves,
         maximum_log_gap_octaves) = support_values
        if support_values[0] < policy.minimum_frequency_span_octaves:
            blockers.append("Measured frequency span is too narrow for the configured Delay policy")
        if support_values[1] < policy.minimum_bins_per_octave:
            blockers.append("Frequency sampling is too sparse per octave for the configured Delay policy")
        if support_values[2] > policy.maximum_gap_to_median_ratio:
            blockers.append("A log-frequency gap is too large relative to the median log-frequency step")
    if resolution / step > policy.maximum_resolution_to_delay_step_ratio:
        blockers.append("Frequency bandwidth cannot resolve Delay changes at the supplied candidate-grid spacing")
    raw_alias_period = pair_result.delay_alias_period_ms
    alias_period = None
    search_span_alias_fraction = None
    if raw_alias_period is not None:
        try:
            if (isinstance(raw_alias_period, (bool, np.bool_))
                    or not isinstance(raw_alias_period, (
                        int, float, np.integer, np.floating
                    ))):
                raise ValueError
            alias_period = float(raw_alias_period)
            if not math.isfinite(alias_period) or alias_period <= 0.0:
                raise ValueError
            search_span = float(delays[-1] - delays[0])
            if not math.isfinite(search_span) or search_span <= 0.0:
                raise ValueError
            search_span_alias_fraction = search_span / alias_period
            if not math.isfinite(search_span_alias_fraction):
                raise ValueError
            if search_span_alias_fraction > policy.maximum_search_span_alias_fraction:
                blockers.append("Delay search interval spans more than the permitted fraction of the uniform-grid alias period")
        except (TypeError, ValueError, OverflowError):
            alias_period = None
            search_span_alias_fraction = None
            blockers.append("Uniform-grid Delay alias period is invalid")

    margin_fraction = None
    if boundary_peak:
        blockers.append("Best score reaches a Delay search boundary; the search interval may truncate the optimum")
    if local_peak_count == 0 and not boundary_peak:
        blockers.append("No interior local maximum was resolved on the Delay candidate grid")
    competing_peak_fraction = None
    if local_peak_count >= 2:
        if peak_margin_value is None:
            blockers.append("Competing local Delay peaks lack a valid separation measure")
        elif spread > 0.0:
            competing_peak_fraction = peak_margin_value / spread
            if competing_peak_fraction < policy.minimum_competing_peak_margin_fraction:
                blockers.append("Two or more local Delay peaks have insufficient score separation")
    if not math.isfinite(spread) or spread <= 1e-12:
        blockers.append("Delay objective is flat or numerically indistinguishable across the tested grid")
    if margin_value is None or alternative_value is None:
        blockers.append("No separated nonlocal Delay alternative is available for comparison")
    elif abs(alternative_value - candidate) < 2.0 * step:
        blockers.append("Reported nonlocal Delay alternative is not sufficiently separated from the selected candidate")
    elif spread > 0.0:
        margin_fraction = margin_value / spread
        if not math.isfinite(margin_fraction) or margin_fraction < policy.minimum_nonlocal_margin_fraction:
            blockers.append("Best Delay is not sufficiently separated from the strongest nonlocal alternative")

    if band_sensitivity is None:
        blockers.append("Frequency-band sensitivity diagnostics are missing")
        band_spread = None
    else:
        try:
            band_values = (
                band_sensitivity.full_band_delay_ms,
                band_sensitivity.low_band_delay_ms,
                band_sensitivity.middle_band_delay_ms,
                band_sensitivity.high_band_delay_ms,
                band_sensitivity.spread_ms,
                *band_sensitivity.band_edges_hz,
            )
            if not all(_is_real_number(value) for value in band_values):
                raise ValueError("frequency-band evidence must use real numeric scalars")
            band_numeric = tuple(float(value) for value in band_values)
            band_optima = band_numeric[:4]
            measured_band_spread = max(band_optima) - min(band_optima)
            band_valid = (
                all(math.isfinite(value) for value in band_numeric)
                and all(np.any(delays == optimum) for optimum in band_optima)
                and band_numeric[4] >= 0.0
                and math.isclose(
                    band_numeric[4], measured_band_spread,
                    rel_tol=1e-7, abs_tol=1e-9,
                )
                and band_numeric[5] > 0.0
                and band_numeric[6] > band_numeric[5]
            )
        except (TypeError, ValueError, OverflowError):
            band_valid = False
        if not band_valid:
            blockers.append("Frequency-band sensitivity result is invalid")
            band_spread = None
        else:
            band_spread = band_numeric[4]
            if band_spread > resolution * policy.max_band_spread_resolution_factor:
                cautions.append("Low/middle/high frequency bands prefer materially different Delay values")
            if abs(band_numeric[0] - candidate) > resolution:
                blockers.append("Full-band sensitivity optimum disagrees with pair optimizer beyond frequency resolution")

    if robustness is None:
        blockers.append("Phase-noise and grid-refinement diagnostics are missing")
        noise_width = None
        refinement_delta = None
    else:
        try:
            robustness_values = (
                robustness.baseline_delay_ms,
                robustness.refined_grid_delay_ms,
                robustness.grid_refinement_delta_ms,
                robustness.trials_per_noise_level,
                robustness.seed,
            )
            if not all(_is_real_number(value) for value in robustness_values):
                raise ValueError("robustness evidence must use real numeric scalars")
            baseline = float(robustness.baseline_delay_ms)
            refined_delay = float(robustness.refined_grid_delay_ms)
            refinement_raw = float(robustness.grid_refinement_delta_ms)
            noise_levels = tuple(robustness.noise_results)
            refined_midpoints = delays[:-1] + 0.5 * (delays[1:] - delays[:-1])
            refined_candidates = np.sort(np.concatenate((delays, refined_midpoints)))
            robustness_valid = (
                math.isfinite(baseline) and math.isfinite(refined_delay)
                and math.isfinite(refinement_raw)
                and np.any(delays == baseline)
                and np.any(refined_candidates == refined_delay)
                and type(robustness.trials_per_noise_level) is int
                and robustness.trials_per_noise_level >= 10
                and type(robustness.seed) is int and robustness.seed >= 0
                and bool(noise_levels)
            )
            seen_noise_levels: set[float] = set()
            for item in noise_levels:
                raw_noise_values = (
                    item.phase_noise_rms_deg, item.median_delay_ms,
                    item.percentile_05_delay_ms, item.percentile_95_delay_ms,
                    item.unique_delay_fraction,
                )
                if not all(_is_real_number(value) for value in raw_noise_values):
                    raise ValueError("phase-noise evidence must use real numeric scalars")
                level, median, p05, p95, unique = tuple(
                    float(value) for value in raw_noise_values
                )
                unique_count_estimate = unique * robustness.trials_per_noise_level
                nearest_unique_count = round(unique_count_estimate)
                unique_count_roundoff = 4.0 * math.ulp(
                    max(1.0, abs(unique_count_estimate))
                )
                unique_fraction_valid = (
                    1 <= nearest_unique_count <= robustness.trials_per_noise_level
                    and abs(unique_count_estimate - nearest_unique_count)
                    <= unique_count_roundoff
                )
                if not (
                    all(math.isfinite(v) for v in (level, median, p05, p95, unique))
                    and level >= 0.0 and level not in seen_noise_levels
                    and p05 <= median <= p95
                    and delays[0] <= p05 <= p95 <= delays[-1]
                    and all(
                        _quantile_is_attainable_on_delay_grid(value, delays,
                            robustness.trials_per_noise_level, quantile)
                        for value, quantile in ((p05, 0.05), (median, 0.50), (p95, 0.95))
                    )
                    and unique_fraction_valid
                ):
                    robustness_valid = False
                    break
                seen_noise_levels.add(level)
            # A zero-noise control is useful, but cannot establish robustness.
            if not any(level > 0.0 for level in seen_noise_levels):
                robustness_valid = False
        except (AttributeError, TypeError, ValueError, OverflowError):
            robustness_valid = False
            noise_levels = ()
            baseline = refined_delay = refinement_raw = math.nan
        if not robustness_valid:
            blockers.append("Phase-noise robustness result is invalid or incomplete")
            noise_width = None
            refinement_delta = None
        else:
            if abs(baseline - candidate) > resolution:
                blockers.append("Robustness baseline disagrees with pair optimizer beyond frequency resolution")
            worst = max(noise_levels, key=lambda item: float(item.phase_noise_rms_deg))
            measured_noise_width = float(
                worst.percentile_95_delay_ms - worst.percentile_05_delay_ms
            )
            if not math.isfinite(measured_noise_width) or measured_noise_width < 0.0:
                blockers.append(
                    "Phase-noise percentile interval width is not representable as a finite Delay span"
                )
                noise_width = None
            else:
                noise_width = measured_noise_width
                if noise_width > resolution * policy.max_noise_interval_resolution_factor:
                    cautions.append("Delay distribution broadens beyond the configured resolution tolerance under phase noise")
            refinement_delta = abs(refinement_raw)
            refinement_difference = (refined_delay - baseline) - refinement_raw
            refinement_roundoff = 8.0 * max(
                math.ulp(refined_delay), math.ulp(baseline), math.ulp(refinement_raw)
            )
            if abs(refinement_difference) > refinement_roundoff:
                blockers.append("Delay-grid refinement delta is inconsistent with its reported optima")
            elif refinement_delta > step * policy.max_grid_refinement_step_factor:
                cautions.append("Recommendation moves materially when the Delay candidate grid is refined")

    if blockers:
        status: ReliabilityStatus = "insufficient_evidence"
        reasons.extend(blockers)
        reasons.extend(cautions)
    elif cautions:
        status = "caution"
        reasons.extend(cautions)
    else:
        status = "supported"
        reasons.append("All supplied diagnostics satisfy the explicit reliability policy")

    return DelayReliabilityAssessment(
        status=status,
        candidate_delay_ms=candidate,
        reasons=tuple(reasons),
        delay_resolution_ms=resolution,
        nonlocal_margin_fraction=margin_fraction,
        band_spread_ms=band_spread,
        worst_noise_interval_ms=noise_width,
        grid_refinement_delta_ms=refinement_delta,
        delay_alias_period_ms=alias_period,
        search_span_alias_fraction=search_span_alias_fraction,
        diagnostics_complete=not blockers and band_sensitivity is not None and robustness is not None,
        delay_boundary_peak=boundary_peak,
        delay_local_peak_count=local_peak_count,
        competing_local_peak_margin_fraction=competing_peak_fraction,
        frequency_span_octaves=None if span_octaves is None else float(span_octaves),
        bins_per_octave=None if bins_per_octave is None else float(bins_per_octave),
        maximum_gap_to_median_ratio=None if gap_ratio is None else float(gap_ratio),
    )



def analyze_pair_delay_reliability(
    pair_result: PairAlignmentResult,
    frequency_hz: np.ndarray,
    reference_complex: np.ndarray,
    target_complex: np.ndarray,
    delay_candidates_ms: np.ndarray,
    *,
    policy: DelayReliabilityPolicy = DelayReliabilityPolicy(),
    phase_noise_rms_levels_deg: tuple[float, ...] | list[float] = (0.25, 0.5, 1.0, 2.0),
    trials_per_level: int = 100,
    seed: int = 0,
) -> DelayReliabilityAssessment:
    """Run all Delay reliability diagnostics with the exact pair objective.

    The caller must pass the same contiguous, validated common-band FRFs and
    Delay candidate grid used by optimize_pair. Phase Rotation is deliberately
    excluded because the current band/noise perturbation models do not model
    a frequency-dependent DSP Phase Rotation transfer.
    """
    if not isinstance(pair_result, PairAlignmentResult):
        raise TypeError("pair_result must be a PairAlignmentResult")
    if type(pair_result.phase_rotation_optimized) is not bool:
        raise ValueError("pair result has an invalid Phase Rotation optimization flag")
    if pair_result.phase_rotation_optimized:
        raise ValueError(
            "integrated Delay reliability does not support Phase Rotation-optimized results"
        )
    band_sensitivity = analyze_delay_band_sensitivity(
        frequency_hz,
        reference_complex,
        target_complex,
        delay_candidates_ms,
        crossover_priority_hz=pair_result.crossover_priority_hz,
        crossover_priority_multiplier=pair_result.crossover_priority_multiplier,
    )
    robustness = analyze_delay_robustness(
        frequency_hz,
        reference_complex,
        target_complex,
        delay_candidates_ms,
        phase_noise_rms_levels_deg=phase_noise_rms_levels_deg,
        trials_per_level=trials_per_level,
        seed=seed,
        crossover_priority_hz=pair_result.crossover_priority_hz,
        crossover_priority_multiplier=pair_result.crossover_priority_multiplier,
    )
    return assess_delay_reliability(
        pair_result,
        band_sensitivity,
        robustness,
        delay_candidates_ms,
        policy=policy,
    )
