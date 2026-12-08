"""Identify candidate Phase Rotation transfer models from phase-coherent REW FRFs.

The identifier is deliberately conservative: sparse hardware-angle samples can
compare simple all-pass candidates, but cannot validate the undocumented A10D
implementation or certify unmeasured intermediate settings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .alignment import _log_frequency_weights as _alignment_log_frequency_weights
from .numeric import finite_real_float, real_float_array, scale_complex_arrays
from .phase_models import first_order_all_pass, second_order_all_pass


@dataclass(frozen=True)
class RotationMeasurement:
    """One REW response captured at a known A10D Phase Rotation setting."""

    angle_deg: int
    frequency_hz: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray
    timing_reference_id: str
    measurement_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.measurement_id, str):
            raise TypeError("measurement_id must be a string")
        if (type(self.angle_deg) is not int or not 0 <= self.angle_deg <= 360
                or self.angle_deg % 6):
            raise ValueError("measurement angle must be an A10D 6-degree setting")
        if not isinstance(self.timing_reference_id, str) or not self.timing_reference_id.strip():
            raise ValueError("a non-empty common timing_reference_id is required")
        f = real_float_array(self.frequency_hz, "measurement frequency")
        mag = real_float_array(self.magnitude_db, "measurement magnitude")
        phase = real_float_array(self.phase_deg, "measurement phase")
        if (f.ndim != 1 or len(f) < 8 or mag.shape != f.shape or phase.shape != f.shape
                or not np.all(np.isfinite(f)) or not np.all(np.isfinite(mag))
                or not np.all(np.isfinite(phase)) or np.any(f <= 0)
                or np.any(np.diff(f) <= 0)):
            raise ValueError("measurement arrays must be finite, matching, and use an increasing frequency grid")
        if np.any(np.abs(phase / 360.0) >= 2.0 ** 52):
            raise ValueError("measurement phase exceeds resolvable float64 cycle count")
        # Modulo reduction cannot recover phase detail finer than the input
        # float64 spacing. Reject values whose representable step exceeds
        # 0.01 degree, even when the cycle count is below the 2**52 limit.
        if np.any(np.spacing(np.abs(phase)) > 0.01):
            raise ValueError(
                "measurement phase precision is insufficient for 0.01-degree modulo accuracy"
            )
        max_linear_db = 20.0 * math.log10(np.finfo(np.float64).max) - 10.0
        min_linear_db = 20.0 * math.log10(np.nextafter(0.0, 1.0)) + 10.0
        if np.any(mag > max_linear_db) or np.any(mag < min_linear_db):
            raise ValueError(
                "measurement magnitude exceeds the finite non-zero float64 complex-FRF range"
            )
        for value in (f, mag, phase):
            value.setflags(write=False)
        object.__setattr__(self, "frequency_hz", f)
        object.__setattr__(self, "magnitude_db", mag)
        object.__setattr__(self, "phase_deg", phase)

    @property
    def complex_response(self) -> np.ndarray:
        amplitude = np.power(10.0, self.magnitude_db / 20.0)
        # Match FrequencyResponse: reduce full-turn phase before radians conversion.
        # Large finite phase values can pass the 2^52-cycle guard but still lose
        # trigonometric accuracy if handed directly to exp().
        wrapped_phase = np.remainder(self.phase_deg, 360.0)
        result = amplitude * np.exp(1j * np.deg2rad(wrapped_phase))
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class CandidateFit:
    angle_deg: int
    family: str
    center_hz: float
    q: float | None
    complex_nrmse: float
    phase_rmse_deg: float
    magnitude_rmse_db: float


@dataclass(frozen=True)
class AngleDiagnostics:
    angle_deg: int
    magnitude_deviation_rms_db: float
    phase_change_min_deg: float
    phase_change_max_deg: float
    best_candidate: CandidateFit
    alternative_candidate: CandidateFit


@dataclass(frozen=True)
class PhaseRotationIdentification:
    """Preliminary fit report; never a validated 61-position DSP transfer model."""

    frequency_hz: np.ndarray
    measured_angles_deg: tuple[int, ...]
    diagnostics: tuple[AngleDiagnostics, ...]
    zero_to_360_magnitude_rms_db: float | None
    zero_to_360_phase_rms_deg: float | None
    common_timing_reference_id: str
    preliminary_only: bool = True
    intermediate_angles_validated: bool = False
    recommendation_allowed: bool = False
    warnings: tuple[str, ...] = ()


def _log_frequency_weights(frequency_hz: np.ndarray) -> np.ndarray:
    """Normalized trapezoidal weights using the shared precision-safe quadrature."""
    weights = _alignment_log_frequency_weights(frequency_hz)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("frequency grid cannot define log-frequency integration weights")
    return weights / total


def _weighted_rms(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sqrt(np.sum(weights * np.square(values))))


def _candidate_complex_nrmse(
    candidate: np.ndarray,
    measured: np.ndarray,
    weights: np.ndarray,
    measured_scale: float,
) -> float:
    """Score candidates against one fixed measured-response RMS scale."""
    scale, (normalized_candidate, normalized_measured) = scale_complex_arrays(
        (candidate, measured), "candidate search responses"
    )
    if scale <= 0.0:
        raise ValueError("candidate fit has no finite non-zero complex scale")
    residual_rms = float(np.sqrt(np.sum(
        weights * np.square(np.abs(normalized_candidate - normalized_measured))
    )))
    if residual_rms == 0.0:
        return 0.0
    log_error = math.log(residual_rms) + math.log(scale) - math.log(measured_scale)
    log_min = math.log(float(np.nextafter(0.0, 1.0)))
    log_max = math.log(float(np.finfo(np.float64).max))
    if log_error < log_min or log_error > log_max:
        raise ValueError(
            "complex NRMSE is outside the representable finite float64 range"
        )
    return math.exp(log_error)


def _candidate_metrics(
    candidate: np.ndarray,
    measured: np.ndarray,
    weights: np.ndarray,
    measured_scale: float,
) -> tuple[float, float, float]:
    # Normalize before subtraction/squaring: finite complex FRFs near the
    # float64 ceiling otherwise overflow even though their relative error is
    # perfectly representable.
    scale, (normalized_candidate, normalized_measured) = scale_complex_arrays(
        (candidate, measured), "candidate fit responses"
    )
    if scale <= 0.0:
        raise ValueError("candidate fit has no finite non-zero complex scale")
    residual = normalized_candidate - normalized_measured
    residual_rms = float(np.sqrt(np.sum(weights * np.square(np.abs(residual)))))
    if residual_rms == 0.0:
        complex_error = 0.0
    else:
        log_complex_error = (
            math.log(residual_rms) + math.log(scale) - math.log(measured_scale)
        )
        log_min = math.log(float(np.nextafter(0.0, 1.0)))
        log_max = math.log(float(np.finfo(np.float64).max))
        if log_complex_error < log_min or log_complex_error > log_max:
            raise ValueError(
                "complex NRMSE is outside the representable finite float64 range"
            )
        complex_error = math.exp(log_complex_error)
    phase_delta = np.angle(candidate, deg=True) - np.angle(measured, deg=True)
    phase_error = np.remainder(phase_delta + 180.0, 360.0) - 180.0
    candidate_magnitude = np.hypot(
        normalized_candidate.real, normalized_candidate.imag
    )
    measured_magnitude = np.hypot(
        normalized_measured.real, normalized_measured.imag
    )
    magnitude_floor = np.nextafter(0.0, 1.0)
    magnitude_error = 20.0 * (
        np.log10(np.maximum(candidate_magnitude, magnitude_floor))
        - np.log10(np.maximum(measured_magnitude, magnitude_floor))
    )
    return complex_error, _weighted_rms(phase_error, weights), _weighted_rms(magnitude_error, weights)



def _relative_complex_response(response: np.ndarray, baseline: np.ndarray, label: str) -> np.ndarray:
    """Divide complex FRFs while rejecting overflow and nonzero-to-zero underflow."""
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ratio = response / baseline
    if not np.all(np.isfinite(ratio.real)) or not np.all(np.isfinite(ratio.imag)):
        raise ValueError(f"{label} relative transfer is not representable as finite complex128")
    lost = (response != 0.0) & (ratio == 0.0)
    if np.any(lost):
        raise ValueError(f"{label} relative transfer underflowed non-zero complex FRF bins to zero")
    return ratio


def _fit_candidates(
    frequency_hz: np.ndarray, measured: np.ndarray, angle_deg: int
) -> tuple[CandidateFit, CandidateFit]:
    """Fit candidates with log-frequency quadrature and deterministic grid refinement.

    Refinement reduces parameter quantization from a single coarse grid. It
    does not imply that either ideal all-pass family describes the A10D circuit.
    """
    weights = _log_frequency_weights(frequency_hz)
    measured_component_scale, (normalized_measured,) = scale_complex_arrays(
        (measured,), "measured relative transfer"
    )
    normalized_magnitude = np.hypot(
        normalized_measured.real, normalized_measured.imag
    )
    if measured_component_scale <= 0.0 or not np.all(np.isfinite(normalized_magnitude)):
        raise ValueError("measured relative transfer has no finite non-zero magnitude")
    normalized_rms = float(
        np.sqrt(np.sum(weights * np.square(normalized_magnitude)))
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        measured_rms = measured_component_scale * normalized_rms
    if not math.isfinite(measured_rms) or measured_rms <= 0.0:
        raise ValueError(
            "measured relative transfer RMS is below the representable float64 range"
        )
    measured_scale = measured_rms
    log_low = math.log(float(frequency_hz[0]))
    log_high = math.log(float(frequency_hz[-1]))

    def score(candidate: np.ndarray) -> float:
        return _candidate_complex_nrmse(
            candidate, measured, weights, measured_scale
        )

    # First-order: coarse global scan followed by four local log-frequency refinements.
    center_grid = np.linspace(log_low, log_high, 96)
    first_best_log = min(
        center_grid,
        key=lambda value: score(first_order_all_pass(frequency_hz, math.exp(float(value)))),
    )
    half_width = (log_high - log_low) / 95.0
    for _ in range(4):
        local = np.linspace(max(log_low, first_best_log - half_width),
                            min(log_high, first_best_log + half_width), 33)
        first_best_log = min(
            local,
            key=lambda value: score(first_order_all_pass(frequency_hz, math.exp(float(value)))),
        )
        half_width = (local[-1] - local[0]) / 32.0
    first_center = math.exp(float(first_best_log))
    first_metrics = _candidate_metrics(
        first_order_all_pass(frequency_hz, first_center), measured, weights, measured_scale
    )
    first_fit = CandidateFit(
        angle_deg, "first_order_all_pass", first_center, None, *first_metrics
    )

    # Second-order: coarse two-dimensional scan, then local coordinate refinement.
    log_q_low, log_q_high = math.log(0.15), math.log(10.0)
    center_grid = np.linspace(log_low, log_high, 64)
    q_grid = np.linspace(log_q_low, log_q_high, 40)
    best = (math.inf, float(center_grid[0]), float(q_grid[0]))
    for log_center in center_grid:
        center = math.exp(float(log_center))
        for log_q in q_grid:
            q = math.exp(float(log_q))
            value = score(second_order_all_pass(frequency_hz, center, q))
            if value < best[0]:
                best = (value, float(log_center), float(log_q))
    center_half = (log_high - log_low) / 63.0
    q_half = (log_q_high - log_q_low) / 39.0
    for _ in range(4):
        centers = np.linspace(max(log_low, best[1] - center_half),
                              min(log_high, best[1] + center_half), 17)
        qs = np.linspace(max(log_q_low, best[2] - q_half),
                         min(log_q_high, best[2] + q_half), 17)
        for log_center in centers:
            center = math.exp(float(log_center))
            for log_q in qs:
                q = math.exp(float(log_q))
                value = score(second_order_all_pass(frequency_hz, center, q))
                if value < best[0]:
                    best = (value, float(log_center), float(log_q))
        center_half = (centers[-1] - centers[0]) / 16.0
        q_half = (qs[-1] - qs[0]) / 16.0
    second_center, second_q = math.exp(best[1]), math.exp(best[2])
    second_metrics = _candidate_metrics(
        second_order_all_pass(frequency_hz, second_center, second_q),
        measured, weights, measured_scale,
    )
    second_fit = CandidateFit(
        angle_deg, "second_order_all_pass", second_center, second_q, *second_metrics
    )
    return tuple(sorted((first_fit, second_fit), key=lambda fit: fit.complex_nrmse))  # type: ignore[return-value]


def identify_phase_rotation(
    measurements: tuple[RotationMeasurement, ...] | list[RotationMeasurement],
    *,
    maximum_magnitude_deviation_rms_db: float = 0.5,
) -> PhaseRotationIdentification:
    """Compare candidate transfer families using complex ratios to the 0-degree FRF.

    No per-measurement phase re-zeroing or linear-delay removal is performed.
    Such corrections would erase real DSP behavior unless independently
    established by an external timing reference. Error metrics integrate over
    log-frequency, so dense high-frequency bins do not dominate merely because
    the REW grid contains more samples there.
    """
    items = tuple(measurements)
    if len(items) < 3:
        raise ValueError("at least three Phase Rotation measurements including 0 degrees are required")
    if any(not isinstance(item, RotationMeasurement) for item in items):
        raise TypeError("measurements must contain RotationMeasurement instances")
    if len({item.angle_deg for item in items}) != len(items):
        raise ValueError("measurement angles must be unique")
    by_angle = {item.angle_deg: item for item in items}
    if 0 not in by_angle:
        raise ValueError("a 0-degree baseline measurement is required")
    if len({item.timing_reference_id for item in items}) != 1:
        raise ValueError("all measurements must share the same independent timing reference")
    baseline = by_angle[0]
    for item in items:
        if not np.array_equal(item.frequency_hz, baseline.frequency_hz):
            raise ValueError("all measurements must use an identical frequency grid; resampling is not implicit")
    try:
        maximum_magnitude_deviation_rms_db = finite_real_float(
            maximum_magnitude_deviation_rms_db, "magnitude deviation threshold"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "magnitude deviation threshold must be a finite real number"
        ) from exc
    if maximum_magnitude_deviation_rms_db < 0:
        raise ValueError("magnitude deviation threshold must be finite and non-negative")

    f = baseline.frequency_hz
    weights = _log_frequency_weights(f)
    h0 = baseline.complex_response
    baseline_scale, (normalized_baseline,) = scale_complex_arrays(
        (h0,), "0-degree baseline"
    )
    baseline_magnitude = np.hypot(
        normalized_baseline.real, normalized_baseline.imag
    )
    baseline_peak = float(np.max(baseline_magnitude))
    if baseline_scale <= 0.0 or not math.isfinite(baseline_peak) or baseline_peak <= 0.0:
        raise ValueError("0-degree baseline has no finite non-zero magnitude")
    # Conditioning is scale invariant: compare each bin with the baseline's
    # own normalized peak rather than an absolute amplitude threshold.
    if np.any(baseline_magnitude / baseline_peak <= 1e-12):
        raise ValueError("0-degree baseline contains near-zero bins relative to its peak; complex ratios would be ill-conditioned")
    diagnostics: list[AngleDiagnostics] = []
    warnings = [
        "Only measured hardware angles are characterized; intermediate 6-degree settings are unvalidated.",
        "All-pass fits are candidate approximations, not evidence of the A10D internal circuit.",
        "A shared timing-reference label does not prove timing stability; inspect REW acquisition metadata.",
    ]
    for angle in sorted(a for a in by_angle if a != 0):
        measured = _relative_complex_response(
            by_angle[angle].complex_response, h0, f"{angle}-degree"
        )
        measured_component_scale, (normalized_measured,) = scale_complex_arrays(
            (measured,), "measured relative transfer"
        )
        normalized_magnitude = np.hypot(
            normalized_measured.real, normalized_measured.imag
        )
        if measured_component_scale <= 0.0 or np.any(normalized_magnitude <= 0.0):
            raise ValueError("measured relative transfer has no finite non-zero magnitude")
        magnitude_db = 20.0 * (
            math.log10(measured_component_scale) + np.log10(normalized_magnitude)
        )
        phase_unwrapped = np.rad2deg(np.unwrap(np.angle(measured)))
        candidates = _fit_candidates(f, measured, angle)
        diagnostics.append(AngleDiagnostics(
            angle_deg=angle,
            magnitude_deviation_rms_db=_weighted_rms(magnitude_db, weights),
            phase_change_min_deg=float(np.min(phase_unwrapped)),
            phase_change_max_deg=float(np.max(phase_unwrapped)),
            best_candidate=candidates[0],
            alternative_candidate=candidates[1],
        ))

    zero_to_360_mag = None
    zero_to_360_phase = None
    if 360 in by_angle:
        ratio = _relative_complex_response(
            by_angle[360].complex_response, h0, "360-degree"
        )
        magnitude_floor = np.nextafter(0.0, 1.0)
        mag = 20.0 * np.log10(np.maximum(np.abs(ratio), magnitude_floor))
        phase = np.angle(ratio, deg=True)
        zero_to_360_mag = _weighted_rms(mag, weights)
        zero_to_360_phase = _weighted_rms(phase, weights)

    excessive_magnitude = [
        d.angle_deg for d in diagnostics
        if d.magnitude_deviation_rms_db > maximum_magnitude_deviation_rms_db
    ]
    if excessive_magnitude:
        warnings.append(
            "Magnitude changed beyond the configured phase-only tolerance at "
            + ", ".join(f"{angle}°" for angle in excessive_magnitude)
            + "; pure all-pass interpretation is not supported for those settings."
        )
    if 360 in by_angle and (
        zero_to_360_mag is not None and zero_to_360_mag > maximum_magnitude_deviation_rms_db
        or zero_to_360_phase is not None and zero_to_360_phase > 10.0
    ):
        warnings.append("The measured 360-degree state does not reproduce the 0-degree baseline within tolerance.")

    f_copy = f.copy()
    f_copy.setflags(write=False)
    return PhaseRotationIdentification(
        frequency_hz=f_copy,
        measured_angles_deg=tuple(sorted(by_angle)),
        diagnostics=tuple(diagnostics),
        zero_to_360_magnitude_rms_db=zero_to_360_mag,
        zero_to_360_phase_rms_deg=zero_to_360_phase,
        common_timing_reference_id=baseline.timing_reference_id,
        recommendation_allowed=False,
        warnings=tuple(warnings),
    )
