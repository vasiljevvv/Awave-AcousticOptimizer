"""Repeatability-based hardware validation for the Awave A10D Phase Rotation model.

A preliminary sparse-angle fit is never sufficient. This protocol requires two
independent complete acquisitions of all 61 hardware settings and uses the
second run as a hold-out repeatability check.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .alignment import (
    PhaseRotationTransferModel,
    PhaseRotationValidationEvidence,
    _PHASE_ROTATION_VALIDATION_ISSUER,
    _phase_rotation_model_fingerprint,
    _log_frequency_weights as _alignment_log_frequency_weights,
)
from .phase_identification import RotationMeasurement
from .numeric import finite_real_float, require_below_nyquist, scale_complex_arrays


REQUIRED_ANGLES = tuple(range(0, 361, 6))


@dataclass(frozen=True)
class PhaseRotationValidationRun:
    """One complete acquisition pass over all hardware Phase Rotation settings."""

    run_id: str
    emitter_index: int
    reference_emitter_index: int
    sample_rate_hz: float
    measurement_ids: tuple[str, ...]
    reference_unchanged: bool
    conditions_confirmed_by_user: bool
    measurements: tuple[RotationMeasurement, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("validation run requires a non-empty run_id")
        if type(self.emitter_index) is not int or self.emitter_index not in (0, 2, 3, 4, 5, 6):
            raise ValueError("validation run must target a non-reference physical emitter")
        if type(self.reference_emitter_index) is not int or self.reference_emitter_index != 1:
            raise ValueError("right CDT emitter 1 must remain the fixed reference")
        try:
            sample_rate = finite_real_float(self.sample_rate_hz, "sample_rate_hz")
        except (TypeError, ValueError) as exc:
            raise ValueError("validation run sample rate must be a finite positive real number") from exc
        if sample_rate <= 0.0:
            raise ValueError("validation run sample rate must be positive")
        object.__setattr__(self, "sample_rate_hz", sample_rate)
        measurement_ids = tuple(self.measurement_ids)
        if (len(measurement_ids) != len(REQUIRED_ANGLES)
                or any(not isinstance(value, str) or not value.strip() for value in measurement_ids)
                or len(set(measurement_ids)) != len(measurement_ids)):
            raise ValueError("each of 61 angles requires a unique non-empty REW measurement ID")
        object.__setattr__(self, "measurement_ids", measurement_ids)
        if type(self.reference_unchanged) is not bool or not self.reference_unchanged:
            raise ValueError("right CDT reference must be explicitly confirmed unchanged")
        if type(self.conditions_confirmed_by_user) is not bool or not self.conditions_confirmed_by_user:
            raise ValueError("DSP and acquisition conditions must be explicitly confirmed")
        items = tuple(self.measurements)
        if len(items) != len(REQUIRED_ANGLES) or any(
            not isinstance(item, RotationMeasurement) for item in items
        ):
            raise ValueError("each validation run requires exactly 61 RotationMeasurement records")
        by_angle = {item.angle_deg: item for item in items}
        if len(by_angle) != len(items) or tuple(sorted(by_angle)) != REQUIRED_ANGLES:
            raise ValueError("validation run must contain every 6-degree setting from 0 to 360 exactly once")
        if tuple(item.angle_deg for item in items) != REQUIRED_ANGLES:
            raise ValueError("measurements must be ordered by ascending angle to match the supplied REW measurement IDs")
        bound_ids = tuple(item.measurement_id for item in items)
        if (any(not value for value in bound_ids)
                or bound_ids != measurement_ids):
            raise ValueError(
                "each RotationMeasurement must carry the exact REW measurement ID listed for its angle"
            )
        timing_ids = {item.timing_reference_id for item in items}
        if len(timing_ids) != 1:
            raise ValueError("all measurements in one run must share one timing reference")
        timing_reference_id = next(iter(timing_ids))
        if timing_reference_id in measurement_ids:
            raise ValueError(
                "fixed timing-reference measurement ID must be distinct from the 61 emitter measurement IDs"
            )
        grid = items[0].frequency_hz
        require_below_nyquist(grid, sample_rate, "Phase Rotation validation frequency grid")
        if any(not np.array_equal(item.frequency_hz, grid) for item in items[1:]):
            raise ValueError("all 61 measurements in one run must use an identical frequency grid")
        object.__setattr__(self, "measurements", tuple(by_angle[a] for a in REQUIRED_ANGLES))


def _log_frequency_weights(frequency_hz: np.ndarray) -> np.ndarray:
    """Normalized shared precision-safe trapezoidal weights in log2-frequency."""
    weights = _alignment_log_frequency_weights(frequency_hz)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("frequency grid cannot define log-frequency validation weights")
    return weights / total


def validate_phase_rotation_hardware(
    first_run: PhaseRotationValidationRun,
    repeat_run: PhaseRotationValidationRun,
) -> PhaseRotationTransferModel:
    """Validate repeatability and construct the measured 61-position transfer model.

    The first complete run supplies the transfer matrix. The second independent
    run is held out and compared angle-by-angle after normalization to each run's
    own 0-degree baseline. The function verifies measurement consistency and
    user-attested conditions; it cannot independently observe the physical DSP
    controls or prove the authenticity of REW metadata.
    """
    if not isinstance(first_run, PhaseRotationValidationRun) or not isinstance(
        repeat_run, PhaseRotationValidationRun
    ):
        raise TypeError("both inputs must be PhaseRotationValidationRun instances")
    if first_run.run_id == repeat_run.run_id:
        raise ValueError("validation requires two distinct acquisition runs")
    if set(first_run.measurement_ids).intersection(repeat_run.measurement_ids):
        raise ValueError(
            "independent validation runs must use disjoint REW measurement IDs"
        )
    if first_run.emitter_index != repeat_run.emitter_index:
        raise ValueError("both runs must measure the same physical emitter")
    if first_run.sample_rate_hz != repeat_run.sample_rate_hz:
        raise ValueError("independent runs must use the same sample rate")
    first_ref = first_run.measurements[0].timing_reference_id
    repeat_ref = repeat_run.measurements[0].timing_reference_id
    if first_ref != repeat_ref:
        raise ValueError("both independent runs must share the same fixed timing-reference measurement")
    f = first_run.measurements[0].frequency_hz
    if not np.array_equal(f, repeat_run.measurements[0].frequency_hz):
        raise ValueError("independent runs must use an identical frequency grid")
    weights = _log_frequency_weights(f)
    first = np.stack([item.complex_response for item in first_run.measurements])
    repeat = np.stack([item.complex_response for item in repeat_run.measurements])
    first_zero = first[0]
    repeat_zero = repeat[0]
    for baseline, label in ((first_zero, "first-run"), (repeat_zero, "repeat-run")):
        baseline_scale, (normalized_baseline,) = scale_complex_arrays(
            (baseline,), f"{label} 0-degree baseline"
        )
        baseline_magnitude = np.hypot(
            normalized_baseline.real, normalized_baseline.imag
        )
        baseline_peak = float(np.max(baseline_magnitude))
        if baseline_scale <= 0.0 or not math.isfinite(baseline_peak) or baseline_peak <= 0.0:
            raise ValueError(f"{label} 0-degree baseline has no finite non-zero peak")
        relative_baseline = baseline_magnitude / baseline_peak
        if np.any(relative_baseline <= 1e-12):
            raise ValueError(
                f"{label} 0-degree baseline contains near-zero bins relative to its peak"
            )

    def relative_rows(matrix: np.ndarray, baseline: np.ndarray, label: str) -> np.ndarray:
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            relative = matrix / baseline
        if (not np.all(np.isfinite(relative.real))
                or not np.all(np.isfinite(relative.imag))):
            raise ValueError(f"{label} relative transfer contains non-finite values")
        if np.any((matrix != 0.0) & (relative == 0.0)):
            raise ValueError(f"{label} relative transfer underflowed non-zero bins to zero")
        return relative

    first_relative = relative_rows(first, first_zero, "first-run")
    repeat_relative = relative_rows(repeat, repeat_zero, "repeat-run")

    complex_errors = []
    magnitude_errors = []
    phase_errors = []
    for angle_index in range(len(REQUIRED_ANGLES)):
        reference = first_relative[angle_index]
        measured = repeat_relative[angle_index]
        scale, (normalized_reference, normalized_measured) = scale_complex_arrays(
            (reference, measured), "repeatability comparison responses"
        )
        if scale <= 0.0:
            raise ValueError("repeatability comparison contains no finite non-zero response")
        numerator = float(np.sqrt(np.sum(
            weights * np.square(np.abs(normalized_measured - normalized_reference))
        )))
        denominator = float(np.sqrt(np.sum(
            weights * np.square(np.abs(normalized_reference))
        )))
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("repeatability reference response has zero weighted energy")
        complex_errors.append(numerator / denominator)
        measured_magnitude = np.hypot(normalized_measured.real, normalized_measured.imag)
        reference_magnitude = np.hypot(normalized_reference.real, normalized_reference.imag)
        magnitude_delta = 20.0 * (
            np.log10(measured_magnitude) - np.log10(reference_magnitude)
        )
        magnitude_errors.append(float(np.sqrt(np.sum(weights * np.square(magnitude_delta)))))
        phase_delta = np.angle(measured, deg=True) - np.angle(reference, deg=True)
        phase_delta = np.remainder(phase_delta + 180.0, 360.0) - 180.0
        phase_errors.append(float(np.sqrt(np.sum(weights * np.square(phase_delta)))))

    max_complex = max(complex_errors)
    max_magnitude = max(magnitude_errors)
    max_phase = max(phase_errors)
    evidence = PhaseRotationValidationEvidence(
        run_ids=(first_run.run_id, repeat_run.run_id),
        emitter_index=first_run.emitter_index,
        reference_emitter_index=1,
        measured_angles_deg=REQUIRED_ANGLES,
        frequency_bin_count=len(f),
        sample_rate_hz=first_run.sample_rate_hz,
        measurement_ids=first_run.measurement_ids + repeat_run.measurement_ids,
        source_model_sha256=_phase_rotation_model_fingerprint(f, REQUIRED_ANGLES, first),
        max_complex_nrmse=max_complex,
        max_magnitude_delta_rms_db=max_magnitude,
        max_phase_delta_rms_deg=max_phase,
        conditions_confirmed_by_user=(
            first_run.reference_unchanged and repeat_run.reference_unchanged
            and first_run.conditions_confirmed_by_user
            and repeat_run.conditions_confirmed_by_user
        ),
        _issuer_token=_PHASE_ROTATION_VALIDATION_ISSUER,
    )
    return PhaseRotationTransferModel(
        frequency_hz=f,
        angles_deg=REQUIRED_ANGLES,
        transfer=first,
        validated=True,
        provenance=f"two-run repeatability validation: {first_run.run_id}; {repeat_run.run_id}",
        validation_evidence=evidence,
    )
