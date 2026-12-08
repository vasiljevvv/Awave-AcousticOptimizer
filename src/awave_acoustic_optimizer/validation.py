"""Fail-closed validation of imported REW measurement evidence.

This layer validates metadata and comparability before any phase optimizer is
allowed to consume a set of FRFs. It does not repair, re-time, resample, or
silently discard measurement data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .numeric import finite_real_float, real_float_array, require_below_nyquist

from .models import FrequencyResponse


@dataclass(frozen=True)
class MeasurementEvidence:
    """FRF plus acquisition provenance required for trustworthy comparison.

    reference_drift_ms describes drift measured on an independent timing
    reference between acquisitions. It is not the acoustic arrival time of
    the emitter and must never be used as an automatic delay correction.
    """

    emitter_index: int
    measurement_id: str
    response: FrequencyResponse
    timing_reference_id: str
    sample_rate_hz: float
    phase_rotation_deg: int = 0
    reference_drift_ms: float | None = None
    clipped: bool | None = None
    coherence: np.ndarray | None = None
    valid_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if type(self.emitter_index) is not int or not 0 <= self.emitter_index < 7:
            raise ValueError("emitter_index must be a physical A10D emitter index in range 0..6")
        if not isinstance(self.measurement_id, str) or not self.measurement_id.strip():
            raise ValueError("measurement_id must not be empty")
        if not isinstance(self.response, FrequencyResponse):
            raise TypeError("response must be a FrequencyResponse")
        if not isinstance(self.timing_reference_id, str) or not self.timing_reference_id.strip():
            raise ValueError("timing_reference_id must identify the independent timing reference")
        try:
            sample_rate = finite_real_float(self.sample_rate_hz, "sample_rate_hz")
        except (TypeError, ValueError) as exc:
            raise ValueError("sample_rate_hz must be finite and positive") from exc
        if sample_rate <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        object.__setattr__(self, "sample_rate_hz", sample_rate)
        require_below_nyquist(
            self.response.frequency_hz, sample_rate, "measurement FRF frequency grid"
        )
        if (type(self.phase_rotation_deg) is not int
                or not 0 <= self.phase_rotation_deg <= 360
                or self.phase_rotation_deg % 6):
            raise ValueError("phase_rotation_deg must be an A10D 6-degree setting")
        if self.reference_drift_ms is not None:
            try:
                drift = finite_real_float(self.reference_drift_ms, "reference_drift_ms")
            except (TypeError, ValueError) as exc:
                raise ValueError("reference_drift_ms must be finite when supplied") from exc
            object.__setattr__(self, "reference_drift_ms", drift)
        if self.clipped is not None and type(self.clipped) is not bool:
            raise TypeError("clipped must be True, False, or None")
        if self.coherence is not None:
            try:
                coherence = real_float_array(self.coherence, "coherence")
            except (TypeError, ValueError) as exc:
                raise TypeError("coherence must be a real numeric array") from exc
            if (coherence.shape != self.response.frequency_hz.shape
                    or not np.all(np.isfinite(coherence))
                    or np.any(coherence < 0.0) or np.any(coherence > 1.0)):
                raise ValueError("coherence must match the FRF grid and contain values in [0, 1]")
            coherence.setflags(write=False)
            object.__setattr__(self, "coherence", coherence)
        if self.valid_mask is not None:
            raw_valid = np.asarray(self.valid_mask)
            if raw_valid.dtype.kind != "b":
                raise TypeError("valid_mask must contain boolean values; numeric truthiness is not accepted")
            valid = raw_valid.copy()
            if valid.shape != self.response.frequency_hz.shape:
                raise ValueError("valid_mask must match the FRF frequency grid")
            if not np.any(valid):
                raise ValueError("valid_mask must contain at least one valid frequency bin")
            valid.setflags(write=False)
            object.__setattr__(self, "valid_mask", valid)


@dataclass(frozen=True)
class ValidationPolicy:
    """Explicit quality thresholds; unspecified thresholds are not invented."""

    minimum_common_bins: int = 8
    maximum_reference_drift_ms: float | None = None
    minimum_coherence: float | None = None
    require_phase_rotation_zero: bool = True

    def __post_init__(self) -> None:
        if type(self.minimum_common_bins) is not int or self.minimum_common_bins < 3:
            raise ValueError("minimum_common_bins must be an integer >= 3")
        if self.maximum_reference_drift_ms is not None:
            try:
                maximum_drift = finite_real_float(
                    self.maximum_reference_drift_ms, "maximum_reference_drift_ms"
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "maximum_reference_drift_ms must be finite and non-negative"
                ) from exc
            if maximum_drift < 0:
                raise ValueError(
                    "maximum_reference_drift_ms must be finite and non-negative"
                )
            object.__setattr__(self, "maximum_reference_drift_ms", maximum_drift)
        if self.minimum_coherence is not None:
            try:
                minimum_coherence = finite_real_float(
                    self.minimum_coherence, "minimum_coherence"
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("minimum_coherence must be within [0, 1]") from exc
            if not 0.0 <= minimum_coherence <= 1.0:
                raise ValueError("minimum_coherence must be within [0, 1]")
            object.__setattr__(self, "minimum_coherence", minimum_coherence)
        if type(self.require_phase_rotation_zero) is not bool:
            raise TypeError("require_phase_rotation_zero must be boolean")


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    emitter_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.severity, str) or self.severity not in {"error", "warning"}:
            raise ValueError("validation issue severity must be 'error' or 'warning'")
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("validation issue code must not be empty")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("validation issue message must not be empty")
        try:
            indices = tuple(self.emitter_indices)
        except TypeError as exc:
            raise TypeError("validation issue emitter_indices must be iterable") from exc
        if any(type(index) is not int or not 0 <= index < 7 for index in indices):
            raise ValueError("validation issue emitter_indices must be physical indices 0..6")
        if len(set(indices)) != len(indices):
            raise ValueError("validation issue emitter_indices must be unique")
        object.__setattr__(self, "emitter_indices", indices)


@dataclass(frozen=True)
class MeasurementValidationReport:
    required_emitters: tuple[int, ...]
    valid: bool
    issues: tuple[ValidationIssue, ...]
    common_frequency_band_hz: tuple[float, float] | None
    common_valid_bin_count: int
    common_timing_reference_id: str | None
    reference_drift_spread_ms: float | None
    common_valid_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        try:
            required = tuple(self.required_emitters)
            issues = tuple(self.issues)
        except TypeError as exc:
            raise TypeError("report required_emitters and issues must be iterable") from exc
        if (not required or any(type(index) is not int or not 0 <= index < 7 for index in required)
                or len(set(required)) != len(required)):
            raise ValueError("report required_emitters must contain unique physical indices 0..6")
        if any(not isinstance(issue, ValidationIssue) for issue in issues):
            raise TypeError("report issues must contain ValidationIssue instances")
        if type(self.valid) is not bool:
            raise TypeError("report valid must be boolean")
        if type(self.common_valid_bin_count) is not int or self.common_valid_bin_count < 0:
            raise ValueError("common_valid_bin_count must be a non-negative integer")
        if self.common_timing_reference_id is not None and (
            not isinstance(self.common_timing_reference_id, str)
            or not self.common_timing_reference_id.strip()
        ):
            raise ValueError("common_timing_reference_id must be a non-empty string when supplied")
        band = self.common_frequency_band_hz
        if band is not None:
            try:
                band_values = tuple(band)
            except TypeError as exc:
                raise TypeError("common_frequency_band_hz must contain two real frequencies") from exc
            if len(band_values) != 2:
                raise ValueError("common_frequency_band_hz must contain exactly two frequencies")
            try:
                low_hz = finite_real_float(band_values[0], "common band lower frequency")
                high_hz = finite_real_float(band_values[1], "common band upper frequency")
            except (TypeError, ValueError) as exc:
                raise ValueError("common frequency band must contain finite real frequencies") from exc
            if low_hz <= 0 or high_hz <= low_hz:
                raise ValueError("common frequency band must be positive and strictly increasing")
            band = (low_hz, high_hz)
        if (self.common_valid_bin_count > 0) != (band is not None):
            raise ValueError("common frequency band must be present exactly when valid bins exist")
        drift_spread = self.reference_drift_spread_ms
        if drift_spread is not None:
            try:
                drift_spread = finite_real_float(drift_spread, "reference_drift_spread_ms")
            except (TypeError, ValueError) as exc:
                raise ValueError("reference_drift_spread_ms must be finite and non-negative") from exc
            if drift_spread < 0:
                raise ValueError("reference_drift_spread_ms must be finite and non-negative")
        has_errors = any(issue.severity == "error" for issue in issues)
        if self.valid == has_errors:
            raise ValueError("report valid flag must agree with error issue severity")
        if self.valid and (
            self.common_valid_bin_count == 0
            or self.common_timing_reference_id is None
        ):
            raise ValueError(
                "a valid measurement report requires common valid bins and a shared timing reference"
            )
        object.__setattr__(self, "required_emitters", required)
        object.__setattr__(self, "issues", issues)
        object.__setattr__(self, "common_frequency_band_hz", band)
        object.__setattr__(self, "reference_drift_spread_ms", drift_spread)
        if self.common_valid_mask is not None:
            raw_mask = np.asarray(self.common_valid_mask)
            if raw_mask.dtype.kind != "b" or raw_mask.ndim != 1:
                raise TypeError("common_valid_mask must be a one-dimensional boolean array")
            mask = raw_mask.copy()
            if int(np.count_nonzero(mask)) != self.common_valid_bin_count:
                raise ValueError("common_valid_mask count must match common_valid_bin_count")
            mask.setflags(write=False)
            object.__setattr__(self, "common_valid_mask", mask)
        elif self.common_valid_bin_count != 0:
            raise ValueError("common_valid_bin_count requires a common_valid_mask")

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    @property
    def quality_status(self) -> str:
        """blocked, qualified, or qualified_with_warnings; warnings never imply certification."""
        if not self.valid:
            return "blocked"
        return "qualified_with_warnings" if self.warnings else "qualified"

    def require_valid(self) -> MeasurementValidationReport:
        if not self.valid:
            details = "; ".join(issue.message for issue in self.errors)
            raise ValueError(f"measurement validation failed: {details}")
        return self

    def require_warning_free(self) -> MeasurementValidationReport:
        if not self.valid or self.warnings:
            details = "; ".join(issue.message for issue in (*self.errors, *self.warnings))
            raise ValueError(f"measurement quality is not warning-free: {details}")
        return self


def validate_measurement_set(
    measurements: Mapping[int, MeasurementEvidence],
    *,
    required_emitters: tuple[int, ...] | list[int],
    policy: ValidationPolicy = ValidationPolicy(),
) -> MeasurementValidationReport:
    """Validate a stage's REW evidence without modifying the source FRFs."""
    if not isinstance(measurements, Mapping):
        raise TypeError("measurements must be a mapping of physical emitter indices to evidence")
    try:
        required = tuple(required_emitters)
    except TypeError as exc:
        raise TypeError("required_emitters must be an iterable of physical indices") from exc
    if not required or any(
        type(index) is not int or not 0 <= index < 7 for index in required
    ):
        raise ValueError("required_emitters must contain unique physical indices in range 0..6")
    if len(set(required)) != len(required):
        raise ValueError("required_emitters must contain unique physical indices in range 0..6")
    if any(type(index) is not int or not 0 <= index < 7 for index in measurements):
        raise ValueError("measurement mapping keys must be physical emitter indices in range 0..6")
    if not isinstance(policy, ValidationPolicy):
        raise TypeError("policy must be a ValidationPolicy")

    issues: list[ValidationIssue] = []
    missing = tuple(index for index in required if index not in measurements)
    if missing:
        issues.append(ValidationIssue(
            "error", "missing_measurement",
            f"missing REW measurements for emitters {list(missing)}", missing,
        ))
    selected = [measurements[index] for index in required if index in measurements]
    if not selected:
        return MeasurementValidationReport(required, False, tuple(issues), None, 0, None, None)

    for index, item in zip((i for i in required if i in measurements), selected):
        if not isinstance(item, MeasurementEvidence):
            raise TypeError(f"measurement for emitter {index} must be MeasurementEvidence")
        if item.emitter_index != index:
            issues.append(ValidationIssue(
                "error", "emitter_mapping_mismatch",
                f"mapping key {index} contains evidence for emitter {item.emitter_index}", (index,),
            ))
        if not item.response.has_phase:
            issues.append(ValidationIssue(
                "error", "phase_missing",
                f"emitter {index} has magnitude-only data; phase optimization is blocked", (index,),
            ))
        if policy.require_phase_rotation_zero and item.phase_rotation_deg != 0:
            issues.append(ValidationIssue(
                "error", "nonzero_rotation_baseline",
                f"emitter {index} was measured at Phase Rotation {item.phase_rotation_deg}°, expected 0°",
                (index,),
            ))
        if item.clipped is True:
            issues.append(ValidationIssue(
                "error", "clipping_detected", f"emitter {index} measurement is marked clipped", (index,),
            ))
        elif item.clipped is None:
            issues.append(ValidationIssue(
                "warning", "clipping_unknown",
                f"clipping status is unavailable for emitter {index}", (index,),
            ))

    ids = [item.measurement_id for item in selected]
    if len(set(ids)) != len(ids):
        issues.append(ValidationIssue(
            "error", "duplicate_measurement_id",
            "measurement_id values must be unique within a measurement set",
        ))
    timing_ids = {item.timing_reference_id for item in selected}
    common_timing_id = next(iter(timing_ids)) if len(timing_ids) == 1 else None
    if common_timing_id is None:
        issues.append(ValidationIssue(
            "error", "timing_reference_mismatch",
            "measurements do not share one independent timing reference",
        ))

    sample_rates = {float(item.sample_rate_hz) for item in selected}
    if len(sample_rates) != 1:
        issues.append(ValidationIssue(
            "error", "sample_rate_mismatch",
            "measurements use different sample rates",
        ))

    reference_drift_values = [item.reference_drift_ms for item in selected]
    drift_spread = None
    if all(value is not None for value in reference_drift_values):
        # Finite endpoints can still have an unrepresentable float64 difference
        # (for example, +1e308 - (-1e308)). Never publish inf as evidence.
        with np.errstate(over="ignore", invalid="ignore"):
            candidate_spread = float(
                np.float64(max(reference_drift_values))
                - np.float64(min(reference_drift_values))
            )
        if not np.isfinite(candidate_spread):
            issues.append(ValidationIssue(
                "error", "reference_drift_spread_unrepresentable",
                "independent timing-reference drift spread exceeds finite float64 range",
            ))
        else:
            drift_spread = candidate_spread
            if (policy.maximum_reference_drift_ms is not None
                    and drift_spread > policy.maximum_reference_drift_ms):
                issues.append(ValidationIssue(
                    "error", "reference_drift_exceeded",
                    f"independent timing-reference drift spread {drift_spread:.6g} ms exceeds "
                    f"{policy.maximum_reference_drift_ms:.6g} ms",
                ))
    elif policy.maximum_reference_drift_ms is not None:
        issues.append(ValidationIssue(
            "error", "reference_drift_unavailable",
            "a drift tolerance was requested but independent reference-drift metadata is incomplete",
        ))
    else:
        issues.append(ValidationIssue(
            "warning", "reference_drift_unchecked",
            "independent timing-reference drift was not thresholded; matching reference IDs alone "
            "do not prove timing stability",
        ))

    first_grid = selected[0].response.frequency_hz
    grids_match = all(np.array_equal(first_grid, item.response.frequency_hz) for item in selected[1:])
    common_band = None
    common_count = 0
    common_mask_result = None
    if not grids_match:
        issues.append(ValidationIssue(
            "error", "frequency_grid_mismatch",
            "measurements do not use an identical frequency grid; automatic resampling is disabled",
        ))
    else:
        common_mask = np.ones(first_grid.shape, dtype=bool)
        for item in selected:
            if item.valid_mask is not None:
                common_mask &= item.valid_mask
            if policy.minimum_coherence is not None:
                if item.coherence is None:
                    issues.append(ValidationIssue(
                        "error", "coherence_unavailable",
                        f"coherence threshold requested but unavailable for emitter {item.emitter_index}",
                        (item.emitter_index,),
                    ))
                else:
                    common_mask &= item.coherence >= policy.minimum_coherence
        common_count = int(np.count_nonzero(common_mask))
        common_mask_result = common_mask.copy()
        if common_count:
            valid_frequencies = first_grid[common_mask]
            common_band = (float(valid_frequencies[0]), float(valid_frequencies[-1]))
        if common_count < policy.minimum_common_bins:
            issues.append(ValidationIssue(
                "error", "insufficient_common_bins",
                f"only {common_count} common valid bins remain; "
                f"{policy.minimum_common_bins} are required",
            ))

    valid = not any(issue.severity == "error" for issue in issues)
    return MeasurementValidationReport(
        required_emitters=required,
        valid=valid,
        issues=tuple(issues),
        common_frequency_band_hz=common_band,
        common_valid_bin_count=common_count,
        common_timing_reference_id=common_timing_id,
        reference_drift_spread_ms=drift_spread,
        common_valid_mask=common_mask_result,
    )


@dataclass(frozen=True)
class SessionComparisonReport:
    """Whether two independently acquired REW sessions are phase-comparable.

    This is a metadata/grid gate only. It does not claim acoustic repeatability
    or establish that a shared timing-reference identifier was physically stable.
    """

    comparable: bool
    compared_emitters: tuple[int, ...]
    issues: tuple[ValidationIssue, ...]

    def __post_init__(self) -> None:
        if type(self.comparable) is not bool:
            raise TypeError("session comparable flag must be boolean")
        try:
            emitters = tuple(self.compared_emitters)
            issues = tuple(self.issues)
        except TypeError as exc:
            raise TypeError("session comparison emitters and issues must be iterable") from exc
        if (any(type(index) is not int or not 0 <= index < 7 for index in emitters)
                or tuple(sorted(set(emitters))) != emitters):
            raise ValueError("compared_emitters must be unique sorted physical indices 0..6")
        if any(not isinstance(issue, ValidationIssue) for issue in issues):
            raise TypeError("session comparison issues must contain ValidationIssue instances")
        has_errors = any(issue.severity == "error" for issue in issues)
        if self.comparable == has_errors:
            raise ValueError("session comparable flag must agree with error issue severity")
        if self.comparable and not emitters:
            raise ValueError("a comparable session report requires at least one common emitter")
        object.__setattr__(self, "compared_emitters", emitters)
        object.__setattr__(self, "issues", issues)

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def quality_status(self) -> str:
        if not self.comparable:
            return "blocked"
        return "qualified_with_warnings" if any(
            issue.severity == "warning" for issue in self.issues
        ) else "qualified"

    def require_comparable(self) -> SessionComparisonReport:
        if not self.comparable:
            details = "; ".join(issue.message for issue in self.errors)
            raise ValueError(f"measurement sessions are not comparable: {details}")
        return self

    def require_warning_free(self) -> SessionComparisonReport:
        if not self.comparable or any(issue.severity == "warning" for issue in self.issues):
            details = "; ".join(issue.message for issue in self.issues)
            raise ValueError(f"session quality is not warning-free: {details}")
        return self


def compare_measurement_sessions(
    reference: Mapping[int, MeasurementEvidence],
    candidate: Mapping[int, MeasurementEvidence],
) -> SessionComparisonReport:
    """Fail closed unless two REW sessions share the phase-comparison contract.

    Requires the same physical emitters, unique measurement IDs across sessions,
    identical per-emitter frequency grids, sample rates, timing-reference IDs and
    Phase Rotation settings. No phase/time correction or resampling is performed.
    """
    if not isinstance(reference, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("reference and candidate sessions must be mappings")
    for label, session in (("reference", reference), ("candidate", candidate)):
        if not session:
            raise ValueError(f"{label} session must not be empty")
        for index, item in session.items():
            if type(index) is not int or not 0 <= index < 7:
                raise ValueError(f"{label} session contains an invalid physical emitter index")
            if not isinstance(item, MeasurementEvidence) or item.emitter_index != index:
                raise ValueError(f"{label} session evidence does not match emitter key {index}")

    issues: list[ValidationIssue] = []
    reference_emitters = set(reference)
    candidate_emitters = set(candidate)
    if reference_emitters != candidate_emitters:
        missing = tuple(sorted(reference_emitters ^ candidate_emitters))
        issues.append(ValidationIssue(
            "error", "session_emitter_set_mismatch",
            "sessions do not contain the same physical emitter set", missing,
        ))

    common = tuple(sorted(reference_emitters & candidate_emitters))
    all_ids = [item.measurement_id for item in (*reference.values(), *candidate.values())]
    if len(set(all_ids)) != len(all_ids):
        issues.append(ValidationIssue(
            "error", "session_measurement_id_collision",
            "measurement IDs must be unique across both sessions",
        ))

    for index in common:
        left, right = reference[index], candidate[index]
        if not np.array_equal(left.response.frequency_hz, right.response.frequency_hz):
            issues.append(ValidationIssue(
                "error", "session_frequency_grid_mismatch",
                f"emitter {index} uses different frequency grids across sessions; resampling is disabled",
                (index,),
            ))
        if float(left.sample_rate_hz) != float(right.sample_rate_hz):
            issues.append(ValidationIssue(
                "error", "session_sample_rate_mismatch",
                f"emitter {index} uses different sample rates across sessions", (index,),
            ))
        if left.timing_reference_id != right.timing_reference_id:
            issues.append(ValidationIssue(
                "error", "session_timing_reference_mismatch",
                f"emitter {index} does not share the same independent timing reference across sessions",
                (index,),
            ))
        if left.phase_rotation_deg != right.phase_rotation_deg:
            issues.append(ValidationIssue(
                "error", "session_phase_rotation_mismatch",
                f"emitter {index} was measured at different Phase Rotation settings across sessions",
                (index,),
            ))
        if not left.response.has_phase or not right.response.has_phase:
            issues.append(ValidationIssue(
                "error", "session_phase_missing",
                f"emitter {index} lacks phase data in at least one session; phase comparison is blocked",
                (index,),
            ))
        if left.response.has_phase != right.response.has_phase:
            issues.append(ValidationIssue(
                "error", "session_phase_availability_mismatch",
                f"emitter {index} has inconsistent phase availability across sessions", (index,),
            ))

    if not any(issue.severity == "error" for issue in issues):
        issues.append(ValidationIssue(
            "warning", "session_comparability_is_not_repeatability",
            "matching metadata and grids permit numerical comparison but do not prove acoustic or timing repeatability",
        ))
    return SessionComparisonReport(
        comparable=not any(issue.severity == "error" for issue in issues),
        compared_emitters=common,
        issues=tuple(issues),
    )
