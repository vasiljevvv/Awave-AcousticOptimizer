"""Identify candidate Phase Rotation transfer models from phase-coherent REW FRFs.

The identifier is deliberately conservative: sparse hardware-angle samples can
compare simple all-pass candidates, but cannot validate the undocumented A10D
implementation or certify unmeasured intermediate settings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .phase_models import first_order_all_pass, second_order_all_pass


@dataclass(frozen=True)
class RotationMeasurement:
    """One REW response captured at a known A10D Phase Rotation setting."""

    angle_deg: int
    frequency_hz: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray
    timing_reference_id: str

    def __post_init__(self) -> None:
        if (type(self.angle_deg) is not int or not 0 <= self.angle_deg <= 360
                or self.angle_deg % 6):
            raise ValueError("measurement angle must be an A10D 6-degree setting")
        if not isinstance(self.timing_reference_id, str) or not self.timing_reference_id.strip():
            raise ValueError("a non-empty common timing_reference_id is required")
        f = np.asarray(self.frequency_hz, dtype=np.float64).copy()
        mag = np.asarray(self.magnitude_db, dtype=np.float64).copy()
        phase = np.asarray(self.phase_deg, dtype=np.float64).copy()
        if (f.ndim != 1 or len(f) < 8 or mag.shape != f.shape or phase.shape != f.shape
                or not np.all(np.isfinite(f)) or not np.all(np.isfinite(mag))
                or not np.all(np.isfinite(phase)) or np.any(f <= 0)
                or np.any(np.diff(f) <= 0)):
            raise ValueError("measurement arrays must be finite, matching, and use an increasing frequency grid")
        for value in (f, mag, phase):
            value.setflags(write=False)
        object.__setattr__(self, "frequency_hz", f)
        object.__setattr__(self, "magnitude_db", mag)
        object.__setattr__(self, "phase_deg", phase)

    @property
    def complex_response(self) -> np.ndarray:
        amplitude = np.power(10.0, self.magnitude_db / 20.0)
        result = amplitude * np.exp(1j * np.deg2rad(self.phase_deg))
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


def _fit_candidates(frequency_hz: np.ndarray, measured: np.ndarray, angle_deg: int) -> tuple[CandidateFit, CandidateFit]:
    """Grid-fit first/second-order ideal all-pass candidates to a complex ratio."""
    centers = np.geomspace(float(frequency_hz[0]), float(frequency_hz[-1]), 64)
    measured_scale = max(float(np.sqrt(np.mean(np.abs(measured) ** 2))), 1e-12)
    fits: list[CandidateFit] = []
    for center in centers:
        first = first_order_all_pass(frequency_hz, float(center))
        residual = first - measured
        phase_error = np.angle(first * np.conj(measured), deg=True)
        mag_error = 20.0 * np.log10(np.maximum(np.abs(first), 1e-12) / np.maximum(np.abs(measured), 1e-12))
        fits.append(CandidateFit(
            angle_deg, "first_order_all_pass", float(center), None,
            float(np.sqrt(np.mean(np.abs(residual) ** 2)) / measured_scale),
            float(np.sqrt(np.mean(np.square(phase_error)))),
            float(np.sqrt(np.mean(np.square(mag_error)))),
        ))
    q_values = np.geomspace(0.25, 5.0, 24)
    for center in centers:
        for q in q_values:
            candidate = second_order_all_pass(frequency_hz, float(center), float(q))
            residual = candidate - measured
            phase_error = np.angle(candidate * np.conj(measured), deg=True)
            mag_error = 20.0 * np.log10(np.maximum(np.abs(candidate), 1e-12) / np.maximum(np.abs(measured), 1e-12))
            fits.append(CandidateFit(
                angle_deg, "second_order_all_pass", float(center), float(q),
                float(np.sqrt(np.mean(np.abs(residual) ** 2)) / measured_scale),
                float(np.sqrt(np.mean(np.square(phase_error)))),
                float(np.sqrt(np.mean(np.square(mag_error)))),
            ))
    first_best = min((fit for fit in fits if fit.family == "first_order_all_pass"),
                     key=lambda fit: fit.complex_nrmse)
    second_best = min((fit for fit in fits if fit.family == "second_order_all_pass"),
                      key=lambda fit: fit.complex_nrmse)
    return tuple(sorted((first_best, second_best), key=lambda fit: fit.complex_nrmse))  # type: ignore[return-value]


def identify_phase_rotation(
    measurements: tuple[RotationMeasurement, ...] | list[RotationMeasurement],
    *,
    maximum_magnitude_deviation_rms_db: float = 0.5,
) -> PhaseRotationIdentification:
    """Compare candidate transfer families using complex ratios to the 0-degree FRF.

    No per-measurement phase re-zeroing or linear-delay removal is performed.
    Such corrections would erase real DSP behavior unless independently
    established by an external timing reference.
    """
    items = tuple(measurements)
    if len(items) < 3:
        raise ValueError("at least three Phase Rotation measurements including 0 degrees are required")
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
    if (isinstance(maximum_magnitude_deviation_rms_db, bool)
            or not isinstance(maximum_magnitude_deviation_rms_db, (int, float))
            or not math.isfinite(maximum_magnitude_deviation_rms_db)
            or maximum_magnitude_deviation_rms_db < 0):
        raise ValueError("magnitude deviation threshold must be finite and non-negative")

    f = baseline.frequency_hz
    h0 = baseline.complex_response
    diagnostics: list[AngleDiagnostics] = []
    warnings = [
        "Only measured hardware angles are characterized; intermediate 6-degree settings are unvalidated.",
        "All-pass fits are candidate approximations, not evidence of the A10D internal circuit.",
        "A shared timing-reference label does not prove timing stability; inspect REW acquisition metadata.",
    ]
    for angle in sorted(a for a in by_angle if a != 0):
        measured = by_angle[angle].complex_response / h0
        magnitude_db = 20.0 * np.log10(np.maximum(np.abs(measured), 1e-15))
        phase_unwrapped = np.rad2deg(np.unwrap(np.angle(measured)))
        candidates = _fit_candidates(f, measured, angle)
        diagnostics.append(AngleDiagnostics(
            angle_deg=angle,
            magnitude_deviation_rms_db=float(np.sqrt(np.mean(np.square(magnitude_db)))),
            phase_change_min_deg=float(np.min(phase_unwrapped)),
            phase_change_max_deg=float(np.max(phase_unwrapped)),
            best_candidate=candidates[0],
            alternative_candidate=candidates[1],
        ))

    zero_to_360_mag = None
    zero_to_360_phase = None
    if 360 in by_angle:
        ratio = by_angle[360].complex_response / h0
        mag = 20.0 * np.log10(np.maximum(np.abs(ratio), 1e-15))
        phase = np.angle(ratio, deg=True)
        zero_to_360_mag = float(np.sqrt(np.mean(np.square(mag))))
        zero_to_360_phase = float(np.sqrt(np.mean(np.square(phase))))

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
