"""A10D-constrained pair optimization with explicit validation and baseline safety."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .alignment import PairAlignmentResult, PhaseRotationTransferModel, _log_frequency_weights, optimize_pair
from .models import (
    A10DEmitterState,
    AWAVE_A10D_PROFILE,
    FrequencyResponse,
)
from .validation import (
    MeasurementEvidence,
    MeasurementValidationReport,
    ValidationPolicy,
    validate_measurement_set,
)

@dataclass(frozen=True)
class A10DPairOptimizationDecision:
    """Proposed target-emitter state; never writes settings to the DSP."""

    reference_emitter_index: int
    target_emitter_index: int
    reference_state_unchanged: A10DEmitterState
    baseline_target_state: A10DEmitterState
    proposed_target_state: A10DEmitterState
    alignment: PairAlignmentResult
    baseline_score: float
    improvement: float
    recommendation_ready: bool
    validation: MeasurementValidationReport
    explanation: str


def _unadjusted_pair_score(
    reference: FrequencyResponse,
    target: FrequencyResponse,
    *,
    crossover_priority_hz: float | None,
    crossover_priority_multiplier: float,
) -> float:
    """Score the exact measured baseline with no delay, polarity, or rotation change."""
    f = reference.frequency_hz
    a = reference.complex_response
    b = target.complex_response
    usable = (
        np.isfinite(a.real) & np.isfinite(a.imag)
        & np.isfinite(b.real) & np.isfinite(b.imag)
        & (np.abs(a) > 0.0) & (np.abs(b) > 0.0)
    )
    indices = np.flatnonzero(usable)
    if len(indices) < 3 or np.any(np.diff(indices) != 1):
        raise ValueError("pair baseline needs at least three contiguous non-zero complex FRF bins")
    f = f[usable]
    a = a[usable]
    b = b[usable]
    weights = _log_frequency_weights(f)
    if crossover_priority_hz is not None:
        distance = np.log2(f / crossover_priority_hz)
        emphasis = np.exp(-0.5 * np.square(distance / 0.5))
        weights = weights * (1.0 + crossover_priority_multiplier * emphasis)
    denominator = float(np.sum(weights * np.square(np.abs(a) + np.abs(b))))
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("pair baseline has no usable energy")
    score = float(np.sum(weights * np.square(np.abs(a + b))) / denominator)
    return min(1.0, max(0.0, score))


def optimize_a10d_pair(
    *,
    reference_emitter_index: int,
    target_emitter_index: int,
    measurements: Mapping[int, MeasurementEvidence],
    reference_state: A10DEmitterState,
    target_state: A10DEmitterState,
    delay_corrections_ms: np.ndarray,
    phase_rotation_model: PhaseRotationTransferModel | None = None,
    validation_policy: ValidationPolicy = ValidationPolicy(),
    minimum_score_improvement: float = 0.005,
    crossover_priority_hz: float | None = None,
    crossover_priority_multiplier: float = 8.0,
) -> A10DPairOptimizationDecision:
    """Optimize one adjustable A10D emitter against a fixed reference emitter.

    delay_corrections_ms are signed *increments* to the target's current DSP
    delay. They are filtered against the physical 0..15 ms setting range;
    the current target delay is never silently treated as zero. The reference
    state is immutable during this operation.

    Polarity is interpreted as a toggle relative to the measured baseline.
    Phase Rotation is searched only with a fully validated, frequency-dependent
    complex transfer model. Without that model it remains at the baseline 0°.
    """
    for label, index in (
        ("reference_emitter_index", reference_emitter_index),
        ("target_emitter_index", target_emitter_index),
    ):
        if type(index) is not int or not 0 <= index < 7:
            raise ValueError(f"{label} must be a physical emitter index in range 0..6")
    if reference_emitter_index == target_emitter_index:
        raise ValueError("reference and target emitters must be different")
    if not isinstance(reference_state, A10DEmitterState) or not isinstance(target_state, A10DEmitterState):
        raise TypeError("reference_state and target_state must be A10DEmitterState instances")
    if reference_state.phase_rotation_deg != 0 or target_state.phase_rotation_deg != 0:
        raise ValueError("pair optimization requires a 0-degree Phase Rotation measurement baseline")
    if phase_rotation_model is not None and not phase_rotation_model.validated:
        raise ValueError("Phase Rotation model must be validated before it can drive a DSP recommendation")
    if (isinstance(minimum_score_improvement, bool)
            or not isinstance(minimum_score_improvement, (int, float))
            or not math.isfinite(minimum_score_improvement)
            or minimum_score_improvement < 0):
        raise ValueError("minimum_score_improvement must be finite and non-negative")
    if crossover_priority_hz is not None and (
        isinstance(crossover_priority_hz, bool)
        or not isinstance(crossover_priority_hz, (int, float))
        or not math.isfinite(crossover_priority_hz)
        or crossover_priority_hz <= 0
    ):
        raise ValueError("crossover_priority_hz must be finite and positive")
    if (isinstance(crossover_priority_multiplier, bool)
            or not isinstance(crossover_priority_multiplier, (int, float))
            or not math.isfinite(crossover_priority_multiplier)
            or crossover_priority_multiplier < 0):
        raise ValueError("crossover_priority_multiplier must be finite and non-negative")

    validation = validate_measurement_set(
        measurements,
        required_emitters=(reference_emitter_index, target_emitter_index),
        policy=validation_policy,
    ).require_valid()
    common_mask = validation.common_valid_mask
    if common_mask is None:
        raise ValueError("measurement validation did not produce a common valid-bin mask")
    valid_indices = np.flatnonzero(common_mask)
    if len(valid_indices) < 3 or np.any(np.diff(valid_indices) != 1):
        raise ValueError(
            "pair optimizer requires one contiguous common valid frequency band; "
            "split disjoint bands into separate qualified analyses"
        )

    def trim_response(response: FrequencyResponse) -> FrequencyResponse:
        return FrequencyResponse(
            response.frequency_hz[common_mask],
            response.magnitude_db[common_mask],
            response.phase_deg[common_mask],
            source_name=response.source_name,
        )

    reference = trim_response(measurements[reference_emitter_index].response)
    target = trim_response(measurements[target_emitter_index].response)
    effective_phase_model = None
    if phase_rotation_model is not None:
        original_grid = measurements[reference_emitter_index].response.frequency_hz
        if not np.array_equal(original_grid, phase_rotation_model.frequency_hz):
            raise ValueError("Phase Rotation model must match the original measurement frequency grid")
        effective_phase_model = PhaseRotationTransferModel(
            frequency_hz=reference.frequency_hz,
            angles_deg=phase_rotation_model.angles_deg,
            transfer=phase_rotation_model.transfer[:, common_mask],
            validated=phase_rotation_model.validated,
            provenance=phase_rotation_model.provenance,
        )

    raw = np.asarray(delay_corrections_ms)
    if raw.dtype.kind not in "iuf":
        raise ValueError("delay corrections must be numeric")
    corrections = np.asarray(raw, dtype=np.float64)
    if (corrections.ndim != 1 or len(corrections) == 0
            or not np.all(np.isfinite(corrections))
            or np.any(np.diff(corrections) <= 0.0)):
        raise ValueError("delay corrections must be finite and strictly increasing")
    if not np.any(np.isclose(corrections, 0.0, atol=1e-12, rtol=0.0)):
        raise ValueError("delay correction grid must include zero")
    feasible = corrections[
        (target_state.delay_ms + corrections >= 0.0)
        & (target_state.delay_ms + corrections <= 15.0)
    ]
    if len(feasible) == 0 or not np.any(np.isclose(feasible, 0.0, atol=1e-12, rtol=0.0)):
        raise ValueError("no feasible delay correction remains within the A10D 0..15 ms range")

    baseline_score = _unadjusted_pair_score(
        reference,
        target,
        crossover_priority_hz=crossover_priority_hz,
        crossover_priority_multiplier=float(crossover_priority_multiplier),
    )
    alignment = optimize_pair(
        reference,
        target,
        delay_candidates_ms=feasible,
        dsp_profile=AWAVE_A10D_PROFILE,
        phase_rotation_model=effective_phase_model,
        measurement_phase_rotation_deg=0,
        crossover_priority_hz=crossover_priority_hz,
        crossover_priority_multiplier=float(crossover_priority_multiplier),
    )
    proposed_delay = target_state.delay_ms + alignment.delay_correction_ms
    proposed_polarity = (
        target_state.polarity_deg
        if alignment.polarity_deg == 0
        else 180 - target_state.polarity_deg
    )
    proposed_rotation = (
        alignment.phase_rotation_deg
        if phase_rotation_model is not None
        else target_state.phase_rotation_deg
    )
    proposed_state = A10DEmitterState(
        delay_ms=proposed_delay,
        polarity_deg=proposed_polarity,
        phase_rotation_deg=int(proposed_rotation),
    )
    improvement = alignment.score - baseline_score
    recommendation_ready = improvement >= minimum_score_improvement
    if recommendation_ready:
        explanation = (
            f"Predicted pair score improves by {improvement:.4f}; "
            "the reference emitter remains unchanged."
        )
    else:
        explanation = (
            f"Predicted improvement {improvement:.4f} is below the required "
            f"{minimum_score_improvement:.4f}; retain the current DSP settings."
        )
    if phase_rotation_model is None:
        explanation += " Phase Rotation remains at 0° because no validated transfer model was supplied."

    return A10DPairOptimizationDecision(
        reference_emitter_index=reference_emitter_index,
        target_emitter_index=target_emitter_index,
        reference_state_unchanged=reference_state,
        baseline_target_state=target_state,
        proposed_target_state=proposed_state,
        alignment=alignment,
        baseline_score=baseline_score,
        improvement=improvement,
        recommendation_ready=recommendation_ready,
        validation=validation,
        explanation=explanation,
    )
