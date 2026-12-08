"""A10D-constrained pair optimization with explicit validation and baseline safety."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .numeric import finite_real_float, real_float_array

from .alignment import (
    PairAlignmentResult,
    PhaseRotationTransferModel,
    _log_frequency_weights,
    crossover_weighted_log_frequency_weights,
    optimize_pair,
    coherent_energy_ratio,
    delay_phase_transfer,
)
from .all_pass import A10DAllPassSetting, evaluate_a10d_all_pass
from .models import A10DEmitterState, AWAVE_A10D_PROFILE, FrequencyResponse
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
    exploratory_all_pass_setting: A10DAllPassSetting | None = None
    exploratory_all_pass_score: float | None = None
    all_pass_search_performed: bool = False


def _pair_score(
    reference: np.ndarray,
    adjusted_target: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Use the shared scale-invariant coherent-energy objective."""
    return coherent_energy_ratio((reference, adjusted_target), weights)


def _unadjusted_pair_score(
    reference: FrequencyResponse,
    target: FrequencyResponse,
    *,
    crossover_priority_hz: float | None,
    crossover_priority_multiplier: float,
) -> float:
    """Score the exact measured baseline with no DSP changes."""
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
    f, a, b = f[usable], a[usable], b[usable]
    weights = crossover_weighted_log_frequency_weights(
        f, () if crossover_priority_hz is None else (float(crossover_priority_hz),),
        multiplier=float(crossover_priority_multiplier),
    )
    return _pair_score(a, b, weights)


def optimize_a10d_pair(
    *,
    reference_emitter_index: int,
    target_emitter_index: int,
    measurements: Mapping[int, MeasurementEvidence],
    reference_state: A10DEmitterState,
    target_state: A10DEmitterState,
    delay_corrections_ms: np.ndarray,
    phase_rotation_model: PhaseRotationTransferModel | None = None,
    enable_phase_rotation: bool = False,
    enable_all_pass: bool = False,
    all_pass_candidates: tuple[A10DAllPassSetting, ...] | list[A10DAllPassSetting] = (),
    validation_policy: ValidationPolicy = ValidationPolicy(),
    minimum_score_improvement: float = 0.005,
    crossover_priority_hz: float | None = None,
    crossover_priority_multiplier: float = 8.0,
) -> A10DPairOptimizationDecision:
    """Optimize one emitter against a fixed reference, with optional AP fallback.

    Delay/polarity are the primary controls. Phase Rotation is independently
    opt-in and requires a validated measured transfer model. All-Pass is a
    separate opt-in, last-resort exploratory search: it is evaluated only if
    the primary controls fail the minimum improvement threshold. Only one AP
    section is evaluated at a time. Since A10D AP firmware behavior and control
    limits are not yet validated, an AP candidate is never recommendation-ready.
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
    if phase_rotation_model is not None and not isinstance(
        phase_rotation_model, PhaseRotationTransferModel
    ):
        raise TypeError("phase_rotation_model must be a PhaseRotationTransferModel or None")
    if reference_state.phase_rotation_deg != 0 or target_state.phase_rotation_deg != 0:
        raise ValueError("pair optimization requires a 0-degree Phase Rotation measurement baseline")
    if type(enable_phase_rotation) is not bool or type(enable_all_pass) is not bool:
        raise TypeError("feature enable flags must be boolean")
    if enable_phase_rotation and phase_rotation_model is None:
        raise ValueError("Phase Rotation is enabled but no validated transfer model was supplied")
    if not enable_phase_rotation and phase_rotation_model is not None:
        raise ValueError("Phase Rotation model supplied while its optimization option is disabled")
    if phase_rotation_model is not None and not phase_rotation_model.validated:
        raise ValueError("Phase Rotation model must be validated before it can drive a DSP recommendation")
    if phase_rotation_model is not None and (
        phase_rotation_model.validation_evidence.emitter_index != target_emitter_index
    ):
        raise ValueError("Phase Rotation validation evidence belongs to a different target emitter")
    ap_items = tuple(all_pass_candidates)
    if not enable_all_pass and ap_items:
        raise ValueError("All-Pass candidates supplied while All-Pass optimization is disabled")
    if enable_all_pass and not ap_items:
        raise ValueError("All-Pass is enabled but no explicit candidate settings were supplied")
    if any(not isinstance(item, A10DAllPassSetting) for item in ap_items):
        raise TypeError("all_pass_candidates must contain A10DAllPassSetting instances")
    if len(set(ap_items)) != len(ap_items):
        raise ValueError("All-Pass candidate settings must be unique")
    try:
        minimum_score_improvement = finite_real_float(
            minimum_score_improvement, "minimum_score_improvement"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("minimum_score_improvement must be finite and non-negative") from exc
    if minimum_score_improvement < 0:
        raise ValueError("minimum_score_improvement must be finite and non-negative")
    if crossover_priority_hz is not None:
        try:
            crossover_priority_hz = finite_real_float(
                crossover_priority_hz, "crossover_priority_hz"
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("crossover_priority_hz must be finite and positive") from exc
        if crossover_priority_hz <= 0:
            raise ValueError("crossover_priority_hz must be finite and positive")
    try:
        crossover_priority_multiplier = finite_real_float(
            crossover_priority_multiplier, "crossover_priority_multiplier"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "crossover_priority_multiplier must be finite and non-negative"
        ) from exc
    if crossover_priority_multiplier < 0:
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

    original_grid = measurements[reference_emitter_index].response.frequency_hz
    reference = trim_response(measurements[reference_emitter_index].response)
    target = trim_response(measurements[target_emitter_index].response)
    effective_phase_model = None
    if enable_phase_rotation and phase_rotation_model is not None:
        if not np.array_equal(original_grid, phase_rotation_model.frequency_hz):
            raise ValueError("Phase Rotation model must match the original measurement frequency grid")
        effective_phase_model = PhaseRotationTransferModel(
            frequency_hz=reference.frequency_hz,
            angles_deg=phase_rotation_model.angles_deg,
            transfer=phase_rotation_model.transfer[:, common_mask],
            validated=phase_rotation_model.validated,
            provenance=phase_rotation_model.provenance,
            validation_evidence=phase_rotation_model.validation_evidence,
            source_model_sha256=phase_rotation_model.source_model_sha256,
        )

    try:
        corrections = real_float_array(delay_corrections_ms, "delay corrections")
    except (TypeError, ValueError) as exc:
        raise ValueError("delay corrections must be a real numeric array") from exc
    if (corrections.ndim != 1 or len(corrections) == 0
            or not np.all(np.isfinite(corrections))
            or np.any(np.diff(corrections) <= 0.0)):
        raise ValueError("delay corrections must be finite and strictly increasing")
    if not np.any(corrections == 0.0):
        raise ValueError("delay correction grid must include zero exactly (exact zero baseline)")
    with np.errstate(over="ignore", invalid="ignore"):
        absolute_delays = target_state.delay_ms + corrections
    feasible = corrections[
        np.isfinite(absolute_delays)
        & (absolute_delays >= 0.0)
        & (absolute_delays <= 15.0)
    ]
    if len(feasible) == 0 or not np.any(feasible == 0.0):
        raise ValueError("no feasible delay correction remains within the A10D 0..15 ms range")

    baseline_score = _unadjusted_pair_score(
        reference, target,
        crossover_priority_hz=crossover_priority_hz,
        crossover_priority_multiplier=float(crossover_priority_multiplier),
    )
    alignment = optimize_pair(
        reference, target,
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
        alignment.phase_rotation_deg if enable_phase_rotation
        else target_state.phase_rotation_deg
    )
    proposed_state = A10DEmitterState(
        delay_ms=proposed_delay,
        polarity_deg=proposed_polarity,
        phase_rotation_deg=int(proposed_rotation),
    )
    improvement = alignment.score - baseline_score
    recommendation_ready = (
        proposed_state != target_state
        and improvement >= minimum_score_improvement
    )
    explanation = (
        f"Predicted pair score improves by {improvement:.4f}; the reference emitter remains unchanged."
        if recommendation_ready else
        f"Predicted improvement {improvement:.4f} is below the required "
        f"{minimum_score_improvement:.4f}; retain the current DSP settings."
    )
    if not enable_phase_rotation:
        explanation += " Phase Rotation optimization is disabled."
    elif effective_phase_model is not None:
        explanation += " Phase Rotation used a validated frequency-dependent transfer model."

    ap_setting = None
    ap_score = None
    ap_search_performed = False
    if enable_all_pass and not recommendation_ready:
        ap_search_performed = True
        f = reference.frequency_hz
        a = reference.complex_response
        b = target.complex_response
        weights = crossover_weighted_log_frequency_weights(
            f, () if crossover_priority_hz is None else (float(crossover_priority_hz),),
            multiplier=float(crossover_priority_multiplier),
        )
        delayed = b * delay_phase_transfer(f, alignment.delay_correction_ms)
        polarity_factor = -1.0 if alignment.polarity_deg == 180 else 1.0
        rotation_factor = (
            effective_phase_model.relative_response(int(alignment.phase_rotation_deg))
            if effective_phase_model is not None and alignment.phase_rotation_deg is not None
            else np.ones_like(f, dtype=np.complex128)
        )
        pre_ap = delayed * polarity_factor * rotation_factor
        best_ap_score = alignment.score
        for candidate in ap_items:
            sample_rate_hz = measurements[target_emitter_index].sample_rate_hz
            transfer = evaluate_a10d_all_pass(f, candidate, sample_rate_hz)
            score = _pair_score(a, pre_ap * transfer, weights)
            if score > best_ap_score + 1e-12:
                best_ap_score = score
                ap_setting = candidate
        if ap_setting is not None:
            ap_score = best_ap_score
            explanation += (
                f" An exploratory All-Pass candidate (order {ap_setting.order}, "
                f"{ap_setting.frequency_hz:g} Hz"
                + (f", Q {ap_setting.q:g}" if ap_setting.q is not None else "")
                + (", Invert" if ap_setting.invert else "")
                + f") raises the mathematical score to {ap_score:.4f}. "
                "It is not a hardware recommendation: A10D All-Pass transfer behavior and limits "
                "are not validated. This is a last-resort candidate only."
            )
            recommendation_ready = False
        else:
            explanation += " All-Pass fallback was evaluated; no candidate improved the primary result."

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
        exploratory_all_pass_setting=ap_setting,
        exploratory_all_pass_score=ap_score,
        all_pass_search_performed=ap_search_performed,
    )
