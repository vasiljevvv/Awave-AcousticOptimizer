"""Subwoofer-to-front integration with fixed front and protected L/R bass junctions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .alignment import (
    PhaseRotationTransferModel,
    _log_frequency_weights,
    crossover_weighted_log_frequency_weights,
    delay_phase_transfer,
    apply_phase_rotation_transfer,
    coherent_energy_ratio,
    scaled_complex_sum,
)
from .all_pass import (
    A10DAllPassSetting, all_pass_setting_preference, evaluate_a10d_all_pass,
)
from .front_joint_optimizer import _pair_score
from .numeric import (
    nonnegative_real_float,
    require_python_int_mapping_keys,
    snapshot_nonempty_sequence,
    score_drop_exceeds_tolerance,
)
from .models import A10DAcousticCrossoverSet, A10DEmitterState, FrequencyResponse
from .validation import MeasurementEvidence, MeasurementValidationReport, ValidationPolicy, validate_measurement_set
from .workflow import CrossoverJunction, CrossoverPair, stage_crossover_junctions


SUB_FRONT_EMITTERS = (0, 1, 2, 3, 6)
SUB_FRONT_FIXED_EMITTERS = (0, 1, 2, 3)
SUBWOOFER_EMITTER = 6
SUB_FRONT_CROSSOVER_PAIRS = (CrossoverPair(6, 2), CrossoverPair(6, 3))
SUB_PROTECTED_PAIRS = ((6, 2), (6, 3))


@dataclass(frozen=True)
class SubwooferIntegrationResult:
    """Immutable subwoofer proposal; all four front emitter states remain fixed."""

    baseline_states: Mapping[int, A10DEmitterState]
    proposed_states: Mapping[int, A10DEmitterState]
    baseline_integration_score: float
    proposed_integration_score: float
    score_improvement: float
    baseline_pair_scores: Mapping[tuple[int, int], float]
    proposed_pair_scores: Mapping[tuple[int, int], float]
    measured_junctions: Mapping[CrossoverPair, CrossoverJunction]
    recommendation_ready: bool
    validation: MeasurementValidationReport
    explanation: str
    exploratory_all_pass_setting: A10DAllPassSetting | None = None
    exploratory_all_pass_score: float | None = None




def _state_change_preference(
    state: A10DEmitterState, baseline: A10DEmitterState
) -> tuple[float, int, int, float, int, int]:
    """Stable tie-break: prefer the smallest change from the accepted baseline."""
    return (
        abs(float(state.delay_ms) - float(baseline.delay_ms)),
        int(state.polarity_deg != baseline.polarity_deg),
        abs(state.phase_rotation_deg - baseline.phase_rotation_deg),
        float(state.delay_ms),
        state.polarity_deg,
        state.phase_rotation_deg,
    )


def _integration_score(
    front_sum: np.ndarray,
    sub_response: np.ndarray,
    frequency_hz: np.ndarray,
    junctions: Mapping[CrossoverPair, CrossoverJunction],
    crossover_multiplier: float,
) -> float:
    weights = crossover_weighted_log_frequency_weights(
        frequency_hz, tuple(j.frequency_hz for j in junctions.values()),
        multiplier=crossover_multiplier,
    )
    return coherent_energy_ratio((front_sum, sub_response), weights)


def optimize_subwoofer_integration(
    *,
    measurements: Mapping[int, MeasurementEvidence],
    baseline_states: Mapping[int, A10DEmitterState],
    candidate_states: tuple[A10DEmitterState, ...] | list[A10DEmitterState],
    crossovers: A10DAcousticCrossoverSet,
    phase_rotation_model: PhaseRotationTransferModel | None = None,
    validation_policy: ValidationPolicy = ValidationPolicy(),
    minimum_score_improvement: float = 0.005,
    pair_floor_tolerance: float = 0.0,
    crossover_multiplier: float = 8.0,
    enable_all_pass: bool = False,
    all_pass_candidates: tuple[A10DAllPassSetting, ...] | list[A10DAllPassSetting] = (),
) -> SubwooferIntegrationResult:
    """Optimize one physical subwoofer against the already accepted front.

    Front emitters 0..3 are fixed. Candidate states are absolute A10D settings
    for physical emitter 6 (outputs 7+8 as one subwoofer). Both measured
    sub-to-midbass junctions must exist. Pair scores for sub↔R6-L and
    sub↔R6-R may not fall below their baseline values by more than
    ``pair_floor_tolerance``.
    """
    if type(enable_all_pass) is not bool:
        raise TypeError("enable_all_pass must be boolean")
    ap_items = tuple(all_pass_candidates)
    if not enable_all_pass and ap_items:
        raise ValueError("All-Pass candidates supplied while All-Pass optimization is disabled")
    if enable_all_pass and not ap_items:
        raise ValueError("All-Pass is enabled but no explicit candidate settings were supplied")
    if any(not isinstance(item, A10DAllPassSetting) for item in ap_items):
        raise TypeError("all_pass_candidates must contain A10DAllPassSetting instances")
    if len(set(ap_items)) != len(ap_items):
        raise ValueError("All-Pass candidate settings must be unique")

    require_python_int_mapping_keys(baseline_states, "baseline_states")
    if set(baseline_states) != set(SUB_FRONT_EMITTERS):
        raise ValueError("baseline_states must contain exactly emitters 0, 1, 2, 3, and 6")
    if any(not isinstance(state, A10DEmitterState) for state in baseline_states.values()):
        raise TypeError("all baseline states must be A10DEmitterState instances")
    candidate_states = snapshot_nonempty_sequence(candidate_states, "candidate_states")
    if any(not isinstance(item, A10DEmitterState) for item in candidate_states):
        raise ValueError("candidate_states must contain only A10DEmitterState instances")
    if baseline_states[SUBWOOFER_EMITTER] not in candidate_states:
        raise ValueError("subwoofer candidate states must include the current baseline state")
    if len(set(candidate_states)) != len(candidate_states):
        raise ValueError("subwoofer candidate states must be unique")
    if any(state.phase_rotation_deg != 0 for state in baseline_states.values()):
        raise ValueError("subwoofer integration measurements and baseline states must use Phase Rotation 0°")
    try:
        minimum_score_improvement = nonnegative_real_float(
            minimum_score_improvement, "minimum_score_improvement"
        )
        pair_floor_tolerance = nonnegative_real_float(
            pair_floor_tolerance, "pair_floor_tolerance"
        )
        crossover_multiplier = nonnegative_real_float(
            crossover_multiplier, "crossover_multiplier"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "objective thresholds and crossover multiplier must be finite non-negative real numbers"
        ) from exc
    if pair_floor_tolerance > 1.0:
        raise ValueError("pair_floor_tolerance must not exceed the score range [0, 1]")

    validation = validate_measurement_set(
        measurements, required_emitters=SUB_FRONT_EMITTERS, policy=validation_policy
    ).require_valid()
    common_mask = validation.common_valid_mask
    if common_mask is None:
        raise ValueError("measurement validation did not produce a common valid-bin mask")
    valid_indices = np.flatnonzero(common_mask)
    if len(valid_indices) < 3 or np.any(np.diff(valid_indices) != 1):
        raise ValueError(
            "subwoofer integration requires one contiguous common valid frequency band; "
            "split disjoint bands into separate qualified analyses"
        )

    original_frequency = measurements[SUBWOOFER_EMITTER].response.frequency_hz
    frequency = original_frequency[common_mask]
    trimmed = {
        index: FrequencyResponse(
            measurements[index].response.frequency_hz[common_mask],
            measurements[index].response.magnitude_db[common_mask],
            measurements[index].response.phase_deg[common_mask],
            source_name=measurements[index].response.source_name,
        )
        for index in SUB_FRONT_EMITTERS
    }
    source_responses = {index: trimmed[index].complex_response for index in SUB_FRONT_EMITTERS}
    junction_result = stage_crossover_junctions("sub_front", trimmed, crossovers)
    if any(value is None for value in junction_result.values()):
        missing = [pair for pair, value in junction_result.items() if value is None]
        raise ValueError(f"measured subwoofer acoustic junction not found for pairs: {missing}")
    junctions = {pair: value for pair, value in junction_result.items() if value is not None}

    if phase_rotation_model is not None:
        if not isinstance(phase_rotation_model, PhaseRotationTransferModel):
            raise TypeError("phase_rotation_model must be a PhaseRotationTransferModel or None")
        if not phase_rotation_model.validated:
            raise ValueError("subwoofer Phase Rotation model must be validated")
        if phase_rotation_model.validation_evidence.emitter_index != 6:
            raise ValueError("subwoofer Phase Rotation validation evidence must belong to physical emitter 6")
        if phase_rotation_model.angles_deg != tuple(range(0, 361, 6)):
            raise ValueError("subwoofer Phase Rotation model must validate all 61 A10D settings")
        if not np.array_equal(original_frequency, phase_rotation_model.frequency_hz):
            raise ValueError("subwoofer Phase Rotation model must match the original measurement grid")
        effective_model = phase_rotation_model.restrict_frequency(common_mask)
    else:
        effective_model = None
    if any(state.phase_rotation_deg != 0 for state in candidate_states) and effective_model is None:
        raise ValueError("non-zero subwoofer Phase Rotation candidates require a validated transfer model")

    baseline_sub_state = baseline_states[SUBWOOFER_EMITTER]
    front_sum = scaled_complex_sum(
        tuple(source_responses[index] for index in SUB_FRONT_FIXED_EMITTERS)
    )
    baseline_sub = source_responses[SUBWOOFER_EMITTER]
    baseline_pair_scores = {
        pair: _pair_score(
            baseline_sub, source_responses[pair[1]], frequency,
            (junctions[CrossoverPair(6, pair[1])].frequency_hz,),
            float(crossover_multiplier),
        )
        for pair in SUB_PROTECTED_PAIRS
    }
    baseline_score = _integration_score(
        front_sum, baseline_sub, frequency, junctions, float(crossover_multiplier)
    )

    best_state = baseline_sub_state
    best_score = baseline_score
    maximum_score = baseline_score
    best_pair_scores = dict(baseline_pair_scores)
    adjusted_cache: dict[A10DEmitterState, np.ndarray] = {baseline_sub_state: baseline_sub}

    for state in candidate_states:
        if state not in adjusted_cache:
            delay_delta_ms = state.delay_ms - baseline_sub_state.delay_ms
            response = baseline_sub * delay_phase_transfer(frequency, delay_delta_ms)
            if state.polarity_deg != baseline_sub_state.polarity_deg:
                response = -response
            if state.phase_rotation_deg != 0:
                response = apply_phase_rotation_transfer(response, effective_model, state.phase_rotation_deg)
            adjusted_cache[state] = response
        response = adjusted_cache[state]
        pair_scores = {
            pair: _pair_score(
                response, source_responses[pair[1]], frequency,
                (junctions[CrossoverPair(6, pair[1])].frequency_hz,),
                float(crossover_multiplier),
            )
            for pair in SUB_PROTECTED_PAIRS
        }
        if any(
            score_drop_exceeds_tolerance(baseline_pair_scores[pair], pair_scores[pair], pair_floor_tolerance)
            for pair in SUB_PROTECTED_PAIRS
        ):
            continue
        score = _integration_score(
            front_sum, response, frequency, junctions, float(crossover_multiplier)
        )
        candidate_preference = _state_change_preference(state, baseline_sub_state)
        best_preference = _state_change_preference(best_state, baseline_sub_state)
        if score > maximum_score:
            maximum_score = score
        # Compare tie candidates with the global maximum, avoiding chained
        # sub-tolerance losses as candidate enumeration proceeds.
        if (not score_drop_exceeds_tolerance(maximum_score, score, 1e-12)
                and (score_drop_exceeds_tolerance(maximum_score, best_score, 1e-12)
                     or candidate_preference < best_preference)):
            best_state = state
            best_score = score
            best_pair_scores = pair_scores

    improvement = best_score - baseline_score
    recommendation_ready = (
        best_state != baseline_sub_state
        and improvement >= minimum_score_improvement
    )
    if recommendation_ready:
        explanation = (
            f"Front+sub integration score improves by {improvement:.4f}; "
            "all four front emitters remain fixed and both sub-to-midbass pair scores remain within the configured tolerance of their baseline floors."
        )
    else:
        explanation = (
            f"Integration improvement {improvement:.4f} is below the required "
            f"{minimum_score_improvement:.4f}; retain the current subwoofer settings."
        )

    ap_setting = None
    ap_score = None
    if enable_all_pass and not recommendation_ready:
        current_sub = adjusted_cache[best_state]
        maximum_ap_score = best_score
        best_ap_preference = None
        sample_rate_hz = measurements[SUBWOOFER_EMITTER].sample_rate_hz
        for setting in ap_items:
            trial_sub = current_sub * evaluate_a10d_all_pass(frequency, setting, sample_rate_hz)
            pair_scores = {
                pair: _pair_score(
                    trial_sub, source_responses[pair[1]], frequency,
                    (junctions[CrossoverPair(6, pair[1])].frequency_hz,),
                    float(crossover_multiplier),
                )
                for pair in SUB_PROTECTED_PAIRS
            }
            if any(score_drop_exceeds_tolerance(baseline_pair_scores[pair], pair_scores[pair], pair_floor_tolerance)
                   for pair in SUB_PROTECTED_PAIRS):
                continue
            score = _integration_score(
                front_sum, trial_sub, frequency, junctions, float(crossover_multiplier)
            )
            preference = all_pass_setting_preference(setting)
            if score > maximum_ap_score:
                maximum_ap_score = score
            if (not score_drop_exceeds_tolerance(maximum_ap_score, score, 1e-12)
                    and (ap_setting is None
                         or score_drop_exceeds_tolerance(maximum_ap_score, (ap_score if ap_score is not None else best_score), 1e-12)
                         or preference < best_ap_preference)):
                ap_score = score
                ap_setting = setting
                best_ap_preference = preference
        if ap_setting is not None:
            explanation += (
                f" An exploratory All-Pass candidate raises the front+sub mathematical "
                f"score to {ap_score:.4f}; both sub-to-midbass pair scores remain within the configured tolerance of their baseline floors. "
                "It is not a hardware recommendation. Last-resort candidate only."
            )
            recommendation_ready = False
        else:
            explanation += " All-Pass fallback was checked; no candidate improved the primary result."

    proposed_states = {index: baseline_states[index] for index in SUB_FRONT_EMITTERS}
    proposed_states[SUBWOOFER_EMITTER] = best_state
    return SubwooferIntegrationResult(
        baseline_states={index: baseline_states[index] for index in SUB_FRONT_EMITTERS},
        proposed_states=proposed_states,
        baseline_integration_score=baseline_score,
        proposed_integration_score=best_score,
        score_improvement=improvement,
        baseline_pair_scores=baseline_pair_scores,
        proposed_pair_scores=best_pair_scores,
        measured_junctions=junctions,
        recommendation_ready=recommendation_ready,
        validation=validation,
        explanation=explanation,
        exploratory_all_pass_setting=ap_setting,
        exploratory_all_pass_score=ap_score,
    )
