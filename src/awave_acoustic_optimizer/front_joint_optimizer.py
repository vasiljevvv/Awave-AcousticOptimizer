"""Joint four-emitter front-stage optimization with accepted-pair safeguards."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .alignment import (
    PhaseRotationTransferModel,
    crossover_weighted_log_frequency_weights,
    delay_phase_transfer,
    apply_phase_rotation_transfer,
    coherent_energy_ratio,
)
from .all_pass import (
    A10DAllPassSetting, all_pass_setting_preference, evaluate_a10d_all_pass,
)
from .numeric import (
    nonnegative_real_float,
    require_python_int_mapping_keys,
    snapshot_nonempty_sequence,
    score_drop_exceeds_tolerance,
)
from .models import (
    A10DAcousticCrossoverSet,
    A10DEmitterState,
    FrequencyResponse,
)
from .validation import (
    MeasurementEvidence,
    MeasurementValidationReport,
    ValidationPolicy,
    validate_measurement_set,
)
from .workflow import CrossoverJunction, CrossoverPair, stage_crossover_junctions


FRONT_EMITTERS = (0, 1, 2, 3)
FRONT_REFERENCE_EMITTER = 1
FRONT_ADJUSTABLE_EMITTERS = (0, 2, 3)
FRONT_CROSSOVER_PAIRS = (CrossoverPair(2, 0), CrossoverPair(3, 1))
PROTECTED_PAIR_IDS = ((0, 1), (2, 3))


@dataclass(frozen=True)
class FrontJointOptimizationResult:
    """Immutable joint-front proposal; accepted pair-quality floors are preserved."""

    baseline_states: Mapping[int, A10DEmitterState]
    proposed_states: Mapping[int, A10DEmitterState]
    baseline_group_score: float
    proposed_group_score: float
    group_score_improvement: float
    baseline_pair_scores: Mapping[tuple[int, int], float]
    proposed_pair_scores: Mapping[tuple[int, int], float]
    measured_junctions: Mapping[CrossoverPair, CrossoverJunction]
    iterations: int
    recommendation_ready: bool
    validation: MeasurementValidationReport
    explanation: str
    exploratory_all_pass_emitter_index: int | None = None
    exploratory_all_pass_setting: A10DAllPassSetting | None = None
    exploratory_all_pass_score: float | None = None
    converged: bool = False
    search_scope: str = "coordinate_descent_local"
    global_optimum_certified: bool = False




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


def _pair_score(
    a: np.ndarray,
    b: np.ndarray,
    frequency_hz: np.ndarray,
    crossover_priority_hz: float | tuple[float, ...] | None = None,
    crossover_multiplier: float = 8.0,
) -> float:
    """Score a protected pair with the same crossover-focused weighting as its stage."""
    anchors = (
        () if crossover_priority_hz is None
        else (crossover_priority_hz,) if isinstance(crossover_priority_hz, (int, float))
        else tuple(crossover_priority_hz)
    )
    weights = crossover_weighted_log_frequency_weights(
        frequency_hz, anchors, multiplier=crossover_multiplier
    )
    return coherent_energy_ratio((a, b), weights)


def _group_score(
    responses: Mapping[int, np.ndarray],
    frequency_hz: np.ndarray,
    junctions: Mapping[CrossoverPair, CrossoverJunction],
    crossover_multiplier: float,
) -> float:
    weights = crossover_weighted_log_frequency_weights(
        frequency_hz, tuple(j.frequency_hz for j in junctions.values()),
        multiplier=crossover_multiplier,
    )
    return coherent_energy_ratio(
        tuple(responses[index] for index in FRONT_EMITTERS), weights
    )


def optimize_front_joint(
    *,
    measurements: Mapping[int, MeasurementEvidence],
    baseline_states: Mapping[int, A10DEmitterState],
    candidate_states: Mapping[int, tuple[A10DEmitterState, ...] | list[A10DEmitterState]],
    crossovers: A10DAcousticCrossoverSet,
    phase_rotation_models: Mapping[int, PhaseRotationTransferModel] | None = None,
    validation_policy: ValidationPolicy = ValidationPolicy(),
    minimum_score_improvement: float = 0.005,
    pair_floor_tolerance: float = 0.0,
    crossover_multiplier: float = 8.0,
    max_iterations: int = 8,
    enable_all_pass: bool = False,
    all_pass_candidates: tuple[A10DAllPassSetting, ...] | list[A10DAllPassSetting] = (),
) -> FrontJointOptimizationResult:
    """Coordinate-search the four-emitter front while protecting accepted pairs.

    The right CDT (emitter 1) is fixed. Emitters 0, 2, and 3 are adjustable.
    Candidate states are complete absolute DSP states supplied by the caller;
    no undocumented Delay increment is assumed. The objective uses the measured
    acoustic junctions for R6-L/CDT-L and R6-R/CDT-R. Missing junctions block
    optimization rather than falling back to nominal crossover frequencies.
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
    require_python_int_mapping_keys(candidate_states, "candidate_states")
    candidate_states = {
        index: snapshot_nonempty_sequence(candidates, f"candidate states for emitter {index}")
        for index, candidates in candidate_states.items()
    }
    if set(baseline_states) != set(FRONT_EMITTERS):
        raise ValueError("baseline_states must contain exactly front emitters 0, 1, 2, and 3")
    if set(candidate_states) != set(FRONT_ADJUSTABLE_EMITTERS):
        raise ValueError("candidate_states must contain exactly adjustable emitters 0, 2, and 3")
    if any(not isinstance(state, A10DEmitterState) for state in baseline_states.values()):
        raise TypeError("all baseline states must be A10DEmitterState instances")
    for index, candidates in candidate_states.items():
        if any(not isinstance(item, A10DEmitterState) for item in candidates):
            raise ValueError(f"candidate states for emitter {index} must be a non-empty state sequence")
        if baseline_states[index] not in candidates:
            raise ValueError(f"candidate states for emitter {index} must include its current baseline state")
        if len(set(candidates)) != len(candidates):
            raise ValueError(f"candidate states for emitter {index} must be unique")
    if any(state.phase_rotation_deg != 0 for state in baseline_states.values()):
        raise ValueError("front measurements and baseline states must use Phase Rotation 0°")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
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
        measurements, required_emitters=FRONT_EMITTERS, policy=validation_policy
    ).require_valid()
    common_mask = validation.common_valid_mask
    if common_mask is None:
        raise ValueError("measurement validation did not produce a common valid-bin mask")
    valid_indices = np.flatnonzero(common_mask)
    if len(valid_indices) < 3 or np.any(np.diff(valid_indices) != 1):
        raise ValueError(
            "front optimizer requires one contiguous common valid frequency band; "
            "split disjoint bands into separate qualified analyses"
        )
    original_frequency = measurements[FRONT_REFERENCE_EMITTER].response.frequency_hz
    frequency = original_frequency[common_mask]
    trimmed_measurements = {
        index: FrequencyResponse(
            measurements[index].response.frequency_hz[common_mask],
            measurements[index].response.magnitude_db[common_mask],
            measurements[index].response.phase_deg[common_mask],
            source_name=measurements[index].response.source_name,
        )
        for index in FRONT_EMITTERS
    }
    source_responses = {
        index: trimmed_measurements[index].complex_response for index in FRONT_EMITTERS
    }
    for index, response in source_responses.items():
        if not np.all(np.isfinite(response.real)) or not np.all(np.isfinite(response.imag)):
            raise ValueError(f"emitter {index} contains non-finite complex response values")

    junction_result = stage_crossover_junctions(
        "front_joint",
        trimmed_measurements,
        crossovers,
    )
    if any(value is None for value in junction_result.values()):
        missing = [pair for pair, value in junction_result.items() if value is None]
        raise ValueError(f"measured acoustic crossover junction not found for pairs: {missing}")
    junctions = {pair: value for pair, value in junction_result.items() if value is not None}

    if phase_rotation_models is not None:
        require_python_int_mapping_keys(phase_rotation_models, "phase_rotation_models")
    models = dict(phase_rotation_models or {})
    adjusted_cache: dict[tuple[int, A10DEmitterState], np.ndarray] = {}
    for index, model in models.items():
        if not isinstance(model, PhaseRotationTransferModel):
            raise TypeError("Phase Rotation models must contain PhaseRotationTransferModel instances")
        if index not in FRONT_ADJUSTABLE_EMITTERS:
            raise ValueError("Phase Rotation models may only be supplied for adjustable front emitters")
        if not model.validated:
            raise ValueError(f"Phase Rotation model for emitter {index} is not validated")
        if model.validation_evidence.emitter_index != index:
            raise ValueError(f"Phase Rotation validation evidence belongs to a different emitter than {index}")
        if model.angles_deg != tuple(range(0, 361, 6)):
            raise ValueError(
                f"Phase Rotation model for emitter {index} must validate all 61 A10D settings"
            )
        if not np.array_equal(original_frequency, model.frequency_hz):
            raise ValueError(f"Phase Rotation model for emitter {index} uses a different frequency grid")
        models[index] = model.restrict_frequency(common_mask)

    for index, candidates in candidate_states.items():
        for state in candidates:
            if state.phase_rotation_deg != 0 and index not in models:
                raise ValueError(
                    f"non-zero Phase Rotation candidate for emitter {index} requires a validated transfer model"
                )

    def adjusted_response(index: int, state: A10DEmitterState) -> np.ndarray:
        key = (index, state)
        if key in adjusted_cache:
            return adjusted_cache[key]
        baseline = baseline_states[index]
        delay_delta_ms = state.delay_ms - baseline.delay_ms
        response = source_responses[index] * delay_phase_transfer(frequency, delay_delta_ms)
        if state.polarity_deg != baseline.polarity_deg:
            response = -response
        if state.phase_rotation_deg != 0:
            response = apply_phase_rotation_transfer(response, models[index], state.phase_rotation_deg)
        adjusted_cache[key] = response
        return response

    current_states = {index: baseline_states[index] for index in FRONT_EMITTERS}
    current_responses = {
        index: adjusted_response(index, current_states[index]) for index in FRONT_EMITTERS
    }
    baseline_group_score = _group_score(
        current_responses, frequency, junctions, float(crossover_multiplier)
    )
    protected_pair_anchors = tuple(junction.frequency_hz for junction in junctions.values())
    baseline_pair_scores = {
        pair: _pair_score(
            current_responses[pair[0]], current_responses[pair[1]], frequency,
            protected_pair_anchors, float(crossover_multiplier),
        )
        for pair in PROTECTED_PAIR_IDS
    }
    pair_floors = {
        pair: baseline_pair_scores[pair] for pair in PROTECTED_PAIR_IDS
    }

    iterations = 0
    converged = False
    for iteration in range(max_iterations):
        changed = False
        for emitter_index in FRONT_ADJUSTABLE_EMITTERS:
            best_state = current_states[emitter_index]
            best_score = _group_score(
                current_responses, frequency, junctions, float(crossover_multiplier)
            )
            maximum_score = best_score
            for candidate in candidate_states[emitter_index]:
                trial_responses = dict(current_responses)
                trial_responses[emitter_index] = adjusted_response(emitter_index, candidate)
                pair_scores = {
                    pair: _pair_score(
                        trial_responses[pair[0]], trial_responses[pair[1]], frequency,
                        protected_pair_anchors, float(crossover_multiplier),
                    )
                    for pair in PROTECTED_PAIR_IDS
                }
                if any(
                    score_drop_exceeds_tolerance(pair_floors[pair], pair_scores[pair], pair_floor_tolerance)
                    for pair in PROTECTED_PAIR_IDS
                ):
                    continue
                score = _group_score(
                    trial_responses, frequency, junctions, float(crossover_multiplier)
                )
                candidate_preference = _state_change_preference(
                    candidate, baseline_states[emitter_index]
                )
                best_preference = _state_change_preference(
                    best_state, baseline_states[emitter_index]
                )
                if score > maximum_score:
                    maximum_score = score
                # Tie eligibility is measured against the true maximum for
                # this coordinate search, never against a moving selected score.
                if (not score_drop_exceeds_tolerance(maximum_score, score, 1e-12)
                        and (score_drop_exceeds_tolerance(maximum_score, best_score, 1e-12)
                             or candidate_preference < best_preference)):
                    best_score = score
                    best_state = candidate
            if best_state != current_states[emitter_index]:
                current_states[emitter_index] = best_state
                current_responses[emitter_index] = adjusted_response(emitter_index, best_state)
                changed = True
        iterations = iteration + 1
        if not changed:
            converged = True
            break

    proposed_pair_scores = {
        pair: _pair_score(
            current_responses[pair[0]], current_responses[pair[1]], frequency,
            protected_pair_anchors, float(crossover_multiplier),
        )
        for pair in PROTECTED_PAIR_IDS
    }
    proposed_group_score = _group_score(
        current_responses, frequency, junctions, float(crossover_multiplier)
    )
    improvement = proposed_group_score - baseline_group_score
    changed_from_baseline = any(
        current_states[index] != baseline_states[index]
        for index in FRONT_ADJUSTABLE_EMITTERS
    )
    recommendation_ready = (
        converged and changed_from_baseline
        and improvement >= minimum_score_improvement
    )
    if not converged:
        explanation = (
            f"Coordinate search reached the {max_iterations}-iteration limit; "
            "the candidate is provisional and no recommendation is released. "
            "Increase max_iterations and recalculate."
        )
    elif recommendation_ready:
        explanation = (
            f"Front group score improves by {improvement:.4f}; right CDT remains fixed and "
            "both protected pair scores remain within the configured tolerance of their baseline floors."
        )
    else:
        explanation = (
            f"Front group improvement {improvement:.4f} is below the required "
            f"{minimum_score_improvement:.4f}; retain the current front settings."
        )

    ap_emitter = None
    ap_setting = None
    ap_score = None
    if enable_all_pass and not recommendation_ready:
        maximum_ap_score = proposed_group_score
        best_ap_preference = None
        for emitter_index in FRONT_ADJUSTABLE_EMITTERS:
            sample_rate_hz = measurements[emitter_index].sample_rate_hz
            for setting in ap_items:
                trial = dict(current_responses)
                trial[emitter_index] = current_responses[emitter_index] * evaluate_a10d_all_pass(
                    frequency, setting, sample_rate_hz
                )
                pair_scores = {
                    pair: _pair_score(
                        trial[pair[0]], trial[pair[1]], frequency,
                        protected_pair_anchors, float(crossover_multiplier),
                    )
                    for pair in PROTECTED_PAIR_IDS
                }
                if any(score_drop_exceeds_tolerance(pair_floors[pair], pair_scores[pair], pair_floor_tolerance)
                       for pair in PROTECTED_PAIR_IDS):
                    continue
                score = _group_score(trial, frequency, junctions, float(crossover_multiplier))
                preference = (emitter_index, *all_pass_setting_preference(setting))
                if score > maximum_ap_score:
                    maximum_ap_score = score
                if (not score_drop_exceeds_tolerance(maximum_ap_score, score, 1e-12)
                        and (ap_setting is None
                             or score_drop_exceeds_tolerance(maximum_ap_score, (ap_score if ap_score is not None else proposed_group_score), 1e-12)
                             or preference < best_ap_preference)):
                    ap_score = score
                    ap_emitter = emitter_index
                    ap_setting = setting
                    best_ap_preference = preference
        if ap_setting is not None:
            explanation += (
                f" Exploratory All-Pass on emitter {ap_emitter} raises the mathematical "
                f"front score to {ap_score:.4f}; protected pair scores remain within the configured tolerance of their baseline floors. "
                "This is not a hardware recommendation: A10D All-Pass behavior and limits "
                "remain unvalidated. Last-resort candidate only."
            )
            recommendation_ready = False
        else:
            explanation += " All-Pass fallback was checked; no candidate improved the primary result."

    return FrontJointOptimizationResult(
        baseline_states={index: baseline_states[index] for index in FRONT_EMITTERS},
        proposed_states={index: current_states[index] for index in FRONT_EMITTERS},
        baseline_group_score=baseline_group_score,
        proposed_group_score=proposed_group_score,
        group_score_improvement=improvement,
        baseline_pair_scores=baseline_pair_scores,
        proposed_pair_scores=proposed_pair_scores,
        measured_junctions=junctions,
        iterations=iterations,
        recommendation_ready=recommendation_ready,
        validation=validation,
        explanation=explanation,
        exploratory_all_pass_emitter_index=ap_emitter,
        exploratory_all_pass_setting=ap_setting,
        exploratory_all_pass_score=ap_score,
        converged=converged,
        search_scope="coordinate_descent_local",
        global_optimum_certified=False,
    )
