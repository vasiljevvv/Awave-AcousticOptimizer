"""Rear-fill optimization with explicit user limits and a fixed front/sub system."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .alignment import PhaseRotationTransferModel, _log_frequency_weights, delay_phase_transfer, apply_phase_rotation_transfer, coherent_energy_ratio
from .all_pass import A10DAllPassSetting, evaluate_a10d_all_pass
from .front_joint_optimizer import _pair_score
from .models import A10DEmitterState
from .numeric import (
    finite_real_float,
    require_python_int_mapping_keys,
    scale_complex_arrays,
    snapshot_nonempty_sequence,
)
from .validation import MeasurementEvidence, MeasurementValidationReport, ValidationPolicy, validate_measurement_set


FIXED_FRONT_AND_SUB = (0, 1, 2, 3, 6)
REAR_EMITTERS = (4, 5)
ALL_SYSTEM_EMITTERS = (0, 1, 2, 3, 4, 5, 6)


@dataclass(frozen=True)
class RearFillPolicy:
    """User-authored rear contribution and front-preservation constraints.

    No psychoacoustic or rear-level thresholds are supplied by the optimizer.
    The user must explicitly define the permitted rear/front energy ratio and
    maximum allowed loss in the measured coherent system score.
    """

    evaluation_band_hz: tuple[float, float]
    minimum_rear_to_front_level_db: float
    maximum_rear_to_front_level_db: float
    maximum_system_score_degradation: float

    def __post_init__(self) -> None:
        if isinstance(self.evaluation_band_hz, (str, bytes)):
            raise ValueError("evaluation_band_hz must be an increasing pair of finite positive frequencies")
        try:
            band = tuple(
                finite_real_float(value, "evaluation_band_hz")
                for value in self.evaluation_band_hz
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "evaluation_band_hz must be an increasing pair of finite positive frequencies"
            ) from exc
        if len(band) != 2 or any(value <= 0.0 for value in band) or band[0] >= band[1]:
            raise ValueError("evaluation_band_hz must be an increasing pair of finite positive frequencies")
        minimum_level = finite_real_float(
            self.minimum_rear_to_front_level_db, "minimum_rear_to_front_level_db"
        )
        maximum_level = finite_real_float(
            self.maximum_rear_to_front_level_db, "maximum_rear_to_front_level_db"
        )
        maximum_degradation = finite_real_float(
            self.maximum_system_score_degradation, "maximum_system_score_degradation"
        )
        if minimum_level > maximum_level:
            raise ValueError("minimum rear/front level must not exceed maximum rear/front level")
        if not 0.0 <= maximum_degradation <= 1.0:
            raise ValueError("maximum_system_score_degradation must be within [0, 1]")
        object.__setattr__(self, "evaluation_band_hz", band)
        object.__setattr__(self, "minimum_rear_to_front_level_db", minimum_level)
        object.__setattr__(self, "maximum_rear_to_front_level_db", maximum_level)
        object.__setattr__(self, "maximum_system_score_degradation", maximum_degradation)


@dataclass(frozen=True)
class RearFillMetrics:
    rear_to_front_level_db: float
    front_score: float
    combined_system_score: float
    system_score_degradation: float
    rear_pair_score: float


@dataclass(frozen=True)
class RearFillOptimizationResult:
    baseline_states: Mapping[int, A10DEmitterState]
    proposed_states: Mapping[int, A10DEmitterState]
    baseline_metrics: RearFillMetrics
    proposed_metrics: RearFillMetrics
    feasible: bool
    recommendation_ready: bool
    evaluated_combinations: int
    validation: MeasurementValidationReport
    policy: RearFillPolicy
    explanation: str
    exploratory_all_pass_emitter_index: int | None = None
    exploratory_all_pass_setting: A10DAllPassSetting | None = None
    exploratory_all_pass_score: float | None = None


def _coherent_score(
    responses: Mapping[int, np.ndarray],
    indices: tuple[int, ...],
    frequency_hz: np.ndarray,
) -> float:
    weights = _log_frequency_weights(frequency_hz)
    return coherent_energy_ratio(
        tuple(responses[index] for index in indices), weights
    )


def _rear_fill_metrics(
    responses: Mapping[int, np.ndarray],
    frequency_hz: np.ndarray,
) -> RearFillMetrics:
    def scaled_group_energy(indices: tuple[int, ...]) -> tuple[float, float]:
        scale, normalized_responses = scale_complex_arrays(
            tuple(responses[index] for index in indices), "rear-fill group responses"
        )
        if scale <= 0.0:
            raise ValueError(
                "front and rear energy must be positive to calculate a rear/front level ratio"
            )
        normalized = tuple(
            np.hypot(response.real, response.imag)
            for response in normalized_responses
        )
        per_bin_energy = np.sum(np.stack([
            np.square(values) for values in normalized
        ]), axis=0)
        # Integrate power over log-frequency rather than averaging bins.
        # REW grids need not be uniformly spaced; an unweighted mean would
        # make the reported rear/front level depend on export bin density.
        weights = _log_frequency_weights(frequency_hz)
        normalized_weights = weights / float(np.max(weights))
        normalized_weights /= float(np.sum(normalized_weights))
        energy = float(np.dot(normalized_weights, per_bin_energy))
        if not math.isfinite(energy) or energy <= 0.0:
            raise ValueError("group energy is not numerically representable")
        return scale, energy

    front_scale, front_energy = scaled_group_energy(FIXED_FRONT_AND_SUB)
    rear_scale, rear_energy = scaled_group_energy(REAR_EMITTERS)
    # Work in log space: rear_energy / front_energy can overflow or underflow
    # even when the resulting dB level difference is perfectly representable.
    level_ratio_db = (
        20.0 * (math.log10(rear_scale) - math.log10(front_scale))
        + 10.0 * (math.log10(rear_energy) - math.log10(front_energy))
    )
    front_score = _coherent_score(responses, FIXED_FRONT_AND_SUB, frequency_hz)
    combined_score = _coherent_score(responses, ALL_SYSTEM_EMITTERS, frequency_hz)
    degradation = front_score - combined_score
    rear_pair_score = _pair_score(
        responses[REAR_EMITTERS[0]], responses[REAR_EMITTERS[1]], frequency_hz
    )
    return RearFillMetrics(
        rear_to_front_level_db=level_ratio_db,
        front_score=front_score,
        combined_system_score=combined_score,
        system_score_degradation=degradation,
        rear_pair_score=rear_pair_score,
    )


def optimize_rear_fill(
    *,
    measurements: Mapping[int, MeasurementEvidence],
    baseline_states: Mapping[int, A10DEmitterState],
    candidate_states: Mapping[int, tuple[A10DEmitterState, ...] | list[A10DEmitterState]],
    policy: RearFillPolicy,
    phase_rotation_models: Mapping[int, PhaseRotationTransferModel] | None = None,
    validation_policy: ValidationPolicy = ValidationPolicy(),
    maximum_candidate_combinations: int = 100_000,
    enable_all_pass: bool = False,
    all_pass_candidates: tuple[A10DAllPassSetting, ...] | list[A10DAllPassSetting] = (),
) -> RearFillOptimizationResult:
    """Exhaustively compare rear L/R candidates while holding front and sub fixed.

    Rear level limits and front-system degradation tolerance are mandatory
    user inputs. The algorithm does not infer a preferred rear level from
    music genre, vehicle geometry, or generic surround-audio conventions.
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

    if not isinstance(policy, RearFillPolicy):
        raise TypeError("policy must be an explicit RearFillPolicy")
    require_python_int_mapping_keys(baseline_states, "baseline_states")
    require_python_int_mapping_keys(candidate_states, "candidate_states")
    candidate_states = {
        index: snapshot_nonempty_sequence(candidates, f"candidate states for rear emitter {index}")
        for index, candidates in candidate_states.items()
    }
    if set(baseline_states) != set(ALL_SYSTEM_EMITTERS):
        raise ValueError("baseline_states must contain all seven physical emitters 0..6")
    if any(not isinstance(state, A10DEmitterState) for state in baseline_states.values()):
        raise TypeError("all baseline states must be A10DEmitterState instances")
    if set(candidate_states) != set(REAR_EMITTERS):
        raise ValueError("candidate_states must contain exactly rear emitters 4 and 5")
    for index, candidates in candidate_states.items():
        if any(not isinstance(item, A10DEmitterState) for item in candidates):
            raise ValueError(f"candidate states for rear emitter {index} must be a non-empty state sequence")
        if baseline_states[index] not in candidates:
            raise ValueError(f"candidate states for rear emitter {index} must include its current baseline state")
        if len(set(candidates)) != len(candidates):
            raise ValueError(f"candidate states for rear emitter {index} must be unique")
    if any(state.phase_rotation_deg != 0 for state in baseline_states.values()):
        raise ValueError("rear-fill measurements and baseline states must use Phase Rotation 0°")
    if (type(maximum_candidate_combinations) is not int
            or maximum_candidate_combinations < 1):
        raise ValueError("maximum_candidate_combinations must be a positive integer")

    validation = validate_measurement_set(
        measurements, required_emitters=ALL_SYSTEM_EMITTERS, policy=validation_policy
    ).require_valid()
    common_mask = validation.common_valid_mask
    if common_mask is None:
        raise ValueError("measurement validation did not produce a common valid-bin mask")
    valid_indices = np.flatnonzero(common_mask)
    if len(valid_indices) < 3 or np.any(np.diff(valid_indices) != 1):
        raise ValueError(
            "rear-fill optimizer requires one contiguous common valid frequency band; "
            "split disjoint bands into separate qualified analyses"
        )

    original_frequency = measurements[0].response.frequency_hz
    frequency = original_frequency[common_mask]
    band_low, band_high = policy.evaluation_band_hz
    band_mask = (frequency >= band_low) & (frequency <= band_high)
    band_indices = np.flatnonzero(band_mask)
    if len(band_indices) < 3 or np.any(np.diff(band_indices) != 1):
        raise ValueError("user-defined rear-fill evaluation band has fewer than three contiguous valid bins")
    frequency = frequency[band_mask]

    source_responses: dict[int, np.ndarray] = {}
    for index in ALL_SYSTEM_EMITTERS:
        response = measurements[index].response
        source_responses[index] = response.complex_response[common_mask][band_mask]

    if phase_rotation_models is not None:
        require_python_int_mapping_keys(phase_rotation_models, "phase_rotation_models")
    models = dict(phase_rotation_models or {})
    for index, model in models.items():
        if not isinstance(model, PhaseRotationTransferModel):
            raise TypeError("Phase Rotation models must contain PhaseRotationTransferModel instances")
        if index not in REAR_EMITTERS:
            raise ValueError("Phase Rotation models may only be supplied for rear emitters 4 and 5")
        if not model.validated:
            raise ValueError(f"Phase Rotation model for rear emitter {index} is not validated")
        if model.validation_evidence.emitter_index != index:
            raise ValueError(f"Phase Rotation validation evidence belongs to a different rear emitter than {index}")
        if model.angles_deg != tuple(range(0, 361, 6)):
            raise ValueError(f"Phase Rotation model for rear emitter {index} must validate all 61 A10D settings")
        if not np.array_equal(original_frequency, model.frequency_hz):
            raise ValueError(f"Phase Rotation model for rear emitter {index} uses a different frequency grid")
        models[index] = model.restrict_frequency(common_mask).restrict_frequency(band_mask)
    for index, candidates in candidate_states.items():
        if any(state.phase_rotation_deg != 0 for state in candidates) and index not in models:
            raise ValueError(
                f"non-zero Phase Rotation candidates for rear emitter {index} require a validated transfer model"
            )

    baseline_responses = dict(source_responses)
    baseline_metrics = _rear_fill_metrics(baseline_responses, frequency)

    def within_policy(metrics: RearFillMetrics) -> bool:
        return (
            policy.minimum_rear_to_front_level_db
            <= metrics.rear_to_front_level_db
            <= policy.maximum_rear_to_front_level_db
            and metrics.system_score_degradation <= policy.maximum_system_score_degradation
            and metrics.rear_pair_score + 1e-12 >= baseline_metrics.rear_pair_score
        )

    best_states = {index: baseline_states[index] for index in ALL_SYSTEM_EMITTERS}
    best_metrics = baseline_metrics
    best_feasible = within_policy(baseline_metrics)
    best_score = baseline_metrics.combined_system_score if best_feasible else -math.inf
    combinations = itertools.product(candidate_states[4], candidate_states[5])
    combination_count = len(candidate_states[4]) * len(candidate_states[5])
    if combination_count > maximum_candidate_combinations:
        raise ValueError(
            f"rear candidate grid has {combination_count} combinations; "
            f"limit is {maximum_candidate_combinations}"
        )

    evaluated = 0
    for left_state, right_state in combinations:
        evaluated += 1
        trial = dict(source_responses)
        for index, state in ((4, left_state), (5, right_state)):
            baseline = baseline_states[index]
            delta_ms = state.delay_ms - baseline.delay_ms
            adjusted = source_responses[index] * delay_phase_transfer(frequency, delta_ms)
            if state.polarity_deg != baseline.polarity_deg:
                adjusted = -adjusted
            if state.phase_rotation_deg != 0:
                adjusted = apply_phase_rotation_transfer(adjusted, models[index], state.phase_rotation_deg)
            trial[index] = adjusted
        metrics = _rear_fill_metrics(trial, frequency)
        if not within_policy(metrics):
            continue
        if metrics.combined_system_score > best_score + 1e-12:
            best_states[4] = left_state
            best_states[5] = right_state
            best_metrics = metrics
            best_score = metrics.combined_system_score
            best_feasible = True

    changed = (
        best_states[4] != baseline_states[4]
        or best_states[5] != baseline_states[5]
    )
    recommendation_ready = best_feasible and changed
    if recommendation_ready:
        explanation = (
            "Rear-fill candidate satisfies the user-defined rear/front level range, "
            "front-system degradation limit, and accepted rear-pair score floor. "
            "All front and subwoofer settings remain fixed."
        )
    elif not best_feasible:
        explanation = (
            "No rear L/R candidate satisfies all user-defined level and front-preservation constraints; "
            "retain the current system settings."
        )
    else:
        explanation = (
            "The current rear settings are already the best feasible candidate in the supplied search grid; "
            "no DSP change is recommended."
        )

    ap_emitter = None
    ap_setting = None
    ap_score = None
    if enable_all_pass and not recommendation_ready:
        best_ap_score = best_metrics.combined_system_score if best_feasible else -math.inf
        for emitter_index in REAR_EMITTERS:
            trial_base = dict(source_responses)
            for idx in REAR_EMITTERS:
                state = best_states[idx]
                base_state = baseline_states[idx]
                delta_ms = state.delay_ms - base_state.delay_ms
                trial_base[idx] = source_responses[idx] * delay_phase_transfer(frequency, delta_ms)
                if state.polarity_deg != base_state.polarity_deg:
                    trial_base[idx] = -trial_base[idx]
                if state.phase_rotation_deg != 0:
                    trial_base[idx] = apply_phase_rotation_transfer(trial_base[idx], models[idx], state.phase_rotation_deg)
            sample_rate_hz = measurements[emitter_index].sample_rate_hz
            for setting in ap_items:
                trial = dict(trial_base)
                trial[emitter_index] = trial_base[emitter_index] * evaluate_a10d_all_pass(
                    frequency, setting, sample_rate_hz
                )
                metrics = _rear_fill_metrics(trial, frequency)
                if not within_policy(metrics):
                    continue
                if metrics.combined_system_score > best_ap_score + 1e-12:
                    best_ap_score = metrics.combined_system_score
                    ap_emitter = emitter_index
                    ap_setting = setting
        if ap_setting is not None:
            ap_score = best_ap_score
            explanation += (
                f" Exploratory All-Pass on rear emitter {ap_emitter} raises the mathematical "
                f"system score to {ap_score:.4f} within the user policy. "
                "It is not a hardware recommendation. Last-resort candidate only."
            )
            recommendation_ready = False
        else:
            explanation += " All-Pass fallback was checked; no candidate improved the primary result."

    return RearFillOptimizationResult(
        baseline_states={index: baseline_states[index] for index in ALL_SYSTEM_EMITTERS},
        proposed_states=best_states,
        baseline_metrics=baseline_metrics,
        proposed_metrics=best_metrics,
        feasible=best_feasible,
        recommendation_ready=recommendation_ready,
        evaluated_combinations=evaluated,
        validation=validation,
        policy=policy,
        explanation=explanation,
        exploratory_all_pass_emitter_index=ap_emitter,
        exploratory_all_pass_setting=ap_setting,
        exploratory_all_pass_score=ap_score,
    )
