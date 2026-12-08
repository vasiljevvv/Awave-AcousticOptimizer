"""Rear-fill optimization with explicit user limits and a fixed front/sub system."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .alignment import PhaseRotationTransferModel, _log_frequency_weights
from .front_joint_optimizer import _pair_score
from .models import A10DEmitterState, FrequencyResponse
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
        if (len(self.evaluation_band_hz) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) or v <= 0 for v in self.evaluation_band_hz)
                or self.evaluation_band_hz[0] >= self.evaluation_band_hz[1]):
            raise ValueError("evaluation_band_hz must be an increasing pair of finite positive frequencies")
        for name, value in (
            ("minimum_rear_to_front_level_db", self.minimum_rear_to_front_level_db),
            ("maximum_rear_to_front_level_db", self.maximum_rear_to_front_level_db),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.minimum_rear_to_front_level_db > self.maximum_rear_to_front_level_db:
            raise ValueError("minimum rear/front level must not exceed maximum rear/front level")
        if (isinstance(self.maximum_system_score_degradation, bool)
                or not isinstance(self.maximum_system_score_degradation, (int, float))
                or not math.isfinite(self.maximum_system_score_degradation)
                or not 0.0 <= self.maximum_system_score_degradation <= 1.0):
            raise ValueError("maximum_system_score_degradation must be within [0, 1]")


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


def _coherent_score(
    responses: Mapping[int, np.ndarray],
    indices: tuple[int, ...],
    frequency_hz: np.ndarray,
) -> float:
    weights = _log_frequency_weights(frequency_hz)
    total = sum(responses[index] for index in indices)
    magnitude_sum = sum(np.abs(responses[index]) for index in indices)
    denominator = float(np.sum(weights * np.square(magnitude_sum)))
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise ValueError("rear-fill score has no usable complex response energy")
    score = float(np.sum(weights * np.square(np.abs(total))) / denominator)
    return min(1.0, max(0.0, score))


def _rear_fill_metrics(
    responses: Mapping[int, np.ndarray],
    frequency_hz: np.ndarray,
) -> RearFillMetrics:
    front_energy = float(np.mean(sum(np.square(np.abs(responses[index])) for index in FIXED_FRONT_AND_SUB)))
    rear_energy = float(np.mean(sum(np.square(np.abs(responses[index])) for index in REAR_EMITTERS)))
    if front_energy <= 0.0 or rear_energy <= 0.0:
        raise ValueError("front and rear energy must be positive to calculate a rear/front level ratio")
    level_ratio_db = 10.0 * math.log10(rear_energy / front_energy)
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
) -> RearFillOptimizationResult:
    """Exhaustively compare rear L/R candidates while holding front and sub fixed.

    Rear level limits and front-system degradation tolerance are mandatory
    user inputs. The algorithm does not infer a preferred rear level from
    music genre, vehicle geometry, or generic surround-audio conventions.
    """
    if not isinstance(policy, RearFillPolicy):
        raise TypeError("policy must be an explicit RearFillPolicy")
    if set(baseline_states) != set(ALL_SYSTEM_EMITTERS):
        raise ValueError("baseline_states must contain all seven physical emitters 0..6")
    if any(not isinstance(state, A10DEmitterState) for state in baseline_states.values()):
        raise TypeError("all baseline states must be A10DEmitterState instances")
    if set(candidate_states) != set(REAR_EMITTERS):
        raise ValueError("candidate_states must contain exactly rear emitters 4 and 5")
    for index, candidates in candidate_states.items():
        if not candidates or any(not isinstance(item, A10DEmitterState) for item in candidates):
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

    models = dict(phase_rotation_models or {})
    for index, model in models.items():
        if index not in REAR_EMITTERS:
            raise ValueError("Phase Rotation models may only be supplied for rear emitters 4 and 5")
        if not model.validated:
            raise ValueError(f"Phase Rotation model for rear emitter {index} is not validated")
        if model.angles_deg != tuple(range(0, 361, 6)):
            raise ValueError(f"Phase Rotation model for rear emitter {index} must validate all 61 A10D settings")
        if not np.array_equal(original_frequency, model.frequency_hz):
            raise ValueError(f"Phase Rotation model for rear emitter {index} uses a different frequency grid")
        models[index] = PhaseRotationTransferModel(
            frequency_hz=frequency,
            angles_deg=model.angles_deg,
            transfer=model.transfer[:, common_mask][:, band_mask],
            validated=True,
            provenance=model.provenance,
        )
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
            adjusted = source_responses[index] * np.exp(-2j * np.pi * frequency * delta_ms / 1000.0)
            if state.polarity_deg != baseline.polarity_deg:
                adjusted = -adjusted
            if state.phase_rotation_deg != 0:
                adjusted = adjusted * models[index].relative_response(state.phase_rotation_deg)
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
    )
