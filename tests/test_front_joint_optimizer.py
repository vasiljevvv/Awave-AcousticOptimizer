import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import PhaseRotationTransferModel

from awave_acoustic_optimizer.front_joint_optimizer import _group_score, _pair_score, optimize_front_joint
from awave_acoustic_optimizer.models import (
    A10DAcousticCrossoverSet,
    A10DEmitterState,
    AcousticFilterEdge,
    EmitterAcousticCrossover,
    FrequencyResponse,
)
from awave_acoustic_optimizer.validation import MeasurementEvidence, ValidationPolicy
from awave_acoustic_optimizer.workflow import CrossoverPair
def _synthetic_validation_evidence(emitter_index=2, *, frequency_hz=None, transfer=None):
    from awave_acoustic_optimizer.alignment import (
        PhaseRotationValidationEvidence,
        _PHASE_ROTATION_VALIDATION_ISSUER,
        _phase_rotation_model_fingerprint,
    )

    angles = tuple(range(0, 361, 6))
    frequency = (
        np.geomspace(80.0, 8000.0, 121)
        if frequency_hz is None else np.asarray(frequency_hz, dtype=float)
    )
    matrix = (
        np.ones((len(angles), len(frequency)), dtype=complex)
        if transfer is None else np.asarray(transfer, dtype=complex)
    )
    return PhaseRotationValidationEvidence(
        run_ids=("synthetic-validation-run-1", "synthetic-validation-run-2"),
        emitter_index=emitter_index,
        reference_emitter_index=1,
        measured_angles_deg=angles,
        frequency_bin_count=len(frequency),
        sample_rate_hz=48000,
        measurement_ids=tuple(f"synthetic-rew-{i}" for i in range(122)),
        source_model_sha256=_phase_rotation_model_fingerprint(frequency, angles, matrix),
        max_complex_nrmse=0.0,
        max_magnitude_delta_rms_db=0.0,
        max_phase_delta_rms_deg=0.0,
        conditions_confirmed_by_user=True,
        _issuer_token=_PHASE_ROTATION_VALIDATION_ISSUER,
    )

def front_fixture(phases=None, magnitudes=None):
    f = np.geomspace(80.0, 1200.0, 121)
    phases = phases or {index: np.zeros(len(f)) for index in range(4)}
    if magnitudes is None:
        octave_offset = np.log2(f / 400.0)
        high_pass = np.minimum(24.0 * octave_offset, 0.0)
        low_pass = np.minimum(-24.0 * octave_offset, 0.0)
        magnitudes = {
            0: high_pass.copy(), 1: high_pass.copy(),
            2: low_pass.copy(), 3: low_pass.copy(),
        }
    measurements = {
        index: MeasurementEvidence(
            emitter_index=index,
            measurement_id=f"front-{index}",
            response=FrequencyResponse(f, magnitudes[index], phases[index]),
            timing_reference_id="front-independent-ref",
            sample_rate_hz=48000,
            phase_rotation_deg=0,
            reference_drift_ms=0.0,
            clipped=False,
        )
        for index in range(4)
    }
    edge = AcousticFilterEdge(400.0, 24.0)
    declarations = tuple(
        EmitterAcousticCrossover(
            physical_index=index,
            high_pass=edge if index in (0, 1) else None,
            low_pass=edge if index in (2, 3) else None,
        )
        for index in range(7)
    )
    crossovers = A10DAcousticCrossoverSet(declarations)
    states = {index: A10DEmitterState(0.0, 0, 0) for index in range(4)}
    candidates = {
        index: (states[index],)
        for index in (0, 2, 3)
    }
    return f, measurements, crossovers, states, candidates


def test_front_joint_optimizer_improves_group_and_keeps_right_cdt_fixed():
    f, measurements, crossovers, states, candidates = front_fixture(
        phases={0: np.full(121, 180.0),
                1: np.zeros(121), 2: np.zeros(121), 3: np.zeros(121)}
    )
    candidates[0] = (states[0], A10DEmitterState(0.0, 180, 0))
    result = optimize_front_joint(
        measurements=measurements,
        baseline_states=states,
        candidate_states=candidates,
        crossovers=crossovers,
        validation_policy=ValidationPolicy(maximum_reference_drift_ms=0.01),
    )
    assert result.recommendation_ready
    assert result.converged
    assert result.search_scope == "coordinate_descent_local"
    assert not result.global_optimum_certified
    assert result.proposed_group_score > result.baseline_group_score
    assert result.proposed_states[0].polarity_deg == 180
    assert result.proposed_states[1] == states[1]
    assert result.proposed_pair_scores[(0, 1)] >= result.baseline_pair_scores[(0, 1)]
    assert result.proposed_pair_scores[(2, 3)] >= result.baseline_pair_scores[(2, 3)]
    assert set(result.measured_junctions) == {CrossoverPair(2, 0), CrossoverPair(3, 1)}


def test_front_joint_accepts_numpy_real_objective_scalars():
    _, measurements, crossovers, states, candidates = front_fixture()
    result = optimize_front_joint(
        measurements=measurements,
        baseline_states=states,
        candidate_states=candidates,
        crossovers=crossovers,
        minimum_score_improvement=np.float32(0.005),
        pair_floor_tolerance=np.float64(0.0),
        crossover_multiplier=np.float32(8.0),
    )
    assert np.isfinite(result.baseline_group_score)


@pytest.mark.parametrize("field", [
    "minimum_score_improvement", "pair_floor_tolerance", "crossover_multiplier"
])
def test_front_joint_rejects_boolean_objective_scalars(field):
    _, measurements, crossovers, states, candidates = front_fixture()
    kwargs = {
        "minimum_score_improvement": 0.005,
        "pair_floor_tolerance": 0.0,
        "crossover_multiplier": 8.0,
    }
    kwargs[field] = True
    with pytest.raises(ValueError, match="finite non-negative real"):
        optimize_front_joint(
            measurements=measurements,
            baseline_states=states,
            candidate_states=candidates,
            crossovers=crossovers,
            **kwargs,
        )


def test_front_joint_optimizer_does_not_recommend_noop_at_zero_threshold():
    _, measurements, crossovers, states, candidates = front_fixture()
    result = optimize_front_joint(
        measurements=measurements,
        baseline_states=states,
        candidate_states=candidates,
        crossovers=crossovers,
        minimum_score_improvement=0.0,
    )
    assert result.proposed_states == states
    assert result.group_score_improvement == pytest.approx(0.0)
    assert not result.recommendation_ready


def test_front_joint_optimizer_does_not_degrade_accepted_pair_score():
    f, measurements, crossovers, states, candidates = front_fixture()
    phases = {index: np.zeros(len(f)) for index in range(4)}
    phases[0] = np.full(len(f), 180.0)
    phases[1] = np.full(len(f), 180.0)
    base_magnitudes = {
        index: measurements[index].response.magnitude_db for index in range(4)
    }
    measurements = {
        index: MeasurementEvidence(
            index, f"m-{index}", FrequencyResponse(f, base_magnitudes[index], phases[index]),
            "ref", 48000, clipped=False, reference_drift_ms=0.0,
        )
        for index in range(4)
    }
    candidates[2] = (states[2], A10DEmitterState(0.0, 180, 0))
    result = optimize_front_joint(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
    )
    assert result.proposed_states[2] == states[2]
    assert result.proposed_pair_scores[(2, 3)] >= result.baseline_pair_scores[(2, 3)]


def test_front_joint_optimizer_requires_real_measured_junctions():
    f = np.geomspace(80.0, 1200.0, 121)
    phases = {index: np.zeros(len(f)) for index in range(4)}
    magnitudes = {
        0: np.full(len(f), 10.0),
        1: np.zeros(len(f)),
        2: np.full(len(f), -10.0),
        3: np.zeros(len(f)),
    }
    _, measurements, crossovers, states, candidates = front_fixture(phases, magnitudes)
    with pytest.raises(ValueError, match="junction not found"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
        )


def test_front_joint_optimizer_rejects_nonzero_rotation_without_model():
    f, measurements, crossovers, states, candidates = front_fixture()
    candidates[0] = (states[0], A10DEmitterState(0.0, 0, 6))
    with pytest.raises(ValueError, match="requires a validated transfer model"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
        )


def test_front_joint_optimizer_rejects_unvalidated_or_incomplete_rotation_model():
    f, measurements, crossovers, states, candidates = front_fixture()
    candidates[0] = (states[0], A10DEmitterState(0.0, 0, 6))
    full_angles = tuple(range(0, 361, 6))
    unvalidated = PhaseRotationTransferModel(
        f, full_angles, np.ones((len(full_angles), len(f)), dtype=complex), validated=False
    )
    with pytest.raises(ValueError, match="not validated"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
            phase_rotation_models={0: unvalidated},
        )
    incomplete = PhaseRotationTransferModel(
        f, (0, 6), np.ones((2, len(f)), dtype=complex), validated=False
    )
    with pytest.raises(ValueError, match="not validated"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
            phase_rotation_models={0: incomplete},
        )


def test_front_joint_optimizer_requires_baseline_state_and_unique_candidates():
    f, measurements, crossovers, states, candidates = front_fixture()
    with pytest.raises(ValueError, match="include its current baseline"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states={0: (A10DEmitterState(1.0, 0, 0),), 2: candidates[2], 3: candidates[3]},
            crossovers=crossovers,
        )
    with pytest.raises(ValueError, match="must be unique"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states={0: (states[0], states[0]), 2: candidates[2], 3: candidates[3]},
            crossovers=crossovers,
        )


def test_front_joint_optimizer_rejects_incomplete_measurement_set_and_bad_policy():
    f, measurements, crossovers, states, candidates = front_fixture()
    del measurements[3]
    with pytest.raises(ValueError, match="measurement validation failed"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
        )
    with pytest.raises(ValueError, match="max_iterations"):
        optimize_front_joint(
            measurements=front_fixture()[1], baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
            max_iterations=0,
        )


def test_front_joint_optimizer_uses_only_common_contiguous_valid_bins():
    f, measurements, crossovers, states, candidates = front_fixture()
    mask = np.ones(len(f), dtype=bool)
    mask[:8] = False
    mask[-7:] = False
    measurements = {
        index: MeasurementEvidence(
            index, f"masked-{index}", item.response, item.timing_reference_id,
            item.sample_rate_hz, phase_rotation_deg=0, reference_drift_ms=0.0,
            clipped=False, valid_mask=mask,
        )
        for index, item in measurements.items()
    }
    result = optimize_front_joint(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
    )
    assert result.validation.common_valid_bin_count == 106
    assert result.measured_junctions[CrossoverPair(2, 0)].frequency_hz == pytest.approx(400.0, rel=0.05)


def test_front_joint_optimizer_rejects_disjoint_valid_bins():
    f, measurements, crossovers, states, candidates = front_fixture()
    mask = np.ones(len(f), dtype=bool)
    mask[50:55] = False
    measurements = {
        index: MeasurementEvidence(
            index, f"gap-{index}", item.response, item.timing_reference_id,
            item.sample_rate_hz, phase_rotation_deg=0, reference_drift_ms=0.0,
            clipped=False, valid_mask=mask,
        )
        for index, item in measurements.items()
    }
    with pytest.raises(ValueError, match="contiguous common valid frequency band"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
        )

def test_front_all_pass_is_opt_in_and_never_hardware_ready():
    from awave_acoustic_optimizer.all_pass import A10DAllPassSetting

    _, measurements, crossovers, states, candidates = front_fixture()
    setting = A10DAllPassSetting(2, 400.0, 0.707)
    with pytest.raises(ValueError, match="disabled"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
            all_pass_candidates=(setting,),
        )
    result = optimize_front_joint(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
        enable_all_pass=True, all_pass_candidates=(setting,),
    )
    assert result.exploratory_all_pass_setting is None
    assert not result.recommendation_ready
    assert "All-Pass fallback was checked" in result.explanation



def test_front_joint_equal_score_candidates_use_baseline_nearest_state_not_input_order():
    f, measurements, crossovers, states, candidates = front_fixture(
        phases={0: np.full(121, 180.0),
                1: np.zeros(121), 2: np.zeros(121), 3: np.zeros(121)}
    )
    angles = tuple(range(0, 361, 6))
    flat_model = PhaseRotationTransferModel(
        f, angles, np.ones((len(angles), len(f)), dtype=complex),
        validated=True, provenance="flat synthetic tie-break fixture",
        validation_evidence=_synthetic_validation_evidence(0, frequency_hz=f, transfer=np.ones((len(angles), len(f)), dtype=complex)),
    )
    baseline = states[0]
    farther = A10DEmitterState(0.0, 180, 6)
    nearer = A10DEmitterState(0.0, 180, 0)
    results = []
    for order in ((baseline, farther, nearer), (baseline, nearer, farther)):
        trial_candidates = dict(candidates)
        trial_candidates[0] = order
        results.append(optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=trial_candidates, crossovers=crossovers,
            phase_rotation_models={0: flat_model},
        ))
    assert results[0].proposed_states[0] == nearer
    assert results[1].proposed_states[0] == nearer


@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_front_pair_and_group_scores_survive_extreme_common_scale(scale):
    frequency = np.geomspace(80.0, 1200.0, 121)
    base = np.exp(1j * np.linspace(0.0, 2.0, len(frequency)))
    responses = {index: base * np.exp(1j * index * 0.3) * scale for index in range(4)}
    pair = _pair_score(responses[0], responses[1], frequency)
    group = _group_score(responses, frequency, {}, 8.0)
    assert np.isfinite(pair) and 0.0 <= pair <= 1.0
    assert np.isfinite(group) and 0.0 <= group <= 1.0


def test_front_joint_withholds_recommendation_when_iteration_limit_is_reached():
    f, measurements, crossovers, states, candidates = front_fixture(
        phases={0: np.full(121, 180.0),
                1: np.zeros(121), 2: np.zeros(121), 3: np.zeros(121)}
    )
    candidates[0] = (states[0], A10DEmitterState(0.0, 180, 0))
    result = optimize_front_joint(
        measurements=measurements,
        baseline_states=states,
        candidate_states=candidates,
        crossovers=crossovers,
        max_iterations=1,
    )
    assert result.proposed_states[0].polarity_deg == 180
    assert not result.converged
    assert not result.recommendation_ready
    assert not result.global_optimum_certified
    assert "iteration limit" in result.explanation

def test_front_joint_rejects_wrong_phase_rotation_model_type():
    _, measurements, crossovers, states, candidates = front_fixture()
    with pytest.raises(TypeError, match="PhaseRotationTransferModel instances"):
        optimize_front_joint(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
            phase_rotation_models={0: object()},
        )


def test_front_protected_pair_scores_use_measured_crossover_focused_weights():
    from awave_acoustic_optimizer.alignment import (
        coherent_energy_ratio, crossover_weighted_log_frequency_weights,
    )

    f, measurements, crossovers, states, candidates = front_fixture(
        phases={0: np.linspace(0.0, 100.0, 121),
                1: np.zeros(121), 2: np.linspace(0.0, 80.0, 121),
                3: np.zeros(121)}
    )
    result = optimize_front_joint(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
        crossover_multiplier=11.0,
    )
    anchors = tuple(item.frequency_hz for item in result.measured_junctions.values())
    weights = crossover_weighted_log_frequency_weights(f, anchors, multiplier=11.0)
    expected_cdt = coherent_energy_ratio(
        (measurements[0].response.complex_response,
         measurements[1].response.complex_response), weights
    )
    expected_midbass = coherent_energy_ratio(
        (measurements[2].response.complex_response,
         measurements[3].response.complex_response), weights
    )
    assert result.baseline_pair_scores[(0, 1)] == pytest.approx(expected_cdt)
    assert result.baseline_pair_scores[(2, 3)] == pytest.approx(expected_midbass)



def test_front_joint_tie_tolerance_cannot_chain_below_global_maximum(monkeypatch):
    import awave_acoustic_optimizer.front_joint_optimizer as front

    _, measurements, crossovers, states, candidates = front_fixture()
    farther = A10DEmitterState(1.0, 0, 0)
    near_tie = A10DEmitterState(2.0, 0, 0)
    chained_loss = A10DEmitterState(3.0, 0, 0)
    candidates[0] = (states[0], farther, near_tie, chained_loss)
    scores = iter([
        0.5,  # baseline group score
        0.5, 0.5, 0.8, 0.8 - 0.9e-12, 0.8 - 1.8e-12,
        0.8, 0.8, 0.8, 0.8,  # remaining coordinates
        0.8,  # final group score
    ])
    monkeypatch.setattr(front, "_group_score", lambda *args, **kwargs: next(scores))
    monkeypatch.setattr(front, "_pair_score", lambda *args, **kwargs: 0.5)

    result = optimize_front_joint(
        measurements=measurements,
        baseline_states=states,
        candidate_states=candidates,
        crossovers=crossovers,
        max_iterations=1,
    )

    assert result.proposed_states[0] == farther
    assert not result.recommendation_ready  # one iteration is deliberately provisional
    assert not result.converged


@pytest.mark.parametrize("tolerance", [1.0000000001, 2.0, 1e308])
def test_front_joint_rejects_pair_floor_tolerance_above_score_range(tolerance):
    _, measurements, crossovers, states, candidates = front_fixture()
    with pytest.raises(ValueError, match=r"must not exceed the score range"):
        optimize_front_joint(
            measurements=measurements,
            baseline_states=states,
            candidate_states=candidates,
            crossovers=crossovers,
            pair_floor_tolerance=tolerance,
        )


def test_front_joint_result_is_independent_of_mapping_insertion_order():
    _, measurements, crossovers, states, candidates = front_fixture()
    first = optimize_front_joint(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
    )
    reordered_states = dict(reversed(tuple(states.items())))
    reordered_candidates = dict(reversed(tuple(candidates.items())))
    second = optimize_front_joint(
        measurements=measurements, baseline_states=reordered_states,
        candidate_states=reordered_candidates, crossovers=crossovers,
    )
    assert second.proposed_states == first.proposed_states
    assert second.proposed_group_score == pytest.approx(first.proposed_group_score)
    assert second.iterations == first.iterations
    assert second.converged == first.converged
    assert second.recommendation_ready == first.recommendation_ready
