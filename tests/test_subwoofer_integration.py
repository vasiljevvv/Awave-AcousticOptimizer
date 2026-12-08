import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import PhaseRotationTransferModel

from awave_acoustic_optimizer.models import (
    A10DAcousticCrossoverSet,
    A10DEmitterState,
    AcousticFilterEdge,
    EmitterAcousticCrossover,
    FrequencyResponse,
)
from awave_acoustic_optimizer.subwoofer_integration import _integration_score, optimize_subwoofer_integration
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

def sub_fixture(phases=None, magnitudes=None):
    f = np.geomspace(30.0, 250.0, 121)
    phases = phases or {index: np.zeros(len(f)) for index in (0, 1, 2, 3, 6)}
    if magnitudes is None:
        octave_offset = np.log2(f / 70.0)
        high_pass = np.minimum(24.0 * octave_offset, 0.0)
        low_pass = np.minimum(-24.0 * octave_offset, 0.0)
        magnitudes = {
            0: np.zeros(len(f)), 1: np.zeros(len(f)),
            2: high_pass.copy(), 3: high_pass.copy(), 6: low_pass.copy(),
        }
    measurements = {
        index: MeasurementEvidence(
            index, f"sub-front-{index}",
            FrequencyResponse(f, magnitudes[index], phases[index]),
            "independent-sub-ref", 48000,
            reference_drift_ms=0.0, clipped=False,
        )
        for index in (0, 1, 2, 3, 6)
    }
    edge = AcousticFilterEdge(70.0, 24.0)
    declarations = tuple(
        EmitterAcousticCrossover(
            physical_index=index,
            high_pass=edge if index in (2, 3) else None,
            low_pass=edge if index == 6 else None,
        )
        for index in range(7)
    )
    crossovers = A10DAcousticCrossoverSet(declarations)
    states = {index: A10DEmitterState(0.0, 0, 0) for index in (0, 1, 2, 3, 6)}
    candidates = (states[6], A10DEmitterState(0.0, 180, 0))
    return f, measurements, crossovers, states, candidates


def test_subwoofer_integration_improves_sum_and_keeps_front_fixed():
    f, measurements, crossovers, states, candidates = sub_fixture(
        phases={0: np.zeros(121), 1: np.zeros(121), 2: np.zeros(121),
                3: np.zeros(121), 6: np.full(121, 180.0)}
    )
    result = optimize_subwoofer_integration(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
        validation_policy=ValidationPolicy(maximum_reference_drift_ms=0.01),
    )
    assert result.recommendation_ready
    assert result.proposed_integration_score > result.baseline_integration_score
    assert result.proposed_states[6].polarity_deg == 180
    for index in (0, 1, 2, 3):
        assert result.proposed_states[index] == states[index]
    assert set(result.measured_junctions) == {CrossoverPair(6, 2), CrossoverPair(6, 3)}
    assert all(result.proposed_pair_scores[pair] >= result.baseline_pair_scores[pair]
               for pair in ((6, 2), (6, 3)))


def test_subwoofer_optimizer_blocks_improvement_that_degrades_one_midbass_junction():
    f = np.geomspace(30.0, 250.0, 121)
    phases = {
        0: np.full(len(f), 180.0),
        1: np.full(len(f), 180.0),
        2: np.zeros(len(f)),
        3: np.full(len(f), 180.0),
        6: np.zeros(len(f)),
    }
    _, measurements, crossovers, states, candidates = sub_fixture(phases=phases)
    result = optimize_subwoofer_integration(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
    )
    assert result.proposed_states[6] == states[6]
    assert result.proposed_pair_scores[(6, 2)] >= result.baseline_pair_scores[(6, 2)]


def test_subwoofer_optimizer_requires_measured_junctions():
    f = np.geomspace(30.0, 250.0, 121)
    magnitudes = {index: np.zeros(len(f)) for index in (0, 1, 2, 3, 6)}
    magnitudes[6] = np.full(len(f), -20.0)
    _, measurements, crossovers, states, candidates = sub_fixture(magnitudes=magnitudes)
    with pytest.raises(ValueError, match="junction not found"):
        optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
        )


def test_subwoofer_optimizer_requires_validated_full_rotation_model():
    f, measurements, crossovers, states, _ = sub_fixture()
    candidates = (states[6], A10DEmitterState(0.0, 0, 6))
    angles = tuple(range(0, 361, 6))
    unvalidated = PhaseRotationTransferModel(
        f, angles, np.ones((len(angles), len(f)), dtype=complex), validated=False
    )
    with pytest.raises(ValueError, match="must be validated"):
        optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
            phase_rotation_model=unvalidated,
        )


def test_subwoofer_optimizer_uses_only_common_contiguous_valid_bins():
    f, measurements, crossovers, states, candidates = sub_fixture()
    mask = np.ones(len(f), dtype=bool)
    mask[:5] = False
    mask[-6:] = False
    measurements = {
        index: MeasurementEvidence(
            index, f"masked-{index}", item.response, item.timing_reference_id,
            item.sample_rate_hz, reference_drift_ms=0.0, clipped=False, valid_mask=mask,
        )
        for index, item in measurements.items()
    }
    result = optimize_subwoofer_integration(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
    )
    assert result.validation.common_valid_bin_count == 110
    assert result.measured_junctions[CrossoverPair(6, 2)].frequency_hz == pytest.approx(70.0, rel=0.05)


def test_subwoofer_optimizer_rejects_disjoint_valid_bins_and_missing_measurement():
    f, measurements, crossovers, states, candidates = sub_fixture()
    mask = np.ones(len(f), dtype=bool)
    mask[50:55] = False
    measurements = {
        index: MeasurementEvidence(
            index, f"gap-{index}", item.response, item.timing_reference_id,
            item.sample_rate_hz, reference_drift_ms=0.0, clipped=False, valid_mask=mask,
        )
        for index, item in measurements.items()
    }
    with pytest.raises(ValueError, match="contiguous common valid frequency band"):
        optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
        )
    del measurements[3]
    with pytest.raises(ValueError, match="measurement validation failed"):
        optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
        )


def test_subwoofer_accepts_numpy_real_objective_scalars():
    _, measurements, crossovers, states, candidates = sub_fixture()
    result = optimize_subwoofer_integration(
        measurements=measurements,
        baseline_states=states,
        candidate_states=candidates,
        crossovers=crossovers,
        minimum_score_improvement=np.float32(0.005),
        pair_floor_tolerance=np.float64(0.0),
        crossover_multiplier=np.float32(8.0),
    )
    assert np.isfinite(result.baseline_integration_score)


@pytest.mark.parametrize("field", [
    "minimum_score_improvement", "pair_floor_tolerance", "crossover_multiplier"
])
def test_subwoofer_rejects_boolean_objective_scalars(field):
    _, measurements, crossovers, states, candidates = sub_fixture()
    kwargs = {
        "minimum_score_improvement": 0.005,
        "pair_floor_tolerance": 0.0,
        "crossover_multiplier": 8.0,
    }
    kwargs[field] = True
    with pytest.raises(ValueError, match="finite non-negative real"):
        optimize_subwoofer_integration(
            measurements=measurements,
            baseline_states=states,
            candidate_states=candidates,
            crossovers=crossovers,
            **kwargs,
        )


def test_subwoofer_optimizer_does_not_recommend_noop_at_zero_threshold():
    _, measurements, crossovers, states, candidates = sub_fixture()
    result = optimize_subwoofer_integration(
        measurements=measurements,
        baseline_states=states,
        candidate_states=candidates,
        crossovers=crossovers,
        minimum_score_improvement=0.0,
    )
    assert result.proposed_states[6] == states[6]
    assert result.score_improvement == pytest.approx(0.0)
    assert not result.recommendation_ready


def test_subwoofer_optimizer_requires_baseline_and_unique_candidate_states():
    f, measurements, crossovers, states, candidates = sub_fixture()
    with pytest.raises(ValueError, match="include the current baseline"):
        optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=(A10DEmitterState(1.0, 0, 0),),
            crossovers=crossovers,
        )
    with pytest.raises(ValueError, match="must be unique"):
        optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=(states[6], states[6]), crossovers=crossovers,
        )

def test_subwoofer_all_pass_is_opt_in_and_never_hardware_ready():
    from awave_acoustic_optimizer.all_pass import A10DAllPassSetting

    _, measurements, crossovers, states, candidates = sub_fixture()
    setting = A10DAllPassSetting(2, 70.0, 0.707)
    with pytest.raises(ValueError, match="disabled"):
        optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
            all_pass_candidates=(setting,),
        )
    result = optimize_subwoofer_integration(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
        enable_all_pass=True, all_pass_candidates=(setting,),
    )
    assert result.exploratory_all_pass_setting is None
    assert not result.recommendation_ready
    assert "All-Pass fallback was checked" in result.explanation



def test_subwoofer_equal_score_candidates_use_baseline_nearest_state_not_input_order():
    f, measurements, crossovers, states, _ = sub_fixture(
        phases={0: np.zeros(121), 1: np.zeros(121), 2: np.zeros(121),
                3: np.zeros(121), 6: np.full(121, 180.0)}
    )
    angles = tuple(range(0, 361, 6))
    flat_model = PhaseRotationTransferModel(
        f, angles, np.ones((len(angles), len(f)), dtype=complex),
        validated=True, provenance="flat synthetic tie-break fixture",
        validation_evidence=_synthetic_validation_evidence(6, frequency_hz=f, transfer=np.ones((len(angles), len(f)), dtype=complex)),
    )
    baseline = states[6]
    farther = A10DEmitterState(0.0, 180, 6)
    nearer = A10DEmitterState(0.0, 180, 0)
    results = []
    for order in ((baseline, farther, nearer), (baseline, nearer, farther)):
        results.append(optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=order, crossovers=crossovers,
            phase_rotation_model=flat_model,
        ))
    assert results[0].proposed_states[6] == nearer
    assert results[1].proposed_states[6] == nearer


@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_subwoofer_integration_score_survives_extreme_common_scale(scale):
    frequency = np.geomspace(30.0, 250.0, 121)
    phase = np.linspace(0.0, 2.0, len(frequency))
    front = np.exp(1j * phase) * scale
    sub = np.exp(1j * (phase + 0.5)) * scale
    score = _integration_score(front, sub, frequency, {}, 8.0)
    assert np.isfinite(score) and 0.0 <= score <= 1.0

def test_subwoofer_rejects_wrong_phase_rotation_model_type():
    _, measurements, crossovers, states, candidates = sub_fixture()
    with pytest.raises(TypeError, match="PhaseRotationTransferModel or None"):
        optimize_subwoofer_integration(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, crossovers=crossovers,
            phase_rotation_model=object(),
        )


def test_subwoofer_pair_floors_use_each_measured_junction_anchor():
    from awave_acoustic_optimizer.alignment import (
        coherent_energy_ratio, crossover_weighted_log_frequency_weights,
    )

    f, measurements, crossovers, states, candidates = sub_fixture(
        phases={0: np.zeros(121), 1: np.zeros(121), 2: np.linspace(0, 70, 121),
                3: np.linspace(0, 110, 121), 6: np.linspace(0, 20, 121)}
    )
    result = optimize_subwoofer_integration(
        measurements=measurements, baseline_states=states,
        candidate_states=(states[6],), crossovers=crossovers,
        crossover_multiplier=9.0,
    )
    for pair in ((6, 2), (6, 3)):
        anchor = result.measured_junctions[CrossoverPair(*pair)].frequency_hz
        weights = crossover_weighted_log_frequency_weights(
            f, (anchor,), multiplier=9.0
        )
        expected = coherent_energy_ratio(
            (measurements[6].response.complex_response,
             measurements[pair[1]].response.complex_response), weights
        )
        assert result.baseline_pair_scores[pair] == pytest.approx(expected)



def test_subwoofer_tie_tolerance_cannot_chain_below_global_maximum(monkeypatch):
    import awave_acoustic_optimizer.subwoofer_integration as integration

    _, measurements, crossovers, states, _ = sub_fixture()
    baseline = A10DEmitterState(10.0, 0, 0)
    states[6] = baseline
    candidates = (
        A10DEmitterState(8.0, 0, 0),
        A10DEmitterState(9.0, 0, 0),
        A10DEmitterState(9.5, 0, 0),
        baseline,
    )
    scores = iter([
        0.5,
        0.8,
        0.8 - 0.9e-12,
        0.8 - 1.8e-12,
        0.5,
    ])
    monkeypatch.setattr(
        integration, "_integration_score", lambda *args, **kwargs: next(scores)
    )
    monkeypatch.setattr(integration, "_pair_score", lambda *args, **kwargs: 0.5)
    monkeypatch.setattr(
        integration, "delay_phase_transfer",
        lambda frequency, delay: np.ones(len(frequency), dtype=complex),
    )

    result = optimize_subwoofer_integration(
        measurements=measurements,
        baseline_states=states,
        candidate_states=candidates,
        crossovers=crossovers,
    )

    # The 9.5 ms candidate is only 1.8e-12 below the true maximum,
    # despite being within 0.9e-12 of the previously selected 9 ms candidate.
    assert result.proposed_states[6] == candidates[1]
    assert result.proposed_integration_score == pytest.approx(0.8 - 0.9e-12)


@pytest.mark.parametrize("tolerance", [1.0000000001, 2.0, 1e308])
def test_subwoofer_rejects_pair_floor_tolerance_above_score_range(tolerance):
    _, measurements, crossovers, states, candidates = sub_fixture()
    with pytest.raises(ValueError, match=r"must not exceed the score range"):
        optimize_subwoofer_integration(
            measurements=measurements,
            baseline_states=states,
            candidate_states=candidates,
            crossovers=crossovers,
            pair_floor_tolerance=tolerance,
        )


def test_subwoofer_result_is_independent_of_baseline_mapping_insertion_order():
    _, measurements, crossovers, states, candidates = sub_fixture()
    first = optimize_subwoofer_integration(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, crossovers=crossovers,
    )
    reordered_states = dict(reversed(tuple(states.items())))
    second = optimize_subwoofer_integration(
        measurements=measurements, baseline_states=reordered_states,
        candidate_states=candidates, crossovers=crossovers,
    )
    assert second.proposed_states == first.proposed_states
    assert second.proposed_integration_score == pytest.approx(first.proposed_integration_score)
    assert second.recommendation_ready == first.recommendation_ready
