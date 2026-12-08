import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import PhaseRotationTransferModel
from awave_acoustic_optimizer.models import A10DEmitterState, FrequencyResponse
from awave_acoustic_optimizer.rear_fill_optimizer import RearFillPolicy, _coherent_score, _rear_fill_metrics, optimize_rear_fill
from awave_acoustic_optimizer.validation import MeasurementEvidence, ValidationPolicy


def rear_fixture(phases=None, magnitudes=None):
    f = np.geomspace(80.0, 12000.0, 121)
    indices = tuple(range(7))
    phases = phases or {index: np.zeros(len(f)) for index in indices}
    magnitudes = magnitudes or {index: np.zeros(len(f)) for index in indices}
    measurements = {
        index: MeasurementEvidence(
            index, f"rear-{index}", FrequencyResponse(f, magnitudes[index], phases[index]),
            "independent-rear-ref", 48000, reference_drift_ms=0.0, clipped=False,
        )
        for index in indices
    }
    states = {index: A10DEmitterState(0.0, 0, 0) for index in indices}
    candidates = {
        4: (states[4], A10DEmitterState(0.0, 180, 0)),
        5: (states[5], A10DEmitterState(0.0, 180, 0)),
    }
    policy = RearFillPolicy(
        evaluation_band_hz=(200.0, 8000.0),
        minimum_rear_to_front_level_db=-5.0,
        maximum_rear_to_front_level_db=-3.0,
        maximum_system_score_degradation=0.9,
    )
    return f, measurements, states, candidates, policy


def test_rear_fill_optimizes_rear_only_and_preserves_fixed_front_sub():
    _, measurements, states, candidates, policy = rear_fixture(
        phases={index: np.full(121, 180.0) if index in (4, 5) else np.zeros(121)
                for index in range(7)}
    )
    result = optimize_rear_fill(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, policy=policy,
        validation_policy=ValidationPolicy(maximum_reference_drift_ms=0.01),
    )
    assert result.feasible
    assert result.recommendation_ready
    assert result.proposed_states[4].polarity_deg == 180
    assert result.proposed_states[5].polarity_deg == 180
    for index in (0, 1, 2, 3, 6):
        assert result.proposed_states[index] == states[index]
    assert result.proposed_metrics.combined_system_score > result.baseline_metrics.combined_system_score
    assert result.proposed_metrics.rear_to_front_level_db == pytest.approx(
        result.baseline_metrics.rear_to_front_level_db
    )


def test_rear_fill_rejects_one_sided_change_that_degrades_accepted_rear_pair():
    _, measurements, states, candidates, policy = rear_fixture(
        phases={index: np.full(121, 180.0) if index in (4, 5) else np.zeros(121)
                for index in range(7)}
    )
    candidates = {
        4: (states[4], A10DEmitterState(0.0, 180, 0)),
        5: (states[5],),
    }
    result = optimize_rear_fill(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, policy=policy,
    )
    assert result.proposed_states[4] == states[4]
    assert result.proposed_states[5] == states[5]
    assert result.proposed_metrics.rear_pair_score >= result.baseline_metrics.rear_pair_score


def test_rear_fill_policy_normalizes_numpy_scalars_and_copies_band():
    band = [np.float32(200.0), np.float64(8000.0)]
    policy = RearFillPolicy(band, np.float32(-5.0), np.float64(-3.0), np.float32(0.9))
    band[0] = 300.0
    assert policy.evaluation_band_hz == (200.0, 8000.0)
    assert all(type(value) is float for value in policy.evaluation_band_hz)
    assert type(policy.minimum_rear_to_front_level_db) is float
    assert type(policy.maximum_rear_to_front_level_db) is float
    assert type(policy.maximum_system_score_degradation) is float


@pytest.mark.parametrize("band", [
    (True, 8000.0), (200.0, "8000"), (200.0, 8000.0, 12000.0), "200,8000",
])
def test_rear_fill_policy_rejects_invalid_band_types_and_shapes(band):
    with pytest.raises(ValueError, match="evaluation_band_hz"):
        RearFillPolicy(band, -5.0, -3.0, 0.9)


def test_rear_fill_requires_explicit_user_level_and_degradation_limits():
    with pytest.raises(TypeError):
        RearFillPolicy(evaluation_band_hz=(200.0, 8000.0))
    with pytest.raises(ValueError, match="minimum rear/front level"):
        RearFillPolicy((200.0, 8000.0), -3.0, -5.0, 0.2)
    with pytest.raises(ValueError, match="within"):
        RearFillPolicy((200.0, 8000.0), -20.0, -10.0, 1.1)


def test_rear_fill_returns_infeasible_when_user_level_range_cannot_be_met():
    _, measurements, states, candidates, _ = rear_fixture()
    restrictive_policy = RearFillPolicy(
        evaluation_band_hz=(200.0, 8000.0),
        minimum_rear_to_front_level_db=-20.0,
        maximum_rear_to_front_level_db=-10.0,
        maximum_system_score_degradation=1.0,
    )
    result = optimize_rear_fill(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, policy=restrictive_policy,
    )
    assert not result.feasible
    assert not result.recommendation_ready
    assert "No rear L/R candidate" in result.explanation


def test_rear_fill_requires_full_validated_rotation_model_for_nonzero_rotation():
    f, measurements, states, candidates, policy = rear_fixture()
    candidates[4] = (states[4], A10DEmitterState(0.0, 0, 6))
    angles = tuple(range(0, 361, 6))
    model = PhaseRotationTransferModel(
        f, angles, np.ones((len(angles), len(f)), dtype=complex), validated=False
    )
    with pytest.raises(ValueError, match="not validated"):
        optimize_rear_fill(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, policy=policy,
            phase_rotation_models={4: model},
        )
    with pytest.raises(ValueError, match="require a validated transfer model"):
        optimize_rear_fill(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, policy=policy,
        )


def test_rear_fill_uses_only_validated_contiguous_band_and_user_evaluation_band():
    f, measurements, states, candidates, policy = rear_fixture()
    mask = np.ones(len(f), dtype=bool)
    mask[:5] = False
    mask[-5:] = False
    measurements = {
        index: MeasurementEvidence(
            index, f"masked-{index}", item.response, item.timing_reference_id,
            item.sample_rate_hz, reference_drift_ms=0.0, clipped=False, valid_mask=mask,
        )
        for index, item in measurements.items()
    }
    result = optimize_rear_fill(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, policy=policy,
    )
    assert result.validation.common_valid_bin_count == 111
    assert result.evaluated_combinations == 4


def test_rear_fill_rejects_disjoint_bins_missing_emitters_and_large_search_grid():
    f, measurements, states, candidates, policy = rear_fixture()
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
        optimize_rear_fill(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, policy=policy,
        )
    del measurements[6]
    with pytest.raises(ValueError, match="measurement validation failed"):
        optimize_rear_fill(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, policy=policy,
        )
    _, clean, states, _, policy = rear_fixture()
    many = {
        4: (states[4], *(A10DEmitterState(float(i) / 100, 0, 0) for i in range(1, 400))),
        5: (states[5], *(A10DEmitterState(float(i) / 100, 0, 0) for i in range(1, 400))),
    }
    with pytest.raises(ValueError, match="combinations"):
        optimize_rear_fill(
            measurements=clean, baseline_states=states,
            candidate_states=many, policy=policy,
        )

def test_rear_all_pass_is_opt_in_and_preserves_user_policy():
    from awave_acoustic_optimizer.all_pass import A10DAllPassSetting

    _, measurements, states, candidates, policy = rear_fixture()
    setting = A10DAllPassSetting(2, 1000.0, 0.707)
    with pytest.raises(ValueError, match="disabled"):
        optimize_rear_fill(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, policy=policy,
            all_pass_candidates=(setting,),
        )
    result = optimize_rear_fill(
        measurements=measurements, baseline_states=states,
        candidate_states=candidates, policy=policy,
        enable_all_pass=True, all_pass_candidates=(setting,),
    )
    assert result.exploratory_all_pass_setting is None
    assert not result.recommendation_ready
    assert "All-Pass fallback was checked" in result.explanation



@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_rear_fill_coherent_score_survives_extreme_common_scale(scale):
    frequency = np.geomspace(80.0, 12000.0, 121)
    base = np.exp(1j * np.linspace(0.0, 2.0, len(frequency))) * scale
    responses = {index: base * np.exp(1j * index * 0.2) for index in range(7)}
    score = _coherent_score(responses, (0, 1, 2, 3, 4, 5, 6), frequency)
    assert np.isfinite(score) and 0.0 <= score <= 1.0


@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_rear_front_level_metric_survives_extreme_common_amplitude_scale(scale):
    frequency = np.geomspace(80.0, 12000.0, 121)
    responses = {
        index: np.full(len(frequency), scale * np.exp(1j * index * 0.1))
        for index in range(7)
    }
    metrics = _rear_fill_metrics(responses, frequency)
    assert np.isfinite(metrics.rear_to_front_level_db)
    assert metrics.rear_to_front_level_db == pytest.approx(10.0 * np.log10(2.0 / 5.0))


def test_rear_front_level_metric_uses_log_domain_for_extreme_relative_groups():
    frequency = np.geomspace(80.0, 12000.0, 121)
    responses = {
        index: np.full(
            len(frequency),
            (1e300 if index in (0, 1, 2, 3, 6) else 1e-300)
            * np.exp(1j * index * 0.1),
        )
        for index in range(7)
    }
    metrics = _rear_fill_metrics(responses, frequency)
    assert np.isfinite(metrics.rear_to_front_level_db)
    assert metrics.rear_to_front_level_db == pytest.approx(
        -12000.0 + 10.0 * np.log10(2.0 / 5.0), abs=1e-8
    )

def test_rear_fill_rejects_wrong_phase_rotation_model_type():
    _, measurements, states, candidates, policy = rear_fixture()
    with pytest.raises(TypeError, match="PhaseRotationTransferModel instances"):
        optimize_rear_fill(
            measurements=measurements, baseline_states=states,
            candidate_states=candidates, policy=policy,
            phase_rotation_models={4: object()},
        )


def test_rear_front_level_metric_is_invariant_to_frequency_bin_density():
    from awave_acoustic_optimizer.alignment import _log_frequency_weights

    sparse = np.geomspace(200.0, 8000.0, 31)
    dense = np.unique(np.concatenate((
        sparse, np.geomspace(700.0, 1400.0, 151)
    )))

    def responses_for(frequency):
        x = np.log2(frequency / frequency[0]) / np.log2(frequency[-1] / frequency[0])
        front_power = 0.5 + 2.0 * x
        rear_power = 0.8 + 0.3 * x
        return {
            **{index: np.sqrt(front_power).astype(complex) for index in (0, 1, 2, 3, 6)},
            **{index: np.sqrt(rear_power).astype(complex) for index in (4, 5)},
        }

    sparse_metrics = _rear_fill_metrics(responses_for(sparse), sparse)
    dense_metrics = _rear_fill_metrics(responses_for(dense), dense)
    assert dense_metrics.rear_to_front_level_db == pytest.approx(
        sparse_metrics.rear_to_front_level_db, abs=2e-3
    )

    weights = _log_frequency_weights(dense)
    responses = responses_for(dense)
    expected_front = np.dot(weights, 5.0 * (0.5 + 2.0 * (
        np.log2(dense / dense[0]) / np.log2(dense[-1] / dense[0])
    ))) / np.sum(weights)
    expected_rear = np.dot(weights, 2.0 * (0.8 + 0.3 * (
        np.log2(dense / dense[0]) / np.log2(dense[-1] / dense[0])
    ))) / np.sum(weights)
    expected_db = 10.0 * np.log10(expected_rear / expected_front)
    assert dense_metrics.rear_to_front_level_db == pytest.approx(expected_db, abs=1e-10)


def test_rear_fill_metrics_handles_finite_components_with_overflowing_hypot():
    frequency = np.geomspace(80.0, 12000.0, 9)
    large = np.full(9, complex(1.7e308, 1.7e308))
    responses = {index: large for index in range(7)}
    metrics = _rear_fill_metrics(responses, frequency)
    assert np.isfinite(metrics.rear_to_front_level_db)
    assert metrics.rear_to_front_level_db == pytest.approx(10.0 * np.log10(2.0 / 5.0))
