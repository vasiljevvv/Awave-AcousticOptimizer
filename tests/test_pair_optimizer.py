import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import PhaseRotationTransferModel

from awave_acoustic_optimizer.all_pass import A10DAllPassSetting
from awave_acoustic_optimizer.models import A10DEmitterState, FrequencyResponse
from awave_acoustic_optimizer.pair_optimizer import _pair_score, optimize_a10d_pair
from awave_acoustic_optimizer.validation import MeasurementEvidence, ValidationPolicy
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

def pair_evidence(reference_phase, target_phase, *, clipped=False):
    f = np.geomspace(100.0, 1000.0, 81)
    reference = FrequencyResponse(f, np.zeros(len(f)), reference_phase)
    target = FrequencyResponse(f, np.zeros(len(f)), target_phase)
    return f, {
        1: MeasurementEvidence(1, "right-cdt", reference, "external-ref", 48000,
                              reference_drift_ms=0.0, clipped=clipped),
        0: MeasurementEvidence(0, "left-cdt", target, "external-ref", 48000,
                              reference_drift_ms=0.0, clipped=False),
    }


def test_pair_optimizer_converts_signed_correction_to_feasible_a10d_delay():
    f = np.geomspace(100.0, 1000.0, 81)
    target_phase = -0.36 * f  # Equivalent to 1 ms additional acoustic delay.
    _, measurements = pair_evidence(np.zeros(len(f)), target_phase)
    reference_state = A10DEmitterState(2.0, 0, 0)
    target_state = A10DEmitterState(5.0, 0, 0)
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=reference_state,
        target_state=target_state,
        delay_corrections_ms=np.array([-1.0, 0.0, 1.0]),
        validation_policy=ValidationPolicy(maximum_reference_drift_ms=0.01),
    )
    assert decision.alignment.delay_correction_ms == pytest.approx(-1.0)
    assert decision.proposed_target_state.delay_ms == pytest.approx(4.0)
    assert decision.proposed_target_state.polarity_deg == 0
    assert decision.proposed_target_state.phase_rotation_deg == 0
    assert decision.reference_state_unchanged is reference_state
    assert decision.recommendation_ready
    assert decision.alignment.score == pytest.approx(1.0)


def test_pair_optimizer_toggles_polarity_relative_to_current_baseline():
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.full(len(f), 180.0))
    target_state = A10DEmitterState(3.0, 180, 0)
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=target_state,
        delay_corrections_ms=np.array([0.0]),
    )
    assert decision.alignment.polarity_deg == 180
    assert decision.proposed_target_state.polarity_deg == 0
    assert decision.proposed_target_state.delay_ms == 3.0
    assert decision.recommendation_ready


def test_pair_optimizer_does_not_recommend_unchanged_state_with_zero_threshold():
    _, measurements = pair_evidence(np.zeros(81), np.zeros(81))
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([0.0]),
        minimum_score_improvement=0.0,
    )
    assert decision.proposed_target_state == decision.baseline_target_state
    assert decision.improvement == pytest.approx(0.0)
    assert not decision.recommendation_ready


def test_pair_optimizer_does_not_recommend_when_baseline_is_already_optimal():
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([0.0]),
    )
    assert decision.improvement == pytest.approx(0.0)
    assert not decision.recommendation_ready
    assert "retain the current DSP settings" in decision.explanation


def test_pair_optimizer_filters_corrections_outside_a10d_delay_limits():
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(15.0, 0, 0),
        delay_corrections_ms=np.array([0.0, 1.0]),
    )
    assert decision.proposed_target_state.delay_ms == 15.0


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("invalid_model", [object(), {"validated": True}, "model"])
def test_pair_optimizer_rejects_wrong_phase_rotation_model_type(enabled, invalid_model):
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    with pytest.raises(TypeError, match="PhaseRotationTransferModel or None"):
        optimize_a10d_pair(
            reference_emitter_index=1,
            target_emitter_index=0,
            measurements=measurements,
            reference_state=A10DEmitterState(2.0, 0, 0),
            target_state=A10DEmitterState(3.0, 0, 0),
            delay_corrections_ms=np.array([0.0]),
            phase_rotation_model=invalid_model,
            enable_phase_rotation=enabled,
        )


def test_pair_optimizer_rejects_unvalidated_phase_rotation_model():
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    angles = tuple(range(0, 361, 6))
    model = PhaseRotationTransferModel(f, angles, np.ones((len(angles), len(f)), complex))
    with pytest.raises(ValueError, match="must be validated"):
        optimize_a10d_pair(
            reference_emitter_index=1,
            target_emitter_index=0,
            measurements=measurements,
            reference_state=A10DEmitterState(2.0, 0, 0),
            target_state=A10DEmitterState(3.0, 0, 0),
            delay_corrections_ms=np.array([0.0]),
            phase_rotation_model=model,
            enable_phase_rotation=True,
        )


def test_pair_optimizer_uses_only_validated_frequency_dependent_rotation_model():
    f = np.geomspace(100.0, 1000.0, 81)
    phase = np.linspace(20.0, 140.0, len(f))
    _, measurements = pair_evidence(np.zeros(len(f)), -phase)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    transfer[angles.index(60)] = np.exp(1j * np.deg2rad(phase))
    model = PhaseRotationTransferModel(f, angles, transfer, validated=True,
                                        provenance="synthetic validation fixture",
                                        validation_evidence=_synthetic_validation_evidence(0, frequency_hz=f, transfer=transfer))
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([0.0]),
        phase_rotation_model=model,
        enable_phase_rotation=True,
    )
    assert decision.proposed_target_state.phase_rotation_deg == 60
    assert decision.alignment.phase_model_verified
    assert decision.recommendation_ready


def test_pair_optimizer_blocks_invalid_measurement_and_nonzero_rotation_baseline():
    f = np.geomspace(100.0, 1000.0, 81)
    _, clipped = pair_evidence(np.zeros(len(f)), np.zeros(len(f)), clipped=True)
    kwargs = dict(
        reference_emitter_index=1,
        target_emitter_index=0,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([0.0]),
    )
    with pytest.raises(ValueError, match="measurement validation failed"):
        optimize_a10d_pair(measurements=clipped, **kwargs)
    _, clean = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    with pytest.raises(ValueError, match="0-degree Phase Rotation"):
        optimize_a10d_pair(
            measurements=clean,
            target_state=A10DEmitterState(3.0, 0, 6),
            **{key: value for key, value in kwargs.items() if key != "target_state"},
        )


def test_pair_optimizer_requires_zero_and_feasible_delay_candidate_grid():
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    kwargs = dict(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(0.0, 0, 0),
    )
    with pytest.raises(ValueError, match="include zero"):
        optimize_a10d_pair(delay_corrections_ms=np.array([1.0, 2.0]), **kwargs)
    decision = optimize_a10d_pair(delay_corrections_ms=np.array([-1.0, 0.0]), **kwargs)
    assert decision.proposed_target_state.delay_ms == 0.0


def test_pair_optimizer_uses_only_contiguous_validated_frequency_bins():
    f = np.geomspace(100.0, 1000.0, 81)
    mask = np.ones(len(f), dtype=bool)
    mask[:5] = False
    mask[-4:] = False
    reference = FrequencyResponse(f, np.zeros(len(f)), np.zeros(len(f)))
    target = FrequencyResponse(f, np.zeros(len(f)), np.zeros(len(f)))
    measurements = {
        1: MeasurementEvidence(1, "right-cdt", reference, "ref", 48000,
                              reference_drift_ms=0.0, clipped=False, valid_mask=mask),
        0: MeasurementEvidence(0, "left-cdt", target, "ref", 48000,
                              reference_drift_ms=0.0, clipped=False, valid_mask=mask),
    }
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([0.0]),
    )
    assert decision.validation.common_valid_bin_count == 72
    assert decision.alignment.overlap_bins == 72


def test_pair_optimizer_rejects_disjoint_valid_frequency_segments():
    f = np.geomspace(100.0, 1000.0, 81)
    mask = np.ones(len(f), dtype=bool)
    mask[30:35] = False
    reference = FrequencyResponse(f, np.zeros(len(f)), np.zeros(len(f)))
    measurements = {
        1: MeasurementEvidence(1, "right-cdt", reference, "ref", 48000,
                              clipped=False, valid_mask=mask),
        0: MeasurementEvidence(0, "left-cdt", reference, "ref", 48000,
                              clipped=False, valid_mask=mask),
    }
    with pytest.raises(ValueError, match="contiguous common valid frequency band"):
        optimize_a10d_pair(
            reference_emitter_index=1,
            target_emitter_index=0,
            measurements=measurements,
            reference_state=A10DEmitterState(2.0, 0, 0),
            target_state=A10DEmitterState(3.0, 0, 0),
            delay_corrections_ms=np.array([0.0]),
        )



def test_all_pass_is_disabled_by_default_and_requires_explicit_opt_in():
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    setting = A10DAllPassSetting(1, 400.0)
    with pytest.raises(ValueError, match="disabled"):
        optimize_a10d_pair(
            reference_emitter_index=1,
            target_emitter_index=0,
            measurements=measurements,
            reference_state=A10DEmitterState(2.0, 0, 0),
            target_state=A10DEmitterState(3.0, 0, 0),
            delay_corrections_ms=np.array([0.0]),
            all_pass_candidates=(setting,),
        )
    with pytest.raises(ValueError, match="no explicit candidate"):
        optimize_a10d_pair(
            reference_emitter_index=1,
            target_emitter_index=0,
            measurements=measurements,
            reference_state=A10DEmitterState(2.0, 0, 0),
            target_state=A10DEmitterState(3.0, 0, 0),
            delay_corrections_ms=np.array([0.0]),
            enable_all_pass=True,
        )


def test_all_pass_fallback_runs_only_when_primary_alignment_is_insufficient():
    f = np.geomspace(100.0, 1000.0, 81)
    # First-order AP phase is the inverse of the target's measured phase.
    from awave_acoustic_optimizer.all_pass import evaluate_a10d_all_pass

    ap = evaluate_a10d_all_pass(f, A10DAllPassSetting(1, 400.0), 48000)
    target_phase = -np.angle(ap, deg=True)
    _, measurements = pair_evidence(np.zeros(len(f)), target_phase)
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([0.0]),
        enable_all_pass=True,
        all_pass_candidates=(A10DAllPassSetting(1, 400.0),),
        minimum_score_improvement=0.005,
    )
    assert decision.all_pass_search_performed
    assert decision.exploratory_all_pass_setting == A10DAllPassSetting(1, 400.0)
    assert decision.exploratory_all_pass_score == pytest.approx(1.0, abs=1e-8)
    assert not decision.recommendation_ready
    assert "not a hardware recommendation" in decision.explanation


def test_all_pass_fallback_is_not_run_when_primary_controls_succeed():
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), -0.36 * f)
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(5.0, 0, 0),
        delay_corrections_ms=np.array([-1.0, 0.0, 1.0]),
        enable_all_pass=True,
        all_pass_candidates=(A10DAllPassSetting(2, 400.0, 0.707),),
    )
    assert decision.recommendation_ready
    assert not decision.all_pass_search_performed
    assert decision.exploratory_all_pass_setting is None


@pytest.mark.parametrize("magnitude_db", [6000.0, -6000.0])
def test_pair_baseline_and_candidate_scores_are_scale_invariant(magnitude_db):
    f = np.geomspace(100.0, 1000.0, 81)
    reference = FrequencyResponse(f, np.full(len(f), magnitude_db), np.zeros(len(f)))
    target = FrequencyResponse(f, np.full(len(f), magnitude_db), np.full(len(f), 180.0))
    measurements = {
        1: MeasurementEvidence(1, "right-cdt", reference, "external-ref", 48000,
                              reference_drift_ms=0.0, clipped=False),
        0: MeasurementEvidence(0, "left-cdt", target, "external-ref", 48000,
                              reference_drift_ms=0.0, clipped=False),
    }
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([0.0]),
        enable_all_pass=True,
        all_pass_candidates=(A10DAllPassSetting(1, 400.0),),
        minimum_score_improvement=2.0,
    )
    assert _pair_score(reference.complex_response, target.complex_response,
                       np.ones(len(f))) == pytest.approx(0.0, abs=1e-12)
    assert decision.all_pass_search_performed
    assert np.isfinite(decision.baseline_score)
    assert decision.baseline_score == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(decision.alignment.score)
    assert 0.0 <= decision.alignment.score <= 1.0



@pytest.mark.parametrize("invalid", [
    np.array([True, False]),
    np.array([0.0 + 1j, 1.0 + 0j]),
    np.array(["-1", "0", "1"]),
    np.array([object(), object()], dtype=object),
])
def test_pair_optimizer_rejects_non_real_delay_candidate_arrays(invalid):
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    with pytest.raises(ValueError, match="real numeric array"):
        optimize_a10d_pair(
            reference_emitter_index=1,
            target_emitter_index=0,
            measurements=measurements,
            reference_state=A10DEmitterState(2.0, 0, 0),
            target_state=A10DEmitterState(3.0, 0, 0),
            delay_corrections_ms=invalid,
        )


def test_pair_optimizer_accepts_numpy_real_scalar_objective_parameters():
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([-1.0, 0.0, 1.0]),
        minimum_score_improvement=np.float32(0.005),
        crossover_priority_hz=np.float32(400.0),
        crossover_priority_multiplier=np.float64(8.0),
    )
    assert np.isfinite(decision.baseline_score)


@pytest.mark.parametrize("parameter", [
    "minimum_score_improvement",
    "crossover_priority_hz",
    "crossover_priority_multiplier",
])
@pytest.mark.parametrize("invalid", [True, np.bool_(False), "1.0", 1.0 + 0j])
def test_pair_optimizer_rejects_non_real_objective_parameters(parameter, invalid):
    f = np.geomspace(100.0, 1000.0, 81)
    _, measurements = pair_evidence(np.zeros(len(f)), np.zeros(len(f)))
    kwargs = dict(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([-1.0, 0.0, 1.0]),
    )
    kwargs[parameter] = invalid
    with pytest.raises(ValueError):
        optimize_a10d_pair(**kwargs)



@pytest.mark.parametrize("corrections", [
    np.array([1e-13, 2e-13, 3e-13]),
    np.array([-3e-13, -2e-13, -1e-13]),
])
def test_pair_optimizer_requires_exact_zero_correction_baseline(corrections):
    _, measurements = pair_evidence(np.zeros(81), np.zeros(81))
    with pytest.raises(ValueError, match="exact zero baseline"):
        optimize_a10d_pair(
            reference_emitter_index=1,
            target_emitter_index=0,
            measurements=measurements,
            reference_state=A10DEmitterState(2.0, 0, 0),
            target_state=A10DEmitterState(3.0, 0, 0),
            delay_corrections_ms=corrections,
        )


def test_pair_optimizer_accepts_tiny_grid_only_when_zero_is_exact():
    _, measurements = pair_evidence(np.zeros(81), np.zeros(81))
    decision = optimize_a10d_pair(
        reference_emitter_index=1,
        target_emitter_index=0,
        measurements=measurements,
        reference_state=A10DEmitterState(2.0, 0, 0),
        target_state=A10DEmitterState(3.0, 0, 0),
        delay_corrections_ms=np.array([-1e-13, 0.0, 1e-13]),
    )
    assert decision.alignment.delay_correction_ms == 0.0


def test_pair_optimizer_never_allows_right_cdt_reference_as_adjustable_target():
    _, measurements = pair_evidence(np.zeros(81), np.zeros(81))
    with pytest.raises(ValueError, match="right CDT emitter 1 is the fixed"):
        optimize_a10d_pair(
            reference_emitter_index=0,
            target_emitter_index=1,
            measurements=measurements,
            reference_state=A10DEmitterState(2.0, 0, 0),
            target_state=A10DEmitterState(3.0, 0, 0),
            delay_corrections_ms=np.array([-1.0, 0.0, 1.0]),
        )
