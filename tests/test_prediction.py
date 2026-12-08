import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import PhaseRotationTransferModel
from awave_acoustic_optimizer.models import A10DEmitterState, FrequencyResponse
from awave_acoustic_optimizer.prediction import (
    predict_emitter_response,
    sum_predicted_responses,
)


def response(frequency, phase=None):
    f = np.asarray(frequency, dtype=float)
    return FrequencyResponse(f, np.zeros(len(f)), np.zeros(len(f)) if phase is None else phase)


def _validated_evidence(frequency, transfer, emitter_index=2):
    from awave_acoustic_optimizer.alignment import (
        PhaseRotationValidationEvidence,
        _PHASE_ROTATION_VALIDATION_ISSUER,
        _phase_rotation_model_fingerprint,
    )
    angles = tuple(range(0, 361, 6))
    return PhaseRotationValidationEvidence(
        run_ids=("prediction-run-1", "prediction-run-2"),
        emitter_index=emitter_index,
        reference_emitter_index=1,
        measured_angles_deg=angles,
        frequency_bin_count=len(frequency),
        sample_rate_hz=48000,
        measurement_ids=tuple(f"prediction-rew-{i}" for i in range(122)),
        source_model_sha256=_phase_rotation_model_fingerprint(frequency, angles, transfer),
        max_complex_nrmse=0.0,
        max_magnitude_delta_rms_db=0.0,
        max_phase_delta_rms_deg=0.0,
        conditions_confirmed_by_user=True,
        _issuer_token=_PHASE_ROTATION_VALIDATION_ISSUER,
    )


def test_delay_prediction_uses_negative_phase_for_positive_delay_delta():
    f = np.array([100.0, 250.0, 1000.0])
    measured = response(f)
    result = predict_emitter_response(
        measured,
        baseline_state=A10DEmitterState(2.0, 0, 0),
        proposed_state=A10DEmitterState(3.0, 0, 0),
    )
    expected = -360.0 * f / 1000.0
    np.testing.assert_allclose(result.phase_deg, (expected + 180.0) % 360.0 - 180.0)
    np.testing.assert_allclose(result.magnitude_db, 0.0, atol=1e-12)


def test_polarity_prediction_is_relative_to_baseline():
    f = np.geomspace(20.0, 20000.0, 30)
    measured = response(f, np.full(len(f), 25.0))
    result = predict_emitter_response(
        measured,
        baseline_state=A10DEmitterState(4.0, 180, 0),
        proposed_state=A10DEmitterState(4.0, 0, 0),
    )
    np.testing.assert_allclose(np.abs(result.complex_response), 1.0)
    np.testing.assert_allclose(np.abs(np.angle(result.complex_response, deg=True)), 155.0)


def test_changed_phase_rotation_requires_validated_measured_model():
    f = np.geomspace(100.0, 1000.0, 20)
    measured = response(f)
    state = A10DEmitterState(0.0, 0, 0)
    proposed = A10DEmitterState(0.0, 0, 6)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    unvalidated = PhaseRotationTransferModel(f, angles, transfer)
    with pytest.raises(ValueError, match="not validated"):
        predict_emitter_response(
            measured, baseline_state=state, proposed_state=proposed,
            phase_rotation_model=unvalidated,
        )


def test_validated_phase_rotation_uses_complex_transfer_ratio():
    f = np.geomspace(100.0, 1000.0, 20)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    transfer[angles.index(12)] = np.exp(1j * np.deg2rad(np.linspace(10, 80, len(f))))
    evidence = _validated_evidence(f, transfer)
    model = PhaseRotationTransferModel(
        f, angles, transfer, validated=True,
        provenance="synthetic validation fixture",
        validation_evidence=evidence,
    )
    result = predict_emitter_response(
        response(f),
        baseline_state=A10DEmitterState(0.0, 0, 0),
        proposed_state=A10DEmitterState(0.0, 0, 12),
        phase_rotation_model=model,
    )
    np.testing.assert_allclose(result.complex_response, transfer[angles.index(12)])


def test_coherent_sum_cancels_opposite_equal_responses():
    f = np.geomspace(30.0, 300.0, 24)
    positive = predict_emitter_response(
        response(f), baseline_state=A10DEmitterState(0, 0, 0),
        proposed_state=A10DEmitterState(0, 0, 0),
    )
    negative = predict_emitter_response(
        response(f), baseline_state=A10DEmitterState(0, 0, 0),
        proposed_state=A10DEmitterState(0, 180, 0),
    )
    summed = sum_predicted_responses({2: positive, 6: negative})
    floor_db = 20.0 * np.log10(np.nextafter(0.0, 1.0))
    np.testing.assert_allclose(summed.magnitude_db, floor_db, rtol=0.0, atol=1e-10)




def test_coherent_sum_preserves_deep_finite_attenuation_below_minus_300_db():
    f = np.geomspace(30.0, 300.0, 24)
    quiet_response = FrequencyResponse(
        f, np.full(len(f), -400.0), np.zeros(len(f))
    )
    quiet = predict_emitter_response(
        quiet_response,
        baseline_state=A10DEmitterState(0, 0, 0),
        proposed_state=A10DEmitterState(0, 0, 0),
    )
    summed = sum_predicted_responses({2: quiet, 6: quiet})
    expected_db = -400.0 + 20.0 * np.log10(2.0)
    np.testing.assert_allclose(summed.magnitude_db, expected_db, atol=1e-10)

def test_coherent_sum_rejects_mismatched_frequency_grids():
    a = predict_emitter_response(
        response([100, 200, 400]), baseline_state=A10DEmitterState(0, 0, 0),
        proposed_state=A10DEmitterState(0, 0, 0),
    )
    b = predict_emitter_response(
        response([100, 201, 400]), baseline_state=A10DEmitterState(0, 0, 0),
        proposed_state=A10DEmitterState(0, 0, 0),
    )
    with pytest.raises(ValueError, match="identical frequency grid"):
        sum_predicted_responses({0: a, 1: b})


def test_magnitude_only_measurement_cannot_be_predicted_as_complex():
    measured = FrequencyResponse(np.array([100.0, 200.0, 400.0]), np.zeros(3))
    with pytest.raises(ValueError, match="requires a complex REW response"):
        predict_emitter_response(
            measured, baseline_state=A10DEmitterState(0, 0, 0),
            proposed_state=A10DEmitterState(1, 0, 0),
        )



def test_predicted_response_accepts_large_equivalent_unwrapped_phase():
    from awave_acoustic_optimizer.prediction import PredictedResponse

    phase = np.array([0.0, 360.0 * (2.0 ** 40), -360.0 * (2.0 ** 40)])
    result = PredictedResponse(
        frequency_hz=np.array([100.0, 200.0, 400.0]),
        magnitude_db=np.zeros(3),
        phase_deg=phase,
        complex_response=np.ones(3, dtype=complex),
    )
    assert result.phase_deg == pytest.approx(phase)


def test_predicted_response_rejects_magnitude_inconsistent_with_complex_data():
    from awave_acoustic_optimizer.prediction import PredictedResponse

    with pytest.raises(ValueError, match="magnitude must match"):
        PredictedResponse(
            frequency_hz=np.array([100.0, 200.0, 400.0]),
            magnitude_db=np.array([0.0, -3.0, 0.0]),
            phase_deg=np.zeros(3),
            complex_response=np.ones(3, dtype=complex),
        )


def test_predicted_response_rejects_phase_inconsistent_with_complex_data():
    from awave_acoustic_optimizer.prediction import PredictedResponse

    with pytest.raises(ValueError, match="phase must match"):
        PredictedResponse(
            frequency_hz=np.array([100.0, 200.0, 400.0]),
            magnitude_db=np.zeros(3),
            phase_deg=np.full(3, 90.0),
            complex_response=np.ones(3, dtype=complex),
        )


def test_predicted_response_arrays_are_immutable():
    result = predict_emitter_response(
        response([100.0, 200.0, 400.0]),
        baseline_state=A10DEmitterState(0.0, 0, 0),
        proposed_state=A10DEmitterState(0.0, 0, 0),
    )
    with pytest.raises(ValueError):
        result.complex_response[0] = 2.0



def test_prediction_rejects_unresolvable_delay_phase_advance():
    f = np.array([1e19, 1.1e19, 1.2e19])
    measured = response(f)
    with pytest.raises(ValueError, match="unresolvable float64 phase advance"):
        predict_emitter_response(
            measured,
            baseline_state=A10DEmitterState(0.0, 0, 0),
            proposed_state=A10DEmitterState(15.0, 0, 0),
        )


@pytest.mark.parametrize(
    "baseline_magnitude, proposed_magnitude",
    [(1e308, 1e-308), (1e-308, 1e308)],
)
def test_prediction_rejects_unrepresentable_phase_rotation_ratio(
    baseline_magnitude, proposed_magnitude
):
    f = np.geomspace(100.0, 400.0, 8)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    transfer[angles.index(6)] = baseline_magnitude
    transfer[angles.index(12)] = proposed_magnitude
    evidence = _validated_evidence(f, transfer)
    model = PhaseRotationTransferModel(
        f, angles, transfer, validated=True,
        provenance="synthetic validation fixture",
        validation_evidence=evidence,
    )
    with pytest.raises(ValueError, match="relative Phase Rotation change is not numerically representable"):
        predict_emitter_response(
            response(f),
            baseline_state=A10DEmitterState(0.0, 0, 6),
            proposed_state=A10DEmitterState(0.0, 0, 12),
            phase_rotation_model=model,
        )


def test_prediction_rejects_overflowing_combined_phase_rotation_transfer():
    f = np.geomspace(100.0, 400.0, 8)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    transfer[angles.index(12)] = 1e308
    evidence = _validated_evidence(f, transfer)
    model = PhaseRotationTransferModel(
        f, angles, transfer, validated=True,
        provenance="synthetic validation fixture",
        validation_evidence=evidence,
    )
    measured = FrequencyResponse(f, np.full(len(f), 6000.0), np.zeros(len(f)))
    with pytest.raises(ValueError, match="predicted complex response exceeds float64 representability"):
        predict_emitter_response(
            measured,
            baseline_state=A10DEmitterState(0.0, 0, 0),
            proposed_state=A10DEmitterState(0.0, 0, 12),
            phase_rotation_model=model,
        )



@pytest.mark.parametrize("field,invalid", [
    ("frequency_hz", [True, 200.0, 400.0]),
    ("frequency_hz", [100.0 + 1j, 200.0, 400.0]),
    ("magnitude_db", [0.0, "0", 0.0]),
    ("phase_deg", [0.0, 1.0 + 0j, 0.0]),
    ("complex_response", [True, 1.0 + 0j, 1.0 + 0j]),
    ("complex_response", ["1+0j", "1+0j", "1+0j"]),
    ("complex_response", np.ones(3, dtype=object)),
])
def test_predicted_response_rejects_non_numeric_or_coerced_arrays(field, invalid):
    from awave_acoustic_optimizer.prediction import PredictedResponse

    values = {
        "frequency_hz": np.array([100.0, 200.0, 400.0]),
        "magnitude_db": np.zeros(3),
        "phase_deg": np.zeros(3),
        "complex_response": np.ones(3, dtype=complex),
    }
    values[field] = invalid
    with pytest.raises(TypeError, match="real/complex numeric types"):
        PredictedResponse(**values)


def test_predicted_response_rejects_unresolvable_phase_cycle_count():
    from awave_acoustic_optimizer.prediction import PredictedResponse

    with pytest.raises(ValueError, match="resolvable float64 cycle count"):
        PredictedResponse(
            frequency_hz=np.array([100.0, 200.0, 400.0]),
            magnitude_db=np.zeros(3),
            phase_deg=np.array([0.0, 360.0 * (2.0 ** 52), 0.0]),
            complex_response=np.ones(3, dtype=complex),
        )


def test_coherent_sum_requires_a_mapping():
    with pytest.raises(TypeError, match="responses must be a mapping"):
        sum_predicted_responses([object()])



def test_coherent_sum_scales_before_intermediate_addition_overflow():
    from awave_acoustic_optimizer.prediction import PredictedResponse

    frequency = np.array([100.0, 200.0, 400.0])
    pressure = np.array([1e308 + 0j, 1e308 + 0j, 1e308 + 0j])
    negative = -pressure
    magnitude = 20.0 * np.log10(np.abs(pressure))
    positive_response = PredictedResponse(
        frequency, magnitude, np.zeros(3), pressure
    )
    negative_response = PredictedResponse(
        frequency, magnitude, np.full(3, 180.0), negative
    )
    # The first two terms overflow if summed directly; the exact result is
    # still representable after the third term cancels one large term.
    summed = sum_predicted_responses({
        0: positive_response,
        1: positive_response,
        2: negative_response,
    })
    np.testing.assert_allclose(summed.complex_response, pressure, rtol=1e-15)
    np.testing.assert_allclose(summed.magnitude_db, magnitude, rtol=0.0, atol=1e-12)


def test_coherent_sum_rejects_unrepresentable_final_pressure():
    from awave_acoustic_optimizer.prediction import PredictedResponse

    frequency = np.array([100.0, 200.0, 400.0])
    pressure = np.full(3, 1e308 + 0j)
    magnitude = 20.0 * np.log10(np.abs(pressure))
    response_value = PredictedResponse(
        frequency, magnitude, np.zeros(3), pressure
    )
    with pytest.raises(ValueError, match="coherent sum exceeds float64 representability"):
        sum_predicted_responses({0: response_value, 1: response_value})



def test_coherent_sum_preserves_all_zero_predicted_responses():
    from awave_acoustic_optimizer.prediction import PredictedResponse

    frequency = np.array([100.0, 200.0, 400.0])
    zero = np.zeros(3, dtype=complex)
    silent = PredictedResponse(
        frequency,
        np.full(3, 20.0 * np.log10(np.nextafter(0.0, 1.0))),
        np.zeros(3),
        zero,
    )
    summed = sum_predicted_responses({0: silent, 1: silent})
    np.testing.assert_array_equal(summed.complex_response, zero)
