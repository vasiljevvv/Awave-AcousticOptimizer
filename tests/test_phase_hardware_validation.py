import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import PhaseRotationTransferModel
from awave_acoustic_optimizer.phase_hardware_validation import (
    REQUIRED_ANGLES,
    PhaseRotationValidationRun,
    validate_phase_rotation_hardware,
)
from awave_acoustic_optimizer.phase_identification import RotationMeasurement


def _run(run_id, timing_reference_id, *, perturb_angle=None, perturb_phase_deg=0.0, magnitude_db=0.0, baseline_notch_db=None, extreme_angle=None, extreme_magnitude_db=None, frequency=None):
    frequency = np.geomspace(40.0, 16000.0, 24) if frequency is None else np.asarray(frequency, dtype=float)
    measurements = []
    for angle in REQUIRED_ANGLES:
        phase = angle * frequency / (frequency + 1000.0)
        if angle == perturb_angle:
            phase = phase + perturb_phase_deg
        magnitude = np.full(len(frequency), magnitude_db, dtype=float)
        if angle == 0 and baseline_notch_db is not None:
            magnitude[len(magnitude) // 2] = baseline_notch_db
        if angle == extreme_angle:
            magnitude[:] = extreme_magnitude_db
        measurements.append(RotationMeasurement(
            angle_deg=angle,
            frequency_hz=frequency,
            magnitude_db=magnitude,
            phase_deg=phase,
            timing_reference_id=timing_reference_id,
            measurement_id=f"{run_id}-measurement-{angle}",
        ))
    return PhaseRotationValidationRun(
        run_id=run_id,
        emitter_index=2,
        reference_emitter_index=1,
        sample_rate_hz=48000,
        measurement_ids=tuple(f"{run_id}-measurement-{angle}" for angle in REQUIRED_ANGLES),
        reference_unchanged=True,
        conditions_confirmed_by_user=True,
        measurements=tuple(measurements),
    )


def test_two_complete_independent_runs_create_validated_model():
    first = _run("run-A", "fixed-right-cdt-ref")
    repeat = _run("run-B", "fixed-right-cdt-ref")
    model = validate_phase_rotation_hardware(first, repeat)

    assert model.validated
    assert model.validation_evidence is not None
    assert model.angles_deg == REQUIRED_ANGLES
    assert model.validation_evidence.run_ids == ("run-A", "run-B")
    assert model.validation_evidence.emitter_index == 2
    assert model.validation_evidence.reference_emitter_index == 1
    assert model.validation_evidence.max_complex_nrmse == pytest.approx(0.0)
    assert model.relative_response(0) == pytest.approx(np.ones(24, dtype=complex))


def test_repeat_run_is_independent_holdout_and_bad_repeatability_is_rejected():
    first = _run("run-A", "fixed-right-cdt-ref")
    repeat = _run("run-B", "fixed-right-cdt-ref", perturb_angle=180, perturb_phase_deg=35.0)
    with pytest.raises(ValueError, match="repeatability"):
        validate_phase_rotation_hardware(first, repeat)


def test_validation_rejects_sample_rate_mismatch():
    first = _run("run-A", "fixed-right-cdt-ref")
    repeat = PhaseRotationValidationRun(
        run_id="run-B",
        emitter_index=2,
        reference_emitter_index=1,
        sample_rate_hz=44100,
        measurement_ids=tuple(f"run-B-measurement-{angle}" for angle in REQUIRED_ANGLES),
        reference_unchanged=True,
        conditions_confirmed_by_user=True,
        measurements=_run("run-B", "fixed-right-cdt-ref").measurements,
    )
    with pytest.raises(ValueError, match="same sample rate"):
        validate_phase_rotation_hardware(first, repeat)


def test_validation_rejects_same_run_id_or_same_timing_reference():
    first = _run("run-A", "fixed-right-cdt-ref")
    with pytest.raises(ValueError, match="distinct acquisition runs"):
        validate_phase_rotation_hardware(first, _run("run-A", "fixed-right-cdt-ref"))
    with pytest.raises(ValueError, match="share the same fixed timing-reference"):
        validate_phase_rotation_hardware(first, _run("run-B", "different-reference"))


def test_validation_rejects_missing_angles_and_wrong_fixed_reference():
    first = _run("run-A", "timing-A")
    with pytest.raises(ValueError, match="exactly 61"):
        PhaseRotationValidationRun(
            run_id="run-B",
            emitter_index=2,
            reference_emitter_index=1,
            sample_rate_hz=48000,
            measurement_ids=tuple(f"incomplete-measurement-{angle}" for angle in REQUIRED_ANGLES),
            reference_unchanged=True,
            conditions_confirmed_by_user=True,
            measurements=first.measurements[:-1],
        )

    with pytest.raises(ValueError, match="right CDT emitter 1 must remain the fixed reference"):
        PhaseRotationValidationRun(
            run_id="bad-reference",
            emitter_index=2,
            reference_emitter_index=0,
            sample_rate_hz=48000,
            measurement_ids=tuple(f"bad-reference-measurement-{angle}" for angle in REQUIRED_ANGLES),
            reference_unchanged=True,
            conditions_confirmed_by_user=True,
            measurements=first.measurements,
        )


def test_validation_requires_explicit_reference_and_conditions_confirmation():
    first = _run("run-A", "timing-A")
    with pytest.raises(ValueError, match="confirmed unchanged"):
        PhaseRotationValidationRun(
            run_id="bad-confirmation",
            emitter_index=2,
            reference_emitter_index=1,
            sample_rate_hz=48000,
            measurement_ids=tuple(f"bad-confirm-measurement-{angle}" for angle in REQUIRED_ANGLES),
            reference_unchanged=False,
            conditions_confirmed_by_user=True,
            measurements=first.measurements,
        )


def test_direct_validated_model_cannot_use_provenance_string_as_evidence():
    frequency = np.geomspace(40.0, 16000.0, 24)
    with pytest.raises(ValueError, match="structured repeatability evidence"):
        PhaseRotationTransferModel(
            frequency_hz=frequency,
            angles_deg=REQUIRED_ANGLES,
            transfer=np.ones((61, len(frequency)), dtype=complex),
            validated=True,
            provenance="operator says it was tested",
        )

def test_validated_model_rejects_tampered_transfer_even_with_original_digest():
    first = _run("run-A", "fixed-right-cdt-ref")
    repeat = _run("run-B", "fixed-right-cdt-ref")
    model = validate_phase_rotation_hardware(first, repeat)
    tampered = model.transfer.copy()
    tampered[1, 3] *= 1.25

    with pytest.raises(ValueError, match="fingerprint"):
        PhaseRotationTransferModel(
            frequency_hz=model.frequency_hz,
            angles_deg=model.angles_deg,
            transfer=tampered,
            validated=True,
            provenance=model.provenance,
            validation_evidence=model.validation_evidence,
            source_model_sha256=model.source_model_sha256,
        )


def test_validated_model_frequency_subset_preserves_source_lineage():
    model = validate_phase_rotation_hardware(
        _run("run-A", "fixed-right-cdt-ref"),
        _run("run-B", "fixed-right-cdt-ref"),
    )
    mask = np.ones(len(model.frequency_hz), dtype=bool)
    mask[[0, -1]] = False
    subset = model.restrict_frequency(mask)

    assert subset.validated
    assert subset.source_model_sha256 == model.source_model_sha256
    np.testing.assert_array_equal(subset.frequency_hz, model.frequency_hz[mask])
    np.testing.assert_array_equal(subset.transfer, model.transfer[:, mask])
    assert subset.validation_evidence == model.validation_evidence


def test_validated_model_frequency_subset_rejects_tampering():
    model = validate_phase_rotation_hardware(
        _run("run-A", "fixed-right-cdt-ref"),
        _run("run-B", "fixed-right-cdt-ref"),
    )
    mask = np.ones(len(model.frequency_hz), dtype=bool)
    mask[[0, -1]] = False
    subset = model.restrict_frequency(mask)
    tampered = subset.transfer.copy()
    tampered[2, 4] *= 0.75

    with pytest.raises(ValueError, match="derived Phase Rotation transfer"):
        PhaseRotationTransferModel(
            frequency_hz=subset.frequency_hz,
            angles_deg=subset.angles_deg,
            transfer=tampered,
            validated=True,
            provenance=subset.provenance,
            validation_evidence=subset.validation_evidence,
            source_model_sha256=subset.source_model_sha256,
            _validation_source_model=model,
            _source_frequency_indices=subset._source_frequency_indices,
        )


def test_validated_model_frequency_subset_rejects_noncontiguous_mask():
    model = validate_phase_rotation_hardware(
        _run("run-A", "fixed-right-cdt-ref"),
        _run("run-B", "fixed-right-cdt-ref"),
    )
    mask = np.ones(len(model.frequency_hz), dtype=bool)
    mask[5] = False
    with pytest.raises(ValueError, match="contiguous bins"):
        model.restrict_frequency(mask)

def test_validation_run_binds_each_rew_id_to_its_rotation_measurement():
    valid = _run("run-A", "fixed-right-cdt-ref")
    mismatched = list(valid.measurements)
    item = mismatched[17]
    mismatched[17] = RotationMeasurement(
        angle_deg=item.angle_deg,
        frequency_hz=item.frequency_hz,
        magnitude_db=item.magnitude_db,
        phase_deg=item.phase_deg,
        timing_reference_id=item.timing_reference_id,
        measurement_id="different-rew-id",
    )
    with pytest.raises(ValueError, match="exact REW measurement ID"):
        PhaseRotationValidationRun(
            run_id=valid.run_id,
            emitter_index=valid.emitter_index,
            reference_emitter_index=valid.reference_emitter_index,
            sample_rate_hz=valid.sample_rate_hz,
            measurement_ids=valid.measurement_ids,
            reference_unchanged=True,
            conditions_confirmed_by_user=True,
            measurements=tuple(mismatched),
        )


def test_validation_run_rejects_rotation_measurements_without_rew_ids():
    valid = _run("run-A", "fixed-right-cdt-ref")
    missing = list(valid.measurements)
    item = missing[0]
    missing[0] = RotationMeasurement(
        angle_deg=item.angle_deg,
        frequency_hz=item.frequency_hz,
        magnitude_db=item.magnitude_db,
        phase_deg=item.phase_deg,
        timing_reference_id=item.timing_reference_id,
    )
    with pytest.raises(ValueError, match="exact REW measurement ID"):
        PhaseRotationValidationRun(
            run_id=valid.run_id,
            emitter_index=valid.emitter_index,
            reference_emitter_index=valid.reference_emitter_index,
            sample_rate_hz=valid.sample_rate_hz,
            measurement_ids=valid.measurement_ids,
            reference_unchanged=True,
            conditions_confirmed_by_user=True,
            measurements=tuple(missing),
        )



@pytest.mark.parametrize("magnitude_db", [-320.0, 320.0])
def test_hardware_validation_is_invariant_to_absolute_frf_scale(magnitude_db):
    first = _run("run-A", "fixed-right-cdt-ref", magnitude_db=magnitude_db)
    repeat = _run("run-B", "fixed-right-cdt-ref", magnitude_db=magnitude_db)
    model = validate_phase_rotation_hardware(first, repeat)
    assert model.validated
    extreme = model.transfer[15, 10]
    assert np.isfinite(extreme.real) and np.isfinite(extreme.imag)
    with np.errstate(over="ignore"):
        assert np.hypot(extreme.real, extreme.imag) == pytest.approx(
            10.0 ** (magnitude_db / 20.0), rel=1e-12
        )
    assert model.validation_evidence.max_complex_nrmse == pytest.approx(0.0)


def test_hardware_validation_rejects_baseline_bins_near_zero_relative_to_peak():
    first = _run(
        "run-A", "fixed-right-cdt-ref", baseline_notch_db=-300.0
    )
    repeat = _run(
        "run-B", "fixed-right-cdt-ref", baseline_notch_db=-300.0
    )
    with pytest.raises(ValueError, match="near-zero bins relative to its peak"):
        validate_phase_rotation_hardware(first, repeat)


def test_hardware_validation_rejects_relative_frf_underflow_to_zero():
    first = _run(
        "run-A", "fixed-right-cdt-ref",
        magnitude_db=3000.0, extreme_angle=6, extreme_magnitude_db=-5000.0,
    )
    repeat = _run(
        "run-B", "fixed-right-cdt-ref",
        magnitude_db=3000.0, extreme_angle=6, extreme_magnitude_db=-5000.0,
    )
    with pytest.raises(ValueError, match="underflowed non-zero bins to zero"):
        validate_phase_rotation_hardware(first, repeat)


def test_hardware_validation_uses_precision_safe_weights_for_adjacent_float_bins():
    frequency = np.array([100.0])
    for _ in range(23):
        frequency = np.append(frequency, np.nextafter(frequency[-1], np.inf))
    first = _run("run-A", "fixed-right-cdt-ref", frequency=frequency)
    repeat = _run("run-B", "fixed-right-cdt-ref", frequency=frequency)
    model = validate_phase_rotation_hardware(first, repeat)
    assert model.validated


def test_phase_rotation_validation_rejects_frequency_above_nyquist():
    frequency = np.geomspace(40.0, 25000.0, 24)
    with pytest.raises(ValueError, match="exceeds the Nyquist limit"):
        _run("run-A", "fixed-right-cdt-ref", frequency=frequency)


def test_phase_rotation_validation_accepts_frequency_at_nyquist():
    frequency = np.geomspace(40.0, 24000.0, 24)
    model = validate_phase_rotation_hardware(
        _run("run-A", "fixed-right-cdt-ref", frequency=frequency),
        _run("run-B", "fixed-right-cdt-ref", frequency=frequency),
    )
    assert model.validated



def test_hardware_repeatability_handles_finite_relative_components_with_overflowing_magnitude():
    def extreme_run(run_id):
        base = _run(run_id, "fixed-right-cdt-ref", magnitude_db=-28.0)
        measurements = list(base.measurements)
        source = measurements[15]  # 90-degree setting
        magnitude = source.magnitude_db.copy()
        phase = source.phase_deg.copy()
        magnitude[10] = 6140.0
        phase[10] = 45.0
        measurements[15] = RotationMeasurement(
            source.angle_deg, source.frequency_hz, magnitude, phase,
            source.timing_reference_id, source.measurement_id,
        )
        return PhaseRotationValidationRun(
            run_id=run_id, emitter_index=2, reference_emitter_index=1,
            sample_rate_hz=48000, measurement_ids=base.measurement_ids,
            reference_unchanged=True, conditions_confirmed_by_user=True,
            measurements=tuple(measurements),
        )

    model = validate_phase_rotation_hardware(
        extreme_run("extreme-A"), extreme_run("extreme-B")
    )
    assert model.validated
    extreme = model.transfer[15, 10]
    assert np.isfinite(extreme.real) and np.isfinite(extreme.imag)
    with np.errstate(over="ignore"):
        assert np.hypot(extreme.real, extreme.imag) == pytest.approx(1e307, rel=1e-12)
    assert model.validation_evidence.max_complex_nrmse == pytest.approx(0.0)
    assert model.validation_evidence.max_magnitude_delta_rms_db == pytest.approx(0.0)



def test_independent_validation_runs_require_disjoint_rew_measurement_ids():
    first = _run("run-A", "fixed-right-cdt-ref")
    repeat = _run("run-B", "fixed-right-cdt-ref")
    reused_measurements = tuple(
        RotationMeasurement(
            angle_deg=item.angle_deg,
            frequency_hz=item.frequency_hz,
            magnitude_db=item.magnitude_db,
            phase_deg=item.phase_deg,
            timing_reference_id=item.timing_reference_id,
            measurement_id=first.measurement_ids[index],
        )
        for index, item in enumerate(repeat.measurements)
    )
    reused_repeat = PhaseRotationValidationRun(
        run_id=repeat.run_id,
        emitter_index=repeat.emitter_index,
        reference_emitter_index=repeat.reference_emitter_index,
        sample_rate_hz=repeat.sample_rate_hz,
        measurement_ids=first.measurement_ids,
        reference_unchanged=True,
        conditions_confirmed_by_user=True,
        measurements=reused_measurements,
    )

    with pytest.raises(ValueError, match="disjoint REW measurement IDs"):
        validate_phase_rotation_hardware(first, reused_repeat)



def test_hardware_model_preserves_measured_360_degree_endpoint_separately():
    model = validate_phase_rotation_hardware(
        _run("run-A", "fixed-right-cdt-ref"),
        _run("run-B", "fixed-right-cdt-ref"),
    )

    zero = model.relative_response(0)
    full_turn = model.relative_response(360)

    np.testing.assert_array_equal(zero, np.ones_like(zero))
    assert np.max(np.abs(full_turn - zero)) > 0.1



def test_validation_run_rejects_timing_reference_reused_as_emitter_measurement():
    valid = _run("run-A", "fixed-right-cdt-ref")
    measurements = list(valid.measurements)
    source = measurements[0]
    measurements[0] = RotationMeasurement(
        angle_deg=source.angle_deg,
        frequency_hz=source.frequency_hz,
        magnitude_db=source.magnitude_db,
        phase_deg=source.phase_deg,
        timing_reference_id=valid.measurement_ids[0],
        measurement_id=source.measurement_id,
    )
    with pytest.raises(ValueError, match="timing-reference measurement ID must be distinct"):
        PhaseRotationValidationRun(
            run_id=valid.run_id,
            emitter_index=valid.emitter_index,
            reference_emitter_index=valid.reference_emitter_index,
            sample_rate_hz=valid.sample_rate_hz,
            measurement_ids=valid.measurement_ids,
            reference_unchanged=True,
            conditions_confirmed_by_user=True,
            measurements=tuple(measurements),
        )
