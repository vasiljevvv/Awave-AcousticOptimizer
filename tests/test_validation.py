import numpy as np
import pytest

from awave_acoustic_optimizer.models import FrequencyResponse
from awave_acoustic_optimizer.validation import (
    MeasurementEvidence,
    ValidationPolicy,
    validate_measurement_set,
)


def evidence(index, *, phase=True, rotation=0, timing="ref-A", sample_rate=48000,
             drift=0.0, clipped=False, coherence=None, valid_mask=None, grid=None):
    f = np.geomspace(20.0, 20000.0, 24) if grid is None else np.asarray(grid, dtype=float)
    response = FrequencyResponse(
        f, np.zeros(len(f)), np.zeros(len(f)) if phase else None,
        source_name=f"emitter-{index}.txt",
    )
    return MeasurementEvidence(
        emitter_index=index,
        measurement_id=f"measurement-{index}",
        response=response,
        timing_reference_id=timing,
        sample_rate_hz=sample_rate,
        phase_rotation_deg=rotation,
        reference_drift_ms=drift,
        clipped=clipped,
        coherence=coherence,
        valid_mask=valid_mask,
    )


def test_valid_measurement_set_reports_common_band_and_drift():
    measurements = {0: evidence(0, drift=0.001), 1: evidence(1, drift=0.004)}
    report = validate_measurement_set(
        measurements, required_emitters=(0, 1),
        policy=ValidationPolicy(maximum_reference_drift_ms=0.01),
    )
    assert report.valid
    assert report.common_frequency_band_hz == pytest.approx((20.0, 20000.0))
    assert report.common_valid_bin_count == 24
    assert report.reference_drift_spread_ms == pytest.approx(0.003)
    assert report.common_timing_reference_id == "ref-A"
    assert report.common_valid_mask is not None
    assert np.all(report.common_valid_mask)
    assert not report.common_valid_mask.flags.writeable
    assert not report.errors


def test_missing_emitter_and_phase_are_hard_errors():
    measurements = {0: evidence(0, phase=False)}
    report = validate_measurement_set(measurements, required_emitters=(0, 1))
    assert not report.valid
    assert {issue.code for issue in report.errors} >= {"missing_measurement", "phase_missing"}


def test_mismatched_timing_reference_sample_rate_and_rotation_are_rejected():
    measurements = {
        0: evidence(0),
        1: evidence(1, timing="ref-B", sample_rate=44100, rotation=6),
    }
    report = validate_measurement_set(measurements, required_emitters=(0, 1))
    assert not report.valid
    assert {issue.code for issue in report.errors} >= {
        "timing_reference_mismatch", "sample_rate_mismatch", "nonzero_rotation_baseline"
    }


def test_frequency_grid_mismatch_is_not_silently_resampled():
    f = np.geomspace(20.0, 20000.0, 24)
    altered = f.copy()
    altered[10] *= 1.001
    report = validate_measurement_set(
        {0: evidence(0, grid=f), 1: evidence(1, grid=altered)},
        required_emitters=(0, 1),
    )
    assert not report.valid
    assert "frequency_grid_mismatch" in {issue.code for issue in report.errors}
    assert report.common_valid_bin_count == 0


def test_clipping_and_reference_drift_threshold_block_validation():
    report = validate_measurement_set(
        {0: evidence(0, clipped=True, drift=0.0),
         1: evidence(1, clipped=False, drift=0.2)},
        required_emitters=(0, 1),
        policy=ValidationPolicy(maximum_reference_drift_ms=0.05),
    )
    assert not report.valid
    assert {issue.code for issue in report.errors} >= {
        "clipping_detected", "reference_drift_exceeded"
    }


def test_coherence_and_valid_masks_define_common_valid_band():
    f = np.geomspace(20.0, 20000.0, 24)
    mask_a = np.ones(24, dtype=bool)
    mask_b = np.ones(24, dtype=bool)
    mask_a[:3] = False
    mask_b[-4:] = False
    coherence = np.full(24, 0.99)
    coherence[8:11] = 0.2
    report = validate_measurement_set(
        {
            0: evidence(0, coherence=coherence, valid_mask=mask_a),
            1: evidence(1, coherence=np.ones(24), valid_mask=mask_b),
        },
        required_emitters=(0, 1),
        policy=ValidationPolicy(minimum_common_bins=8, minimum_coherence=0.8),
    )
    assert report.valid
    assert report.common_valid_bin_count == 14
    assert report.common_frequency_band_hz[0] == pytest.approx(f[3])
    assert report.common_frequency_band_hz[1] == pytest.approx(f[19])


def test_requested_coherence_threshold_without_data_fails_closed():
    report = validate_measurement_set(
        {0: evidence(0), 1: evidence(1)},
        required_emitters=(0, 1),
        policy=ValidationPolicy(minimum_coherence=0.8),
    )
    assert not report.valid
    assert len([issue for issue in report.errors if issue.code == "coherence_unavailable"]) == 2


def test_require_valid_raises_with_actionable_diagnostic():
    report = validate_measurement_set({0: evidence(0)}, required_emitters=(0, 1))
    with pytest.raises(ValueError, match="measurement validation failed"):
        report.require_valid()


def test_evidence_and_policy_reject_invalid_metadata():
    f = np.geomspace(20.0, 20000.0, 24)
    response = FrequencyResponse(f, np.zeros(24), np.zeros(24))
    with pytest.raises(ValueError, match="timing_reference_id"):
        MeasurementEvidence(0, "m0", response, "", 48000)
    with pytest.raises(ValueError, match="coherence"):
        evidence(0, coherence=np.full(24, 1.1))
    with pytest.raises(ValueError, match="minimum_coherence"):
        ValidationPolicy(minimum_coherence=1.1)


@pytest.mark.parametrize("mask", [
    np.array([1.0] * 24),
    np.array([0, 1] * 12, dtype=int),
    np.array([np.nan] + [1.0] * 23),
])
def test_measurement_valid_mask_rejects_numeric_truthiness(mask):
    with pytest.raises(TypeError, match="boolean values"):
        evidence(0, valid_mask=mask)
