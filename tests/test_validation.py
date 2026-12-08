import numpy as np
import pytest

from awave_acoustic_optimizer.models import FrequencyResponse
from awave_acoustic_optimizer.validation import (
    MeasurementEvidence,
    MeasurementValidationReport,
    SessionComparisonReport,
    ValidationIssue,
    ValidationPolicy,
    validate_measurement_set,
    compare_measurement_sessions,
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
    assert report.quality_status == "qualified"
    report.require_warning_free()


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




def test_sessions_with_matching_contract_are_comparable_but_not_certified_repeatable():
    reference = {0: evidence(0), 1: evidence(1)}
    candidate = {
        0: evidence(0, drift=0.001),
        1: evidence(1, drift=0.002),
    }
    # Measurement IDs must differ between sessions.
    candidate = {
        key: MeasurementEvidence(
            emitter_index=value.emitter_index,
            measurement_id=f"second-{key}",
            response=value.response,
            timing_reference_id=value.timing_reference_id,
            sample_rate_hz=value.sample_rate_hz,
            phase_rotation_deg=value.phase_rotation_deg,
            reference_drift_ms=value.reference_drift_ms,
            clipped=value.clipped,
        ) for key, value in candidate.items()
    }
    report = compare_measurement_sessions(reference, candidate)
    assert report.comparable
    assert report.compared_emitters == (0, 1)
    assert "session_comparability_is_not_repeatability" in {item.code for item in report.issues}


@pytest.mark.parametrize(("kwargs", "code"), [
    ({"timing": "ref-other"}, "session_timing_reference_mismatch"),
    ({"sample_rate": 44100}, "session_sample_rate_mismatch"),
    ({"rotation": 6}, "session_phase_rotation_mismatch"),
])
def test_sessions_reject_incompatible_acquisition_metadata(kwargs, code):
    reference = {0: evidence(0)}
    changed = evidence(0, **kwargs)
    candidate = {0: MeasurementEvidence(
        emitter_index=0, measurement_id="second-session-0", response=changed.response,
        timing_reference_id=changed.timing_reference_id,
        sample_rate_hz=changed.sample_rate_hz,
        phase_rotation_deg=changed.phase_rotation_deg,
    )}
    report = compare_measurement_sessions(reference, candidate)
    assert not report.comparable
    assert code in {item.code for item in report.errors}


def test_sessions_reject_grid_emitter_and_measurement_id_mismatches():
    reference = {0: evidence(0), 1: evidence(1)}
    altered_grid = np.geomspace(20.0, 20000.0, 24)
    altered_grid[8] *= 1.01
    candidate = {
        0: MeasurementEvidence(0, "second-0", evidence(0, grid=altered_grid).response,
                               "ref-A", 48000),
        1: MeasurementEvidence(1, "measurement-1", evidence(1).response,
                               "ref-A", 48000),
    }
    report = compare_measurement_sessions(reference, candidate)
    assert not report.comparable
    assert {item.code for item in report.errors} >= {
        "session_frequency_grid_mismatch", "session_measurement_id_collision"
    }
    missing = compare_measurement_sessions(reference, {0: candidate[0]})
    assert "session_emitter_set_mismatch" in {item.code for item in missing.errors}


def test_session_comparison_rejects_malformed_mapping_entries():
    with pytest.raises(ValueError, match="does not match emitter key"):
        compare_measurement_sessions({0: evidence(1)}, {0: evidence(0)})


def test_quality_status_distinguishes_blocked_and_warning_qualified_measurements():
    warning_report = validate_measurement_set(
        {0: evidence(0, clipped=None), 1: evidence(1, clipped=None)},
        required_emitters=(0, 1),
    )
    assert warning_report.valid
    assert warning_report.quality_status == "qualified_with_warnings"
    with pytest.raises(ValueError, match="not warning-free"):
        warning_report.require_warning_free()

    blocked_report = validate_measurement_set(
        {0: evidence(0, phase=False), 1: evidence(1)},
        required_emitters=(0, 1),
    )
    assert not blocked_report.valid
    assert blocked_report.quality_status == "blocked"


def test_session_quality_status_exposes_comparability_warning():
    reference = {0: evidence(0)}
    candidate = {0: MeasurementEvidence(
        0, "session-b-0", evidence(0).response, "ref-A", 48000
    )}
    report = compare_measurement_sessions(reference, candidate)
    assert report.comparable
    assert report.quality_status == "qualified_with_warnings"
    with pytest.raises(ValueError, match="not warning-free"):
        report.require_warning_free()



@pytest.mark.parametrize("sample_rate", [True, np.bool_(False), "48000", 48000 + 0j])
def test_measurement_evidence_rejects_non_real_sample_rate(sample_rate):
    with pytest.raises(ValueError, match="sample_rate_hz"):
        evidence(0, sample_rate=sample_rate)


def test_measurement_evidence_normalizes_numpy_real_acquisition_metadata():
    item = evidence(0, sample_rate=np.float32(48000.0), drift=np.float64(0.001))
    assert type(item.sample_rate_hz) is float
    assert type(item.reference_drift_ms) is float


@pytest.mark.parametrize("drift", [True, np.bool_(False), "0.001", 0.001 + 0j])
def test_measurement_evidence_rejects_non_real_reference_drift(drift):
    with pytest.raises(ValueError, match="reference_drift_ms"):
        evidence(0, drift=drift)


@pytest.mark.parametrize("coherence", [
    np.array([True] * 24),
    np.array([0.5 + 0j] * 24),
    np.array(["0.9"] * 24),
    np.array([object()] * 24, dtype=object),
])
def test_measurement_evidence_rejects_non_real_coherence_arrays(coherence):
    with pytest.raises(TypeError, match="real numeric array"):
        evidence(0, coherence=coherence)


def test_validation_policy_normalizes_numpy_real_thresholds():
    policy = ValidationPolicy(
        maximum_reference_drift_ms=np.float32(0.01),
        minimum_coherence=np.float64(0.8),
    )
    assert type(policy.maximum_reference_drift_ms) is float
    assert type(policy.minimum_coherence) is float


@pytest.mark.parametrize("kwargs", [
    {"maximum_reference_drift_ms": True},
    {"maximum_reference_drift_ms": "0.01"},
    {"maximum_reference_drift_ms": 0.01 + 0j},
    {"minimum_coherence": False},
    {"minimum_coherence": "0.8"},
    {"minimum_coherence": 0.8 + 0j},
])
def test_validation_policy_rejects_non_real_threshold_types(kwargs):
    with pytest.raises(ValueError):
        ValidationPolicy(**kwargs)



@pytest.mark.parametrize("mask", [
    np.array([0, 1, 1], dtype=int),
    np.array([0.0, 1.0, 1.0]),
    np.array([True, False, True], dtype=object),
])
def test_validation_report_rejects_non_boolean_common_mask(mask):
    with pytest.raises(TypeError, match="one-dimensional boolean array"):
        MeasurementValidationReport(
            required_emitters=(0, 1),
            valid=True,
            issues=(),
            common_frequency_band_hz=(100.0, 1000.0),
            common_valid_bin_count=3,
            common_timing_reference_id="external-ref",
            reference_drift_spread_ms=0.0,
            common_valid_mask=mask,
        )



def test_validation_report_normalizes_issue_and_required_emitter_sequences():
    issue_indices = [0, 1]
    issue = ValidationIssue("warning", "test_warning", "warning detail", issue_indices)
    issue_indices.clear()
    required = [0, 1]
    issues = [issue]
    report = MeasurementValidationReport(
        required_emitters=required,
        valid=True,
        issues=issues,
        common_frequency_band_hz=(100.0, 1000.0),
        common_valid_bin_count=3,
        common_timing_reference_id="external-ref",
        reference_drift_spread_ms=0.0,
        common_valid_mask=np.array([True, True, True]),
    )
    required.clear()
    issues.clear()
    assert report.required_emitters == (0, 1)
    assert report.issues == (issue,)
    assert issue.emitter_indices == (0, 1)
    assert not report.common_valid_mask.flags.writeable


@pytest.mark.parametrize("severity", ["info", "", None, []])
def test_validation_issue_rejects_unsupported_severity(severity):
    with pytest.raises((TypeError, ValueError)):
        ValidationIssue(severity, "code", "message")


def test_measurement_validation_report_rejects_inconsistent_valid_flag():
    issue = ValidationIssue("error", "blocked", "measurement is blocked")
    with pytest.raises(ValueError, match="valid flag"):
        MeasurementValidationReport(
            required_emitters=(0, 1),
            valid=True,
            issues=(issue,),
            common_frequency_band_hz=None,
            common_valid_bin_count=0,
            common_timing_reference_id=None,
            reference_drift_spread_ms=None,
        )


def test_validate_measurement_set_rejects_non_mapping_and_invalid_mapping_keys():
    with pytest.raises(TypeError, match="measurements must be a mapping"):
        validate_measurement_set([], required_emitters=(0, 1))
    with pytest.raises(ValueError, match="mapping keys"):
        validate_measurement_set(
            {True: evidence(1), 0: evidence(0)},
            required_emitters=(0, 1),
        )



@pytest.mark.parametrize("band", [
    (True, 1000.0),
    ("100", 1000.0),
    (1000.0, 100.0),
    (0.0, 100.0),
    (100.0, float("inf")),
    (100.0,),
])
def test_validation_report_rejects_invalid_common_frequency_band(band):
    with pytest.raises((TypeError, ValueError), match="common|frequency"):
        MeasurementValidationReport(
            required_emitters=(0, 1),
            valid=True,
            issues=(),
            common_frequency_band_hz=band,
            common_valid_bin_count=3,
            common_timing_reference_id="external-ref",
            reference_drift_spread_ms=0.0,
            common_valid_mask=np.array([True, True, True]),
        )


@pytest.mark.parametrize("drift", [True, "0.001", 0.001 + 0j, -0.001, float("nan")])
def test_validation_report_rejects_invalid_reference_drift_spread(drift):
    with pytest.raises(ValueError, match="reference_drift_spread_ms"):
        MeasurementValidationReport(
            required_emitters=(0, 1),
            valid=True,
            issues=(),
            common_frequency_band_hz=None,
            common_valid_bin_count=0,
            common_timing_reference_id="external-ref",
            reference_drift_spread_ms=drift,
        )


def test_validation_report_requires_band_and_mask_count_to_match():
    with pytest.raises(ValueError, match="frequency band"):
        MeasurementValidationReport(
            required_emitters=(0, 1),
            valid=True,
            issues=(),
            common_frequency_band_hz=None,
            common_valid_bin_count=2,
            common_timing_reference_id="external-ref",
            reference_drift_spread_ms=None,
        )
    with pytest.raises(ValueError, match="count must match"):
        MeasurementValidationReport(
            required_emitters=(0, 1),
            valid=True,
            issues=(),
            common_frequency_band_hz=(100.0, 1000.0),
            common_valid_bin_count=2,
            common_timing_reference_id="external-ref",
            reference_drift_spread_ms=None,
            common_valid_mask=np.array([True, True, True]),
        )


def test_validation_report_normalizes_real_band_and_drift_metadata():
    report = MeasurementValidationReport(
        required_emitters=(0, 1),
        valid=True,
        issues=(),
        common_frequency_band_hz=[np.float32(100.0), np.float64(1000.0)],
        common_valid_bin_count=3,
        common_timing_reference_id="external-ref",
        reference_drift_spread_ms=np.float32(0.001),
        common_valid_mask=np.array([True, True, True]),
    )
    assert report.common_frequency_band_hz == (100.0, 1000.0)
    assert all(type(value) is float for value in report.common_frequency_band_hz)
    assert type(report.reference_drift_spread_ms) is float


def test_session_comparison_report_normalizes_sequences_and_checks_status():
    emitters = [0, 1]
    issues = [ValidationIssue(
        "warning", "not_repeatability", "metadata does not prove repeatability"
    )]
    report = SessionComparisonReport(True, emitters, issues)
    emitters.clear()
    issues.clear()
    assert report.compared_emitters == (0, 1)
    assert len(report.issues) == 1
    assert report.quality_status == "qualified_with_warnings"


@pytest.mark.parametrize("kwargs", [
    {"comparable": 1, "compared_emitters": (0,), "issues": ()},
    {"comparable": True, "compared_emitters": (1, 0), "issues": ()},
    {"comparable": True, "compared_emitters": (0,), "issues": (
        ValidationIssue("error", "blocked", "comparison blocked"),
    )},
    {"comparable": False, "compared_emitters": (0,), "issues": ()},
])
def test_session_comparison_report_rejects_inconsistent_contract(kwargs):
    with pytest.raises((TypeError, ValueError)):
        SessionComparisonReport(**kwargs)



def test_measurement_validation_fails_closed_when_drift_spread_overflows_float64():
    report = validate_measurement_set(
        {
            0: evidence(0, drift=-1e308),
            1: evidence(1, drift=1e308),
        },
        required_emitters=(0, 1),
    )
    assert not report.valid
    assert report.reference_drift_spread_ms is None
    assert "reference_drift_spread_unrepresentable" in {
        issue.code for issue in report.errors
    }



@pytest.mark.parametrize("count,band,timing,mask", [
    (0, None, "external-ref", None),
    (3, (100.0, 1000.0), None, np.array([True, True, True])),
])
def test_validation_report_cannot_qualify_without_common_bins_and_timing_reference(
    count, band, timing, mask
):
    with pytest.raises(ValueError, match="requires common valid bins and a shared timing reference"):
        MeasurementValidationReport(
            required_emitters=(0, 1),
            valid=True,
            issues=(),
            common_frequency_band_hz=band,
            common_valid_bin_count=count,
            common_timing_reference_id=timing,
            reference_drift_spread_ms=None,
            common_valid_mask=mask,
        )


def test_comparable_session_report_requires_at_least_one_common_emitter():
    with pytest.raises(ValueError, match="at least one common emitter"):
        SessionComparisonReport(True, (), ())



def test_session_comparison_blocks_when_both_sessions_are_magnitude_only():
    reference = {0: evidence(0, phase=False)}
    candidate = {
        0: MeasurementEvidence(
            emitter_index=0,
            measurement_id="session-b-0",
            response=evidence(0, phase=False).response,
            timing_reference_id="ref-A",
            sample_rate_hz=48000,
        )
    }
    report = compare_measurement_sessions(reference, candidate)
    assert not report.comparable
    assert "session_phase_missing" in {issue.code for issue in report.errors}


def test_measurement_evidence_rejects_frequency_above_acquisition_nyquist():
    with pytest.raises(ValueError, match="exceeds the Nyquist limit"):
        evidence(0, sample_rate=48000, grid=np.geomspace(20.0, 25000.0, 24))


def test_measurement_evidence_accepts_exact_nyquist_endpoint():
    item = evidence(0, sample_rate=48000, grid=np.geomspace(20.0, 24000.0, 24))
    assert item.response.frequency_hz[-1] == pytest.approx(24000.0)
