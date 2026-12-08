import numpy as np
import pytest

from awave_acoustic_optimizer.phase_identification import (
    RotationMeasurement,
    identify_phase_rotation,
)
from awave_acoustic_optimizer.phase_models import first_order_all_pass, second_order_all_pass


def _measurement(angle, frequency, transfer, reference="independent-ref"):
    phase = np.angle(transfer, deg=True)
    magnitude = 20.0 * np.log10(np.abs(transfer))
    return RotationMeasurement(angle, frequency, magnitude, phase, reference)


def test_identification_fits_synthetic_first_order_candidate():
    f = np.geomspace(40.0, 16000.0, 180)
    baseline = _measurement(0, f, np.ones_like(f, dtype=complex))
    changed = _measurement(90, f, first_order_all_pass(f, 850.0))
    report = identify_phase_rotation([baseline, changed, _measurement(180, f, second_order_all_pass(f, 1800.0, 0.8))])
    first = next(item for item in report.diagnostics if item.angle_deg == 90)
    assert first.best_candidate.family == "first_order_all_pass"
    assert first.best_candidate.center_hz == pytest.approx(850.0, rel=0.12)
    assert first.magnitude_deviation_rms_db < 1e-10
    assert report.preliminary_only
    assert not report.intermediate_angles_validated
    assert not report.recommendation_allowed


def test_identification_compares_zero_and_360_without_assuming_equivalence():
    f = np.geomspace(50.0, 12000.0, 100)
    items = [
        _measurement(0, f, np.ones_like(f, dtype=complex)),
        _measurement(90, f, first_order_all_pass(f, 500.0)),
        _measurement(360, f, np.full_like(f, 0.8 + 0j)),
    ]
    report = identify_phase_rotation(items)
    assert report.zero_to_360_magnitude_rms_db == pytest.approx(abs(20 * np.log10(0.8)))
    assert report.zero_to_360_phase_rms_deg == pytest.approx(0.0)
    assert any("360-degree" in warning for warning in report.warnings)


def test_rejects_missing_zero_baseline_and_duplicate_angles():
    f = np.geomspace(50.0, 12000.0, 30)
    a = _measurement(6, f, np.ones_like(f, dtype=complex))
    b = _measurement(12, f, np.ones_like(f, dtype=complex))
    with pytest.raises(ValueError, match="0-degree baseline"):
        identify_phase_rotation([a, b, _measurement(18, f, np.ones_like(f, dtype=complex))])
    with pytest.raises(ValueError, match="unique"):
        identify_phase_rotation([_measurement(0, f, np.ones_like(f, dtype=complex)), a, a])


def test_rejects_mismatched_timing_reference_or_frequency_grid():
    f = np.geomspace(50.0, 12000.0, 30)
    baseline = _measurement(0, f, np.ones_like(f, dtype=complex))
    other_ref = _measurement(90, f, np.ones_like(f, dtype=complex), "different-ref")
    other_grid = _measurement(180, f * 1.001, np.ones_like(f, dtype=complex))
    with pytest.raises(ValueError, match="timing reference"):
        identify_phase_rotation([baseline, other_ref, _measurement(180, f, np.ones_like(f, dtype=complex))])
    with pytest.raises(ValueError, match="identical frequency grid"):
        identify_phase_rotation([baseline, _measurement(90, f, np.ones_like(f, dtype=complex)), other_grid])


def test_rejects_invalid_measurement_and_tolerance():
    f = np.geomspace(50.0, 12000.0, 30)
    with pytest.raises(ValueError, match="6-degree"):
        RotationMeasurement(91, f, np.zeros_like(f), np.zeros_like(f), "ref")
    baseline = _measurement(0, f, np.ones_like(f, dtype=complex))
    with pytest.raises(ValueError, match="threshold"):
        identify_phase_rotation([baseline, _measurement(6, f, np.ones_like(f, dtype=complex)),
                                 _measurement(12, f, np.ones_like(f, dtype=complex))],
                                maximum_magnitude_deviation_rms_db=-1)
