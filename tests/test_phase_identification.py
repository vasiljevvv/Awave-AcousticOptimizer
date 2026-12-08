import numpy as np
import pytest

from awave_acoustic_optimizer.phase_identification import (
    RotationMeasurement,
    identify_phase_rotation,
    _log_frequency_weights,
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
    assert first.best_candidate.center_hz == pytest.approx(850.0, rel=0.005)
    assert first.best_candidate.complex_nrmse < 1e-5
    assert first.magnitude_deviation_rms_db < 1e-10
    assert report.preliminary_only
    assert not report.intermediate_angles_validated
    assert not report.recommendation_allowed


def test_identification_compares_zero_and_360_without_assuming_equivalence():
    f = np.geomspace(50.0, 12000.0, 100)
    items = [
        _measurement(0, f, np.ones_like(f, dtype=complex)),
        _measurement(90, f, first_order_all_pass(f, 500.0)),
        _measurement(360, f, np.full(f.shape, 0.8 + 0j, dtype=complex)),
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


def test_identification_is_invariant_to_nonuniform_log_frequency_sampling():
    f = np.geomspace(30.0, 18000.0, 240)
    # Densify only the upper octave: a plain sample mean would over-weight it.
    dense_upper = np.geomspace(9000.0, 18000.0, 400)
    f = np.unique(np.concatenate((f, dense_upper)))
    h = first_order_all_pass(f, 730.0)
    report = identify_phase_rotation([
        _measurement(0, f, np.ones_like(f, dtype=complex)),
        _measurement(90, f, h),
        _measurement(180, f, second_order_all_pass(f, 2400.0, 0.9)),
    ])
    fitted = next(item for item in report.diagnostics if item.angle_deg == 90)
    assert fitted.best_candidate.family == "first_order_all_pass"
    assert fitted.best_candidate.center_hz == pytest.approx(730.0, rel=0.005)


def test_near_zero_baseline_bins_are_rejected_as_ill_conditioned():
    f = np.geomspace(40.0, 16000.0, 40)
    baseline = np.ones_like(f, dtype=complex)
    baseline[17] = 1e-16 + 0j
    with pytest.raises(ValueError, match="near-zero"):
        identify_phase_rotation([
            _measurement(0, f, baseline),
            _measurement(90, f, first_order_all_pass(f, 850.0)),
            _measurement(180, f, second_order_all_pass(f, 1800.0, 0.8)),
        ])


def test_baseline_near_zero_guard_is_invariant_to_absolute_measurement_scale():
    frequency = np.geomspace(40.0, 16000.0, 32)
    scale = 1e-16
    baseline = _measurement(0, frequency, np.full(32, scale + 0j, dtype=complex))
    changed = _measurement(90, frequency, scale * first_order_all_pass(frequency, 850.0))
    other = _measurement(180, frequency, scale * second_order_all_pass(frequency, 1800.0, 0.8))
    report = identify_phase_rotation([baseline, changed, other])
    assert len(report.diagnostics) == 2


def test_baseline_near_zero_guard_is_relative_to_baseline_peak():
    frequency = np.geomspace(40.0, 16000.0, 32)
    baseline = np.ones(32, dtype=complex)
    baseline[12] = 1e-16 + 0j
    with pytest.raises(ValueError, match="near-zero bins relative to its peak"):
        identify_phase_rotation([
            _measurement(0, frequency, baseline),
            _measurement(90, frequency, first_order_all_pass(frequency, 850.0)),
            _measurement(180, frequency, second_order_all_pass(frequency, 1800.0, 0.8)),
        ])


@pytest.mark.parametrize("magnitude_db", [7000.0, -7000.0])
def test_rotation_measurement_rejects_unrepresentable_complex_magnitude(magnitude_db):
    frequency = np.geomspace(40.0, 16000.0, 30)
    with pytest.raises(ValueError, match="finite non-zero float64 complex-FRF range"):
        RotationMeasurement(
            0, frequency, np.full(len(frequency), magnitude_db),
            np.zeros(len(frequency)), "independent-ref",
        )



@pytest.mark.parametrize("invalid", [
    np.array([True] * 8),
    np.array([100.0 + 1j] * 8),
    np.array(["100"] * 8),
])
@pytest.mark.parametrize("field", ["frequency", "magnitude", "phase"])
def test_rotation_measurement_rejects_non_real_numeric_array_dtypes(invalid, field):
    frequency = np.geomspace(40.0, 16000.0, 8)
    magnitude = np.zeros(8)
    phase = np.zeros(8)
    if field == "frequency":
        frequency = invalid
    elif field == "magnitude":
        magnitude = invalid
    else:
        phase = invalid
    with pytest.raises(TypeError, match="real numeric array"):
        RotationMeasurement(0, frequency, magnitude, phase, "independent-ref")


@pytest.mark.parametrize("invalid_phase", [360.0 * (2.0 ** 52), -360.0 * (2.0 ** 52)])
def test_rotation_measurement_rejects_unresolvable_phase_cycle_count(invalid_phase):
    frequency = np.geomspace(40.0, 16000.0, 8)
    phase = np.zeros(8)
    phase[3] = invalid_phase
    with pytest.raises(ValueError, match="resolvable float64 cycle count"):
        RotationMeasurement(0, frequency, np.zeros(8), phase, "independent-ref")


@pytest.mark.parametrize("cycles", [2.0 ** 30, -(2.0 ** 30)])
def test_rotation_measurement_reduces_large_integer_phase_turns(cycles):
    frequency = np.geomspace(40.0, 16000.0, 8)
    phase = np.zeros(8)
    phase[3] = 360.0 * cycles
    measurement = RotationMeasurement(
        0, frequency, np.zeros(8), phase, "independent-ref"
    )
    expected = np.ones(8, dtype=np.complex128)
    assert measurement.complex_response == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("cycles", [2.0 ** 40, -(2.0 ** 40)])
def test_rotation_measurement_rejects_phase_with_insufficient_modulo_precision(cycles):
    frequency = np.geomspace(40.0, 16000.0, 8)
    phase = np.zeros(8)
    phase[3] = 360.0 * cycles
    with pytest.raises(ValueError, match="precision is insufficient"):
        RotationMeasurement(0, frequency, np.zeros(8), phase, "independent-ref")


def test_phase_candidate_fit_remains_finite_for_extreme_finite_transfer_magnitudes():
    frequency = np.geomspace(40.0, 16000.0, 12)
    baseline = _measurement(0, frequency, np.ones(len(frequency), dtype=complex))
    huge = np.full(len(frequency), 1e200 + 0j, dtype=complex)
    report = identify_phase_rotation([
        baseline,
        _measurement(90, frequency, huge),
        _measurement(180, frequency, huge * np.exp(1j * np.linspace(0.0, 1.0, len(frequency)))),
    ])
    for diagnostic in report.diagnostics:
        for fit in (diagnostic.best_candidate, diagnostic.alternative_candidate):
            assert np.isfinite(fit.complex_nrmse)
            assert np.isfinite(fit.phase_rmse_deg)
            assert np.isfinite(fit.magnitude_rmse_db)



@pytest.mark.parametrize("angle", [90, 360])
def test_identification_rejects_relative_frf_underflow_to_zero(angle):
    frequency = np.geomspace(40.0, 16000.0, 8)
    baseline = RotationMeasurement(
        0, frequency, np.full(8, 6000.0), np.zeros(8), "independent-ref"
    )
    ordinary = _measurement(180, frequency, np.ones(8, dtype=complex))
    tiny = RotationMeasurement(
        angle, frequency, np.full(8, -6400.0), np.zeros(8), "independent-ref"
    )
    measurements = [baseline, ordinary, tiny]
    with pytest.raises(ValueError, match="underflowed non-zero complex FRF bins to zero"):
        identify_phase_rotation(measurements)



@pytest.mark.parametrize("attenuation_db", [-320.0, -400.0, -600.0])
def test_identification_metrics_preserve_deep_relative_attenuation(attenuation_db):
    frequency = np.geomspace(40.0, 16000.0, 16)
    baseline = _measurement(0, frequency, np.ones(16, dtype=complex))
    quiet = _measurement(90, frequency, np.full(16, 10.0 ** (attenuation_db / 20.0), dtype=complex))
    other = _measurement(180, frequency, np.ones(16, dtype=complex))
    report = identify_phase_rotation([baseline, quiet, other])
    diagnostic = next(item for item in report.diagnostics if item.angle_deg == 90)
    assert diagnostic.magnitude_deviation_rms_db == pytest.approx(abs(attenuation_db), abs=1e-9)
    assert diagnostic.best_candidate.magnitude_rmse_db == pytest.approx(abs(attenuation_db), abs=1e-6)
    assert np.isfinite(diagnostic.best_candidate.complex_nrmse)
    if attenuation_db == -400.0:
        assert diagnostic.best_candidate.complex_nrmse > 1e18



def test_zero_to_360_comparison_preserves_deep_attenuation():
    frequency = np.geomspace(40.0, 16000.0, 16)
    baseline = _measurement(0, frequency, np.ones(16, dtype=complex))
    changed = _measurement(90, frequency, first_order_all_pass(frequency, 800.0))
    attenuated_360 = _measurement(
        360, frequency, np.full(16, 10.0 ** (-400.0 / 20.0), dtype=complex)
    )
    report = identify_phase_rotation([baseline, changed, attenuated_360])
    assert report.zero_to_360_magnitude_rms_db == pytest.approx(400.0, abs=1e-9)
    assert any("360-degree" in warning for warning in report.warnings)



def test_identification_rejects_unrepresentable_complex_nrmse():
    frequency = np.geomspace(40.0, 16000.0, 12)
    baseline = _measurement(0, frequency, np.full(12, 1e100 + 0j, dtype=complex))
    tiny = _measurement(90, frequency, np.full(12, 1e-209 + 0j, dtype=complex))
    other = _measurement(180, frequency, np.full(12, 1e100 + 0j, dtype=complex))
    with pytest.raises(ValueError, match="measured relative transfer cannot be normalized into finite float64 components"):
        identify_phase_rotation([baseline, tiny, other])


def test_phase_identification_rejects_boolean_and_text_tolerance():
    frequency = np.geomspace(40.0, 16000.0, 8)
    measurements = [
        _measurement(0, frequency, np.ones(8, dtype=complex)),
        _measurement(6, frequency, np.ones(8, dtype=complex)),
        _measurement(12, frequency, np.ones(8, dtype=complex)),
    ]
    with pytest.raises(ValueError, match="finite real number"):
        identify_phase_rotation(measurements, maximum_magnitude_deviation_rms_db=True)
    with pytest.raises(ValueError, match="finite real number"):
        identify_phase_rotation(measurements, maximum_magnitude_deviation_rms_db="0.5")



def test_phase_identification_log_quadrature_preserves_adjacent_float_bins():
    frequency = np.empty(8, dtype=np.float64)
    frequency[0] = 1000.0
    for index in range(1, len(frequency)):
        frequency[index] = np.nextafter(frequency[index - 1], np.inf)

    weights = _log_frequency_weights(frequency)

    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)
    assert np.sum(weights) == pytest.approx(1.0)



def test_candidate_fit_metrics_handle_finite_components_with_overflowing_complex_magnitude():
    from awave_acoustic_optimizer.phase_identification import _candidate_metrics, _fit_candidates

    frequency = np.geomspace(80.0, 16000.0, 100)
    measured = np.ones(100, dtype=complex)
    measured[0] = complex(1.7e308, 1.7e308)
    with np.errstate(over="ignore"):
        assert np.isinf(np.hypot(measured[0].real, measured[0].imag))
    weights = _log_frequency_weights(frequency)
    measured_rms = 1.7e308 * np.sqrt(np.sum(
        weights * np.square(np.hypot(
            (measured / 1.7e308).real, (measured / 1.7e308).imag
        ))
    ))
    metrics = _candidate_metrics(np.ones(100, dtype=complex), measured, weights, measured_rms)
    assert all(np.isfinite(value) for value in metrics)
    with pytest.raises(ValueError, match="loses a non-zero component"):
        _fit_candidates(frequency, measured, 90)



def test_candidate_search_ranking_uses_fixed_measured_rms_normalization():
    from awave_acoustic_optimizer.numeric import scale_complex_arrays
    from awave_acoustic_optimizer.phase_identification import _candidate_complex_nrmse

    measured = np.array([0.5 + 0j, 0.5 + 0j], dtype=np.complex128)
    candidate_a = np.array([1.0 + 0j, 0.0 + 1j], dtype=np.complex128)
    candidate_b = np.array([
        (1.0 + 1j) / np.sqrt(2.0),
        (1.0 + 1j) / np.sqrt(2.0),
    ], dtype=np.complex128)
    weights = np.array([0.5, 0.5], dtype=np.float64)
    measured_rms = 0.5

    # The former candidate-dependent normalization reverses the ranking:
    # candidate A has the smaller scaled residual despite a larger true NRMSE.
    legacy_scores = []
    for candidate in (candidate_a, candidate_b):
        _, (normalized_candidate, normalized_measured) = scale_complex_arrays(
            (candidate, measured), "test candidate responses"
        )
        residual = normalized_candidate - normalized_measured
        legacy_scores.append(float(np.sum(weights * np.square(np.abs(residual)))))
    assert legacy_scores[0] < legacy_scores[1]

    score_a = _candidate_complex_nrmse(candidate_a, measured, weights, measured_rms)
    score_b = _candidate_complex_nrmse(candidate_b, measured, weights, measured_rms)
    assert score_b < score_a
    assert score_a == pytest.approx(
        np.sqrt(np.sum(weights * np.square(np.abs(candidate_a - measured)))) / measured_rms
    )
    assert score_b == pytest.approx(
        np.sqrt(np.sum(weights * np.square(np.abs(candidate_b - measured)))) / measured_rms
    )
