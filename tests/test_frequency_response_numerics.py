import numpy as np
import pytest

from awave_acoustic_optimizer.models import FrequencyResponse


def test_frequency_response_rejects_magnitudes_that_overflow_linear_pressure():
    with pytest.raises(ValueError, match="float64 complex-FRF range"):
        FrequencyResponse(
            np.array([100.0, 200.0, 400.0]),
            np.array([0.0, 7000.0, 0.0]),
            np.zeros(3),
        )


def test_frequency_response_rejects_magnitudes_that_underflow_linear_pressure():
    with pytest.raises(ValueError, match="float64 complex-FRF range"):
        FrequencyResponse(
            np.array([100.0, 200.0, 400.0]),
            np.array([0.0, -7000.0, 0.0]),
            np.zeros(3),
        )


@pytest.mark.parametrize("level_db", [-600.0, -300.0, 0.0, 300.0, 600.0])
def test_frequency_response_keeps_wide_finite_magnitude_range(level_db):
    response = FrequencyResponse(
        np.array([100.0, 200.0, 400.0]),
        np.full(3, level_db),
        np.array([0.0, 45.0, 90.0]),
    )
    complex_response = response.complex_response
    assert np.all(np.isfinite(complex_response.real))
    assert np.all(np.isfinite(complex_response.imag))
    assert np.all(np.abs(complex_response) > 0.0)


from awave_acoustic_optimizer.frf_interpolation import interpolate_complex_response


def test_complex_interpolation_preserves_wrapped_phase_continuity():
    source_f = np.array([100.0, 200.0, 400.0])
    source = FrequencyResponse(source_f, np.zeros(3), np.array([170.0, -170.0, -150.0]))
    target = np.array([100.0, 141.421356237, 200.0, 282.842712475, 400.0])
    result = interpolate_complex_response(source, target)
    assert result.frequency_hz.tolist() == pytest.approx(target.tolist())
    assert result.complex_response[0] == pytest.approx(source.complex_response[0])
    assert result.complex_response[2] == pytest.approx(source.complex_response[1])
    assert result.complex_response[-1] == pytest.approx(source.complex_response[-1])
    assert np.all(np.isfinite(result.complex_response))


def test_complex_interpolation_preserves_adjacent_float64_frequency_bins():
    first = 1.0e16
    second = np.nextafter(first, np.inf)
    third = np.nextafter(second, np.inf)
    frequency = np.array([first, second, third])
    assert np.all(np.diff(np.log(frequency)) == 0.0)

    source = FrequencyResponse(
        frequency,
        np.array([-3.0, 0.0, 6.0]),
        np.array([15.0, 95.0, 175.0]),
    )
    result = interpolate_complex_response(source, frequency.copy())

    np.testing.assert_allclose(result.complex_response, source.complex_response, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(result.magnitude_db, source.magnitude_db, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(result.phase_deg, source.wrapped_phase_deg, rtol=0.0, atol=1e-12)


def test_complex_interpolation_rejects_extrapolation_and_bad_grid():
    source = FrequencyResponse(np.array([100.0, 200.0, 400.0]), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="does not extrapolate"):
        interpolate_complex_response(source, np.array([50.0, 100.0, 200.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        interpolate_complex_response(source, np.array([100.0, 200.0, 150.0]))


def test_complex_interpolation_rejects_ill_conditioned_complex_null():
    source = FrequencyResponse(
        np.array([100.0, 200.0, 400.0]), np.zeros(3), np.array([0.0, 180.0, 180.0])
    )
    with pytest.raises(ValueError, match="response null"):
        interpolate_complex_response(source, np.array([100.0, 141.421356237, 200.0]))


def test_complex_interpolation_requires_phase_and_valid_threshold():
    magnitude_only = FrequencyResponse(np.array([100.0, 200.0, 400.0]), np.zeros(3))
    with pytest.raises(ValueError, match="requires phase"):
        interpolate_complex_response(magnitude_only, np.array([100.0, 200.0, 400.0]))
    source = FrequencyResponse(np.array([100.0, 200.0, 400.0]), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="minimum_relative_amplitude"):
        interpolate_complex_response(source, np.array([100.0, 200.0, 400.0]), minimum_relative_amplitude=1.0)



@pytest.mark.parametrize("target", [
    [True, 200.0, 400.0],
    [100.0 + 1j, 200.0, 400.0],
    [100.0, "200", 400.0],
])
def test_complex_interpolation_rejects_non_real_target_grid_types(target):
    source = FrequencyResponse(
        np.array([100.0, 200.0, 400.0]), np.zeros(3), np.zeros(3)
    )
    with pytest.raises(ValueError, match="real numeric array"):
        interpolate_complex_response(source, target)


@pytest.mark.parametrize("threshold", [True, "0.1", 0.1 + 0j, np.bool_(False)])
def test_complex_interpolation_rejects_non_real_threshold_types(threshold):
    source = FrequencyResponse(
        np.array([100.0, 200.0, 400.0]), np.zeros(3), np.zeros(3)
    )
    with pytest.raises(ValueError, match="minimum_relative_amplitude"):
        interpolate_complex_response(
            source,
            np.array([100.0, 200.0, 400.0]),
            minimum_relative_amplitude=threshold,
        )


def test_complex_interpolation_accepts_numpy_real_threshold_and_grid():
    source = FrequencyResponse(
        np.array([100.0, 200.0, 400.0]), np.zeros(3), np.zeros(3)
    )
    result = interpolate_complex_response(
        source,
        np.array([100, 200, 400], dtype=np.int64),
        minimum_relative_amplitude=np.float32(1e-8),
    )
    np.testing.assert_allclose(result.complex_response, source.complex_response)
