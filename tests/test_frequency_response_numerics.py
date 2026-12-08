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
