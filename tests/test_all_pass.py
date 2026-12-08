import numpy as np
import pytest

from awave_acoustic_optimizer.all_pass import (
    A10DAllPassSetting,
    evaluate_a10d_all_pass,
)


def test_first_order_all_pass_has_unity_magnitude_and_no_q():
    f = np.geomspace(20.0, 20000.0, 501)
    response = evaluate_a10d_all_pass(f, A10DAllPassSetting(1, 400.0))
    assert np.abs(response) == pytest.approx(np.ones_like(f), abs=1e-12)
    with pytest.raises(ValueError, match="does not have a Q"):
        A10DAllPassSetting(1, 400.0, 0.707)


def test_second_order_all_pass_has_unity_magnitude_for_candidate_model():
    f = np.geomspace(20.0, 20000.0, 501)
    response = evaluate_a10d_all_pass(f, A10DAllPassSetting(2, 400.0, 0.707))
    assert np.abs(response) == pytest.approx(np.ones_like(f), abs=1e-12)


def test_all_pass_invert_is_distinct_180_degree_polarity_factor():
    f = np.geomspace(20.0, 20000.0, 101)
    normal = evaluate_a10d_all_pass(f, A10DAllPassSetting(1, 400.0))
    inverted = evaluate_a10d_all_pass(f, A10DAllPassSetting(1, 400.0, invert=True))
    assert inverted == pytest.approx(-normal, abs=1e-12)


@pytest.mark.parametrize(
    "setting",
    [
        A10DAllPassSetting(1, 500.0),
        A10DAllPassSetting(2, 500.0, 0.707),
    ],
)
def test_all_pass_response_is_finite(setting):
    f = np.geomspace(20.0, 20000.0, 501)
    response = evaluate_a10d_all_pass(f, setting)
    assert np.all(np.isfinite(response.real))
    assert np.all(np.isfinite(response.imag))


def test_invalid_all_pass_controls_are_rejected():
    with pytest.raises(ValueError, match="order"):
        A10DAllPassSetting(3, 500.0)
    with pytest.raises(ValueError, match="finite and positive"):
        A10DAllPassSetting(1, 0.0)
    with pytest.raises(ValueError, match="requires finite positive Q"):
        A10DAllPassSetting(2, 500.0)
    with pytest.raises(TypeError, match="boolean"):
        A10DAllPassSetting(1, 500.0, invert=1)
