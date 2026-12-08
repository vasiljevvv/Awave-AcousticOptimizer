import numpy as np
import pytest

from awave_acoustic_optimizer.all_pass import A10DAllPassSetting, evaluate_a10d_all_pass
from awave_acoustic_optimizer.rbj_all_pass import (
    BiquadCoefficients, evaluate_rbj_all_pass, rbj_first_order_all_pass_coefficients,
    rbj_second_order_all_pass_coefficients,
)


def test_first_order_digital_all_pass_has_unity_magnitude_and_no_q():
    f = np.geomspace(20.0, 20000.0, 501)
    response = evaluate_a10d_all_pass(f, A10DAllPassSetting(1, 400.0), 48000)
    assert np.abs(response) == pytest.approx(np.ones_like(f), abs=1e-12)
    with pytest.raises(ValueError, match="does not have a Q"):
        A10DAllPassSetting(1, 400.0, 0.707)


def test_second_order_rbj_all_pass_has_unity_magnitude():
    f = np.geomspace(20.0, 20000.0, 501)
    response = evaluate_a10d_all_pass(f, A10DAllPassSetting(2, 400.0, 0.707), 48000)
    assert np.abs(response) == pytest.approx(np.ones_like(f), abs=1e-12)


def test_all_pass_invert_is_distinct_180_degree_polarity_factor():
    f = np.geomspace(20.0, 20000.0, 101)
    normal = evaluate_a10d_all_pass(f, A10DAllPassSetting(1, 400.0), 48000)
    inverted = evaluate_a10d_all_pass(f, A10DAllPassSetting(1, 400.0, invert=True), 48000)
    assert inverted == pytest.approx(-normal, abs=1e-12)


@pytest.mark.parametrize("setting", [
    A10DAllPassSetting(1, 500.0), A10DAllPassSetting(2, 500.0, 0.707),
])
def test_all_pass_response_is_finite(setting):
    response = evaluate_a10d_all_pass(np.geomspace(20.0, 20000.0, 501), setting, 48000)
    assert np.all(np.isfinite(response.real))
    assert np.all(np.isfinite(response.imag))


def test_invalid_controls_and_nyquist_are_rejected():
    with pytest.raises(ValueError, match="order"):
        A10DAllPassSetting(3, 500.0)
    with pytest.raises(ValueError, match="finite and positive"):
        A10DAllPassSetting(1, 0.0)
    with pytest.raises(ValueError, match="requires finite positive Q"):
        A10DAllPassSetting(2, 500.0)
    with pytest.raises(TypeError, match="boolean"):
        A10DAllPassSetting(1, 500.0, invert=1)
    with pytest.raises(ValueError, match="Nyquist"):
        evaluate_a10d_all_pass(np.array([100.0]), A10DAllPassSetting(1, 24000.0), 48000)


@pytest.mark.parametrize("order,q", [(1, None), (2, 0.707)])
def test_digital_candidate_is_sample_rate_dependent_and_unit_magnitude(order, q):
    f = np.geomspace(20.0, 10000.0, 301)
    first = evaluate_rbj_all_pass(
        f, order=order, frequency_hz_center=800.0, sample_rate_hz=48000, q=q
    )
    second = evaluate_rbj_all_pass(
        f, order=order, frequency_hz_center=800.0, sample_rate_hz=96000, q=q
    )
    assert np.abs(first) == pytest.approx(np.ones_like(f), abs=1e-12)
    assert np.abs(second) == pytest.approx(np.ones_like(f), abs=1e-12)
    assert not np.allclose(first, second, atol=1e-8)


def test_rbj_coefficients_are_normalized_and_all_pass_symmetric():
    c = rbj_second_order_all_pass_coefficients(1000.0, 0.707, 48000)
    assert c.b0 == pytest.approx(c.a2)
    assert c.b1 == pytest.approx(c.a1)
    assert c.b2 == pytest.approx(1.0)
    assert c.a2 == pytest.approx(c.b0)
    assert rbj_first_order_all_pass_coefficients(1000.0, 48000).b2 == 0.0


def test_frequency_grid_must_stay_below_nyquist():
    with pytest.raises(ValueError, match="below Nyquist"):
        evaluate_rbj_all_pass(
            np.array([100.0, 24000.0]), order=1,
            frequency_hz_center=1000.0, sample_rate_hz=48000,
        )



@pytest.mark.parametrize("invalid", [
    np.array([True, False]),
    np.array([100.0 + 1j, 200.0 + 0j]),
    np.array(["100", "200"]),
])
def test_rbj_all_pass_rejects_non_real_frequency_array_dtypes(invalid):
    with pytest.raises(TypeError, match="real numeric array"):
        evaluate_rbj_all_pass(
            invalid, order=1, frequency_hz_center=500.0, sample_rate_hz=48000.0
        )


def test_all_pass_settings_normalize_numpy_real_parameters():
    setting = A10DAllPassSetting(2, np.float32(500.0), np.float64(0.707))
    assert type(setting.frequency_hz) is float
    assert type(setting.q) is float


@pytest.mark.parametrize("invalid", [True, np.bool_(False), "500", 1 + 0j])
def test_all_pass_setting_rejects_non_real_frequency(invalid):
    with pytest.raises(TypeError, match="real number"):
        A10DAllPassSetting(1, invalid)


def test_rbj_coefficients_reject_non_finite_or_non_real_values():
    with pytest.raises(TypeError, match="real number"):
        BiquadCoefficients(True, 0.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        BiquadCoefficients(0.0, 0.0, float("inf"), 0.0, 0.0)


def test_rbj_design_accepts_numpy_real_scalar_parameters():
    coefficients = rbj_second_order_all_pass_coefficients(
        np.float32(1000.0), np.float64(0.707), np.int64(48000)
    )
    assert np.all(np.isfinite([
        coefficients.b0, coefficients.b1, coefficients.b2,
        coefficients.a1, coefficients.a2,
    ]))



def test_second_order_all_pass_tiny_positive_q_uses_finite_limit_coefficients():
    setting = A10DAllPassSetting(2, 1000.0, 1e-320)
    frequency = np.array([100.0, 1000.0, 10000.0])
    response = evaluate_a10d_all_pass(frequency, setting, 48000.0)

    assert np.all(np.isfinite(response.real))
    assert np.all(np.isfinite(response.imag))
    assert np.abs(response) == pytest.approx(np.ones_like(frequency), abs=1e-12)
    assert response == pytest.approx(-np.ones_like(response), abs=1e-12)


def test_second_order_all_pass_rejects_unresolvable_high_q_singularity():
    setting = A10DAllPassSetting(2, 1000.0, 1e308)
    with pytest.raises(ValueError, match="singular or not numerically representable"):
        evaluate_a10d_all_pass(np.array([1000.0]), setting, 48000.0)


def test_all_pass_setting_preference_is_canonical_and_type_checked():
    from awave_acoustic_optimizer.all_pass import all_pass_setting_preference

    settings = [
        A10DAllPassSetting(2, 1000.0, 0.707, invert=True),
        A10DAllPassSetting(1, 2000.0),
        A10DAllPassSetting(2, 1000.0, 0.5),
        A10DAllPassSetting(2, 500.0, 0.707),
    ]
    assert sorted(settings, key=all_pass_setting_preference) == [
        A10DAllPassSetting(1, 2000.0),
        A10DAllPassSetting(2, 500.0, 0.707),
        A10DAllPassSetting(2, 1000.0, 0.5),
        A10DAllPassSetting(2, 1000.0, 0.707, invert=True),
    ]
    with pytest.raises(TypeError, match="A10DAllPassSetting"):
        all_pass_setting_preference(object())
