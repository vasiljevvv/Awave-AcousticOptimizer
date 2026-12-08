import numpy as np
import pytest

from awave_acoustic_optimizer.phase_models import (
    AllPassSection,
    evaluate_all_pass_cascade,
    first_order_all_pass,
    second_order_all_pass,
)


def test_first_order_all_pass_has_unity_magnitude_and_minus_90_at_corner():
    f = np.array([100.0, 1000.0, 10000.0])
    h = first_order_all_pass(f, 1000.0)
    assert np.abs(h) == pytest.approx(np.ones(3), abs=1e-12)
    assert np.angle(h[1], deg=True) == pytest.approx(-90.0)


def test_second_order_all_pass_has_unity_magnitude_and_minus_180_at_center():
    f = np.array([100.0, 1000.0, 10000.0])
    h = second_order_all_pass(f, 1000.0, 0.707)
    assert np.abs(h) == pytest.approx(np.ones(3), abs=1e-12)
    assert abs(np.angle(h[1], deg=True)) == pytest.approx(180.0)


def test_all_pass_cascade_multiplies_candidate_sections():
    f = np.geomspace(20.0, 20000.0, 101)
    sections = (
        AllPassSection(order=1, center_hz=300.0),
        AllPassSection(order=2, center_hz=1200.0, q=0.707),
    )
    actual = evaluate_all_pass_cascade(f, sections)
    expected = (
        first_order_all_pass(f, 300.0)
        * second_order_all_pass(f, 1200.0, 0.707)
    )
    assert actual == pytest.approx(expected)
    assert np.abs(actual) == pytest.approx(np.ones(len(f)), abs=1e-12)


@pytest.mark.parametrize(
    "section",
    [
        {"order": 3, "center_hz": 1000.0},
        {"order": 1, "center_hz": 0.0},
        {"order": 1, "center_hz": 1000.0, "q": 0.7},
        {"order": 2, "center_hz": 1000.0},
        {"order": 2, "center_hz": 1000.0, "q": 0.0},
    ],
)
def test_invalid_all_pass_section_is_rejected(section):
    with pytest.raises((TypeError, ValueError)):
        AllPassSection(**section)


@pytest.mark.parametrize("function,args,expected", [
    (first_order_all_pass, (np.array([1e-308]), 1e308), 1.0 + 0.0j),
    (first_order_all_pass, (np.array([1e308]), 1e-308), -1.0 + 0.0j),
    (second_order_all_pass, (np.array([1e-308]), 1e308, 0.707), 1.0 + 0.0j),
    (second_order_all_pass, (np.array([1e308]), 1e-308, 0.707), 1.0 + 0.0j),
])
def test_all_pass_models_remain_finite_at_extreme_frequency_ratios(function, args, expected):
    result = function(*args)
    assert np.all(np.isfinite(result.real))
    assert np.all(np.isfinite(result.imag))
    assert result[0] == pytest.approx(expected, abs=1e-12)
    assert abs(result[0]) == pytest.approx(1.0, abs=1e-12)


def test_second_order_all_pass_matches_polynomial_on_both_sides_of_center():
    frequency = np.array([100.0, 500.0, 1000.0, 2000.0, 10000.0])
    center = 1000.0
    q = 0.707
    ratio = frequency / center
    x = 1j * ratio
    expected = (x * x - x / q + 1.0) / (x * x + x / q + 1.0)
    actual = second_order_all_pass(frequency, center, q)
    assert actual == pytest.approx(expected, abs=1e-12)
    assert np.angle(actual[-1], deg=True) > 0.0


def test_invalid_frequency_grid_is_rejected():
    with pytest.raises(ValueError, match="frequency grid"):
        first_order_all_pass(np.array([100.0, 90.0]), 1000.0)



@pytest.mark.parametrize("invalid", [
    np.array([True, False]),
    np.array([100.0 + 1j, 200.0 + 0j]),
    np.array(["100", "200"]),
])
def test_all_pass_models_reject_non_real_frequency_array_dtypes(invalid):
    with pytest.raises(TypeError, match="real numeric array"):
        first_order_all_pass(invalid, 1000.0)


@pytest.mark.parametrize("function,args", [
    (first_order_all_pass, (np.array([100.0, 200.0]), True)),
    (second_order_all_pass, (np.array([100.0, 200.0]), 1000.0, False)),
])
def test_all_pass_functions_reject_boolean_scalar_parameters(function, args):
    with pytest.raises(TypeError, match="real number"):
        function(*args)


def test_all_pass_section_normalizes_numpy_real_parameters():
    section = AllPassSection(2, np.int64(1000), np.float64(0.707))
    assert type(section.center_hz) is float
    assert type(section.q) is float


def test_all_pass_section_rejects_boolean_q():
    with pytest.raises(TypeError, match="real number"):
        AllPassSection(2, 1000.0, True)

@pytest.mark.parametrize("q", [np.nextafter(0.0, 1.0), 1e-300, 1e-12])
def test_second_order_all_pass_remains_finite_for_extremely_small_positive_q(q):
    frequency = np.array([500.0, 1000.0, 2000.0])
    result = second_order_all_pass(frequency, 1000.0, q)

    assert np.all(np.isfinite(result.real))
    assert np.all(np.isfinite(result.imag))
    assert np.abs(result) == pytest.approx(np.ones(3), abs=1e-12)
    assert result[1] == pytest.approx(-1.0 + 0.0j, abs=1e-12)
