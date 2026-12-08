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


def test_invalid_frequency_grid_is_rejected():
    with pytest.raises(ValueError, match="frequency grid"):
        first_order_all_pass(np.array([100.0, 90.0]), 1000.0)
