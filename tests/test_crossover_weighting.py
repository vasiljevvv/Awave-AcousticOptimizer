import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import (
    _log_frequency_weights,
    crossover_weighted_log_frequency_weights,
)


def test_single_crossover_weighting_preserves_previous_gaussian_shape():
    f = np.geomspace(30.0, 20000.0, 501)
    anchor = 400.0
    multiplier = 8.0
    distance = np.log2(f / anchor)
    expected = _log_frequency_weights(f) * (
        1.0 + multiplier * np.exp(-0.5 * np.square(distance / 0.5))
    )
    expected /= np.sum(expected)
    actual = crossover_weighted_log_frequency_weights(f, (anchor,), multiplier=multiplier)
    np.testing.assert_allclose(actual, expected)


def test_multiple_crossover_weights_add_instead_of_multiplying():
    f = np.array([70.0, 100.0, 400.0, 800.0, 2000.0])
    anchors = (100.0, 400.0)
    multiplier = 8.0
    distances = [np.log2(f / anchor) for anchor in anchors]
    expected_factor = 1.0 + sum(
        multiplier * np.exp(-0.5 * np.square(distance / 0.5))
        for distance in distances
    )
    expected = _log_frequency_weights(f) * expected_factor
    expected /= np.sum(expected)
    actual = crossover_weighted_log_frequency_weights(
        f, anchors, multiplier=multiplier
    )
    np.testing.assert_allclose(actual, expected)


def test_duplicate_crossover_anchor_adds_one_declared_emphasis_each():
    f = np.geomspace(50.0, 1000.0, 101)
    once = crossover_weighted_log_frequency_weights(f, (250.0,))
    twice = crossover_weighted_log_frequency_weights(f, (250.0, 250.0))
    gaussian = np.exp(-0.5 * np.square(np.log2(f / 250.0) / 0.5))
    expected_twice = _log_frequency_weights(f) * (1.0 + 16.0 * gaussian)
    expected_twice /= np.sum(expected_twice)
    np.testing.assert_allclose(twice, expected_twice)


@pytest.mark.parametrize("anchors", [(0.0,), (-10.0,), (float("nan"),)])
def test_invalid_crossover_anchor_is_rejected(anchors):
    with pytest.raises(ValueError, match="finite and positive"):
        crossover_weighted_log_frequency_weights(np.array([100.0, 200.0, 400.0]), anchors)


def test_invalid_frequency_grid_and_sigma_are_rejected():
    with pytest.raises(ValueError, match="frequency grid"):
        crossover_weighted_log_frequency_weights(np.array([100.0, 100.0, 400.0]))
    with pytest.raises(ValueError, match="sigma"):
        crossover_weighted_log_frequency_weights(
            np.array([100.0, 200.0, 400.0]), (200.0,), sigma_octaves=0.0
        )
