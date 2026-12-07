import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import optimize_pair
from awave_acoustic_optimizer.models import FrequencyResponse


def response(freq, phase):
    return FrequencyResponse(
        np.asarray(freq, dtype=float),
        np.zeros(len(freq)),
        np.asarray(phase, dtype=float),
    )


def test_pair_optimizer_finds_known_phase_offset():
    f = np.geomspace(100, 1000, 31)
    ref = response(f, np.zeros(len(f)))
    target = response(f, np.full(len(f), -60.0))
    result = optimize_pair(ref, target, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]))
    assert result.delay_correction_ms == 0.0
    assert result.polarity_deg == 0
    assert result.phase_rotation_deg == 60
    assert result.score == pytest.approx(1.0)
    assert result.phase_model_verified is False
    assert result.evaluated_candidates == 3 * 60


def test_pair_optimizer_rejects_magnitude_only():
    f = np.array([100.0, 200.0, 400.0])
    ref = FrequencyResponse(f, np.zeros(3))
    target = FrequencyResponse(f, np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="contain phase"):
        optimize_pair(ref, target, delay_candidates_ms=np.array([0.0]))


def test_pair_optimizer_rejects_mismatched_frequency_grid():
    a = response([100, 200, 400], [0, 0, 0])
    b = response([100, 201, 400], [0, 0, 0])
    with pytest.raises(ValueError, match="same frequency grid"):
        optimize_pair(a, b, delay_candidates_ms=np.array([0.0]))


def test_pair_optimizer_requires_zero_candidate():
    a = response([100, 200, 400], [0, 0, 0])
    b = response([100, 200, 400], [0, 0, 0])
    with pytest.raises(ValueError, match="include zero"):
        optimize_pair(a, b, delay_candidates_ms=np.array([0.1, 0.2]))
