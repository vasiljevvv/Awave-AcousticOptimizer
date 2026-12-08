import base64
import struct

import numpy as np
import pytest

from awave_acoustic_optimizer.models import ImpulseResponse
from awave_acoustic_optimizer.rew_api import impulse_response_from_api


def _encoded(values):
    return base64.b64encode(b"".join(struct.pack(">f", value) for value in values)).decode("ascii")


def test_decode_rew_impulse_response_preserves_samples_and_timebase():
    payload = {
        "startTime": -0.001,
        "timeStep": 1 / 48000,
        "sampleRate": 48000,
        "response": _encoded([0.0, 0.25, 1.0, -0.5]),
        "timingRef": "Acoustic reference",
    }
    result = impulse_response_from_api(payload, source_name="REW:test")
    assert result.start_time_s == pytest.approx(-0.001)
    assert result.sample_rate_hz == 48000
    assert result.timing_reference == "Acoustic reference"
    np.testing.assert_allclose(result.amplitude, [0.0, 0.25, 1.0, -0.5])
    np.testing.assert_allclose(result.time_ms, [-1.0, -1.0 + 1000 / 48000,
                                                -1.0 + 2000 / 48000,
                                                -1.0 + 3000 / 48000])
    assert not result.amplitude.flags.writeable


def test_impulse_response_rejects_inconsistent_sample_interval():
    with pytest.raises(ValueError, match="conflicts with sample rate"):
        ImpulseResponse(
            start_time_s=0.0, sample_interval_s=1 / 44100,
            sample_rate_hz=48000, amplitude=np.array([0.0, 1.0, 0.0]),
        )


def test_rew_impulse_response_requires_valid_float_samples():
    with pytest.raises(ValueError):
        impulse_response_from_api({
            "startTime": 0.0, "timeStep": 1 / 48000, "sampleRate": 48000,
            "response": _encoded([0.0, float("nan"), 1.0]),
        })
