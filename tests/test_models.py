from __future__ import annotations

import pytest

from awave_acoustic_optimizer.models import DSPProfile


def test_dsp_profile_requires_string_identifier():
    with pytest.raises(TypeError, match="profile_id must be a string"):
        DSPProfile(1, False)  # type: ignore[arg-type]


def test_dsp_profile_rejects_empty_identifier():
    with pytest.raises(ValueError, match="must not be empty"):
        DSPProfile("  ", False)


def test_dsp_profile_requires_boolean_phase_rotation_capability():
    with pytest.raises(TypeError, match="supports_phase_rotation must be a boolean"):
        DSPProfile("test", 1)  # type: ignore[arg-type]


def test_dsp_profile_freezes_phase_rotation_angles_as_tuple():
    angles = [0, 6, 12]
    profile = DSPProfile("test", True, angles)
    angles.append(18)
    assert profile.phase_rotation_angles_deg == (0, 6, 12)
    assert isinstance(profile.phase_rotation_angles_deg, tuple)


def test_dsp_profile_rejects_non_integer_phase_rotation_angles():
    with pytest.raises(ValueError, match="unique, sorted"):
        DSPProfile("test", True, (0, True))  # type: ignore[arg-type]


def test_dsp_profile_rejects_missing_or_non_iterable_angle_metadata():
    with pytest.raises(TypeError, match="must be an iterable"):
        DSPProfile("test", True, None)  # type: ignore[arg-type]


def test_dsp_profile_without_phase_rotation_rejects_angle_metadata():
    with pytest.raises(ValueError, match="cannot declare rotation angles"):
        DSPProfile("test", False, (0,))
