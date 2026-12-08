from __future__ import annotations

import pytest

from awave_acoustic_optimizer.models import (
    A10DBaseline,
    A10DEmitterState,
    A10DAcousticCrossoverSet,
    AcousticFilterEdge,
    DSPProfile,
    EmitterAcousticCrossover,
    EmitterAssignment,
)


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

def test_emitter_assignment_rejects_boolean_physical_index():
    with pytest.raises(ValueError, match="integer in range"):
        EmitterAssignment(True, "speaker", (2,))  # type: ignore[arg-type]


def test_emitter_assignment_rejects_boolean_channel_identifier():
    with pytest.raises(TypeError, match="entries must be integers"):
        EmitterAssignment(0, "speaker", (True,))  # type: ignore[arg-type]


def test_emitter_assignment_requires_name_and_freezes_channel_group():
    channels = [1]
    assignment = EmitterAssignment(0, " CDT left ", channels)
    channels.append(2)
    assert assignment.channel_group == (1,)
    assert isinstance(assignment.channel_group, tuple)
    with pytest.raises(ValueError, match="non-empty string"):
        EmitterAssignment(0, "  ", (1,))


def test_acoustic_crossover_set_validates_types_and_freezes_collection():
    entries = [
        EmitterAcousticCrossover(i, None, AcousticFilterEdge(100.0, 24.0))
        for i in range(7)
    ]
    config = A10DAcousticCrossoverSet(entries)
    entries.clear()
    assert len(config.emitters) == 7
    assert isinstance(config.emitters, tuple)
    with pytest.raises(TypeError, match="each emitter declaration"):
        A10DAcousticCrossoverSet([None] * 7)  # type: ignore[list-item]


def test_a10d_baseline_freezes_states_and_requires_boolean_confirmation():
    states = [A10DEmitterState(0.0, 0, 0) for _ in range(7)]
    baseline = A10DBaseline(states, user_confirmed=True)
    states.clear()
    assert baseline.complete
    assert isinstance(baseline.emitters, tuple)
    with pytest.raises(TypeError, match="user_confirmed must be a boolean"):
        A10DBaseline(tuple([None] * 7), user_confirmed=1)  # type: ignore[arg-type]


def test_a10d_baseline_rejects_invalid_collection_entry():
    with pytest.raises(TypeError, match="baseline entries"):
        A10DBaseline((None, None, None, None, None, None, object()))  # type: ignore[arg-type]
