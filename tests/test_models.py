from __future__ import annotations

import numpy as np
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



@pytest.mark.parametrize("invalid", [True, False])
def test_a10d_emitter_state_rejects_boolean_delay(invalid):
    with pytest.raises(TypeError, match="delay must be a real number"):
        A10DEmitterState(invalid, 0, 0)


def test_a10d_emitter_state_rejects_numpy_boolean_delay():
    import numpy as np

    with pytest.raises(TypeError, match="delay must be a real number"):
        A10DEmitterState(np.bool_(True), 0, 0)


def test_a10d_emitter_state_normalizes_real_scalar_to_float():
    import numpy as np

    state = A10DEmitterState(np.float64(2.5), 180, 6)
    assert state.delay_ms == 2.5
    assert type(state.delay_ms) is float


@pytest.mark.parametrize("invalid", [True, False])
def test_acoustic_filter_edge_rejects_boolean_frequency_and_slope(invalid):
    with pytest.raises(TypeError, match="real number"):
        AcousticFilterEdge(invalid, 24.0)
    with pytest.raises(TypeError, match="real number"):
        AcousticFilterEdge(100.0, invalid)


def test_acoustic_filter_edge_normalizes_numpy_real_scalars():
    import numpy as np

    edge = AcousticFilterEdge(np.int64(400), np.float64(24.0))
    assert edge.frequency_hz == 400.0
    assert edge.slope_db_per_octave == 24.0
    assert type(edge.frequency_hz) is float
    assert type(edge.slope_db_per_octave) is float


def test_acoustic_filter_edge_rejects_non_finite_or_overflowing_real_values():
    with pytest.raises(ValueError, match="must be finite"):
        AcousticFilterEdge(float("inf"), 24.0)
    with pytest.raises(ValueError, match="must be finite"):
        AcousticFilterEdge(10 ** 10000, 24.0)



@pytest.mark.parametrize("invalid", [
    np.array([True, False, True]),
    np.array([1 + 0j, 2 + 0j, 3 + 0j]),
    np.array(["1", "2", "3"]),
])
@pytest.mark.parametrize("field", ["frequency", "magnitude", "phase"])
def test_frequency_response_rejects_non_real_numeric_array_dtypes(invalid, field):
    from awave_acoustic_optimizer.models import FrequencyResponse

    frequency = np.array([20.0, 40.0, 80.0])
    magnitude = np.array([70.0, 72.0, 74.0])
    phase = np.array([0.0, -90.0, -180.0])
    if field == "frequency":
        frequency = invalid
    elif field == "magnitude":
        magnitude = invalid
    else:
        phase = invalid
    with pytest.raises(TypeError, match="real numeric array"):
        FrequencyResponse(frequency, magnitude, phase)


@pytest.mark.parametrize("invalid", [
    np.array([True, False, True]),
    np.array([1 + 0j, 2 + 0j, 3 + 0j]),
    np.array(["0.1", "0.2", "0.3"]),
])
def test_impulse_response_rejects_non_real_numeric_amplitude_arrays(invalid):
    from awave_acoustic_optimizer.models import ImpulseResponse

    with pytest.raises(TypeError, match="real numeric array"):
        ImpulseResponse(0.0, 1 / 48000, 48000, invalid)


def test_response_models_accept_integer_arrays_and_store_float64():
    from awave_acoustic_optimizer.models import FrequencyResponse, ImpulseResponse

    response = FrequencyResponse(
        np.array([20, 40, 80], dtype=np.int64),
        np.array([70, 72, 74], dtype=np.int16),
        np.array([0, -90, -180], dtype=np.int32),
    )
    impulse = ImpulseResponse(0.0, 1 / 48000, 48000, np.array([0, 1, -1]))
    assert response.frequency_hz.dtype == np.float64
    assert response.magnitude_db.dtype == np.float64
    assert response.phase_deg.dtype == np.float64
    assert impulse.amplitude.dtype == np.float64



@pytest.mark.parametrize("field", ["start_time_s", "sample_interval_s", "sample_rate_hz"])
@pytest.mark.parametrize("invalid", [True, np.bool_(True), "1.0", 1 + 0j])
def test_impulse_response_rejects_non_real_scalar_time_metadata(field, invalid):
    from awave_acoustic_optimizer.models import ImpulseResponse

    metadata = {
        "start_time_s": 0.0,
        "sample_interval_s": 1 / 48000,
        "sample_rate_hz": 48000.0,
    }
    metadata[field] = invalid
    with pytest.raises(TypeError, match="real number"):
        ImpulseResponse(**metadata, amplitude=np.array([0.0, 1.0, 0.0]))


def test_impulse_response_normalizes_numpy_real_time_metadata():
    from awave_acoustic_optimizer.models import ImpulseResponse

    impulse = ImpulseResponse(
        np.float64(0.0),
        np.float64(1 / 48000),
        np.int64(48000),
        np.array([0.0, 1.0, 0.0]),
    )
    assert type(impulse.start_time_s) is float
    assert type(impulse.sample_interval_s) is float
    assert type(impulse.sample_rate_hz) is float



@pytest.mark.parametrize("field", ["source_name"])
@pytest.mark.parametrize("invalid", [None, 1, b"measurement"])
def test_frequency_response_rejects_non_string_source_metadata(field, invalid):
    from awave_acoustic_optimizer.models import FrequencyResponse

    with pytest.raises(TypeError, match="source_name must be a string"):
        FrequencyResponse(
            np.array([20.0, 40.0, 80.0]),
            np.array([70.0, 72.0, 74.0]),
            source_name=invalid,
        )


@pytest.mark.parametrize("field", ["timing_reference", "source_name"])
@pytest.mark.parametrize("invalid", [None, 1, b"reference"])
def test_impulse_response_rejects_non_string_provenance_metadata(field, invalid):
    from awave_acoustic_optimizer.models import ImpulseResponse

    metadata = {field: invalid}
    with pytest.raises(TypeError, match=f"{field} must be a string"):
        ImpulseResponse(
            0.0, 1 / 48000, 48000, np.array([0.0, 1.0, 0.0]), **metadata
        )


def test_impulse_response_rejects_millisecond_axis_overflow():
    from awave_acoustic_optimizer.models import ImpulseResponse

    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="millisecond time axis exceeds"):
            ImpulseResponse(
                0.0,
                1e306,
                1e-306,
                np.array([0.0, 1.0, 0.0]),
            )


def test_impulse_response_time_axis_is_finite_and_strictly_increasing():
    from awave_acoustic_optimizer.models import ImpulseResponse

    impulse = ImpulseResponse(
        -0.001, 1 / 48000, 48000, np.array([0.0, 1.0, 0.0])
    )
    axis = impulse.time_ms
    assert np.all(np.isfinite(axis))
    assert np.all(np.diff(axis) > 0.0)


def test_impulse_response_rejects_sample_clock_mismatch_above_one_ppm():
    from awave_acoustic_optimizer.models import ImpulseResponse

    with pytest.raises(ValueError, match="conflicts with sample rate"):
        ImpulseResponse(
            0.0, (1.0 / 48000.0) * 1.001, 48000.0,
            np.array([0.0, 1.0, 0.0]),
        )


def test_impulse_response_accepts_small_sample_clock_serialization_error():
    from awave_acoustic_optimizer.models import ImpulseResponse

    impulse = ImpulseResponse(
        0.0, (1.0 / 48000.0) * (1.0 + 5e-7), 48000.0,
        np.array([0.0, 1.0, 0.0]),
    )
    assert impulse.sample_interval_s == pytest.approx((1.0 / 48000.0) * (1.0 + 5e-7))

@pytest.mark.parametrize("cycles", [2.0 ** 30, -(2.0 ** 30)])
def test_frequency_response_accepts_phase_cycles_with_sub_001_degree_spacing(cycles):
    from awave_acoustic_optimizer.models import FrequencyResponse

    phase = np.array([cycles * 360.0 + 90.0] * 3)
    response = FrequencyResponse(
        np.array([100.0, 200.0, 400.0]),
        np.zeros(3),
        phase,
    )
    np.testing.assert_allclose(response.wrapped_phase_deg, 90.0, atol=0.01)


@pytest.mark.parametrize("cycles", [2.0 ** 40, -(2.0 ** 40)])
def test_frequency_response_rejects_phase_with_insufficient_modulo_precision(cycles):
    from awave_acoustic_optimizer.models import FrequencyResponse

    phase = np.array([cycles * 360.0 + 90.0] * 3)
    with pytest.raises(ValueError, match="phase precision is insufficient"):
        FrequencyResponse(
            np.array([100.0, 200.0, 400.0]),
            np.zeros(3),
            phase,
        )

