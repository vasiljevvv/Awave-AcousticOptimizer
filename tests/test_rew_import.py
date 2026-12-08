import numpy as np
import pytest

from awave_acoustic_optimizer.models import A10DBaseline, A10DEmitterState, FrequencyResponse
from awave_acoustic_optimizer.rew_import import REWImportError, parse_rew_text


def test_import_three_column_rew_export():
    response = parse_rew_text(
        "# REW export\nFrequency(Hz) SPL(dB) Phase(degrees)\n"
        "20 72 -170\n40 75 -90\n80 78 0\n"
    )
    assert response.has_phase
    assert response.frequency_hz.tolist() == [20.0, 40.0, 80.0]
    assert response.complex_response.shape == (3,)


def test_import_magnitude_only_without_fabricating_phase():
    response = parse_rew_text("20 -3\n40 -2\n80 -1\n")
    assert not response.has_phase
    with pytest.raises(ValueError, match="no phase"):
        _ = response.complex_response


@pytest.mark.parametrize("payload", [
    "",
    "20 1\n40 2",
    "20 1\n40 2\n40 3",
    "0 1\n20 2\n40 3",
    "20 nan\n40 2\n80 3",
    "20 1 0 4\n40 2 0 5\n80 3 0 6",
])
def test_reject_invalid_or_ambiguous_data(payload):
    with pytest.raises(REWImportError):
        parse_rew_text(payload)


def test_response_arrays_are_immutable():
    response = FrequencyResponse(np.array([20, 40, 80]), np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        response.frequency_hz[0] = 30


def test_a10d_state_constraints_and_confirmation():
    state = A10DEmitterState(5.0, 0, 6)
    baseline = A10DBaseline((state,) * 7, user_confirmed=False)
    assert baseline.complete
    with pytest.raises(ValueError, match="confirmed"):
        baseline.require_usable()
    assert len(A10DBaseline((state,) * 7, user_confirmed=True).require_usable()) == 7


def test_subwoofer_is_one_physical_emitter():
    from awave_acoustic_optimizer.models import A10D_CHANNEL_GROUPS
    assert A10D_CHANNEL_GROUPS[6] == (7, 8)


@pytest.mark.parametrize("payload", [
    "20 1 0\n30 broken 0\n40 2 0\n80 3 0",
    "20 1 0\n30\n40 2 0\n80 3 0",
])
def test_reject_malformed_numeric_rows_instead_of_silently_skipping(payload):
    with pytest.raises(REWImportError, match="malformed numeric row|fewer than two columns"):
        parse_rew_text(payload)


@pytest.mark.parametrize("separator", [",", ";", " ", "\t"])
def test_import_rew_numeric_columns_with_supported_separators(separator):
    rows = separator.join(("20", "72", "-170")) + "\n" + separator.join(
        ("40", "75", "-90")
    ) + "\n" + separator.join(("80", "78", "0"))
    response = parse_rew_text(rows)
    assert response.has_phase
    assert response.frequency_hz.tolist() == [20.0, 40.0, 80.0]
    assert response.phase_deg.tolist() == [-170.0, -90.0, 0.0]


def test_import_linear_pressure_magnitude_with_explicit_unit():
    response = parse_rew_text(
        "20 1 0\n40 0.1 -90\n80 0.01 180",
        magnitude_unit="linear",
    )
    assert response.magnitude_db.tolist() == pytest.approx([0.0, -20.0, -40.0])
    assert response.has_phase


def test_import_rejects_non_positive_linear_pressure_magnitude():
    with pytest.raises(REWImportError, match="strictly positive pressure ratios"):
        parse_rew_text(
            "20 1 0\n40 0 -90\n80 0.01 180",
            magnitude_unit="linear",
        )


def test_import_magnitude_unit_must_be_explicitly_supported():
    with pytest.raises(REWImportError, match="magnitude_unit"):
        parse_rew_text("20 1\n40 2\n80 3", magnitude_unit="power")


def test_complex_frf_reconstruction_is_invariant_to_full_phase_turns():
    frequency = np.array([100.0, 200.0, 400.0])
    magnitude = np.array([-3.0, -6.0, -9.0])
    base = FrequencyResponse(frequency, magnitude, np.array([-180.0, 0.0, 90.0]))
    unwrapped = FrequencyResponse(
        frequency, magnitude, np.array([540.0, 720.0, 810.0])
    )
    assert np.allclose(base.complex_response, unwrapped.complex_response, atol=1e-14)


def test_complex_frf_reconstruction_rejects_unresolvable_phase_cycle_count():
    frequency = np.array([100.0, 200.0, 400.0])
    with pytest.raises(ValueError, match=r"2\^52 cycles"):
        FrequencyResponse(
            frequency, np.zeros(3), np.array([0.0, 360.0 * (2.0 ** 52), 0.0])
        )


def test_frequency_response_exposes_wrapped_and_unwrapped_phase_views():
    response = FrequencyResponse(
        np.array([100.0, 200.0, 400.0]),
        np.zeros(3),
        np.array([170.0, -170.0, -150.0]),
    )
    assert response.wrapped_phase_deg.tolist() == pytest.approx(
        [170.0, -170.0, -150.0]
    )
    assert response.unwrapped_phase_deg.tolist() == pytest.approx(
        [170.0, 190.0, 210.0]
    )
    assert not response.wrapped_phase_deg.flags.writeable
    assert not response.unwrapped_phase_deg.flags.writeable


def test_phase_views_reject_magnitude_only_response():
    response = FrequencyResponse(
        np.array([100.0, 200.0, 400.0]), np.zeros(3)
    )
    with pytest.raises(ValueError, match="no phase column"):
        _ = response.wrapped_phase_deg
    with pytest.raises(ValueError, match="no phase column"):
        _ = response.unwrapped_phase_deg
