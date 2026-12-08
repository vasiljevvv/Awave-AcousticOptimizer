import numpy as np
import pytest

from awave_acoustic_optimizer.models import (
    A10DAcousticCrossoverSet,
    AcousticFilterEdge,
    EmitterAcousticCrossover,
    FrequencyResponse,
)
from awave_acoustic_optimizer.workflow import (
    AlignmentProgress,
    CrossoverPair,
    STAGED_ALIGNMENT_PLAN,
    declared_crossover_hint_hz,
    find_measured_acoustic_junction,
    stage_crossover_junctions,
    validate_stage_measurements,
)


def make_response(freq, magnitude, phase=None):
    return FrequencyResponse(
        np.asarray(freq, dtype=float),
        np.asarray(magnitude, dtype=float),
        None if phase is None else np.asarray(phase, dtype=float),
    )


@pytest.mark.parametrize("low,high", [
    (True, 0), (0, False), (-1, 0), (0, 7), (0, 0), (1.0, 2),
])
def test_crossover_pair_rejects_invalid_physical_emitter_indices(low, high):
    with pytest.raises(ValueError):
        CrossoverPair(low, high)


@pytest.mark.parametrize("field,invalid", [
    ("hint_frequency_hz", True),
    ("hint_frequency_hz", "400"),
    ("hint_frequency_hz", 400.0 + 0j),
    ("search_half_width_octaves", False),
    ("search_half_width_octaves", "1"),
    ("search_half_width_octaves", 1.0 + 0j),
])
def test_measured_junction_rejects_non_real_search_parameters(field, invalid):
    frequency = np.array([100.0, 200.0, 400.0])
    low = make_response(frequency, [6.0, 0.0, -6.0], np.zeros(3))
    high = make_response(frequency, [-6.0, 0.0, 6.0], np.zeros(3))
    kwargs = {"hint_frequency_hz": 200.0, "search_half_width_octaves": 1.0}
    kwargs[field] = invalid
    with pytest.raises(ValueError, match="finite real"):
        find_measured_acoustic_junction(low, high, **kwargs)


def test_declared_crossover_geometric_mean_avoids_product_overflow_and_underflow():
    low_edge = AcousticFilterEdge(1e308, 24.0)
    high_edge = AcousticFilterEdge(1e308, 24.0)
    emitters = tuple(
        EmitterAcousticCrossover(
            i,
            high_pass=high_edge if i == 0 else None,
            low_pass=low_edge if i == 2 else None,
        )
        for i in range(7)
    )
    hint = declared_crossover_hint_hz(
        A10DAcousticCrossoverSet(emitters), CrossoverPair(2, 0)
    )
    assert hint == pytest.approx(1e308)


def test_plan_has_six_approved_stages_in_order():
    assert [stage.stage_id for stage in STAGED_ALIGNMENT_PLAN] == [
        "cdt_pair", "r6_pair", "front_joint", "sub_front", "rear_pair", "rear_fill"
    ]
    assert STAGED_ALIGNMENT_PLAN[2].required_emitters == (0, 1, 2, 3)
    assert STAGED_ALIGNMENT_PLAN[3].required_emitters == (0, 1, 2, 3, 6)
    assert STAGED_ALIGNMENT_PLAN[5].fixed_emitters == (0, 1, 2, 3, 6)


def test_progress_blocks_skipping_and_is_immutable():
    progress = AlignmentProgress()
    assert progress.can_start("cdt_pair")
    assert not progress.can_start("front_joint")
    with pytest.raises(ValueError, match="blocked"):
        progress.mark_completed("front_joint")

    progress = progress.mark_completed("cdt_pair")
    progress = progress.mark_completed("r6_pair")
    assert progress.can_start("front_joint")
    assert progress.completed_stage_ids == frozenset({"cdt_pair", "r6_pair"})


def test_stage_measurements_require_phase_and_common_grid():
    f = np.array([100.0, 200.0, 400.0])
    responses = {0: make_response(f, [0, 0, 0]), 1: make_response(f, [0, 0, 0])}
    with pytest.raises(ValueError, match="contain phase"):
        validate_stage_measurements("cdt_pair", responses)

    responses = {0: make_response(f, [0, 0, 0], [0, 0, 0]),
                 1: make_response([100, 201, 400], [0, 0, 0], [0, 0, 0])}
    with pytest.raises(ValueError, match="same REW frequency grid"):
        validate_stage_measurements("cdt_pair", responses)


def test_measured_junction_is_interpolated_and_not_assumed_from_hint():
    f = np.geomspace(100.0, 1600.0, 101)
    low = make_response(f, -20.0 * np.log2(f / 400.0), np.zeros(101))
    high = make_response(f, 20.0 * np.log2(f / 400.0), np.zeros(101))
    junction = find_measured_acoustic_junction(
        low, high, hint_frequency_hz=500.0, search_half_width_octaves=1.0
    )
    assert junction is not None
    assert junction.frequency_hz == pytest.approx(400.0, rel=0.01)
    assert junction.frequency_hz != pytest.approx(500.0, rel=0.01)
    assert junction.low_band_level_db == pytest.approx(junction.high_band_level_db)


def test_measured_junction_preserves_frequency_indices_after_stable_crossing_ratio():
    frequency = np.array([100.0, 200.0, 400.0, 800.0, 1600.0])
    low = make_response(frequency, -20.0 * np.log2(frequency / 300.0), np.zeros(5))
    high = make_response(frequency, 20.0 * np.log2(frequency / 300.0), np.zeros(5))
    junction = find_measured_acoustic_junction(
        low, high, hint_frequency_hz=320.0, search_half_width_octaves=1.0
    )
    assert junction is not None
    assert junction.frequency_hz == pytest.approx(300.0)
    assert junction.bracket_frequency_hz == pytest.approx((200.0, 400.0))


def test_measured_junction_offset_belongs_to_nearest_selected_crossing():
    frequency = np.array([100.0, 200.0, 400.0, 800.0, 1600.0])
    difference = np.array([-1.0, 1.0, -1.0, 1.0, -1.0])
    low = make_response(frequency, difference / 2.0, np.zeros(5))
    high = make_response(frequency, -difference / 2.0, np.zeros(5))

    hint = 300.0
    junction = find_measured_acoustic_junction(
        low, high, hint_frequency_hz=hint, search_half_width_octaves=2.0
    )

    assert junction is not None
    assert junction.frequency_hz == pytest.approx(np.sqrt(200.0 * 400.0))
    assert junction.hint_offset_octaves == pytest.approx(
        np.log2(junction.frequency_hz / hint)
    )
    assert junction.hint_offset_octaves < 0.0


def test_no_measured_intersection_returns_none():
    f = np.geomspace(100.0, 1600.0, 50)
    low = make_response(f, np.zeros(50), np.zeros(50))
    high = make_response(f, np.full(50, -6.0), np.zeros(50))
    assert find_measured_acoustic_junction(low, high, hint_frequency_hz=400.0) is None


def test_crossover_hint_uses_both_declared_acoustic_edges():
    edge_lpf = AcousticFilterEdge(350.0, 24.0)
    edge_hpf = AcousticFilterEdge(450.0, 24.0)
    emitters = tuple(
        EmitterAcousticCrossover(
            i,
            high_pass=edge_hpf if i == 0 else None,
            low_pass=edge_lpf if i == 2 else None,
        )
        for i in range(7)
    )
    config = A10DAcousticCrossoverSet(emitters)
    hint = declared_crossover_hint_hz(config, CrossoverPair(2, 0))
    assert hint == pytest.approx(np.sqrt(350.0 * 450.0))


def test_stage_junctions_resolve_both_front_sides():
    f = np.geomspace(100.0, 1600.0, 101)
    responses = {
        i: make_response(f, np.zeros(101), np.zeros(101))
        for i in range(7)
    }
    # Crossings at 400 Hz for both left and right acoustic junctions.
    responses[0] = make_response(f, 6 - 20 * np.log2(f / 400), np.zeros(101))
    responses[1] = make_response(f, 6 - 20 * np.log2(f / 400), np.zeros(101))
    responses[2] = make_response(f, -6 + 20 * np.log2(f / 400), np.zeros(101))
    responses[3] = make_response(f, -6 + 20 * np.log2(f / 400), np.zeros(101))

    lpf = AcousticFilterEdge(400, 24)
    hpf = AcousticFilterEdge(400, 24)
    config = A10DAcousticCrossoverSet(tuple(
        EmitterAcousticCrossover(
            i,
            high_pass=hpf if i in (0, 1) else None,
            low_pass=lpf if i in (2, 3, 6) else None,
        )
        for i in range(7)
    ))
    results = stage_crossover_junctions("front_joint", responses, config)
    assert len(results) == 2
    assert all(value is not None for value in results.values())


def test_measured_junction_does_not_invent_crossing_from_underflowed_same_sign_product():
    frequency = np.array([100.0, 200.0, 400.0, 800.0])
    low = make_response(frequency, [1e-200, 2e-200, 3e-200, 4e-200],
                        np.zeros(4))
    high = make_response(frequency, np.zeros(4), np.zeros(4))
    assert find_measured_acoustic_junction(
        low, high, hint_frequency_hz=200.0, search_half_width_octaves=1.0
    ) is None


def test_measured_junction_uses_log_distance_without_frequency_window_overflow():
    frequency = np.geomspace(100.0, 800.0, 20)
    low = make_response(frequency, np.linspace(10.0, -10.0, 20), np.zeros(20))
    high = make_response(frequency, np.zeros(20), np.zeros(20))
    junction = find_measured_acoustic_junction(
        low, high, hint_frequency_hz=200.0, search_half_width_octaves=1e6
    )
    assert junction is not None
    assert junction.frequency_hz == pytest.approx(np.sqrt(100.0 * 800.0), rel=0.1)


def test_measured_junction_rejects_non_unique_coincident_curve_interval():
    frequency = np.geomspace(100.0, 1600.0, 40)
    response = np.linspace(-12.0, 3.0, len(frequency))
    low = make_response(frequency, response, np.zeros(len(frequency)))
    high = make_response(frequency, response, np.zeros(len(frequency)))
    assert find_measured_acoustic_junction(
        low, high, hint_frequency_hz=400.0
    ) is None


@pytest.mark.parametrize("invalid", [
    "cdt_pair", b"cdt_pair", {"cdt_pair": True}, [""],
    ["cdt_pair", 1], ["unknown_stage"], None,
])
def test_alignment_progress_rejects_invalid_stage_id_collections(invalid):
    with pytest.raises((TypeError, ValueError)):
        AlignmentProgress(invalid)


def test_alignment_progress_normalizes_mutable_iterables_to_frozenset():
    source = ["cdt_pair"]
    progress = AlignmentProgress(source)
    source.append("r6_pair")
    assert progress.completed_stage_ids == frozenset({"cdt_pair"})
    assert isinstance(progress.completed_stage_ids, frozenset)


def test_completed_stage_cannot_be_started_or_completed_twice():
    progress = AlignmentProgress().mark_completed("cdt_pair")
    assert not progress.can_start("cdt_pair")
    with pytest.raises(ValueError, match="already been completed"):
        progress.mark_completed("cdt_pair")


def test_stage_can_start_only_once_dependencies_are_satisfied_and_it_is_pending():
    progress = AlignmentProgress()
    assert progress.can_start("cdt_pair")
    assert not progress.can_start("r6_pair")
    progress = progress.mark_completed("cdt_pair")
    assert progress.can_start("r6_pair")
    assert not progress.can_start("front_joint")
    progress = progress.mark_completed("r6_pair")
    assert progress.can_start("front_joint")



def test_measured_junction_interpolation_preserves_adjacent_float_frequency_steps():
    frequency = np.empty(4, dtype=np.float64)
    frequency[0] = 1000.0
    for index in range(1, len(frequency)):
        frequency[index] = np.nextafter(frequency[index - 1], np.inf)
    low = make_response(frequency, [3.0, -1.0, -1.0, -1.0], np.zeros(4))
    high = make_response(frequency, np.zeros(4), np.zeros(4))

    junction = find_measured_acoustic_junction(
        low, high, hint_frequency_hz=frequency[1], search_half_width_octaves=1.0
    )

    assert junction is not None
    assert junction.frequency_hz == frequency[1]
    assert junction.bracket_frequency_hz == pytest.approx((frequency[0], frequency[1]))


def test_measured_junction_fails_closed_when_db_difference_overflows():
    frequency = np.array([100.0, 200.0, 400.0])
    low = make_response(frequency, [1e308, -1e308, -1e308], np.zeros(3))
    high = make_response(frequency, [-1e308, 1e308, 1e308], np.zeros(3))

    with pytest.raises(ValueError, match="magnitude difference is outside"):
        find_measured_acoustic_junction(
            low, high, hint_frequency_hz=200.0, search_half_width_octaves=1.0
        )



def test_measured_junction_offset_preserves_adjacent_float_frequency_spacing():
    from awave_acoustic_optimizer.models import FrequencyResponse
    from awave_acoustic_optimizer.workflow import find_measured_acoustic_junction

    frequency = np.empty(9, dtype=np.float64)
    frequency[0] = 1e16
    for index in range(1, len(frequency)):
        frequency[index] = np.nextafter(frequency[index - 1], np.inf)

    low = FrequencyResponse(
        frequency, np.array([1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    )
    high = FrequencyResponse(
        frequency, np.array([-1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    )
    junction = find_measured_acoustic_junction(
        low, high, hint_frequency_hz=float(frequency[0]),
        search_half_width_octaves=1e-12,
    )

    assert junction is not None
    assert junction.hint_offset_octaves > 0.0
    assert junction.hint_offset_octaves == pytest.approx(
        np.log1p((junction.frequency_hz - frequency[0]) / frequency[0])
        / np.log(2.0),
        rel=1e-12,
    )
