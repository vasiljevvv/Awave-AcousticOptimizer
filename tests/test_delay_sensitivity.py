import numpy as np
import pytest

from awave_acoustic_optimizer.delay_sensitivity import analyze_delay_band_sensitivity


def test_band_sensitivity_tie_break_cannot_chain_below_global_maximum(monkeypatch):
    import math
    import awave_acoustic_optimizer.delay_sensitivity as sensitivity

    frequency = np.geomspace(80.0, 16000.0, 9)
    target_phase = math.acos(2.0 * (0.8 - 1.8e-12) - 1.0)
    phases = {-2.0: math.acos(2.0 * 0.8 - 1.0),
              -1.0: math.acos(2.0 * (0.8 - 0.9e-12) - 1.0), 0.0: target_phase}
    monkeypatch.setattr(sensitivity, "delay_phase_transfer",
        lambda f, delay: np.full(len(f), np.exp(1j * (phases[delay] - target_phase))))
    result = sensitivity._best_delay(frequency, np.ones(9, complex),
        np.full(9, np.exp(1j * target_phase)), np.array([-2.0, -1.0, 0.0]))
    assert result == -1.0


def test_band_sensitivity_keeps_global_crossover_anchor_in_each_subband(monkeypatch):
    import awave_acoustic_optimizer.delay_sensitivity as sensitivity

    frequency = np.geomspace(80.0, 16000.0, 601)
    reference = np.ones(len(frequency), dtype=complex)
    target = np.exp(2j * np.pi * frequency * 0.75 / 1000.0)
    original = sensitivity.crossover_weighted_log_frequency_weights
    calls = []
    def recording_weights(f, anchors=(), **kwargs):
        calls.append((float(f[0]), float(f[-1]), tuple(anchors), kwargs))
        return original(f, anchors, **kwargs)
    monkeypatch.setattr(sensitivity, "crossover_weighted_log_frequency_weights", recording_weights)
    sensitivity.analyze_delay_band_sensitivity(frequency, reference, target,
        np.arange(0.0, 1.501, 0.125), crossover_priority_hz=12000.0,
        crossover_priority_multiplier=24.0)
    assert len(calls) == 4
    assert all(call[2] == (12000.0,) for call in calls)
    assert any(call[1] < 12000.0 and call[3].get("allow_outside_support") is True
               for call in calls)


def test_band_sensitivity_recovers_same_delay_across_broadband_support():
    frequency = np.geomspace(80.0, 16000.0, 601)
    true_delay = 0.75
    reference = np.ones(len(frequency), dtype=complex)
    target = np.exp(2j * np.pi * frequency * true_delay / 1000.0)
    candidates = np.arange(0.0, 1.501, 0.125)

    result = analyze_delay_band_sensitivity(
        frequency, reference, target, candidates
    )

    assert result.full_band_delay_ms == pytest.approx(true_delay)
    assert result.low_band_delay_ms == pytest.approx(true_delay)
    assert result.middle_band_delay_ms == pytest.approx(true_delay)
    assert result.high_band_delay_ms == pytest.approx(true_delay)
    assert result.spread_ms == pytest.approx(0.0)


def test_band_sensitivity_uses_same_positive_delay_tie_break_as_pair_optimizer():
    frequency = np.geomspace(490.0, 510.0, 9)
    reference = np.ones(9, dtype=complex)
    target = np.full(9, 1j, dtype=complex)
    result = analyze_delay_band_sensitivity(
        frequency, reference, target, np.array([-0.5, 0.0, 0.5])
    )
    assert result.full_band_delay_ms == pytest.approx(0.5)
    assert result.low_band_delay_ms == pytest.approx(0.5)
    assert result.middle_band_delay_ms == pytest.approx(0.5)
    assert result.high_band_delay_ms == pytest.approx(0.5)


def test_band_sensitivity_exposes_different_low_and_high_band_optima():
    frequency = np.geomspace(80.0, 16000.0, 601)
    reference = np.ones(len(frequency), dtype=complex)
    low_delay = 0.5
    high_delay = 1.0
    log_f = np.log2(frequency)
    split = (log_f[0] + log_f[-1]) / 2.0
    delay = np.where(log_f < split, low_delay, high_delay)
    target = np.exp(2j * np.pi * frequency * delay / 1000.0)
    candidates = np.arange(0.0, 1.501, 0.125)

    result = analyze_delay_band_sensitivity(
        frequency, reference, target, candidates
    )

    assert result.low_band_delay_ms == pytest.approx(low_delay)
    assert result.high_band_delay_ms == pytest.approx(high_delay)
    assert result.spread_ms >= 0.375


@pytest.mark.parametrize(
    "frequency,reference,target,delays",
    [
        (np.geomspace(100, 1000, 8), np.ones(8), np.ones(8), [0.0]),
        (np.geomspace(100, 1000, 9), np.ones(8), np.ones(8), [0.0]),
        (np.geomspace(100, 1000, 9), np.ones(9), np.ones(9), [-1.0, 1.0]),
    ],
)
def test_band_sensitivity_rejects_invalid_inputs(frequency, reference, target, delays):
    with pytest.raises(ValueError):
        analyze_delay_band_sensitivity(frequency, reference, target, delays)


@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_band_sensitivity_is_invariant_to_extreme_common_frf_scale(scale):
    frequency, reference, target, candidates = (
        np.geomspace(80.0, 16000.0, 601),
        np.ones(601, dtype=complex),
        np.exp(2j * np.pi * np.geomspace(80.0, 16000.0, 601) * 0.75 / 1000.0),
        np.arange(0.0, 1.501, 0.125),
    )
    result = analyze_delay_band_sensitivity(
        frequency, reference * scale, target * scale, candidates
    )
    assert result.full_band_delay_ms == pytest.approx(0.75)


def test_band_sensitivity_rejects_unresolvable_delay_phase_advance():
    frequency = np.geomspace(1e15, 2e15, 9)
    reference = np.ones(9, dtype=complex)
    target = np.ones(9, dtype=complex)
    with pytest.raises(ValueError, match="unresolvable float64 phase advance"):
        analyze_delay_band_sensitivity(
            frequency, reference, target, np.array([0.0, 10000.0])
        )


def test_band_sensitivity_requires_zero_not_merely_near_zero_candidate():
    frequency = np.geomspace(80.0, 16000.0, 601)
    reference = np.ones(601, dtype=complex)
    target = np.ones(601, dtype=complex)
    with pytest.raises(ValueError, match="include zero"):
        analyze_delay_band_sensitivity(
            frequency, reference, target, np.array([1e-9, 0.25, 0.5])
        )


def test_band_sensitivity_rejects_sub_picosecond_nonzero_baseline_candidate():
    frequency = np.geomspace(80.0, 16000.0, 601)
    reference = np.ones(601, dtype=complex)
    target = np.ones(601, dtype=complex)
    with pytest.raises(ValueError, match="include zero"):
        analyze_delay_band_sensitivity(
            frequency, reference, target, np.array([1e-13, 0.25, 0.5])
        )


def test_band_sensitivity_requires_search_interval_not_single_zero_candidate():
    frequency = np.geomspace(80.0, 16000.0, 601)
    reference = np.ones(601, dtype=complex)
    target = np.ones(601, dtype=complex)
    with pytest.raises(ValueError, match="finite, increasing and include zero"):
        analyze_delay_band_sensitivity(
            frequency, reference, target, np.array([0.0])
        )


@pytest.mark.parametrize("frequency,delays", [
    (np.array([False] * 9), np.array([0.0, 1.0])),
    (np.geomspace(80.0, 16000.0, 9), np.array([False, True])),
    (np.geomspace(80.0, 16000.0, 9).astype(complex) * (1+1j), np.array([0.0, 1.0])),
    (np.geomspace(80.0, 16000.0, 9), np.array([0.0+1j, 1.0+1j])),
])
def test_band_sensitivity_rejects_non_real_frequency_or_delay_arrays(frequency, delays):
    reference = np.ones(len(frequency), dtype=complex)
    target = np.ones(len(frequency), dtype=complex)
    with pytest.raises(ValueError, match="real numeric"):
        analyze_delay_band_sensitivity(frequency, reference, target, delays)


@pytest.mark.parametrize("field", ["frequency", "delays", "reference", "target"])
def test_band_sensitivity_rejects_mixed_boolean_numeric_arrays(field):
    frequency = np.geomspace(80.0, 16000.0, 9)
    reference = np.ones(9, dtype=complex)
    target = np.ones(9, dtype=complex)
    delays = np.array([0.0, 1.0])
    if field == "frequency":
        frequency = [True, *frequency[1:]]
    elif field == "delays":
        delays = [False, 1.0]
    elif field == "reference":
        reference = [True, *reference[1:]]
    else:
        target = [True, *target[1:]]
    with pytest.raises(ValueError, match="real numeric"):
        analyze_delay_band_sensitivity(frequency, reference, target, delays)


def test_log_frequency_weights_preserve_narrow_representable_spacing():
    from awave_acoustic_optimizer.delay_sensitivity import _log_trapezoid_weights

    frequency = 1e12 + np.arange(9, dtype=float) * 0.000244140625
    assert np.all(np.diff(frequency) > 0.0)
    weights = _log_trapezoid_weights(frequency)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)


def test_log_frequency_bands_are_disjoint_and_assign_boundaries_upward():
    from awave_acoustic_optimizer.delay_sensitivity import _log_frequency_band_slices

    frequency = np.geomspace(100.0, 6400.0, 9)
    bands, edges = _log_frequency_band_slices(frequency)
    indices = [list(range(band.start, band.stop)) for band in bands]
    assert [len(item) for item in indices] == [3, 3, 3]
    assert indices == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    assert edges == pytest.approx((np.sqrt(frequency[2] * frequency[3]), np.sqrt(frequency[5] * frequency[6])))


def test_log_frequency_band_edges_remain_finite_near_float_max():
    from awave_acoustic_optimizer.delay_sensitivity import _log_frequency_band_slices

    frequency = np.geomspace(1.0e308, 1.7e308, 9)
    bands, edges = _log_frequency_band_slices(frequency)
    assert [band.stop - band.start for band in bands] == [3, 3, 3]
    assert all(np.isfinite(edge) for edge in edges)
    assert frequency[0] < edges[0] < edges[1] < frequency[-1]


def test_full_band_sensitivity_uses_pair_crossover_objective():
    from awave_acoustic_optimizer.alignment import optimize_pair
    from awave_acoustic_optimizer.models import FrequencyResponse

    frequency = np.geomspace(100.0, 10000.0, 301)
    phase_delay = np.where(frequency < 1000.0, 0.5, 1.0)
    target_phase = 360.0 * frequency * phase_delay / 1000.0
    reference = FrequencyResponse(frequency, np.zeros(len(frequency)), np.zeros(len(frequency)))
    target = FrequencyResponse(frequency, np.zeros(len(frequency)), target_phase)
    candidates = np.arange(0.0, 1.501, 0.125)
    pair = optimize_pair(
        reference, target, delay_candidates_ms=candidates,
        crossover_priority_hz=1000.0, crossover_priority_multiplier=100.0,
    )
    sensitivity = analyze_delay_band_sensitivity(
        frequency, reference.complex_response, target.complex_response, candidates,
        crossover_priority_hz=pair.crossover_priority_hz,
        crossover_priority_multiplier=pair.crossover_priority_multiplier,
    )
    assert sensitivity.full_band_delay_ms == pytest.approx(pair.delay_correction_ms)



@pytest.mark.parametrize("anchor", [True, "1000"])
def test_band_sensitivity_rejects_non_real_crossover_anchor(anchor):
    frequency = np.geomspace(100.0, 10000.0, 9)
    reference = np.ones(9, dtype=complex)
    target = np.ones(9, dtype=complex)
    with pytest.raises(ValueError, match="crossover priority"):
        analyze_delay_band_sensitivity(
            frequency, reference, target, np.array([-1.0, 0.0, 1.0]),
            crossover_priority_hz=anchor,
        )


def test_band_sensitivity_handles_finite_complex_components_with_overflowing_hypot():
    frequency = np.geomspace(80.0, 16000.0, 9)
    large = np.full(9, complex(1.7e308, 1.7e308))
    result = analyze_delay_band_sensitivity(
        frequency, large, large, np.array([0.0, 1e-20])
    )
    assert result.full_band_delay_ms == pytest.approx(0.0)


def test_log_frequency_band_edges_preserve_adjacent_float64_bins_near_large_anchor():
    from awave_acoustic_optimizer.delay_sensitivity import _log_frequency_band_slices

    frequency = [1.0e16]
    for _ in range(8):
        frequency.append(np.nextafter(frequency[-1], np.inf))
    frequency = np.asarray(frequency)
    assert np.all(np.diff(frequency) > 0.0)

    bands, edges = _log_frequency_band_slices(frequency)

    assert [band.stop - band.start for band in bands] == [3, 3, 3]
    assert frequency[0] <= edges[0] < edges[1] <= frequency[-1]
    assert edges[0] in frequency[1:4]
    assert edges[1] in frequency[4:7]


@pytest.mark.parametrize("frequency", [
    [100.0, True, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 800.0],
    [100.0, "125", 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 800.0],
    np.asarray([100.0, 125.0, 200.0, 250.0, 300.0, 400.0, 500.0, 600.0, 800.0], dtype=complex) * (1.0 + 1.0j),
])
def test_log_frequency_band_slices_reject_non_real_numeric_grids(frequency):
    from awave_acoustic_optimizer.delay_sensitivity import _log_frequency_band_slices

    with pytest.raises(ValueError, match="real numeric"):
        _log_frequency_band_slices(frequency)



def test_band_sensitivity_rejects_unrepresentable_optimum_spread(monkeypatch):
    import awave_acoustic_optimizer.delay_sensitivity as sensitivity

    frequency = np.geomspace(80.0, 16000.0, 9)
    reference = np.ones(9, dtype=complex)
    target = np.ones(9, dtype=complex)
    selected = iter((-1.0e308, -1.0e308, 1.0e308, 1.0e308))
    monkeypatch.setattr(sensitivity, "_best_delay", lambda *args, **kwargs: next(selected))

    with pytest.raises(ValueError, match="spread is not numerically representable"):
        analyze_delay_band_sensitivity(
            frequency, reference, target,
            np.array([-1.0e308, 0.0, 1.0e308]),
        )
