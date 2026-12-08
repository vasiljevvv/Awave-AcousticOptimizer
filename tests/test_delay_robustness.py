import numpy as np
import pytest

from awave_acoustic_optimizer.delay_robustness import (
    _linear_percentiles,
    analyze_delay_robustness,
)


def _fixture(true_delay=0.75):
    frequency = np.geomspace(80.0, 16000.0, 601)
    reference = np.ones(len(frequency), dtype=complex)
    target = np.exp(2j * np.pi * frequency * true_delay / 1000.0)
    candidates = np.arange(0.0, 1.501, 0.125)
    return frequency, reference, target, candidates


def test_robustness_tie_break_cannot_chain_below_global_maximum(monkeypatch):
    import math
    import awave_acoustic_optimizer.delay_robustness as robustness

    frequency = np.geomspace(80.0, 16000.0, 9)
    target_phase = math.acos(2.0 * (0.8 - 1.8e-12) - 1.0)
    phases = {-2.0: math.acos(2.0 * 0.8 - 1.0),
              -1.0: math.acos(2.0 * (0.8 - 0.9e-12) - 1.0), 0.0: target_phase}
    monkeypatch.setattr(robustness, "delay_phase_transfer",
        lambda f, delay: np.full(len(f), np.exp(1j * (phases[delay] - target_phase))))
    result = robustness._best_delay(frequency, np.ones(9, complex),
        np.full(9, np.exp(1j * target_phase)), np.array([-2.0, -1.0, 0.0]))
    assert result == -1.0


def test_noise_analysis_is_reproducible_and_reports_percentiles():
    args = _fixture()
    first = analyze_delay_robustness(*args, trials_per_level=40, seed=17)
    second = analyze_delay_robustness(*args, trials_per_level=40, seed=17)

    assert first == second
    assert first.baseline_delay_ms == pytest.approx(0.75)
    assert first.noise_results[0].median_delay_ms == pytest.approx(0.75)
    assert first.noise_results[-1].percentile_05_delay_ms <= (
        first.noise_results[-1].percentile_95_delay_ms
    )
    assert all(0.0 <= item.unique_delay_fraction <= 1.0 for item in first.noise_results)


def test_refined_delay_grid_reports_intermediate_candidate():
    frequency, reference, target, candidates = _fixture(true_delay=0.625)
    coarse = candidates[::2]
    result = analyze_delay_robustness(
        frequency, reference, target, coarse, trials_per_level=10,
        phase_noise_rms_levels_deg=(0.0,),
    )

    assert result.refined_grid_delay_ms == pytest.approx(0.625)
    assert result.grid_refinement_delta_ms != pytest.approx(0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trials_per_level": 9},
        {"seed": -1},
        {"phase_noise_rms_levels_deg": (-0.1,)},
        {"phase_noise_rms_levels_deg": (1.0, 1.0)},
    ],
)
def test_noise_analysis_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        analyze_delay_robustness(*_fixture(), **kwargs)


@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_robustness_is_invariant_to_extreme_common_frf_scale(scale):
    frequency, reference, target, candidates = _fixture()
    result = analyze_delay_robustness(
        frequency, reference * scale, target * scale, candidates,
        trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
    )
    assert result.baseline_delay_ms == pytest.approx(0.75)
    assert result.refined_grid_delay_ms == pytest.approx(0.75)


def test_robustness_rejects_unresolvable_delay_phase_advance():
    frequency = np.geomspace(1e15, 2e15, 9)
    reference = np.ones(9, dtype=complex)
    target = np.ones(9, dtype=complex)
    with pytest.raises(ValueError, match="unresolvable float64 phase advance"):
        analyze_delay_robustness(
            frequency, reference, target, np.array([0.0, 10000.0]),
            trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
        )


def test_robustness_requires_zero_not_merely_near_zero_candidate():
    frequency, reference, target, _ = _fixture()
    with pytest.raises(ValueError, match="include zero"):
        analyze_delay_robustness(
            frequency, reference, target, np.array([1e-9, 0.25]),
            trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
        )


def test_robustness_rejects_sub_picosecond_nonzero_baseline_candidate():
    frequency, reference, target, _ = _fixture()
    with pytest.raises(ValueError, match="include zero"):
        analyze_delay_robustness(
            frequency, reference, target, np.array([1e-13, 0.25]),
            trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
        )


@pytest.mark.parametrize("frequency,delays", [
    (np.array([False, True, True]), np.array([0.0, 1.0])),
    (np.array([100.0, 200.0, 300.0]), np.array([False, True])),
    (np.array([100+1j, 200+1j, 300+1j]), np.array([0.0, 1.0])),
    (np.array([100.0, 200.0, 300.0]), np.array([0.0+1j, 1.0+1j])),
])
def test_robustness_rejects_non_real_frequency_or_delay_arrays(frequency, delays):
    _, reference, target, _ = _fixture()
    reference = np.ones(len(frequency), dtype=complex)
    target = np.ones(len(frequency), dtype=complex)
    with pytest.raises(ValueError, match="real numeric"):
        analyze_delay_robustness(
            frequency, reference, target, delays,
            trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
        )


@pytest.mark.parametrize("field", ["frequency", "delays", "reference", "target"])
def test_robustness_rejects_mixed_boolean_numeric_arrays(field):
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
        analyze_delay_robustness(
            frequency, reference, target, delays,
            trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
        )


def test_robustness_uses_stable_log_weights_for_narrow_frequency_spacing():
    frequency = 1e12 + np.arange(9, dtype=float) * 0.000244140625
    assert np.all(np.diff(frequency) > 0.0)
    reference = np.ones(9, dtype=complex)
    target = np.ones(9, dtype=complex)
    result = analyze_delay_robustness(
        frequency, reference, target, np.array([0.0, 0.001]),
        trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
    )
    assert np.isfinite(result.baseline_delay_ms)


def test_noise_level_results_do_not_depend_on_requested_level_order():
    args = _fixture()
    levels = (0.25, 0.5, 1.0, 2.0)
    forward = analyze_delay_robustness(
        *args, trials_per_level=40, seed=91,
        phase_noise_rms_levels_deg=levels,
    )
    reverse = analyze_delay_robustness(
        *args, trials_per_level=40, seed=91,
        phase_noise_rms_levels_deg=tuple(reversed(levels)),
    )
    by_level_forward = {item.phase_noise_rms_deg: item for item in forward.noise_results}
    by_level_reverse = {item.phase_noise_rms_deg: item for item in reverse.noise_results}
    assert by_level_forward == by_level_reverse



def test_robustness_best_delay_uses_canonical_positive_delay_on_symmetric_tie(monkeypatch):
    import awave_acoustic_optimizer.delay_robustness as robustness

    frequency = np.array([100.0, 200.0, 300.0])
    ones = np.ones(3, dtype=complex)
    monkeypatch.setattr(
        robustness, "delay_phase_transfer",
        lambda f, delay: ones if abs(delay) == 1.0 else 1j * ones,
    )
    result = robustness._best_delay(
        frequency, ones, ones, np.array([-1.0, 0.0, 1.0]),
    )
    assert result == pytest.approx(1.0)


def test_robustness_trial_stream_is_prefix_stable_when_trial_count_increases(monkeypatch):
    import awave_acoustic_optimizer.delay_robustness as robustness

    args = _fixture()
    original = robustness._best_delay
    captured = []

    def recording_best_delay(frequency, reference, target, delays, **kwargs):
        captured.append(np.array(target, copy=True))
        return original(frequency, reference, target, delays, **kwargs)

    monkeypatch.setattr(robustness, "_best_delay", recording_best_delay)
    analyze_delay_robustness(
        *args, trials_per_level=10, seed=314,
        phase_noise_rms_levels_deg=(0.5,),
    )
    short_trials = captured[2:]
    captured.clear()
    analyze_delay_robustness(
        *args, trials_per_level=25, seed=314,
        phase_noise_rms_levels_deg=(0.5,),
    )
    long_trials = captured[2:]

    assert len(short_trials) == 10
    assert len(long_trials) == 25
    assert all(np.array_equal(a, b) for a, b in zip(short_trials, long_trials[:10]))


def test_robustness_repeated_identical_runs_are_bitwise_reproducible():
    args = _fixture()
    first = analyze_delay_robustness(
        *args, trials_per_level=40, seed=2026,
        phase_noise_rms_levels_deg=(0.25, 0.5, 1.0),
    )
    second = analyze_delay_robustness(
        *args, trials_per_level=40, seed=2026,
        phase_noise_rms_levels_deg=(0.25, 0.5, 1.0),
    )
    assert first == second



def test_robustness_baseline_uses_pair_crossover_objective():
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
    robustness = analyze_delay_robustness(
        frequency, reference.complex_response, target.complex_response, candidates,
        phase_noise_rms_levels_deg=(0.0,), trials_per_level=10, seed=7,
        crossover_priority_hz=pair.crossover_priority_hz,
        crossover_priority_multiplier=pair.crossover_priority_multiplier,
    )
    assert robustness.baseline_delay_ms == pytest.approx(pair.delay_correction_ms)



@pytest.mark.parametrize("anchor", [True, "1000"])
def test_delay_robustness_rejects_non_real_crossover_anchor(anchor):
    frequency = np.geomspace(100.0, 10000.0, 9)
    reference = np.ones(9, dtype=complex)
    target = np.ones(9, dtype=complex)
    with pytest.raises(ValueError, match="crossover priority"):
        analyze_delay_robustness(
            frequency, reference, target, np.array([-1.0, 0.0, 1.0]),
            crossover_priority_hz=anchor, trials_per_level=10,
        )


def test_robustness_handles_finite_complex_components_with_overflowing_hypot():
    frequency = np.geomspace(80.0, 16000.0, 9)
    large = np.full(9, complex(1.7e308, 1.7e308))
    result = analyze_delay_robustness(
        frequency, large, large, np.array([0.0, 1e-20]),
        trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
    )
    assert result.baseline_delay_ms == pytest.approx(0.0)


def test_zero_phase_noise_produces_a_degenerate_delay_distribution():
    result = analyze_delay_robustness(
        *_fixture(), trials_per_level=40, seed=12,
        phase_noise_rms_levels_deg=(0.0,),
    )
    noise = result.noise_results[0]

    assert noise.median_delay_ms == result.baseline_delay_ms
    assert noise.percentile_05_delay_ms == result.baseline_delay_ms
    assert noise.percentile_95_delay_ms == result.baseline_delay_ms
    assert noise.unique_delay_fraction == pytest.approx(1.0 / 40.0)


def test_degenerate_noise_distribution_can_retain_a_delay_grid_boundary(monkeypatch):
    import awave_acoustic_optimizer.delay_robustness as robustness

    def select_upper_boundary(frequency, reference, target, delays, **kwargs):
        return float(delays[-1])

    monkeypatch.setattr(robustness, "_best_delay", select_upper_boundary)
    result = analyze_delay_robustness(
        *_fixture(), trials_per_level=10, seed=3,
        phase_noise_rms_levels_deg=(0.0, 1e-9),
    )

    assert result.baseline_delay_ms == pytest.approx(1.5)
    for noise in result.noise_results:
        assert noise.median_delay_ms == pytest.approx(1.5)
        assert noise.percentile_05_delay_ms == pytest.approx(1.5)
        assert noise.percentile_95_delay_ms == pytest.approx(1.5)
        assert noise.unique_delay_fraction == pytest.approx(0.1)


def test_positive_phase_noise_that_underflows_during_degree_conversion_is_rejected():
    frequency, reference, target, delays = _fixture()
    smallest_positive = np.nextafter(0.0, 1.0)

    with pytest.raises(ValueError, match="below the resolvable float64"):
        analyze_delay_robustness(
            frequency, reference, target, delays,
            phase_noise_rms_levels_deg=(smallest_positive,),
            trials_per_level=10,
        )


def test_positive_phase_noise_below_complex_resolution_is_rejected():
    frequency, reference, target, delays = _fixture()

    with pytest.raises(ValueError, match="below the resolvable float64"):
        analyze_delay_robustness(
            frequency, reference, target, delays,
            phase_noise_rms_levels_deg=(1e-300,),
            trials_per_level=10,
        )


def test_positive_phase_noise_above_complex_resolution_is_accepted():
    frequency, reference, target, delays = _fixture()
    result = analyze_delay_robustness(
        frequency, reference, target, delays,
        phase_noise_rms_levels_deg=(1e-9,),
        trials_per_level=10,
    )
    assert result.noise_results[0].phase_noise_rms_deg == 1e-9


def test_extreme_phase_noise_uses_finite_circular_perturbations(monkeypatch):
    import awave_acoustic_optimizer.delay_robustness as robustness

    frequency, reference, target, delays = _fixture()
    captured = []

    def capture_noise(f, a, b, candidates, **kwargs):
        captured.append(np.array(b, copy=True))
        return 0.0

    monkeypatch.setattr(robustness, "_best_delay", capture_noise)
    result = analyze_delay_robustness(
        frequency, reference, target, delays,
        phase_noise_rms_levels_deg=(1e308,), trials_per_level=20, seed=77,
    )

    assert len(captured) == 22  # baseline, refined grid, then 20 trials
    assert all(np.all(np.isfinite(item.real) & np.isfinite(item.imag)) for item in captured)
    assert result.noise_results[0].phase_noise_rms_deg == 1e308


def test_phase_noise_perturbations_are_independent_across_frequency_bins(monkeypatch):
    import awave_acoustic_optimizer.delay_robustness as robustness

    frequency, reference, target, delays = _fixture()
    selected_bins = np.array([0, len(frequency) // 2, len(frequency) - 1])
    captured = []

    def capture_noise(f, a, noisy_target, candidates, **kwargs):
        captured.append(np.angle(noisy_target[selected_bins] / target[selected_bins]))
        return 0.0

    monkeypatch.setattr(robustness, "_best_delay", capture_noise)
    analyze_delay_robustness(
        frequency, reference, target, delays,
        phase_noise_rms_levels_deg=(30.0,), trials_per_level=2000, seed=812,
    )
    samples = np.asarray(captured[2:])
    correlations = np.corrcoef(samples, rowvar=False)

    assert samples.shape == (2000, 3)
    assert np.max(np.abs(correlations - np.eye(3))) < 0.08


def test_refined_delay_midpoints_do_not_overflow_for_large_finite_candidates():
    frequency = np.array([1.0e-305, 1.1e-305, 1.2e-305])
    reference = np.ones(3, dtype=complex)
    target = np.ones(3, dtype=complex)
    candidates = np.array([0.0, 9.0e307, 1.0e308])

    result = analyze_delay_robustness(
        frequency, reference, target, candidates,
        trials_per_level=10, phase_noise_rms_levels_deg=(0.0,),
    )

    assert result.baseline_delay_ms == 0.0
    assert result.refined_grid_delay_ms == 0.0
    assert np.isfinite(result.grid_refinement_delta_ms)


def test_robustness_rejects_phase_noise_lost_on_subnormal_complex_frf_bin():
    frequency = np.array([100.0, 200.0, 300.0])
    reference = np.ones(3, dtype=complex)
    target = np.array([1.0 + 0.0j, np.nextafter(0.0, 1.0) + 0.0j, 1.0 + 0.0j])

    with pytest.raises(ValueError, match="perturbation is lost"):
        analyze_delay_robustness(
            frequency, reference, target, np.array([0.0, 0.25]),
            phase_noise_rms_levels_deg=(1.0,), trials_per_level=10, seed=5,
        )



def test_linear_percentiles_avoid_overflow_for_opposite_sign_extremes():
    values = np.array([-1.0e308, 1.0e308])
    p05, median, p95 = _linear_percentiles(values, (0.05, 0.50, 0.95))
    assert np.isfinite(p05)
    assert median == 0.0
    assert np.isfinite(p95)
    assert p05 < median < p95


def test_linear_percentiles_match_numpy_for_ordinary_delay_samples():
    values = np.array([-1.25, -0.5, 0.0, 0.75, 1.5, 2.0])
    quantiles = (0.05, 0.50, 0.95)
    assert _linear_percentiles(values, quantiles) == pytest.approx(
        np.percentile(values, np.array(quantiles) * 100.0)
    )



def test_robustness_rejects_unrepresentable_grid_refinement_delta(monkeypatch):
    import awave_acoustic_optimizer.delay_robustness as robustness

    args = _fixture()
    selected = iter((-1.0e308, 1.0e308))
    monkeypatch.setattr(
        robustness, "_best_delay",
        lambda *call_args, **kwargs: next(selected),
    )

    with pytest.raises(ValueError, match="refinement delta is not numerically representable"):
        analyze_delay_robustness(
            *args, trials_per_level=10,
            phase_noise_rms_levels_deg=(0.25,),
        )
