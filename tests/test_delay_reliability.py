import numpy as np
import pytest

from awave_acoustic_optimizer.alignment import PairAlignmentResult
from awave_acoustic_optimizer.delay_reliability import (
    DelayReliabilityPolicy, assess_delay_reliability,
    _quantile_is_attainable_on_delay_grid,
)
from awave_acoustic_optimizer.delay_robustness import (
    DelayNoiseLevelResult, DelayRobustnessResult,
)
from awave_acoustic_optimizer.delay_sensitivity import DelayBandSensitivity


def _evidence(*, flat=False, band_spread=0.0, noise_width=0.0, refinement=0.0):
    pair = PairAlignmentResult(
        delay_correction_ms=0.75, polarity_deg=0, phase_rotation_deg=None,
        score=1.0, overlap_bins=501, evaluated_candidates=20,
        delay_score_spread=0.2 if not flat else 0.0,
        nonlocal_delay_margin=0.1 if not flat else 0.0,
        alternative_delay_ms=-0.5,
        delay_resolution_ms=0.084,
        delay_alias_period_ms=None,
        delay_local_peak_count=1,
        frequency_span_octaves=6.0,
        median_frequency_step_hz=20.0,
        maximum_frequency_gap_hz=20.0,
        maximum_gap_to_median_ratio=1.0,
        median_log_frequency_step_octaves=6.0 / 500.0,
        maximum_log_frequency_gap_octaves=6.0 / 500.0,
        bins_per_octave=80.0,
    )
    band = DelayBandSensitivity(0.75, 0.75, 0.75 + band_spread, 0.75,
                                band_spread, (300.0, 1500.0))
    noise = DelayNoiseLevelResult(
        2.0, 0.75, 0.5 if noise_width > 0.0 else 0.75,
        0.75, 0.1,
    )
    robust = DelayRobustnessResult(0.75, 0.75+refinement, refinement,
                                   100, 0, (noise,))
    return pair, band, robust


def _assess(evidence, **kwargs):
    return assess_delay_reliability(*evidence, np.arange(-1.0, 2.01, 0.25), **kwargs)


@pytest.mark.parametrize("unique_fraction", [0.0, 0.123, 1.01])
def test_phase_noise_unique_fraction_must_match_an_integer_trial_count(unique_fraction):
    pair, band, robust = _evidence()
    noise = DelayNoiseLevelResult(2.0, 0.75, 0.75, 0.75, unique_fraction)
    robust = DelayRobustnessResult(
        robust.baseline_delay_ms, robust.refined_grid_delay_ms,
        robust.grid_refinement_delta_ms, robust.trials_per_noise_level,
        robust.seed, (noise,),
    )

    result = _assess((pair, band, robust))

    assert result.status == "insufficient_evidence"
    assert not result.diagnostics_complete
    assert any("Phase-noise robustness result is invalid" in reason
               for reason in result.reasons)


def test_phase_noise_unique_fraction_accepts_float_roundoff_around_trial_ratio():
    pair, band, robust = _evidence()
    noise = DelayNoiseLevelResult(2.0, 0.75, 0.75, 0.75, 0.29)
    robust = DelayRobustnessResult(
        robust.baseline_delay_ms, robust.refined_grid_delay_ms,
        robust.grid_refinement_delta_ms, 100, robust.seed, (noise,),
    )

    result = _assess((pair, band, robust))

    assert result.status == "supported"
    assert result.diagnostics_complete


def test_consistent_and_stable_evidence_supports_delay():
    result = _assess(_evidence())
    assert result.status == "supported"
    assert result.diagnostics_complete
    assert result.candidate_delay_ms == pytest.approx(0.75)


def test_flat_objective_withholds_recommendation():
    result = _assess(_evidence(flat=True))
    assert result.status == "insufficient_evidence"
    assert any("flat" in reason for reason in result.reasons)


def test_conflicting_frequency_bands_raise_caution():
    result = _assess(_evidence(band_spread=0.25))
    assert result.status == "caution"
    assert any("frequency bands" in reason for reason in result.reasons)


def test_wide_noise_distribution_raises_caution():
    result = _assess(_evidence(noise_width=0.2))
    assert result.status == "caution"
    assert result.worst_noise_interval_ms == pytest.approx(0.25)


def test_large_grid_refinement_change_raises_caution():
    result = _assess(_evidence(refinement=0.25))
    assert result.status == "caution"


@pytest.mark.parametrize("missing", ["band", "robustness"])
def test_missing_diagnostic_fails_closed(missing):
    evidence = list(_evidence())
    evidence[1 if missing == "band" else 2] = None
    result = _assess(tuple(evidence))
    assert result.status == "insufficient_evidence"
    assert not result.diagnostics_complete


def test_inconsistent_diagnostic_baseline_fails_closed():
    pair, band, robust = _evidence()
    robust = DelayRobustnessResult(1.5, 1.5, 0.0, 100, 0, robust.noise_results)
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"


def test_policy_thresholds_are_explicit_and_validated():
    with pytest.raises(ValueError):
        DelayReliabilityPolicy(minimum_nonlocal_margin_fraction=1.1)
    strict = DelayReliabilityPolicy(max_band_spread_resolution_factor=0.1)
    result = _assess(_evidence(band_spread=0.25), policy=strict)
    assert result.status == "caution"


def test_delay_candidate_grid_is_validated():
    pair, band, robust = _evidence()
    with pytest.raises(ValueError, match="include zero"):
        assess_delay_reliability(pair, band, robust, np.array([0.1, 0.2]))



@pytest.mark.parametrize("delays", [
    np.array([1e-13, 0.25, 0.5, 0.75, 1.0]),
    [False, 0.25, 0.5, 0.75, 1.0],
])
def test_delay_reliability_requires_exact_numeric_zero_baseline(delays):
    pair, band, robust = _evidence()
    with pytest.raises(ValueError, match="delay candidates"):
        assess_delay_reliability(pair, band, robust, delays)


def test_boundary_peak_withholds_delay_recommendation():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_boundary_peak": True,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("boundary" in reason for reason in result.reasons)


def test_competing_equal_local_peaks_withhold_recommendation():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__,
        "delay_local_peak_count": 3,
        "competing_local_peak_margin": 0.0,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("local Delay peaks" in reason for reason in result.reasons)


def test_candidate_grid_must_match_optimizer_recommendation():
    pair, band, robust = _evidence()
    with pytest.raises(ValueError, match="present in the supplied candidate grid"):
        assess_delay_reliability(pair, band, robust, np.array([-1.0, 0.0, 1.0]))


def test_narrow_band_frequency_support_withholds_recommendation():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "frequency_span_octaves": 0.5,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("span is too narrow" in reason for reason in result.reasons)


def test_sparse_frequency_support_withholds_recommendation():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "bins_per_octave": 1.5,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("sampling is too sparse" in reason for reason in result.reasons)


def test_large_frequency_gap_withholds_recommendation():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__,
        "maximum_gap_to_median_ratio": 12.0,
        "maximum_log_frequency_gap_octaves": 12.0 * pair.median_log_frequency_step_octaves,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("frequency gap" in reason for reason in result.reasons)


def test_bandwidth_resolution_must_match_delay_grid_spacing():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_resolution_ms": 1.2,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("cannot resolve Delay changes" in reason for reason in result.reasons)


def test_frequency_support_thresholds_are_configurable():
    pair, band, robust = _evidence()
    policy = DelayReliabilityPolicy(
        minimum_frequency_span_octaves=0.25,
        minimum_bins_per_octave=1.0,
        maximum_gap_to_median_ratio=20.0,
    )
    result = _assess((pair, band, robust), policy=policy)
    assert result.status == "supported"


def test_search_interval_wider_than_uniform_grid_alias_period_fails_closed():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_alias_period_ms": 2.0,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert result.search_span_alias_fraction == pytest.approx(1.5)
    assert any("alias period" in reason for reason in result.reasons)


def test_search_interval_within_uniform_grid_alias_period_is_reported():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_alias_period_ms": 4.0,
    })
    result = _assess((pair, band, robust))
    assert result.status == "supported"
    assert result.search_span_alias_fraction == pytest.approx(0.75)


def test_alias_search_span_policy_is_configurable_and_bounded():
    with pytest.raises(ValueError, match="cannot exceed 1"):
        DelayReliabilityPolicy(maximum_search_span_alias_fraction=1.1)
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_alias_period_ms": 4.0,
    })
    result = _assess(
        (pair, band, robust),
        policy=DelayReliabilityPolicy(maximum_search_span_alias_fraction=0.5),
    )
    assert result.status == "insufficient_evidence"


@pytest.mark.parametrize("field,value", [
    ("full_band_delay_ms", float("nan")),
    ("low_band_delay_ms", float("inf")),
    ("spread_ms", -0.1),
    ("band_edges_hz", (1500.0, 300.0)),
])
def test_invalid_band_sensitivity_metadata_fails_closed(field, value):
    pair, band, robust = _evidence()
    changes = {field: value}
    band = DelayBandSensitivity(**{**band.__dict__, **changes})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("sensitivity result is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("changes", [
    {"baseline_delay_ms": float("nan")},
    {"refined_grid_delay_ms": float("inf")},
    {"grid_refinement_delta_ms": 0.25},
])
def test_inconsistent_or_nonfinite_robustness_metadata_fails_closed(changes):
    pair, band, robust = _evidence()
    robust = DelayRobustnessResult(**{**robust.__dict__, **changes})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any(
        "robustness result is invalid" in reason
        or "refinement delta is inconsistent" in reason
        for reason in result.reasons
    )


@pytest.mark.parametrize("changes", [
    {"phase_noise_rms_deg": float("nan")},
    {"percentile_05_delay_ms": 1.0},
    {"unique_delay_fraction": 1.2},
])
def test_invalid_phase_noise_trial_metadata_fails_closed(changes):
    pair, band, robust = _evidence()
    trial = DelayNoiseLevelResult(**{**robust.noise_results[0].__dict__, **changes})
    robust = DelayRobustnessResult(**{
        **robust.__dict__, "noise_results": (trial,),
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("robustness result is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("changes", [
    {"score": float("nan")},
    {"score": 1.2},
    {"overlap_bins": 2},
    {"evaluated_candidates": 0},
    {"delay_score_spread": -0.1},
    {"nonlocal_delay_margin": 0.3},
    {"alternative_delay_ms": 0.75},
    {"competing_local_peak_margin": 0.3},
])
def test_invalid_pair_alignment_metadata_fails_closed(changes):
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{**pair.__dict__, **changes})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("Pair alignment result contains invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("field", [
    "nonlocal_delay_margin",
    "competing_local_peak_margin",
])
def test_pair_peak_margins_cannot_exceed_full_objective_spread(field):
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, field: np.nextafter(pair.delay_score_spread, np.inf),
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("Pair alignment result contains invalid" in reason
               for reason in result.reasons)


def test_pair_peak_margins_may_equal_full_objective_spread():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__,
        "nonlocal_delay_margin": pair.delay_score_spread,
        "competing_local_peak_margin": pair.delay_score_spread,
    })
    result = _assess((pair, band, robust))
    assert result.status == "supported"
    assert result.diagnostics_complete


def test_frequency_support_ratio_must_match_reported_step_sizes():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "maximum_gap_to_median_ratio": 1.5,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("Frequency-support diagnostics" in reason for reason in result.reasons)


def test_invalid_alias_period_metadata_fails_closed_without_raising():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_alias_period_ms": float("nan"),
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("alias period is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("changes", [
    {"frequency_span_octaves": float("nan")},
    {"bins_per_octave": "invalid"},
    {"maximum_gap_to_median_ratio": float("inf")},
    {"median_frequency_step_hz": None},
    {"maximum_frequency_gap_hz": "invalid"},
])
def test_malformed_frequency_support_is_reported_without_raising(changes):
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{**pair.__dict__, **changes})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert result.frequency_span_octaves is None
    assert result.bins_per_octave is None
    assert result.maximum_gap_to_median_ratio is None


def test_invalid_alias_period_is_not_reemitted_in_assessment():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_alias_period_ms": float("nan"),
    })
    result = _assess((pair, band, robust))
    assert result.delay_alias_period_ms is None
    assert result.search_span_alias_fraction is None



def test_robustness_delays_must_belong_to_reported_search_grids():
    pair, band, robust = _evidence()
    robust = DelayRobustnessResult(
        baseline_delay_ms=0.8,
        refined_grid_delay_ms=0.75,
        grid_refinement_delta_ms=-0.05,
        trials_per_noise_level=100,
        seed=0,
        noise_results=robust.noise_results,
    )
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("robustness result is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("changes", [
    {"percentile_05_delay_ms": -1.1},
    {"percentile_95_delay_ms": 2.1},
    {"median_delay_ms": 2.0},
])
def test_noise_percentiles_must_stay_inside_tested_delay_grid(changes):
    pair, band, robust = _evidence()
    trial = DelayNoiseLevelResult(**{**robust.noise_results[0].__dict__, **changes})
    robust = DelayRobustnessResult(**{
        **robust.__dict__, "noise_results": (trial,),
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("robustness result is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("changes", [
    {"percentile_05_delay_ms": 0.123},
    {"median_delay_ms": 0.123},
    {"percentile_95_delay_ms": 0.123},
])
def test_phase_noise_quantiles_must_be_attainable_from_delay_grid(changes):
    pair, band, robust = _evidence()
    trial = DelayNoiseLevelResult(**{**robust.noise_results[0].__dict__, **changes})
    robust = DelayRobustnessResult(**{
        **robust.__dict__, "noise_results": (trial,),
    })

    result = _assess((pair, band, robust))

    assert result.status == "insufficient_evidence"
    assert any("Phase-noise robustness result is invalid" in reason
               for reason in result.reasons)


def test_phase_noise_quantiles_accept_numpy_linear_interpolation_of_grid_samples():
    pair, band, robust = _evidence()
    trial = DelayNoiseLevelResult(
        2.0, 0.25,
        0.25 * ((99 * 0.05) % 1.0),
        0.25 + 0.25 * ((99 * 0.95) % 1.0), 0.29,
    )
    robust = DelayRobustnessResult(
        robust.baseline_delay_ms, robust.refined_grid_delay_ms,
        robust.grid_refinement_delta_ms, 100, robust.seed, (trial,),
    )

    result = _assess((pair, band, robust))

    assert result.status == "supported", result.reasons
    assert result.diagnostics_complete


def test_duplicate_phase_noise_levels_are_rejected():
    pair, band, robust = _evidence()
    trial = robust.noise_results[0]
    robust = DelayRobustnessResult(**{
        **robust.__dict__, "noise_results": (trial, trial),
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("robustness result is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("changes", [
    {"low_band_delay_ms": 0.8},
    {"high_band_delay_ms": 1.0},
    {"spread_ms": 0.5},
])
def test_band_sensitivity_must_match_delay_grid_and_reported_spread(changes):
    pair, band, robust = _evidence()
    band = DelayBandSensitivity(**{**band.__dict__, **changes})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("sensitivity result is invalid" in reason for reason in result.reasons)


def test_band_sensitivity_accepts_consistent_grid_optima():
    result = _assess(_evidence())
    assert result.status == "supported"



@pytest.mark.parametrize("field", [
    "delay_correction_ms", "delay_resolution_ms", "score",
    "delay_score_spread", "overlap_bins", "evaluated_candidates",
    "polarity_deg", "delay_local_peak_count",
    "nonlocal_delay_margin", "alternative_delay_ms",
    "competing_local_peak_margin",
])
def test_boolean_pair_metadata_is_not_accepted_as_numeric_evidence(field):
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{**pair.__dict__, field: True})
    if field in ("delay_correction_ms", "delay_resolution_ms"):
        with pytest.raises(ValueError):
            _assess((pair, band, robust))
    else:
        result = _assess((pair, band, robust))
        assert result.status == "insufficient_evidence"


@pytest.mark.parametrize("field", [
    "full_band_delay_ms", "low_band_delay_ms", "middle_band_delay_ms",
    "high_band_delay_ms", "spread_ms", "band_edges_hz",
])
def test_boolean_band_sensitivity_metadata_fails_closed(field):
    pair, band, robust = _evidence()
    value = (True, 1500.0) if field == "band_edges_hz" else True
    band = DelayBandSensitivity(**{**band.__dict__, field: value})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("sensitivity result is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("field", [
    "baseline_delay_ms", "refined_grid_delay_ms",
    "grid_refinement_delta_ms", "trials_per_noise_level", "seed",
])
def test_boolean_robustness_metadata_fails_closed(field):
    pair, band, robust = _evidence()
    robust = DelayRobustnessResult(**{**robust.__dict__, field: True})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("robustness result is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("field", [
    "phase_noise_rms_deg", "median_delay_ms",
    "percentile_05_delay_ms", "percentile_95_delay_ms",
    "unique_delay_fraction",
])
def test_boolean_phase_noise_metadata_fails_closed(field):
    pair, band, robust = _evidence()
    trial = DelayNoiseLevelResult(**{
        **robust.noise_results[0].__dict__, field: True,
    })
    robust = DelayRobustnessResult(**{
        **robust.__dict__, "noise_results": (trial,),
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("robustness result is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("alias_period", [True, False, "4.0"])
def test_alias_period_rejects_boolean_and_text_metadata(alias_period):
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_alias_period_ms": alias_period,
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert result.delay_alias_period_ms is None
    assert result.search_span_alias_fraction is None
    assert any("alias period is invalid" in reason for reason in result.reasons)


@pytest.mark.parametrize("polarity", [0.0, 180.0])
def test_pair_result_requires_integer_hardware_polarity(polarity):
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{**pair.__dict__, "polarity_deg": polarity})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("Pair alignment result contains invalid" in reason for reason in result.reasons)



@pytest.mark.parametrize("field", ["delay_correction_ms", "delay_resolution_ms"])
def test_required_pair_delay_values_reject_numeric_looking_text(field):
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{**pair.__dict__, field: "0.75"})
    with pytest.raises(ValueError):
        _assess((pair, band, robust))


@pytest.mark.parametrize("field", [
    "score", "delay_score_spread", "nonlocal_delay_margin",
    "alternative_delay_ms", "competing_local_peak_margin",
    "frequency_span_octaves", "median_frequency_step_hz",
    "maximum_frequency_gap_hz", "maximum_gap_to_median_ratio",
    "bins_per_octave",
])
def test_optional_pair_evidence_rejects_numeric_looking_text(field):
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{**pair.__dict__, field: "0.75"})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert not result.diagnostics_complete


@pytest.mark.parametrize("field", [
    "full_band_delay_ms", "low_band_delay_ms", "middle_band_delay_ms",
    "high_band_delay_ms", "spread_ms", "band_edges_hz",
])
def test_numeric_band_evidence_rejects_numeric_looking_text(field):
    pair, band, robust = _evidence()
    value = ("300.0", "1500.0") if field == "band_edges_hz" else "0.75"
    band = DelayBandSensitivity(**{**band.__dict__, field: value})
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert not result.diagnostics_complete


def test_numeric_robustness_evidence_rejects_numeric_looking_text():
    pair, band, robust = _evidence()
    robust = DelayRobustnessResult(**{
        **robust.__dict__, "baseline_delay_ms": "0.75",
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert not result.diagnostics_complete



def test_reliability_rejects_corrupted_crossover_objective_metadata():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "crossover_priority_multiplier": float("nan"),
    })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert any("Pair alignment result contains invalid" in reason for reason in result.reasons)



def test_integrated_pair_reliability_reuses_pair_crossover_objective():
    from awave_acoustic_optimizer.alignment import optimize_pair
    from awave_acoustic_optimizer.delay_reliability import analyze_pair_delay_reliability
    from awave_acoustic_optimizer.models import FrequencyResponse

    frequency = np.geomspace(80.0, 16000.0, 601)
    reference = FrequencyResponse(
        frequency, np.zeros(len(frequency)), np.zeros(len(frequency)),
    )
    target = FrequencyResponse(
        frequency, np.zeros(len(frequency)),
        360.0 * frequency * 0.75 / 1000.0,
    )
    candidates = np.arange(0.0, 1.501, 0.125)
    pair = optimize_pair(
        reference, target, delay_candidates_ms=candidates,
        crossover_priority_hz=1000.0, crossover_priority_multiplier=24.0,
    )
    assessment = analyze_pair_delay_reliability(
        pair, frequency, reference.complex_response, target.complex_response,
        candidates, phase_noise_rms_levels_deg=(0.0, 0.25), trials_per_level=10, seed=4,
    )
    assert assessment.status == "supported", assessment.reasons
    assert assessment.candidate_delay_ms == pytest.approx(pair.delay_correction_ms)


def test_integrated_pair_reliability_rejects_phase_rotation_optimized_results():
    from awave_acoustic_optimizer.delay_reliability import analyze_pair_delay_reliability

    pair, _, _ = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "phase_rotation_optimized": True,
    })
    frequency = np.geomspace(100.0, 10000.0, 9)
    with pytest.raises(ValueError, match="does not support Phase Rotation"):
        analyze_pair_delay_reliability(
            pair, frequency, np.ones(9, dtype=complex), np.ones(9, dtype=complex),
            np.array([-1.0, 0.0, 1.0]),
        )


def test_pair_recommendation_must_exactly_match_a_tested_delay_candidate():
    pair, band, robust = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__, "delay_correction_ms": 0.75 + 5e-10,
    })
    with pytest.raises(ValueError, match="present in the supplied candidate grid"):
        _assess((pair, band, robust))


@pytest.mark.parametrize("corruption", ["alternative", "band", "baseline", "refined"])
def test_diagnostic_optima_must_exactly_match_their_tested_delay_grid(corruption):
    pair, band, robust = _evidence()
    offset = 5e-10  # Previously accepted by the fixed 1e-9 ms tolerance.
    if corruption == "alternative":
        pair = PairAlignmentResult(**{
            **pair.__dict__, "alternative_delay_ms": -0.5 + offset,
        })
    elif corruption == "band":
        band = DelayBandSensitivity(**{
            **band.__dict__, "low_band_delay_ms": 0.75 + offset,
        })
    elif corruption == "baseline":
        robust = DelayRobustnessResult(**{
            **robust.__dict__, "baseline_delay_ms": 0.75 + offset,
        })
    else:
        robust = DelayRobustnessResult(**{
            **robust.__dict__, "refined_grid_delay_ms": 0.75 + offset,
        })
    result = _assess((pair, band, robust))
    assert result.status == "insufficient_evidence"
    assert not result.diagnostics_complete



def test_fine_delay_grid_accepts_distinct_exact_nonlocal_alternative():
    pair = PairAlignmentResult(
        delay_correction_ms=0.75, polarity_deg=0, phase_rotation_deg=None,
        score=1.0, overlap_bins=501, evaluated_candidates=20,
        delay_score_spread=0.2, nonlocal_delay_margin=0.1,
        alternative_delay_ms=0.7499999998,
        delay_resolution_ms=1e-11, delay_alias_period_ms=None,
        delay_local_peak_count=1, frequency_span_octaves=6.0,
        median_frequency_step_hz=20.0, maximum_frequency_gap_hz=20.0,
        maximum_gap_to_median_ratio=1.0,
        median_log_frequency_step_octaves=6.0 / 500.0,
        maximum_log_frequency_gap_octaves=6.0 / 500.0,
        bins_per_octave=80.0,
    )
    band = DelayBandSensitivity(
        0.75, 0.75, 0.75, 0.75, 0.0, (300.0, 1500.0)
    )
    noise = DelayNoiseLevelResult(2.0, 0.75, 0.75, 0.75, 1.0)
    robust = DelayRobustnessResult(0.75, 0.75, 0.0, 100, 0, (noise,))
    candidates = np.array([
        0.0, 0.5, 0.7499999996, 0.7499999997, 0.7499999998,
        0.7499999999, 0.75, 0.7500000001, 0.7500000002, 1.0,
    ])

    result = assess_delay_reliability(pair, band, robust, candidates)

    assert result.status == "supported"
    assert result.candidate_delay_ms == 0.75
    assert result.diagnostics_complete



def test_fine_delay_refinement_delta_is_not_hidden_by_absolute_tolerance():
    pair, band, robust = _evidence()
    robust = DelayRobustnessResult(**{
        **robust.__dict__,
        "refined_grid_delay_ms": 0.7500000001,
        "grid_refinement_delta_ms": 0.0,
    })
    candidates = np.array([
        0.0, 0.5, 0.7499999996, 0.7499999997, 0.7499999998,
        0.7499999999, 0.75, 0.7500000001, 0.7500000002, 1.0,
    ])

    result = assess_delay_reliability(pair, band, robust, candidates)

    assert result.status == "insufficient_evidence"
    assert any("refinement delta is inconsistent" in reason for reason in result.reasons)


def test_zero_noise_control_alone_is_not_robustness_evidence():
    pair, band, robust = _evidence()
    zero_noise = DelayNoiseLevelResult(0.0, 0.75, 0.75, 0.75, 0.01)
    robust = DelayRobustnessResult(
        robust.baseline_delay_ms, robust.refined_grid_delay_ms,
        robust.grid_refinement_delta_ms, 100, robust.seed, (zero_noise,),
    )

    result = _assess((pair, band, robust))

    assert result.status == "insufficient_evidence"
    assert any("robustness result is invalid" in reason for reason in result.reasons)


def test_zero_noise_control_is_allowed_alongside_positive_noise():
    pair, band, robust = _evidence()
    zero_noise = DelayNoiseLevelResult(0.0, 0.75, 0.75, 0.75, 0.01)
    robust = DelayRobustnessResult(
        robust.baseline_delay_ms, robust.refined_grid_delay_ms,
        robust.grid_refinement_delta_ms, 100, robust.seed,
        (zero_noise, *robust.noise_results),
    )

    result = _assess((pair, band, robust))

    assert result.status == "supported"
    assert result.diagnostics_complete


def test_reliability_accepts_finite_refined_midpoint_at_extreme_delay_scale():
    pair, band, robust = _evidence()
    candidates = np.array([-0.5, 0.0, 0.75, 9.0e307, 1.0e308])
    midpoint = 9.5e307
    robust = DelayRobustnessResult(
        baseline_delay_ms=0.75,
        refined_grid_delay_ms=midpoint,
        grid_refinement_delta_ms=midpoint - 0.75,
        trials_per_noise_level=100,
        seed=0,
        noise_results=robust.noise_results,
    )

    result = assess_delay_reliability(pair, band, robust, candidates)

    assert result.status == "caution"
    assert result.diagnostics_complete
    assert result.grid_refinement_delta_ms == pytest.approx(midpoint - 0.75)


def test_quantile_attainability_handles_opposite_sign_extreme_delay_values():
    delays = np.array([-1.0e308, 0.0, 1.0e308])

    assert _quantile_is_attainable_on_delay_grid(0.0, delays, 10, 0.5)
    assert not _quantile_is_attainable_on_delay_grid(8.0e307, delays, 10, 0.5)



def test_unrepresentable_phase_noise_interval_width_fails_closed():
    pair, _, _ = _evidence()
    pair = PairAlignmentResult(**{
        **pair.__dict__,
        "delay_correction_ms": 0.0,
        "alternative_delay_ms": -1.0e308,
    })
    band = DelayBandSensitivity(
        0.0, 0.0, 0.0, 0.0, 0.0, (300.0, 1500.0)
    )
    noise = DelayNoiseLevelResult(
        2.0, 0.0, -1.0e308, 1.0e308, 0.03
    )
    robust = DelayRobustnessResult(
        0.0, 0.0, 0.0, 100, 0, (noise,)
    )
    candidates = np.array([
        -1.0e308, -5.0e307, 0.0, 5.0e307, 1.0e308,
    ])

    result = assess_delay_reliability(pair, band, robust, candidates)

    assert result.status == "insufficient_evidence"
    assert not result.diagnostics_complete
    assert result.worst_noise_interval_ms is None
    assert any(
        "interval width is not representable" in reason
        for reason in result.reasons
    )
