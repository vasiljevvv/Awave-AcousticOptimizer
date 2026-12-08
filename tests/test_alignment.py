import math

import numpy as np
import pytest

from awave_acoustic_optimizer.models import FrequencyResponse

from awave_acoustic_optimizer.alignment import (
    PhaseRotationTransferModel,
    apply_phase_rotation_transfer,
    coherent_energy_ratio,
    _delay_frequency_diagnostics,
    _delay_ambiguity_diagnostics,
    _delay_peak_topology,
    _stable_positive_median,
    _frequency_support_diagnostics,
    optimize_pair,
    crossover_weighted_log_frequency_weights,
)
from awave_acoustic_optimizer.models import (
    A10DAcousticCrossoverSet,
    AcousticFilterEdge,
    EmitterAcousticCrossover,
    AWAVE_A10D_PROFILE,
    GENERIC_DSP_PROFILE,
)


def _synthetic_validation_evidence(emitter_index=2, *, frequency_hz=None, transfer=None):
    from awave_acoustic_optimizer.alignment import (
        PhaseRotationValidationEvidence,
        _PHASE_ROTATION_VALIDATION_ISSUER,
        _phase_rotation_model_fingerprint,
    )

    angles = tuple(range(0, 361, 6))
    frequency = (
        np.geomspace(80.0, 8000.0, 121)
        if frequency_hz is None else np.asarray(frequency_hz, dtype=float)
    )
    matrix = (
        np.ones((len(angles), len(frequency)), dtype=complex)
        if transfer is None else np.asarray(transfer, dtype=complex)
    )
    return PhaseRotationValidationEvidence(
        run_ids=("synthetic-validation-run-1", "synthetic-validation-run-2"),
        emitter_index=emitter_index,
        reference_emitter_index=1,
        measured_angles_deg=angles,
        frequency_bin_count=len(frequency),
        sample_rate_hz=48000,
        measurement_ids=tuple(f"synthetic-rew-{i}" for i in range(122)),
        source_model_sha256=_phase_rotation_model_fingerprint(frequency, angles, matrix),
        max_complex_nrmse=0.0,
        max_magnitude_delta_rms_db=0.0,
        max_phase_delta_rms_deg=0.0,
        conditions_confirmed_by_user=True,
        _issuer_token=_PHASE_ROTATION_VALIDATION_ISSUER,
    )

def response(freq, phase):
    return FrequencyResponse(
        np.asarray(freq, dtype=float),
        np.zeros(len(freq)),
        np.asarray(phase, dtype=float),
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dsp_profile": object()},
        {"phase_rotation_model": object()},
    ],
)
def test_pair_optimizer_rejects_invalid_domain_model_types(kwargs):
    frequency = np.array([100.0, 200.0, 400.0])
    measured = response(frequency, [0.0, 0.0, 0.0])
    with pytest.raises(TypeError):
        optimize_pair(
            measured, measured,
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
            **kwargs,
        )


@pytest.mark.parametrize("invalid_side", ["reference", "target"])
def test_pair_optimizer_rejects_non_frequency_response_inputs(invalid_side):
    frequency = np.array([100.0, 200.0, 400.0])
    measured = response(frequency, [0.0, 0.0, 0.0])
    reference = object() if invalid_side == "reference" else measured
    target = object() if invalid_side == "target" else measured
    with pytest.raises(TypeError, match="FrequencyResponse"):
        optimize_pair(
            reference, target,
            delay_candidates_ms=np.array([0.0]),
        )


def test_generic_dsp_does_not_expose_or_optimize_phase_rotation():
    f = np.geomspace(100, 1000, 31)
    ref = response(f, np.zeros(len(f)))
    target = response(f, np.full(len(f), -60.0))
    result = optimize_pair(ref, target, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]))
    assert result.delay_correction_ms == 0.0
    assert result.polarity_deg == 0
    assert result.phase_rotation_deg is None
    assert result.phase_rotation_optimized is False
    assert result.score < 1.0
    assert result.evaluated_candidates == 3 * 2


def test_a10d_without_transfer_model_keeps_measurement_rotation_at_zero():
    f = np.geomspace(100, 1000, 31)
    ref = response(f, np.zeros(len(f)))
    target = response(f, np.full(len(f), -60.0))
    result = optimize_pair(
        ref, target, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert result.phase_rotation_deg == 0
    assert result.phase_rotation_optimized is False
    assert result.phase_model_verified is False
    assert result.evaluated_candidates == 3 * 2


def test_a10d_rejects_unvalidated_frequency_dependent_phase_rotation_model():
    f = np.geomspace(100, 1000, 31)
    phase_curve = np.linspace(20.0, 110.0, len(f))
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    transfer[angles.index(60)] = np.exp(1j * np.deg2rad(phase_curve))
    model = PhaseRotationTransferModel(
        frequency_hz=f,
        angles_deg=angles,
        transfer=transfer,
        validated=False,
        provenance="synthetic unit-test transfer data",
    )
    ref = response(f, np.zeros(len(f)))
    target = response(f, -phase_curve)
    with pytest.raises(ValueError, match="must be validated"):
        optimize_pair(
            ref, target, delay_candidates_ms=np.array([0.0]),
            dsp_profile=AWAVE_A10D_PROFILE,
            phase_rotation_model=model,
        )


def test_a10d_uses_validated_frequency_dependent_phase_rotation_model():
    f = np.geomspace(100, 1000, 31)
    phase_curve = np.linspace(20.0, 110.0, len(f))
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    transfer[angles.index(60)] = np.exp(1j * np.deg2rad(phase_curve))
    model = PhaseRotationTransferModel(
        frequency_hz=f,
        angles_deg=angles,
        transfer=transfer,
        validated=True,
        provenance="validated unit-test fixture",
        validation_evidence=_synthetic_validation_evidence(frequency_hz=f, transfer=transfer),
    )
    ref = response(f, np.zeros(len(f)))
    target = response(f, -phase_curve)
    result = optimize_pair(
        ref, target, delay_candidates_ms=np.array([0.0]),
        dsp_profile=AWAVE_A10D_PROFILE,
        phase_rotation_model=model,
    )
    assert result.delay_correction_ms == 0.0
    assert result.polarity_deg == 0
    assert result.phase_rotation_deg == 60
    assert result.phase_rotation_optimized is True
    assert result.phase_model_verified is True
    assert result.score == pytest.approx(1.0)


def test_phase_rotation_model_is_rejected_for_generic_dsp():
    f = np.array([100.0, 200.0, 400.0])
    model = PhaseRotationTransferModel(
        frequency_hz=f,
        angles_deg=(0, 6),
        transfer=np.ones((2, 3), dtype=complex),
    )
    ref = response(f, [0, 0, 0])
    with pytest.raises(ValueError, match="does not support Phase Rotation"):
        optimize_pair(
            ref, ref, delay_candidates_ms=np.array([0.0]),
            dsp_profile=GENERIC_DSP_PROFILE,
            phase_rotation_model=model,
        )


def test_pair_optimizer_rejects_nonzero_measurement_rotation_baseline():
    f = np.array([100.0, 200.0, 400.0])
    a = response(f, [0, 0, 0])
    with pytest.raises(ValueError, match="baseline must have been measured"):
        optimize_pair(
            a, a, delay_candidates_ms=np.array([0.0]),
            dsp_profile=AWAVE_A10D_PROFILE,
            measurement_phase_rotation_deg=6,
        )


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
    with pytest.raises(ValueError, match="include zero"):
        optimize_pair(a, a, delay_candidates_ms=np.array([0.1, 0.2]))



def test_crossover_priority_changes_objective_to_favor_junction():
    f = np.geomspace(80.0, 5000.0, 301)
    phase = 2.0 * np.pi * f * 0.001
    phase[np.abs(np.log2(f / 500.0)) < 0.5] = 0.0
    ref = response(f, np.zeros(len(f)))
    target = response(f, np.rad2deg(phase))
    candidates = np.array([0.0, 1.0])
    broadband = optimize_pair(ref, target, delay_candidates_ms=candidates)
    crossover_focused = optimize_pair(
        ref, target, delay_candidates_ms=candidates,
        crossover_priority_hz=500.0,
    )
    assert broadband.delay_correction_ms == 1.0
    assert crossover_focused.delay_correction_ms == 0.0
    assert crossover_focused.crossover_priority_hz == 500.0


def test_crossover_priority_frequency_must_be_positive():
    f = np.array([100.0, 200.0, 400.0])
    a = response(f, [0, 0, 0])
    with pytest.raises(ValueError, match="crossover priority frequency"):
        optimize_pair(
            a, a, delay_candidates_ms=np.array([0.0]),
            crossover_priority_hz=0.0,
        )



def test_acoustic_crossover_configuration_is_required_for_all_seven_emitters():
    edge = AcousticFilterEdge(400.0, 24.0)
    declarations = tuple(
        EmitterAcousticCrossover(
            physical_index=index,
            high_pass=edge if index in (0, 1, 2, 3) else None,
            low_pass=edge if index in (2, 3, 4, 5) else None,
        )
        for index in range(7)
    )
    config = A10DAcousticCrossoverSet(declarations)
    assert len(config.require_usable()) == 7
    assert config.emitters[0].high_pass == edge
    assert config.emitters[0].low_pass is None


def test_acoustic_crossover_configuration_rejects_missing_emitter():
    with pytest.raises(ValueError, match="all seven emitters"):
        A10DAcousticCrossoverSet(tuple(
            EmitterAcousticCrossover(i, None, None) for i in range(6)
        ))


def test_acoustic_crossover_configuration_rejects_wrong_emitter_order():
    declarations = tuple(
        EmitterAcousticCrossover(i, None, None) for i in range(7)
    )
    reordered = (declarations[1], declarations[0], *declarations[2:])
    with pytest.raises(ValueError, match="fixed physical emitter order"):
        A10DAcousticCrossoverSet(reordered)


def test_acoustic_filter_edge_rejects_invalid_slope():
    with pytest.raises(ValueError, match="acoustic slope"):
        AcousticFilterEdge(400.0, 0.0)



def test_phase_rotation_model_requires_a_real_boolean_validation_flag():
    f = np.array([100.0, 200.0, 400.0])
    with pytest.raises(TypeError, match="validated must be a boolean"):
        PhaseRotationTransferModel(
            frequency_hz=f,
            angles_deg=(0, 6),
            transfer=np.ones((2, 3), dtype=complex),
            validated=1,
            provenance="test fixture",
        )


def test_phase_rotation_model_freezes_angle_sequence_as_a_tuple():
    f = np.array([100.0, 200.0, 400.0])
    angles = [0, 6]
    model = PhaseRotationTransferModel(
        frequency_hz=f,
        angles_deg=angles,
        transfer=np.ones((2, 3), dtype=complex),
    )
    angles.append(12)
    assert model.angles_deg == (0, 6)
    assert isinstance(model.angles_deg, tuple)


def test_phase_rotation_model_requires_string_provenance():
    f = np.array([100.0, 200.0, 400.0])
    with pytest.raises(TypeError, match="provenance must be a string"):
        PhaseRotationTransferModel(
            frequency_hz=f,
            angles_deg=(0, 6),
            transfer=np.ones((2, 3), dtype=complex),
            provenance=None,
        )



def test_pair_optimizer_breaks_equal_score_ties_with_minimum_hardware_change():
    f = np.geomspace(80.0, 8000.0, 121)
    a = response(f, np.zeros(len(f)))
    result = optimize_pair(
        a, a,
        delay_candidates_ms=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert result.score == pytest.approx(1.0)
    assert result.delay_correction_ms == 0.0
    assert result.polarity_deg == 0
    assert result.phase_rotation_deg == 0


def test_pair_optimizer_tie_tolerance_cannot_chain_below_global_maximum(monkeypatch):
    import awave_acoustic_optimizer.alignment as alignment

    f = np.array([100.0, 200.0, 300.0])
    measured = FrequencyResponse(f, np.zeros(3), np.zeros(3))
    # Each delay is evaluated at both polarities. The preferred delay moves
    # toward zero, while its score falls by 0.9e-12 per step. Pairwise
    # tolerance comparisons would incorrectly chain the three candidates.
    scores = iter([
        1.0, 1.0,
        1.0 - 0.9e-12, 1.0 - 0.9e-12,
        1.0 - 1.8e-12, 1.0 - 1.8e-12,
    ])
    monkeypatch.setattr(
        alignment, "delay_phase_transfer",
        lambda frequency, delay: np.ones(len(frequency), dtype=complex),
    )
    monkeypatch.setattr(
        alignment, "coherent_energy_ratio",
        lambda responses, weights: next(scores),
    )

    result = alignment.optimize_pair(
        measured, measured,
        delay_candidates_ms=np.array([-2.0, -1.0, 0.0]),
    )

    assert result.delay_correction_ms == -1.0
    assert result.score == pytest.approx(1.0 - 0.9e-12)


def test_pair_optimizer_equal_score_tie_prefers_zero_rotation_and_polarity():
    f = np.geomspace(80.0, 8000.0, 121)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    model = PhaseRotationTransferModel(
        f, angles, transfer, validated=True, provenance="flat synthetic test model",
        validation_evidence=_synthetic_validation_evidence(frequency_hz=f, transfer=transfer),
    )
    a = response(f, np.zeros(len(f)))
    result = optimize_pair(
        a, a,
        delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        dsp_profile=AWAVE_A10D_PROFILE,
        phase_rotation_model=model,
    )
    assert result.delay_correction_ms == 0.0
    assert result.polarity_deg == 0
    assert result.phase_rotation_deg == 0

def test_pair_optimizer_recovers_known_positive_delay_with_small_phase_noise():
    rng = np.random.default_rng(20261208)
    frequency = np.geomspace(80.0, 12000.0, 501)
    true_correction_ms = 0.75
    measured_target_phase = (
        2.0 * np.pi * frequency * true_correction_ms / 1000.0
        + rng.normal(0.0, np.deg2rad(0.35), len(frequency))
    )
    reference = FrequencyResponse(
        frequency,
        np.zeros(len(frequency)),
        np.zeros(len(frequency)),
    )
    target = FrequencyResponse(
        frequency,
        np.zeros(len(frequency)),
        np.rad2deg(measured_target_phase),
    )
    candidates = np.arange(0.0, 1.5001, 0.25)

    result = optimize_pair(
        reference,
        target,
        delay_candidates_ms=candidates,
        dsp_profile=AWAVE_A10D_PROFILE,
    )

    assert result.delay_correction_ms == pytest.approx(true_correction_ms)
    assert result.polarity_deg == 0
    assert result.score > 0.999


def test_pair_optimizer_uses_negative_delay_to_cancel_negative_phase_slope():
    frequency = np.geomspace(100.0, 10000.0, 401)
    physical_delay_ms = 1.25
    reference = response(frequency, np.zeros(len(frequency)))
    target = response(
        frequency,
        -360.0 * frequency * physical_delay_ms / 1000.0,
    )
    result = optimize_pair(
        reference,
        target,
        delay_candidates_ms=np.array([-1.5, -1.25, -1.0, -0.5, 0.0, 0.25]),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert result.delay_correction_ms == pytest.approx(-physical_delay_ms)
    assert result.score == pytest.approx(1.0, abs=1e-10)



def test_pair_optimizer_reports_flat_delay_objective_as_ambiguous():
    # Integer-millisecond shifts on integer-kHz bins are exact aliases,
    # producing a genuinely flat sampled objective.
    frequency = np.arange(1000.0, 10001.0, 1000.0)
    flat = response(frequency, np.zeros(len(frequency)))
    result = optimize_pair(
        flat, flat,
        delay_candidates_ms=np.arange(-3.0, 4.0, 1.0),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert result.delay_correction_ms == 0.0
    assert result.delay_score_spread == pytest.approx(0.0, abs=1e-12)
    assert result.nonlocal_delay_margin == pytest.approx(0.0, abs=1e-12)
    assert result.alternative_delay_ms is not None
    assert abs(result.alternative_delay_ms) >= 1.0


def test_pair_optimizer_reports_separated_delay_alternative_for_unique_peak():
    frequency = np.geomspace(80.0, 12000.0, 501)
    true_delay_ms = 0.75
    target = response(
        frequency,
        360.0 * frequency * true_delay_ms / 1000.0,
    )
    reference = response(frequency, np.zeros(len(frequency)))
    result = optimize_pair(
        reference, target,
        delay_candidates_ms=np.arange(-1.0, 2.01, 0.125),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert result.delay_correction_ms == pytest.approx(true_delay_ms)
    assert result.alternative_delay_ms is not None
    assert result.nonlocal_delay_margin is not None
    assert result.nonlocal_delay_margin > 0.01


def test_delay_ambiguity_uses_two_grid_steps_on_sub_picosecond_spacing():
    delays = np.array([0.0, 1e-13, 2e-13, 3e-13])
    scores = np.array([0.1, 0.99, 0.2, 0.8])
    spread, margin, alternative = _delay_ambiguity_diagnostics(
        delays, scores, 1e-13
    )
    assert spread == pytest.approx(0.89)
    assert margin == pytest.approx(0.19)
    assert alternative == pytest.approx(3e-13)


def test_delay_frequency_diagnostics_estimates_uniform_grid_alias_period():
    frequency = np.arange(100.0, 1101.0, 10.0)
    resolution, alias_period, relative_deviation = _delay_frequency_diagnostics(frequency)
    assert resolution == pytest.approx(1.0)
    assert alias_period == pytest.approx(100.0)
    assert relative_deviation == pytest.approx(0.0, abs=1e-12)


def test_delay_frequency_diagnostics_does_not_infer_alias_for_log_grid():
    frequency = np.geomspace(80.0, 12000.0, 501)
    resolution, alias_period, relative_deviation = _delay_frequency_diagnostics(frequency)
    assert resolution == pytest.approx(1000.0 / (12000.0 - 80.0))
    assert alias_period is None
    assert relative_deviation > 1e-6


def test_pair_result_exposes_frequency_limited_delay_resolution():
    frequency = np.geomspace(100.0, 1000.0, 301)
    flat = response(frequency, np.zeros(len(frequency)))
    result = optimize_pair(
        flat, flat,
        delay_candidates_ms=np.arange(-2.0, 2.01, 0.25),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert result.delay_resolution_ms == pytest.approx(1000.0 / 900.0)
    assert result.delay_alias_period_ms is None
    assert result.frequency_step_relative_deviation is not None



def test_delay_peak_topology_accepts_single_feasible_baseline_candidate():
    boundary, peak_count, competing_margin = _delay_peak_topology(
        np.array([0.0]), np.array([1.0])
    )
    assert boundary is True
    assert peak_count == 0
    assert competing_margin is None


def test_delay_peak_topology_boundary_tolerance_is_ulp_exact():
    tolerance = 1e-12
    exact_boundary = np.nextafter(1.0 - tolerance, np.inf)
    outside_boundary = np.nextafter(1.0 - tolerance, -np.inf)

    assert _delay_peak_topology(
        np.array([0.0, 1.0, 2.0]), np.array([exact_boundary, 1.0, 0.0])
    )[0] is True
    assert _delay_peak_topology(
        np.array([0.0, 1.0, 2.0]), np.array([outside_boundary, 1.0, 0.0])
    )[0] is False


def test_delay_peak_topology_plateau_segmentation_is_ulp_exact():
    tolerance = 1e-12
    inside = np.nextafter(1.0 + tolerance, -np.inf)
    outside = np.nextafter(1.0 + tolerance, np.inf)
    delays = np.arange(6.0)

    inside_margin = _delay_peak_topology(
        delays, np.array([0.0, 1.0, inside, 0.0, 1.0, 0.0])
    )[2]
    outside_margin = _delay_peak_topology(
        delays, np.array([0.0, 1.0, outside, 0.0, 1.0, 0.0])
    )[2]

    assert inside_margin == 0.0
    assert outside_margin is not None
    assert outside_margin > tolerance


def test_delay_peak_topology_competing_margin_preserves_float64_boundary():
    tolerance = 1e-12
    at_or_inside = np.nextafter(1.0 - tolerance, np.inf)
    outside = np.nextafter(1.0 - tolerance, -np.inf)
    delays = np.arange(5.0)

    inside_margin = _delay_peak_topology(
        delays, np.array([0.0, 1.0, 0.0, at_or_inside, 0.0])
    )[2]
    outside_margin = _delay_peak_topology(
        delays, np.array([0.0, 1.0, 0.0, outside, 0.0])
    )[2]

    assert inside_margin == pytest.approx(math.fsum((1.0, -at_or_inside)))
    assert outside_margin == pytest.approx(math.fsum((1.0, -outside)))
    assert outside_margin > tolerance


def test_delay_search_flags_optimum_truncated_at_candidate_boundary():
    frequency = np.arange(100.0, 1101.0, 100.0)
    reference = response(frequency, np.zeros(len(frequency)))
    target = response(frequency, 360.0 * frequency * 1.5 / 1000.0)
    result = optimize_pair(
        reference, target,
        delay_candidates_ms=np.arange(-1.0, 1.01, 0.25),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert result.delay_correction_ms == pytest.approx(1.0)
    assert result.delay_boundary_peak is True


def test_delay_search_counts_competing_interior_alias_peaks():
    frequency = np.arange(100.0, 1101.0, 100.0)
    reference = response(frequency, np.zeros(len(frequency)))
    target = reference
    result = optimize_pair(
        reference, target,
        delay_candidates_ms=np.arange(-12.0, 12.01, 0.25),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert result.delay_correction_ms == pytest.approx(0.0)
    assert result.delay_boundary_peak is False
    assert result.delay_local_peak_count >= 3
    assert result.competing_local_peak_margin == pytest.approx(0.0, abs=1e-12)


def test_frequency_support_diagnostics_reports_sparse_and_gapped_grid():
    frequency = np.array([100.0, 110.0, 120.0, 500.0, 510.0, 520.0])
    (span, median_step, maximum_gap, gap_ratio, bins_per_octave,
     median_log_step, maximum_log_gap) = _frequency_support_diagnostics(frequency)
    expected_log_steps = np.log2(frequency[1:] / frequency[:-1])
    assert span == pytest.approx(np.log2(5.2))
    assert median_step == pytest.approx(10.0)
    assert maximum_gap == pytest.approx(380.0)
    assert median_log_step == pytest.approx(np.median(expected_log_steps))
    assert maximum_log_gap == pytest.approx(np.max(expected_log_steps))
    assert gap_ratio == pytest.approx(maximum_log_gap / median_log_step)
    assert bins_per_octave == pytest.approx(5.0 / span)


def test_frequency_support_diagnostics_identifies_narrow_band():
    frequency = np.geomspace(500.0, 700.0, 101)
    (span, _, _, gap_ratio, bins_per_octave,
     median_log_step, maximum_log_gap) = _frequency_support_diagnostics(frequency)
    assert span == pytest.approx(np.log2(1.4))
    assert gap_ratio < 1.1
    assert maximum_log_gap == pytest.approx(median_log_step)
    assert bins_per_octave > 200.0


def test_frequency_support_diagnostics_detects_a_log_frequency_gap():
    frequency = np.geomspace(500.0, 700.0, 101)
    frequency[50:] *= 2.0
    *_, gap_ratio, _bins_per_octave, median_log_step, maximum_log_gap = (
        _frequency_support_diagnostics(frequency)
    )
    assert maximum_log_gap > median_log_step
    assert gap_ratio > 20.0


def test_frequency_support_diagnostics_preserves_adjacent_float_bins():
    frequency = np.empty(9, dtype=np.float64)
    frequency[0] = 1e16
    for index in range(1, len(frequency)):
        frequency[index] = np.nextafter(frequency[index - 1], np.inf)
    span, _, _, gap_ratio, bins_per_octave, median_log_step, maximum_log_gap = (
        _frequency_support_diagnostics(frequency)
    )
    assert span > 0.0
    assert median_log_step > 0.0
    assert maximum_log_gap == pytest.approx(median_log_step)
    assert gap_ratio == pytest.approx(1.0)
    assert bins_per_octave > 0.0


@pytest.mark.parametrize("multiplier", [True, "2", float("nan"), float("inf"), -1.0])
@pytest.mark.parametrize("priority_hz", [None, 500.0])
def test_pair_optimizer_rejects_invalid_crossover_multiplier(multiplier, priority_hz):
    frequency = np.geomspace(100.0, 1000.0, 31)
    measured = response(frequency, np.zeros(len(frequency)))
    with pytest.raises(ValueError, match="crossover priority multiplier"):
        optimize_pair(
            measured, measured,
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
            crossover_priority_hz=priority_hz,
            crossover_priority_multiplier=multiplier,
        )


@pytest.mark.parametrize("anchor", [50.0, 1001.0])
def test_crossover_weighting_rejects_anchor_outside_measured_support(anchor):
    frequency = np.geomspace(100.0, 1000.0, 31)
    with pytest.raises(ValueError, match="inside the measured frequency support"):
        crossover_weighted_log_frequency_weights(frequency, (anchor,))


def test_crossover_weighting_accepts_anchor_at_measured_support_boundaries():
    frequency = np.geomspace(100.0, 1000.0, 31)
    weights = crossover_weighted_log_frequency_weights(
        frequency, (100.0, 1000.0)
    )
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)


def test_pair_optimizer_rejects_crossover_priority_outside_measured_support():
    frequency = np.geomspace(100.0, 1000.0, 31)
    measured = response(frequency, np.zeros(len(frequency)))
    with pytest.raises(ValueError, match="inside the measured frequency support"):
        optimize_pair(
            measured, measured,
            delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
            crossover_priority_hz=1200.0,
        )



def test_crossover_weighting_is_finite_for_extreme_finite_multiplier():
    frequency = np.array([1.0, 1e50, 1e100])
    weights = crossover_weighted_log_frequency_weights(
        frequency, (1e50, 1e50), multiplier=1.7e308
    )
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)
    assert np.sum(weights) == pytest.approx(1.0)


def test_crossover_weighting_is_normalized_without_changing_relative_shape():
    frequency = np.geomspace(100.0, 10000.0, 101)
    baseline = crossover_weighted_log_frequency_weights(frequency)
    emphasized = crossover_weighted_log_frequency_weights(
        frequency, (1000.0,), multiplier=8.0
    )
    assert np.sum(baseline) == pytest.approx(1.0)
    assert np.sum(emphasized) == pytest.approx(1.0)
    assert emphasized[np.argmin(np.abs(frequency - 1000.0))] > (
        baseline[np.argmin(np.abs(frequency - 1000.0))]
    )


def test_phase_rotation_relative_response_rejects_overflowing_ratio():
    frequency = np.array([100.0, 200.0, 400.0])
    transfer = np.array([
        [1e-308 + 0j, 1e-308 + 0j, 1e-308 + 0j],
        [1e308 + 0j, 1e308 + 0j, 1e308 + 0j],
    ])
    model = PhaseRotationTransferModel(
        frequency, (0, 6), transfer, validated=False,
        provenance="extreme finite values regression",
    )
    with pytest.raises(ValueError, match="relative response is not numerically representable"):
        model.relative_response(6)


def test_phase_rotation_relative_response_rejects_underflow_to_zero():
    frequency = np.array([100.0, 200.0, 400.0])
    transfer = np.array([
        [1e308 + 0j, 1e308 + 0j, 1e308 + 0j],
        [1e-308 + 0j, 1e-308 + 0j, 1e-308 + 0j],
    ])
    model = PhaseRotationTransferModel(
        frequency, (0, 6), transfer, validated=False,
        provenance="extreme finite values regression",
    )
    with pytest.raises(ValueError, match="relative response is not numerically representable"):
        model.relative_response(6)


@pytest.mark.parametrize("magnitude_db", [6000.0, -6000.0])
def test_pair_optimizer_score_is_finite_at_extreme_valid_frF_levels(magnitude_db):
    frequency = np.geomspace(100.0, 10000.0, 101)
    measured = FrequencyResponse(
        frequency,
        np.full(len(frequency), magnitude_db),
        np.zeros(len(frequency)),
    )
    result = optimize_pair(
        measured, measured,
        delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        dsp_profile=AWAVE_A10D_PROFILE,
    )
    assert np.isfinite(result.score)
    assert result.score == pytest.approx(1.0)
    assert result.delay_correction_ms == 0.0


@pytest.mark.parametrize("frequency_hz, delay_ms", [
    (1e6, 1e308),
    (1e6, 1e13),
])
def test_pair_optimizer_rejects_unresolvable_delay_phase_advance(frequency_hz, delay_ms):
    frequency = np.array([frequency_hz, frequency_hz * 1.1, frequency_hz * 1.2])
    reference = FrequencyResponse(frequency, np.zeros(3), np.zeros(3))
    target = FrequencyResponse(frequency, np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="unresolvable float64 phase advance"):
        optimize_pair(
            reference, target,
            delay_candidates_ms=np.array([-delay_ms, 0.0, delay_ms]),
            dsp_profile=AWAVE_A10D_PROFILE,
        )


def test_delay_phase_transfer_matches_delay_convention_for_normal_values():
    from awave_acoustic_optimizer.alignment import delay_phase_transfer

    frequency = np.array([100.0, 250.0, 1000.0])
    delay_ms = 1.25
    expected = np.exp(-2j * np.pi * frequency * delay_ms / 1000.0)
    np.testing.assert_allclose(
        delay_phase_transfer(frequency, delay_ms), expected, atol=1e-14
    )


@pytest.mark.parametrize("delay_ms", [True, float("nan"), float("inf"), "1"])
def test_delay_phase_transfer_rejects_invalid_delay(delay_ms):
    from awave_acoustic_optimizer.alignment import delay_phase_transfer

    with pytest.raises(ValueError, match="delay must be a finite real number"):
        delay_phase_transfer(np.array([100.0, 200.0, 300.0]), delay_ms)


@pytest.mark.parametrize("frequency, delay_ms", [
    (np.array([1e6, 1.1e6, 1.2e6]), 1e308),
    (np.array([1e19, 1.1e19, 1.2e19]), 15.0),
])
def test_delay_phase_transfer_rejects_overflow_and_lost_fractional_cycles(
    frequency, delay_ms
):
    from awave_acoustic_optimizer.alignment import delay_phase_transfer

    with pytest.raises(ValueError, match="unresolvable float64 phase advance"):
        delay_phase_transfer(frequency, delay_ms)


@pytest.mark.parametrize(
    "source_level, rotation_level",
    [(1e308, 1e308), (1e-308, 1e-308)],
)
def test_phase_rotation_application_rejects_overflow_and_underflow(
    source_level, rotation_level
):
    frequency = np.array([100.0, 200.0, 400.0])
    angles = (0, 6)
    transfer = np.ones((2, 3), dtype=complex)
    transfer[1] = rotation_level
    model = PhaseRotationTransferModel(frequency, angles, transfer)
    source = np.full(3, source_level, dtype=complex)
    with pytest.raises(ValueError, match="Phase Rotation application is not numerically representable"):
        apply_phase_rotation_transfer(source, model, 6)


def test_phase_rotation_application_preserves_complex_response():
    frequency = np.array([100.0, 200.0, 400.0])
    angles = (0, 6)
    rotation = np.exp(1j * np.deg2rad([10.0, 20.0, 30.0]))
    model = PhaseRotationTransferModel(
        frequency, angles, np.vstack([np.ones(3), rotation])
    )
    source = np.array([1.0 + 1j, 2.0 - 1j, -0.5 + 0.25j])
    result = apply_phase_rotation_transfer(source, model, 6)
    np.testing.assert_allclose(result, source * rotation)


@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_coherent_energy_ratio_is_invariant_to_extreme_common_scale(scale):
    frequency = np.geomspace(80.0, 16000.0, 101)
    weights = np.full(len(frequency), 1.0 / len(frequency))
    first = np.exp(1j * np.linspace(0.0, 1.0, len(frequency)))
    second = np.exp(1j * (np.linspace(0.0, 1.0, len(frequency)) + 0.7))
    expected = coherent_energy_ratio((first, second), weights)
    actual = coherent_energy_ratio((first * scale, second * scale), weights * scale)
    assert actual == pytest.approx(expected, abs=1e-14)


def test_coherent_energy_ratio_handles_exact_cancellation():
    weights = np.array([0.25, 0.5, 0.25])
    first = np.array([1.0, 2.0j, -3.0], dtype=complex)
    second = -first
    assert coherent_energy_ratio((first, second), weights) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "responses,weights",
    [
        ((), np.ones(3)),
        ((np.ones(3, dtype=complex),), np.array([1.0, -1.0, 1.0])),
        ((np.ones(2, dtype=complex),), np.ones(3)),
        ((np.array([1.0, np.inf, 1.0], dtype=complex),), np.ones(3)),
    ],
)
def test_coherent_energy_ratio_rejects_invalid_inputs(responses, weights):
    with pytest.raises(ValueError):
        coherent_energy_ratio(responses, weights)


def test_log_frequency_quadrature_preserves_adjacent_float_spacing():
    from awave_acoustic_optimizer.alignment import _log_frequency_weights

    first = 1000.0
    second = np.nextafter(first, np.inf)
    third = np.nextafter(second, np.inf)
    frequency = np.array([first, second, third])
    weights = _log_frequency_weights(frequency)
    expected_step = np.log1p((second - first) / first) / np.log(2.0)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)
    assert weights[0] == pytest.approx(0.5 * expected_step, rel=1e-12)


def test_log_frequency_quadrature_rejects_unresolvable_or_invalid_grids():
    from awave_acoustic_optimizer.alignment import _log_frequency_weights

    with pytest.raises(ValueError, match="finite, positive and increasing"):
        _log_frequency_weights(np.array([100.0, 100.0, 200.0]))
    with pytest.raises(ValueError, match="finite, positive and increasing"):
        _log_frequency_weights(np.array([100.0, np.nan, 200.0]))


def test_coherent_score_remains_bounded_with_deep_null_and_narrow_resonance():
    frequency = np.geomspace(80.0, 16000.0, 1201)
    reference = np.ones(len(frequency), dtype=complex)
    target = np.ones(len(frequency), dtype=complex)
    target[600] = 1e-150 * np.exp(1j * np.pi)
    target[601] = 1e150 * np.exp(1j * 0.2)
    from awave_acoustic_optimizer.alignment import _log_frequency_weights

    score = coherent_energy_ratio(
        (reference, target), _log_frequency_weights(frequency)
    )
    assert np.isfinite(score)
    assert 0.0 <= score <= 1.0


def test_crossover_anchor_log_distance_handles_extreme_finite_frequency_ratios():
    frequency = np.geomspace(1e-300, 1e300, 301)
    weights = crossover_weighted_log_frequency_weights(
        frequency, (1e-300, 1e300), multiplier=8.0
    )
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)
    assert np.sum(weights) == pytest.approx(1.0)


def test_crossover_anchor_log_distance_preserves_adjacent_float_frequency():
    anchor = 1000.0
    adjacent = np.nextafter(anchor, np.inf)
    frequency = np.array([anchor, adjacent, np.nextafter(adjacent, np.inf)])
    weights = crossover_weighted_log_frequency_weights(
        frequency, (anchor,), multiplier=8.0
    )
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)
    assert np.sum(weights) == pytest.approx(1.0)


def test_delay_phase_transfer_rejects_exact_float64_fractional_cycle_boundary():
    from awave_acoustic_optimizer.alignment import delay_phase_transfer

    delay_ms = (2.0 ** 52) * 1000.0
    with pytest.raises(ValueError, match="unresolvable float64 phase advance"):
        delay_phase_transfer(np.array([1.0, 2.0, 3.0]), delay_ms)



def test_validated_phase_rotation_model_requires_nonempty_provenance():
    f = np.geomspace(80.0, 8000.0, 121)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    for provenance in ("", "   ", "\t\n"):
        with pytest.raises(ValueError, match="non-empty provenance"):
            PhaseRotationTransferModel(
                f, angles, transfer, validated=True, provenance=provenance,
                validation_evidence=_synthetic_validation_evidence(frequency_hz=f, transfer=transfer),
            )


def test_validated_phase_rotation_model_requires_all_61_hardware_settings():
    f = np.array([100.0, 200.0, 400.0])
    transfer = np.ones((2, len(f)), dtype=complex)
    with pytest.raises(ValueError, match="all 61 settings"):
        PhaseRotationTransferModel(
            f, (0, 6), transfer, validated=True,
            provenance="incomplete measured model",
            validation_evidence=_synthetic_validation_evidence(),
        )


def test_validated_phase_rotation_model_rejects_provenance_without_measurement_evidence():
    f = np.geomspace(80.0, 8000.0, 121)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(f)), dtype=complex)
    with pytest.raises(ValueError, match="structured repeatability evidence"):
        PhaseRotationTransferModel(
            f, angles, transfer, validated=True, provenance="looks convincing",
        )


def test_unvalidated_phase_rotation_model_may_have_empty_provenance():
    f = np.array([100.0, 200.0, 400.0])
    transfer = np.ones((2, len(f)), dtype=complex)
    model = PhaseRotationTransferModel(f, (0, 6), transfer)
    assert not model.validated
    assert model.provenance == ""



def test_pair_optimizer_uses_canonical_positive_delay_on_symmetric_tie(monkeypatch):
    import awave_acoustic_optimizer.alignment as alignment

    f = np.array([100.0, 200.0, 300.0])
    reference = FrequencyResponse(f, np.zeros(3), np.zeros(3))
    target = FrequencyResponse(f, np.zeros(3), np.zeros(3))
    monkeypatch.setattr(
        alignment, "delay_phase_transfer",
        lambda frequency, delay: np.ones(3, dtype=complex)
        if abs(delay) == 1.0 else np.full(3, 1j, dtype=complex),
    )
    result = alignment.optimize_pair(
        reference, target, delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
    )
    assert result.delay_correction_ms == pytest.approx(1.0)



@pytest.mark.parametrize("candidates", [
    np.array([1e-13, 2e-13, 3e-13]),
    np.array([-3e-13, -2e-13, -1e-13]),
])
def test_alignment_requires_an_exact_zero_delay_baseline(candidates):
    f = np.array([100.0, 200.0, 400.0])
    measured = response(f, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="exact zero baseline"):
        optimize_pair(measured, measured, delay_candidates_ms=candidates)


@pytest.mark.parametrize("candidates", [
    [True, 1.0, 2.0],
    [0.0, 1.0 + 0j, 2.0],
    [0.0, "1.0", 2.0],
])
def test_alignment_rejects_mixed_or_non_real_delay_candidates(candidates):
    f = np.array([100.0, 200.0, 400.0])
    measured = response(f, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="real numeric array"):
        optimize_pair(measured, measured, delay_candidates_ms=candidates)


def test_alignment_accepts_numpy_real_objective_scalars():
    f = np.array([100.0, 200.0, 400.0])
    measured = response(f, [0.0, 0.0, 0.0])
    result = optimize_pair(
        measured,
        measured,
        delay_candidates_ms=np.array([-1.0, 0.0, 1.0]),
        crossover_priority_hz=np.float32(200.0),
        crossover_priority_multiplier=np.float64(2.0),
    )
    assert result.crossover_priority_hz == pytest.approx(200.0)



@pytest.mark.parametrize("frequency", [
    [True, 200.0, 400.0],
    [100.0, "200", 400.0],
    [100.0 + 1j, 200.0, 400.0],
])
def test_phase_rotation_model_rejects_non_real_frequency_arrays(frequency):
    transfer = np.ones((2, 3), dtype=complex)
    with pytest.raises(TypeError, match="real and complex numeric arrays"):
        PhaseRotationTransferModel(frequency, (0, 6), transfer)


@pytest.mark.parametrize("transfer", [
    np.ones((2, 3), dtype=bool),
    np.full((2, 3), "1+0j"),
    np.ones((2, 3), dtype=object),
    [[True, 1.0 + 0j, 1.0 + 0j], [1.0 + 0j] * 3],
])
def test_phase_rotation_model_rejects_non_numeric_transfer_arrays(transfer):
    frequency = np.array([100.0, 200.0, 400.0])
    with pytest.raises(TypeError, match="real and complex numeric arrays"):
        PhaseRotationTransferModel(frequency, (0, 6), transfer)


def test_phase_rotation_model_normalizes_numpy_numeric_arrays():
    frequency = np.array([100, 200, 400], dtype=np.int64)
    transfer = np.ones((2, 3), dtype=np.complex64)
    model = PhaseRotationTransferModel(frequency, (0, 6), transfer)
    assert model.frequency_hz.dtype == np.float64
    assert model.transfer.dtype == np.complex128
    assert not model.frequency_hz.flags.writeable
    assert not model.transfer.flags.writeable



def test_frequency_support_octave_span_avoids_endpoint_ratio_overflow():
    (span_octaves, median_step, maximum_gap, gap_ratio, bins_per_octave,
     median_log_step, maximum_log_gap) = _frequency_support_diagnostics(
        np.array([1e-300, 1.0, 1e300])
    )

    assert np.isfinite(span_octaves)
    assert span_octaves == pytest.approx(np.log2(1e300) - np.log2(1e-300))
    assert np.isfinite(median_step)
    assert np.isfinite(maximum_gap)
    assert np.isfinite(gap_ratio)
    assert np.isfinite(median_log_step)
    assert np.isfinite(maximum_log_gap)
    assert gap_ratio == pytest.approx(maximum_log_gap / median_log_step)
    assert bins_per_octave == pytest.approx(2.0 / span_octaves)



def test_delay_diagnostics_reject_unrepresentable_resolution():
    frequency = np.array([1e-320, 2e-320, 3e-320])
    with pytest.raises(ValueError, match="delay resolution is outside"):
        _delay_frequency_diagnostics(frequency)


def test_delay_diagnostics_reject_unrepresentable_uniform_grid_alias_period():
    frequency = np.array([1e-305, 1.5e-305, 2e-305])
    with pytest.raises(ValueError, match="delay alias period is outside"):
        _delay_frequency_diagnostics(frequency)


def test_delay_diagnostics_rejects_malformed_frequency_grid():
    with pytest.raises(ValueError, match="finite positive increasing"):
        _delay_frequency_diagnostics(np.array([100.0, 200.0]))


def test_frequency_support_diagnostics_reports_extreme_log_frequency_gap():
    frequency = np.array([1e-300, 2e-300, 3e-300, 4e-300, 1e300])
    result = _frequency_support_diagnostics(frequency)
    gap_ratio = result[3]
    median_log_step = result[5]
    maximum_log_gap = result[6]

    assert np.isfinite(gap_ratio)
    assert gap_ratio > 3.0
    assert gap_ratio == pytest.approx(maximum_log_gap / median_log_step)



@pytest.mark.parametrize("frequency", [
    np.array([100.0 + 1j, 200.0 + 0j, 300.0 + 0j]),
    np.array([True, False, True]),
    [100.0, "200", 300.0],
])
def test_delay_phase_transfer_rejects_non_real_frequency_arrays(frequency):
    from awave_acoustic_optimizer.alignment import delay_phase_transfer

    with pytest.raises(ValueError, match="real numeric array"):
        delay_phase_transfer(frequency, 1.0)


@pytest.mark.parametrize("responses,weights", [
    ((np.ones(3, dtype=bool),), np.ones(3)),
    ((np.ones(3, dtype=complex),), np.array([1.0 + 1j, 1.0, 1.0])),
    ((np.ones(3, dtype=complex),), np.array([True, False, True])),
    ((np.array(["1", "1", "1"]),), np.ones(3)),
])
def test_coherent_energy_ratio_rejects_lossy_or_non_numeric_coercions(
    responses, weights
):
    with pytest.raises(ValueError, match="coherent responses must be numeric"):
        coherent_energy_ratio(responses, weights)



@pytest.mark.parametrize("response", [
    np.ones(3, dtype=bool),
    np.array(["1", "2", "3"]),
    [True, 1.0 + 0j, 1.0 + 0j],
])
def test_phase_rotation_application_rejects_lossy_or_non_numeric_response(response):
    frequency = np.array([100.0, 200.0, 400.0])
    model = PhaseRotationTransferModel(
        frequency, (0, 6), np.ones((2, 3), dtype=complex)
    )
    with pytest.raises(ValueError, match="numeric real/complex array"):
        apply_phase_rotation_transfer(response, model, 6)



def test_scaled_complex_sum_avoids_intermediate_overflow_and_accepts_zero():
    from awave_acoustic_optimizer.alignment import scaled_complex_sum

    large = np.full(3, 1e308 + 0j)
    result = scaled_complex_sum((large, large, -large))
    np.testing.assert_allclose(result, large, rtol=1e-15)
    zero = scaled_complex_sum((np.zeros(3, dtype=complex),) * 4)
    np.testing.assert_array_equal(zero, np.zeros(3, dtype=complex))


def test_scaled_complex_sum_rejects_unrepresentable_final_result():
    from awave_acoustic_optimizer.alignment import scaled_complex_sum

    large = np.full(3, 1e308 + 0j)
    with pytest.raises(ValueError, match="coherent sum exceeds float64 representability"):
        scaled_complex_sum((large, large))


def test_component_scaler_returns_normalized_complex_arrays_once():
    from awave_acoustic_optimizer.numeric import scale_complex_arrays

    large = np.full(3, complex(1.7e308, 1.7e308))
    scale, (normalized,) = scale_complex_arrays((large,), "test response")
    assert scale == 1.7e308
    np.testing.assert_allclose(normalized, np.full(3, 1.0 + 1.0j), rtol=5e-16, atol=0.0)


def test_coherent_energy_ratio_handles_complex_components_whose_hypot_overflows():
    from awave_acoustic_optimizer.alignment import coherent_energy_ratio

    large = np.full(3, complex(1.7e308, 1.7e308))
    score = coherent_energy_ratio((large, -large), np.ones(3))
    assert score == 0.0


def test_scaled_complex_sum_handles_complex_components_whose_hypot_overflows():
    from awave_acoustic_optimizer.alignment import scaled_complex_sum

    large = np.full(3, complex(1.7e308, 1.7e308))
    assert np.all(np.isfinite(large.real))
    assert np.all(np.isfinite(large.imag))
    with np.errstate(over="ignore"):
        assert np.all(np.isinf(np.hypot(large.real, large.imag)))

    result = scaled_complex_sum((large, -large))
    np.testing.assert_array_equal(result, np.zeros(3, dtype=complex))



def test_pair_optimizer_uses_shared_scaler_output_without_a_second_division():
    frequency = np.array([100.0, 200.0, 400.0])
    response = FrequencyResponse(
        frequency, np.full(3, 6000.0), np.zeros(3)
    )
    result = optimize_pair(
        response, response, delay_candidates_ms=np.array([-0.1, 0.0, 0.1])
    )
    assert result.delay_correction_ms == pytest.approx(0.0)
    assert result.score == pytest.approx(1.0)



def test_phase_rotation_objective_normalizes_each_candidate_for_measured_magnitude_change():
    frequency = np.geomspace(100.0, 1000.0, 31)
    angles = tuple(range(0, 361, 6))
    transfer = np.ones((len(angles), len(frequency)), dtype=complex)
    # At 6 degrees the adjusted target is 1.5∠45°: its unnormalized
    # numerator exceeds the old fixed baseline denominator and was clipped to 1.
    transfer[angles.index(6)] = 1.5 * np.exp(-1j * np.deg2rad(45.0))
    # At 60 degrees the adjusted target is 1.1∠0° and is truly coherent.
    transfer[angles.index(60)] = -1.1j
    model = PhaseRotationTransferModel(
        frequency_hz=frequency,
        angles_deg=angles,
        transfer=transfer,
        validated=True,
        provenance="synthetic validation fixture with measured magnitude variation",
        validation_evidence=_synthetic_validation_evidence(
            frequency_hz=frequency, transfer=transfer
        ),
    )
    reference = response(frequency, np.zeros(len(frequency)))
    target = response(frequency, np.full(len(frequency), 90.0))
    result = optimize_pair(
        reference, target, delay_candidates_ms=np.array([0.0]),
        dsp_profile=AWAVE_A10D_PROFILE, phase_rotation_model=model,
    )
    assert result.phase_rotation_deg == 60
    assert result.score == pytest.approx(1.0)


@pytest.mark.parametrize("frequency", [
    np.array([100.0, 200.0 + 0.0j, 400.0]),
    [100.0, True, 400.0],
    np.array(["100", "200", "400"]),
])
def test_crossover_weighting_rejects_lossy_or_non_numeric_frequency_inputs(frequency):
    with pytest.raises(ValueError, match="real numeric values"):
        crossover_weighted_log_frequency_weights(frequency)


@pytest.mark.parametrize("helper", [
    _frequency_support_diagnostics,
    crossover_weighted_log_frequency_weights,
])
@pytest.mark.parametrize("frequency", [
    np.array([100.0, 200.0 + 1j, 400.0]),
    [100.0, True, 400.0],
    ["100", "200", "400"],
])
def test_frequency_diagnostics_reject_lossy_frequency_types(helper, frequency):
    with pytest.raises(ValueError, match="real numeric values"):
        helper(frequency)


@pytest.mark.parametrize("helper, args", [
    (_stable_positive_median, ([1.0, True, 3.0],)),
    (_delay_ambiguity_diagnostics, ([0.0, 1.0, 2.0], [0.1, 0.2, 0.1], 1.0)),
    (_delay_peak_topology, ([0.0, 1.0, 2.0], [0.1, 0.2, 0.1])),
    (crossover_weighted_log_frequency_weights, ([100.0, 200.0, 400.0],)),
])
def test_remaining_alignment_helpers_reject_boolean_real_inputs(helper, args):
    corrupted = list(args)
    if helper is _delay_ambiguity_diagnostics:
        corrupted[0] = [0.0, True, 2.0]
    elif helper is _delay_peak_topology:
        corrupted[0] = [0.0, True, 2.0]
    elif helper is _stable_positive_median:
        corrupted[0] = [1.0, True, 3.0]
    else:
        corrupted[0] = [100.0, True, 400.0]
    with pytest.raises(ValueError):
        helper(*corrupted)



@pytest.mark.parametrize("angle", [6.0, 6.5, True, np.bool_(False)])
def test_phase_rotation_relative_response_rejects_non_integer_dsp_angle(angle):
    frequency = np.array([100.0, 200.0, 400.0])
    model = PhaseRotationTransferModel(
        frequency, (0, 6), np.ones((2, 3), dtype=complex)
    )
    with pytest.raises(TypeError, match="angle must be an integer DSP setting"):
        model.relative_response(angle)


def test_phase_rotation_relative_response_accepts_numpy_integer_setting():
    frequency = np.array([100.0, 200.0, 400.0])
    rotation = np.exp(1j * np.deg2rad([10.0, 20.0, 30.0]))
    model = PhaseRotationTransferModel(
        frequency, (0, 6), np.vstack([np.ones(3), rotation])
    )
    np.testing.assert_allclose(model.relative_response(np.int64(6)), rotation)
