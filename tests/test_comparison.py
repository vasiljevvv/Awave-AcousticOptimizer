import numpy as np
import pytest

from awave_acoustic_optimizer.comparison import (
    compare_magnitude_responses,
    impulse_responses_share_timing,
)
from awave_acoustic_optimizer.models import FrequencyResponse, ImpulseResponse


def fr(frequency, magnitude):
    return FrequencyResponse(np.asarray(frequency), np.asarray(magnitude))


def test_equal_curve_on_different_log_frequency_grids_has_zero_difference():
    f1 = np.geomspace(20, 20000, 501)
    f2 = np.geomspace(30, 18000, 317)
    first = fr(f1, 5 * np.log10(f1))
    second = fr(f2, 5 * np.log10(f2))
    result = compare_magnitude_responses(first, second)
    assert result.rms_db < 1e-10
    assert result.mean_absolute_db < 1e-10
    assert result.lower_frequency_hz == pytest.approx(30)
    assert result.upper_frequency_hz == pytest.approx(18000)


def test_constant_offset_is_reported_as_rms_mae_and_peak():
    f = np.geomspace(20, 20000, 128)
    result = compare_magnitude_responses(fr(f, np.zeros(128)), fr(f, np.full(128, 2.5)))
    assert result.rms_db == pytest.approx(2.5)
    assert result.mean_absolute_db == pytest.approx(2.5)
    assert result.peak_absolute_db == pytest.approx(2.5)


def test_comparison_uses_only_partial_overlap_without_extrapolation():
    first = fr([20, 40, 80, 160, 320], [0, 1, 2, 3, 4])
    second = fr([80, 160, 320, 640], [2, 3, 4, 5])
    result = compare_magnitude_responses(first, second)
    assert result.lower_frequency_hz == pytest.approx(80)
    assert result.upper_frequency_hz == pytest.approx(320)
    assert result.rms_db < 1e-12


def test_non_overlapping_responses_are_rejected():
    with pytest.raises(ValueError, match="no common"):
        compare_magnitude_responses(fr([20, 30, 40], [0, 0, 0]), fr([50, 60, 70], [0, 0, 0]))


@pytest.mark.parametrize("frequency", [[0, 10, 20], [20, 10, 30], [20, np.nan, 30]])
def test_invalid_frequency_grids_are_rejected_by_domain_model(frequency):
    with pytest.raises(ValueError):
        fr(frequency, [0, 0, 0])


def test_invalid_sample_count_is_rejected():
    f = np.geomspace(20, 20000, 20)
    with pytest.raises(ValueError, match="sample_count"):
        compare_magnitude_responses(fr(f, np.zeros(20)), fr(f, np.ones(20)), sample_count=2)


def ir(*, reference="acoustic-ref", start=0.0, rate=48000.0):
    return ImpulseResponse(
        start_time_s=start,
        sample_interval_s=1.0 / rate,
        sample_rate_hz=rate,
        amplitude=np.asarray([0.0, 1.0, 0.0]),
        timing_reference=reference,
    )


def test_impulses_compare_with_same_reference_even_at_different_sample_rates():
    assert impulse_responses_share_timing(ir(start=-0.001), ir(start=0.002, rate=44100))
    assert impulse_responses_share_timing(ir(reference=" Acoustic timing   reference "),
                                          ir(reference="acoustic timing reference", rate=96000))
    assert not impulse_responses_share_timing(ir(), ir(reference=""))
    assert not impulse_responses_share_timing(ir(reference="None"), ir(reference="none"))
    assert not impulse_responses_share_timing(ir(reference="Off"), ir(reference="off"))
    assert not impulse_responses_share_timing(ir(), ir(reference="other"))
