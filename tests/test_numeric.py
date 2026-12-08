import numpy as np
import pytest

from awave_acoustic_optimizer.numeric import (
    complex_float_array,
    finite_real_float,
    real_float_array,
    require_below_nyquist,
    score_drop_exceeds_tolerance,
    scale_complex_arrays,
)


@pytest.mark.parametrize("value,expected", [
    (0, 0.0), (np.float32(1.25), 1.25), (np.float64(2.5), 2.5),
])
def test_nonnegative_real_float_accepts_and_normalizes_real_scalars(value, expected):
    from awave_acoustic_optimizer.numeric import nonnegative_real_float

    result = nonnegative_real_float(value, "value")
    assert result == expected
    assert type(result) is float


@pytest.mark.parametrize("value", [True, np.bool_(False), "1", 1.0 + 0j, -0.01, float("inf")])
def test_nonnegative_real_float_rejects_invalid_values(value):
    from awave_acoustic_optimizer.numeric import nonnegative_real_float

    with pytest.raises((TypeError, ValueError)):
        nonnegative_real_float(value, "value")


def test_real_float_array_accepts_real_integer_and_float_arrays():
    result = real_float_array([1, 2.5, np.float32(3.0)], "values")
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [1.0, 2.5, 3.0])


@pytest.mark.parametrize("values", [
    [True, 1.0, 2.0],
    [0.0, np.bool_(True), 2.0],
    [1, 2, 3 + 0j],
    [1.0, "2", 3.0],
    np.array([1, 2, 3], dtype=object),
])
def test_real_float_array_rejects_mixed_or_object_scalar_types(values):
    with pytest.raises(TypeError, match="real numeric array"):
        real_float_array(values, "values")


@pytest.mark.parametrize("value", [True, np.bool_(False), "1.0", 1.0 + 0j])
def test_finite_real_float_rejects_non_real_scalar_types(value):
    with pytest.raises(TypeError, match="real number"):
        finite_real_float(value, "value")


def test_finite_real_float_normalizes_numpy_real_scalars():
    assert type(finite_real_float(np.float32(1.25), "value")) is float



def test_complex_float_array_accepts_real_and_complex_numeric_arrays():
    result = complex_float_array([1, np.float32(2.0), 3.0 + 4.0j], "transfer")
    assert result.dtype == np.complex128
    np.testing.assert_array_equal(result, [1.0 + 0j, 2.0 + 0j, 3.0 + 4.0j])


@pytest.mark.parametrize("values", [
    [True, 1.0 + 0j],
    [1.0 + 0j, np.bool_(False)],
    ["1+0j", "2+0j"],
    np.array([1.0, 2.0], dtype=object),
    [1.0, object()],
])
def test_complex_float_array_rejects_bool_text_and_object_values(values):
    with pytest.raises(TypeError, match="numeric real/complex array"):
        complex_float_array(values, "transfer")



def test_require_below_nyquist_accepts_valid_frequency_grid():
    require_below_nyquist(np.array([20.0, 1000.0, 24000.0]), 48000.0)


@pytest.mark.parametrize("frequency", [
    np.array([20.0, np.nan, 1000.0]),
    np.array([20.0, np.inf, 1000.0]),
    np.array([20.0, 1000.0, 500.0]),
    np.array([20.0, 0.0, 1000.0]),
    np.array([20.0, 1000.0 + 0j, 2000.0]),
    [20.0, True, 1000.0],
    np.array([20.0, "1000", 2000.0]),
])
def test_require_below_nyquist_rejects_invalid_frequency_grid(frequency):
    with pytest.raises(ValueError):
        require_below_nyquist(frequency, 48000.0)


@pytest.mark.parametrize("sample_rate", [True, 0.0, -48000.0, np.nan, 48000.0 + 0j, "48000"])
def test_require_below_nyquist_rejects_invalid_sample_rate(sample_rate):
    with pytest.raises(ValueError):
        require_below_nyquist(np.array([20.0, 1000.0]), sample_rate)


@pytest.mark.parametrize("mapping", [
    {False: "zero", 1: "one"},
    {np.int64(0): "zero", 1: "one"},
])
def test_mapping_key_validator_rejects_non_python_integer_keys(mapping):
    from awave_acoustic_optimizer.numeric import require_python_int_mapping_keys

    with pytest.raises(TypeError, match="Python integers"):
        require_python_int_mapping_keys(mapping, "emitter mapping")


def test_mapping_key_validator_requires_a_mapping_and_accepts_python_ints():
    from awave_acoustic_optimizer.numeric import require_python_int_mapping_keys

    require_python_int_mapping_keys({0: "left", 1: "right"}, "emitter mapping")
    with pytest.raises(TypeError, match="must be a mapping"):
        require_python_int_mapping_keys([(0, "left")], "emitter mapping")


@pytest.mark.parametrize("values", [
    iter([1, 2]),
    "candidate",
    b"candidate",
    (),
    [],
])
def test_nonempty_sequence_snapshot_rejects_non_sequences_and_empty_inputs(values):
    from awave_acoustic_optimizer.numeric import snapshot_nonempty_sequence

    with pytest.raises((TypeError, ValueError)):
        snapshot_nonempty_sequence(values, "candidates")


def test_nonempty_sequence_snapshot_returns_independent_tuple():
    from awave_acoustic_optimizer.numeric import snapshot_nonempty_sequence

    values = [1, 2]
    snapshot = snapshot_nonempty_sequence(values, "candidates")
    values.append(3)
    assert snapshot == (1, 2)
    assert isinstance(snapshot, tuple)


@pytest.mark.parametrize(
    "baseline,candidate,tolerance,expected",
    [
        (0.75, 0.5, 0.25, False),
        (0.75, np.nextafter(0.5, -np.inf), 0.25, True),
        (0.75, np.nextafter(0.5, np.inf), 0.25, False),
        (0.003, np.nextafter(0.001, -np.inf), 0.002, True),
        (0.003, 0.001, 0.002, False),
    ],
)
def test_score_drop_tolerance_uses_precision_safe_boundary(
    baseline, candidate, tolerance, expected
):
    assert score_drop_exceeds_tolerance(baseline, candidate, tolerance) is expected


@pytest.mark.parametrize(
    "candidate,expected",
    [
        (np.nextafter(1.0 - 1e-12, -np.inf), True),
        (1.0 - 1e-12, False),
        (np.nextafter(1.0 - 1e-12, np.inf), False),
    ],
)
def test_score_drop_tolerance_preserves_optimizer_tie_boundary(candidate, expected):
    assert score_drop_exceeds_tolerance(1.0, candidate, 1e-12) is expected



def test_complex_array_scaling_suppresses_expected_subnormal_warnings():
    import warnings

    large = np.full(12, 1.0e100 + 0.0j, dtype=np.complex128)
    small = np.full(12, 1.0e-209 + 0.0j, dtype=np.complex128)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        scale, normalized = scale_complex_arrays((large, small), "test FRFs")

    assert scale == 1.0e100
    assert np.all(np.isfinite(normalized[0].real))
    assert np.all(np.isfinite(normalized[0].imag))
    assert np.all(np.isfinite(normalized[1].real))
    assert np.all(np.isfinite(normalized[1].imag))
    assert normalized[1][0].real > 0.0
    assert captured == []


def test_complex_array_scaling_rejects_components_lost_to_underflow():
    smallest = np.nextafter(0.0, 1.0)
    large = np.array([1.0e308 + 0.0j])
    tiny = np.array([smallest + 0.0j])

    with pytest.raises(ValueError, match="loses a non-zero component"):
        scale_complex_arrays((large, tiny), "test FRFs")
