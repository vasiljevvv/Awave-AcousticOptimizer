import numpy as np
import pytest

from awave_acoustic_optimizer.numeric import finite_real_float, real_float_array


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
