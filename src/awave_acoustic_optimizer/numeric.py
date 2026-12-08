"""Shared strict numeric coercion helpers for measurement-domain inputs."""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Complex, Real

import numpy as np


def snapshot_nonempty_sequence(values: object, label: str) -> tuple:
    """Snapshot a non-empty tuple/list so validation and search see identical candidates."""
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{label} must be a tuple or list")
    if not values:
        raise ValueError(f"{label} must not be empty")
    return tuple(values)


def require_python_int_mapping_keys(values: object, label: str) -> None:
    """Require a mapping whose keys are exact built-in Python integers."""
    if not isinstance(values, Mapping):
        raise TypeError(f"{label} must be a mapping")
    if any(type(key) is not int for key in values):
        raise TypeError(f"{label} keys must be Python integers")


def finite_real_float(value: object, label: str) -> float:
    """Accept a finite real scalar, excluding bool, and normalize to Python float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number")
    try:
        normalized = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{label} must be finite")
    return normalized


def nonnegative_real_float(value: object, label: str) -> float:
    """Accept a finite non-negative real scalar, excluding bool, as float."""
    normalized = finite_real_float(value, label)
    if normalized < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return normalized


def score_drop_exceeds_tolerance(
    baseline_score: float, candidate_score: float, tolerance: float
) -> bool:
    """Compare a score drop to its tolerance without cancellation loss.

    ``math.fsum`` evaluates the three-term difference with correctly rounded
    summation. A plain ``baseline - candidate`` can round away a real excess
    of one or more ULPs at the tolerance boundary.
    """
    return math.fsum((baseline_score, -candidate_score, -tolerance)) > 0.0


def real_float_array(values: object, label: str) -> np.ndarray:
    """Accept real integer/float arrays only; reject bool, complex, text and object."""
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be a real numeric array") from exc
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{label} must be a real numeric array")
    # Inspect original scalar elements before NumPy's common-dtype promotion:
    # e.g. [True, 1.0] otherwise becomes float64 and loses the boolean type.
    try:
        original_values = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be a real numeric array") from exc
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
        for value in original_values.flat
    ):
        raise TypeError(f"{label} must be a real numeric array")
    try:
        return raw.astype(np.float64, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} cannot be represented as float64") from exc



def complex_float_array(values: object, label: str) -> np.ndarray:
    """Accept real/complex numeric arrays; reject bool, text and object values."""
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be a numeric real/complex array") from exc
    if raw.dtype.kind not in "iufc":
        raise TypeError(f"{label} must be a numeric real/complex array")
    try:
        original_values = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be a numeric real/complex array") from exc
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Complex)
        for value in original_values.flat
    ):
        raise TypeError(f"{label} must be a numeric real/complex array")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            return raw.astype(np.complex128, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} cannot be represented as complex128") from exc


def scale_complex_arrays(
    values: object, label: str
) -> tuple[float, tuple[np.ndarray, ...]]:
    """Normalize finite complex arrays by their largest Cartesian component.

    Complex magnitude (hypot) may overflow although both float64 components
    are finite. Component scaling avoids that false rejection and detects
    non-zero components lost during normalization.
    """
    try:
        items = tuple(complex_float_array(item, label) for item in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain numeric real/complex arrays") from exc
    if not items:
        raise ValueError(f"{label} must contain at least one array")
    shape = items[0].shape
    if len(shape) != 1 or shape[0] == 0 or any(item.shape != shape for item in items):
        raise ValueError(
            f"{label} arrays must be non-empty one-dimensional arrays sharing a grid"
        )
    if any(not np.all(np.isfinite(item.real)) or not np.all(np.isfinite(item.imag))
           for item in items):
        raise ValueError(f"{label} arrays must contain only finite values")
    scale = max(
        float(max(np.max(np.abs(item.real)), np.max(np.abs(item.imag))))
        for item in items
    )
    if scale == 0.0:
        return 0.0, tuple(np.zeros(shape, dtype=np.complex128) for _ in items)
    # Subnormal components may underflow during normalization. Suppress
    # expected NumPy warnings and validate the resulting arrays explicitly.
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        normalized = tuple(item / scale for item in items)
    if any(
        not np.all(np.isfinite(scaled.real))
        or not np.all(np.isfinite(scaled.imag))
        for scaled in normalized
    ):
        raise ValueError(
            f"{label} cannot be normalized into finite float64 components"
        )
    if any(
        np.any((item.real != 0.0) & (scaled.real == 0.0))
        or np.any((item.imag != 0.0) & (scaled.imag == 0.0))
        for item, scaled in zip(items, normalized)
    ):
        raise ValueError(
            f"{label} loses a non-zero component during float64 normalization"
        )
    return scale, normalized


def require_below_nyquist(
    frequency_hz: np.ndarray, sample_rate_hz: float, label: str = "frequency grid"
) -> None:
    """Reject frequency samples materially above the acquisition Nyquist limit."""
    try:
        frequency = real_float_array(frequency_hz, label)
        sample_rate = finite_real_float(sample_rate_hz, "sample rate")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} and sample rate must be real numeric values") from exc
    if (frequency.ndim != 1 or len(frequency) == 0
            or not np.all(np.isfinite(frequency))
            or np.any(frequency <= 0.0)
            or np.any(np.diff(frequency) <= 0.0)):
        raise ValueError(f"{label} must be finite, positive and strictly increasing")
    if sample_rate <= 0.0:
        raise ValueError("sample rate must be finite and positive")
    nyquist_hz = sample_rate * 0.5
    # A tiny relative allowance accommodates decimal serialization/rounding at
    # an exact Nyquist endpoint; it is not permission to extend the measured band.
    maximum_hz = nyquist_hz * (1.0 + 1e-9)
    if not math.isfinite(nyquist_hz) or not math.isfinite(maximum_hz):
        raise ValueError("sample-rate Nyquist limit is not representable")
    if float(frequency[-1]) > maximum_hz:
        raise ValueError(
            f"{label} upper frequency {frequency[-1]:g} Hz exceeds "
            f"the Nyquist limit {nyquist_hz:g} Hz for {sample_rate_hz:g} Hz sampling"
        )
