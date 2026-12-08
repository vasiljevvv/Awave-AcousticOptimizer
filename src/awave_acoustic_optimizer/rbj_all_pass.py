"""Digital RBJ-style All-Pass sections and frequency-response evaluation."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .numeric import finite_real_float, real_float_array


@dataclass(frozen=True)
class BiquadCoefficients:
    """Normalized real-coefficient biquad in b0,b1,b2,a1,a2 form."""
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float

    def __post_init__(self) -> None:
        for name in ("b0", "b1", "b2", "a1", "a2"):
            object.__setattr__(
                self, name, finite_real_float(getattr(self, name), f"biquad {name}")
            )


def _validate_design(frequency_hz: float, sample_rate_hz: float, q: float | None = None) -> None:
    try:
        sample_rate = finite_real_float(sample_rate_hz, "sample rate")
        frequency = finite_real_float(frequency_hz, "All-Pass frequency")
        quality = None if q is None else finite_real_float(q, "Q")
    except (TypeError, ValueError) as exc:
        raise ValueError("All-Pass design parameters must be finite real numbers") from exc
    if sample_rate <= 0:
        raise ValueError("sample rate must be finite and positive")
    if frequency <= 0 or frequency >= sample_rate / 2:
        raise ValueError("All-Pass frequency must be finite, positive and below Nyquist")
    if quality is not None and quality <= 0:
        raise ValueError("Q must be finite and positive")


def rbj_second_order_all_pass_coefficients(
    frequency_hz: float, q: float, sample_rate_hz: float
) -> BiquadCoefficients:
    """RBJ Audio EQ Cookbook second-order digital All-Pass biquad."""
    _validate_design(frequency_hz, sample_rate_hz, q)
    frequency_hz = finite_real_float(frequency_hz, "All-Pass frequency")
    q = finite_real_float(q, "Q")
    sample_rate_hz = finite_real_float(sample_rate_hz, "sample rate")
    omega = 2.0 * math.pi * frequency_hz / sample_rate_hz
    sine = math.sin(omega)
    cosine = math.cos(omega)
    # Avoid overflowing 2*Q for large Q and avoid silently producing NaN
    # coefficients when sin(omega)/(2*Q) exceeds float64 for tiny Q.
    if q > 1.0:
        alpha = (0.5 * sine) / q
    else:
        alpha = sine / (2.0 * q)
    if math.isinf(alpha):
        # Exact limiting coefficients as alpha -> +infinity.
        b0, b1, b2 = -1.0, 0.0, 1.0
    else:
        a0 = 1.0 + alpha
        b0 = (1.0 - alpha) / a0
        b1 = (-2.0 * cosine) / a0
        b2 = (1.0 + alpha) / a0
    return BiquadCoefficients(b0, b1, b2, b1, b0)


def rbj_first_order_all_pass_coefficients(
    frequency_hz: float, sample_rate_hz: float
) -> BiquadCoefficients:
    """First-order all-pass via prewarped bilinear transform.

    H(z)=(a+z^-1)/(1+a*z^-1), a=(tan(pi*f/Fs)-1)/(tan(pi*f/Fs)+1).
    """
    _validate_design(frequency_hz, sample_rate_hz)
    frequency_hz = finite_real_float(frequency_hz, "All-Pass frequency")
    sample_rate_hz = finite_real_float(sample_rate_hz, "sample rate")
    k = math.tan(math.pi * frequency_hz / sample_rate_hz)
    a = (k - 1.0) / (k + 1.0)
    return BiquadCoefficients(a, 1.0, 0.0, a, 0.0)


def evaluate_biquad(
    frequency_hz: np.ndarray, coefficients: BiquadCoefficients, sample_rate_hz: float
) -> np.ndarray:
    """Evaluate normalized digital transfer coefficients on an Hz grid."""
    try:
        sample_rate_hz = finite_real_float(sample_rate_hz, "sample rate")
    except (TypeError, ValueError) as exc:
        raise ValueError("sample rate must be finite and positive") from exc
    if sample_rate_hz <= 0:
        raise ValueError("sample rate must be finite and positive")
    f = real_float_array(frequency_hz, "frequency grid")
    if (f.ndim != 1 or len(f) < 1 or not np.all(np.isfinite(f))
            or np.any(f < 0.0) or np.any(f >= sample_rate_hz / 2)
            or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency grid must be finite, increasing and below Nyquist")
    if not isinstance(coefficients, BiquadCoefficients):
        raise TypeError("coefficients must be BiquadCoefficients")
    z1 = np.exp(-2j * np.pi * f / sample_rate_hz)
    z2 = z1 * z1
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        numerator = coefficients.b0 + coefficients.b1*z1 + coefficients.b2*z2
        denominator = 1.0 + coefficients.a1*z1 + coefficients.a2*z2
        response = np.asarray(numerator / denominator, dtype=np.complex128)
    if (not np.all(np.isfinite(denominator.real))
            or not np.all(np.isfinite(denominator.imag))
            or np.any(np.abs(denominator) == 0.0)
            or not np.all(np.isfinite(response.real))
            or not np.all(np.isfinite(response.imag))):
        raise ValueError(
            "biquad response is singular or not numerically representable on the requested frequency grid"
        )
    response.setflags(write=False)
    return response


def evaluate_rbj_all_pass(
    frequency_hz: np.ndarray, *, order: int, frequency_hz_center: float,
    sample_rate_hz: float, q: float | None = None, invert: bool = False,
) -> np.ndarray:
    """Evaluate a first-/second-order digital RBJ-style All-Pass response."""
    if type(order) is not int or order not in (1, 2):
        raise ValueError("All-Pass order must be 1 or 2")
    if type(invert) is not bool:
        raise TypeError("invert must be boolean")
    if order == 1:
        if q is not None:
            raise ValueError("first-order All-Pass does not have a Q parameter")
        coeffs = rbj_first_order_all_pass_coefficients(frequency_hz_center, sample_rate_hz)
    else:
        if q is None:
            raise ValueError("second-order All-Pass requires Q")
        coeffs = rbj_second_order_all_pass_coefficients(
            frequency_hz_center, q, sample_rate_hz
        )
    response = evaluate_biquad(frequency_hz, coeffs, sample_rate_hz)
    if invert:
        response = -response
        response.setflags(write=False)
    return response
