"""Digital RBJ-style All-Pass sections and frequency-response evaluation."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BiquadCoefficients:
    """Normalized real-coefficient biquad in b0,b1,b2,a1,a2 form."""
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


def _validate_design(frequency_hz: float, sample_rate_hz: float, q: float | None = None) -> None:
    if (isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, (int, float))
            or not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0):
        raise ValueError("sample rate must be finite and positive")
    if (isinstance(frequency_hz, bool) or not isinstance(frequency_hz, (int, float))
            or not math.isfinite(frequency_hz) or frequency_hz <= 0
            or frequency_hz >= sample_rate_hz / 2):
        raise ValueError("All-Pass frequency must be finite, positive and below Nyquist")
    if q is not None and (
        isinstance(q, bool) or not isinstance(q, (int, float))
        or not math.isfinite(q) or q <= 0
    ):
        raise ValueError("Q must be finite and positive")


def rbj_second_order_all_pass_coefficients(
    frequency_hz: float, q: float, sample_rate_hz: float
) -> BiquadCoefficients:
    """RBJ Audio EQ Cookbook second-order digital All-Pass biquad."""
    _validate_design(frequency_hz, sample_rate_hz, q)
    omega = 2.0 * math.pi * frequency_hz / sample_rate_hz
    alpha = math.sin(omega) / (2.0 * q)
    cosine = math.cos(omega)
    a0 = 1.0 + alpha
    return BiquadCoefficients(
        (1.0 - alpha) / a0, (-2.0 * cosine) / a0,
        (1.0 + alpha) / a0, (-2.0 * cosine) / a0,
        (1.0 - alpha) / a0,
    )


def rbj_first_order_all_pass_coefficients(
    frequency_hz: float, sample_rate_hz: float
) -> BiquadCoefficients:
    """First-order all-pass via prewarped bilinear transform.

    H(z)=(a+z^-1)/(1+a*z^-1), a=(tan(pi*f/Fs)-1)/(tan(pi*f/Fs)+1).
    """
    _validate_design(frequency_hz, sample_rate_hz)
    k = math.tan(math.pi * frequency_hz / sample_rate_hz)
    a = (k - 1.0) / (k + 1.0)
    return BiquadCoefficients(a, 1.0, 0.0, a, 0.0)


def evaluate_biquad(
    frequency_hz: np.ndarray, coefficients: BiquadCoefficients, sample_rate_hz: float
) -> np.ndarray:
    """Evaluate normalized digital transfer coefficients on an Hz grid."""
    if (isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, (int, float))
            or not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0):
        raise ValueError("sample rate must be finite and positive")
    f = np.asarray(frequency_hz, dtype=np.float64)
    if (f.ndim != 1 or len(f) < 1 or not np.all(np.isfinite(f))
            or np.any(f < 0.0) or np.any(f >= sample_rate_hz / 2)
            or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency grid must be finite, increasing and below Nyquist")
    if not isinstance(coefficients, BiquadCoefficients):
        raise TypeError("coefficients must be BiquadCoefficients")
    z1 = np.exp(-2j * np.pi * f / sample_rate_hz)
    z2 = z1 * z1
    numerator = coefficients.b0 + coefficients.b1*z1 + coefficients.b2*z2
    denominator = 1.0 + coefficients.a1*z1 + coefficients.a2*z2
    response = np.asarray(numerator / denominator, dtype=np.complex128)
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
