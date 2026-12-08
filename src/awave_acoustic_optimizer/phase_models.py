"""Analytical all-pass building blocks for Phase Rotation model identification.

These are candidate mathematical structures only. They are NOT asserted to
represent the undocumented internal implementation of the Awave A10D control.
The mapping from the hardware angle to section parameters must be identified
from phase-coherent REW measurements and independently validated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .numeric import finite_real_float, real_float_array


def _frequency_grid(frequency_hz: np.ndarray) -> np.ndarray:
    f = real_float_array(frequency_hz, "frequency grid")
    if (f.ndim != 1 or len(f) < 1 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency grid must be finite, positive and strictly increasing")
    return f


@dataclass(frozen=True)
class AllPassSection:
    """One ideal continuous-time all-pass candidate section.

    First order uses corner_hz and has a 0..-180 degree phase transition.
    Second order uses center_hz and q and has a 0..-360 degree phase winding.
    These ideal sections are fitting candidates, not an A10D specification.
    """

    order: int
    center_hz: float
    q: float | None = None

    def __post_init__(self) -> None:
        if type(self.order) is not int or self.order not in (1, 2):
            raise ValueError("all-pass section order must be 1 or 2")
        center = finite_real_float(self.center_hz, "all-pass corner/center frequency")
        if center <= 0.0:
            raise ValueError("all-pass corner/center frequency must be finite and positive")
        object.__setattr__(self, "center_hz", center)
        if self.order == 1 and self.q is not None:
            raise ValueError("first-order all-pass section does not use Q")
        if self.order == 2:
            q = finite_real_float(self.q, "all-pass Q")
            if q <= 0.0:
                raise ValueError("second-order all-pass section requires finite positive Q")
            object.__setattr__(self, "q", q)


def first_order_all_pass(frequency_hz: np.ndarray, corner_hz: float) -> np.ndarray:
    """Evaluate H(s)=(1-s/wc)/(1+s/wc) at s=j*2*pi*f."""
    f = _frequency_grid(frequency_hz)
    corner_hz = finite_real_float(corner_hz, "corner frequency")
    if corner_hz <= 0.0:
        raise ValueError("corner frequency must be finite and positive")
    # Evaluate the low- and high-frequency forms separately. Direct f/corner
    # can overflow even though the all-pass limit is finite and well-defined.
    low = f <= corner_hz
    ratio = np.empty_like(f)
    ratio[low] = f[low] / corner_hz
    ratio[~low] = corner_hz / f[~low]
    result = np.empty(f.shape, dtype=np.complex128)
    result[low] = (1.0 - 1j * ratio[low]) / (1.0 + 1j * ratio[low])
    result[~low] = (ratio[~low] - 1j) / (ratio[~low] + 1j)
    if not np.all(np.isfinite(result.real)) or not np.all(np.isfinite(result.imag)):
        raise ValueError("first-order all-pass response is not numerically representable")
    return result


def second_order_all_pass(
    frequency_hz: np.ndarray, center_hz: float, q: float
) -> np.ndarray:
    """Evaluate a normalized second-order all-pass candidate at s=j*2*pi*f."""
    f = _frequency_grid(frequency_hz)
    center_hz = finite_real_float(center_hz, "center frequency")
    q = finite_real_float(q, "Q")
    if center_hz <= 0.0:
        raise ValueError("center frequency must be finite and positive")
    if q <= 0.0:
        raise ValueError("Q must be finite and positive")
    # Scale the high-frequency form by (center/f)^2 so neither x nor x*x
    # overflows. Both branches use a ratio whose magnitude is at most one.
    low = f <= center_hz
    ratio = np.empty_like(f)
    ratio[low] = f[low] / center_hz
    ratio[~low] = center_hz / f[~low]
    squared = np.square(ratio)
    # The low-frequency polynomial is evaluated in x=f/f0 form; the
    # high-frequency polynomial is divided by x^2. The real terms therefore
    # have opposite signs: 1-r^2 below center and r^2-1 above center.
    real_term = np.where(low, 1.0 - squared, squared - 1.0)
    # Form the ratio without dividing by an arbitrarily small Q. For Q <= 1,
    # multiply the real term by Q instead; this is algebraically equivalent
    # and keeps the imaginary term bounded by one. In particular, at f=f0
    # the exact response remains -1 even for the smallest positive float Q.
    if q <= 1.0:
        scaled_real_term = real_term * q
        scaled_imaginary_term = ratio
    else:
        scaled_real_term = real_term
        scaled_imaginary_term = ratio / q
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        numerator = scaled_real_term - 1j * scaled_imaginary_term
        denominator = scaled_real_term + 1j * scaled_imaginary_term
        result = numerator / denominator
    if (not np.all(np.isfinite(result.real))
            or not np.all(np.isfinite(result.imag))):
        raise ValueError("second-order all-pass response is not numerically representable")
    return result


def evaluate_all_pass_cascade(
    frequency_hz: np.ndarray, sections: Iterable[AllPassSection]
) -> np.ndarray:
    """Evaluate a cascade of ideal first-/second-order all-pass candidates."""
    f = _frequency_grid(frequency_hz)
    result = np.ones(f.shape, dtype=np.complex128)
    section_list = tuple(sections)
    if not section_list:
        return result
    for section in section_list:
        if not isinstance(section, AllPassSection):
            raise TypeError("sections must contain AllPassSection instances")
        if section.order == 1:
            result *= first_order_all_pass(f, section.center_hz)
        else:
            assert section.q is not None
            result *= second_order_all_pass(f, section.center_hz, section.q)
    return result
