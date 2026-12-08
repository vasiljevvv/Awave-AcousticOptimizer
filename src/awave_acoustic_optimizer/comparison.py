"""Numerically explicit helpers for comparing REW measurements."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .models import FrequencyResponse, ImpulseResponse


@dataclass(frozen=True)
class MagnitudeDifference:
    """Difference between two magnitude responses on their shared log-frequency band."""

    rms_db: float
    mean_absolute_db: float
    peak_absolute_db: float
    peak_frequency_hz: float
    lower_frequency_hz: float
    upper_frequency_hz: float
    sample_count: int


def compare_magnitude_responses(
    first: FrequencyResponse,
    second: FrequencyResponse,
    *,
    sample_count: int | None = None,
) -> MagnitudeDifference:
    """Compare dB magnitudes only on the common band, interpolating in log10(f).

    No extrapolation is performed. The default grid has at most 4096 points and
    at least three points; it is based on the denser source response.
    """
    if not isinstance(first, FrequencyResponse) or not isinstance(second, FrequencyResponse):
        raise TypeError("both inputs must be FrequencyResponse instances")
    lower = max(float(first.frequency_hz[0]), float(second.frequency_hz[0]))
    upper = min(float(first.frequency_hz[-1]), float(second.frequency_hz[-1]))
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower < upper):
        raise ValueError("frequency responses have no common positive frequency interval")
    if sample_count is None:
        sample_count = min(4096, max(3, len(first.frequency_hz), len(second.frequency_hz)))
    if type(sample_count) is not int or sample_count < 3 or sample_count > 16384:
        raise ValueError("sample_count must be an integer in range 3..16384")

    grid_log = np.linspace(math.log10(lower), math.log10(upper), sample_count)
    grid_hz = np.power(10.0, grid_log)
    first_db = np.interp(grid_log, np.log10(first.frequency_hz), first.magnitude_db)
    second_db = np.interp(grid_log, np.log10(second.frequency_hz), second.magnitude_db)
    delta = first_db - second_db
    absolute = np.abs(delta)
    peak_index = int(np.argmax(absolute))
    return MagnitudeDifference(
        rms_db=float(np.sqrt(np.mean(np.square(delta)))),
        mean_absolute_db=float(np.mean(absolute)),
        peak_absolute_db=float(absolute[peak_index]),
        peak_frequency_hz=float(grid_hz[peak_index]),
        lower_frequency_hz=lower,
        upper_frequency_hz=upper,
        sample_count=sample_count,
    )


def impulse_responses_share_timing(
    first: ImpulseResponse,
    second: ImpulseResponse,
) -> bool:
    """Whether two raw REW impulses share a declared REW timing reference.

    Different start times and sample clocks are valid. Each trace retains its
    own REW time axis and is plotted without resampling or shifting.
    """
    if not isinstance(first, ImpulseResponse) or not isinstance(second, ImpulseResponse):
        return False
    first_reference = " ".join(first.timing_reference.split()).casefold()
    second_reference = " ".join(second.timing_reference.split()).casefold()
    unavailable_references = {
        "", "none", "no timing reference", "no reference", "not set", "disabled", "off"
    }
    if (
        first_reference in unavailable_references
        or second_reference in unavailable_references
        or first_reference != second_reference
    ):
        return False
    # REW time axes are expressed in seconds relative to the selected timing
    # reference. Different sample clocks are valid: each trace is plotted at
    # its own original timestamps, with no resampling or time shifting.
    return True
