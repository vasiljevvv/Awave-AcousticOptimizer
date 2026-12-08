"""Phase-safe interpolation of complex REW frequency responses."""
from __future__ import annotations

import numpy as np

from .models import FrequencyResponse
from .numeric import finite_real_float, real_float_array


def interpolate_complex_response(
    response: FrequencyResponse,
    target_frequency_hz: np.ndarray,
    *,
    minimum_relative_amplitude: float = 1e-8,
) -> FrequencyResponse:
    """Interpolate complex FRF in log-frequency; never interpolate wrapped phase.

    Real and imaginary components are interpolated independently. Extrapolation
    is forbidden. Intervals approaching the complex origin relative to endpoint
    levels are rejected because phase is ill-conditioned there. This is a local
    linear model, not a reconstruction of the unknown physical response.
    """
    if not isinstance(response, FrequencyResponse):
        raise TypeError("response must be a FrequencyResponse")
    if not response.has_phase:
        raise ValueError("complex interpolation requires phase-bearing REW data")
    try:
        minimum_relative_amplitude = finite_real_float(
            minimum_relative_amplitude, "minimum_relative_amplitude"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "minimum_relative_amplitude must be finite and in [0, 1)"
        ) from exc
    if not 0.0 <= minimum_relative_amplitude < 1.0:
        raise ValueError("minimum_relative_amplitude must be finite and in [0, 1)")

    try:
        target = real_float_array(target_frequency_hz, "target frequency grid")
    except (TypeError, ValueError) as exc:
        raise ValueError("target frequency grid must be a real numeric array") from exc
    if (target.ndim != 1 or target.size < 3 or not np.all(np.isfinite(target))
            or np.any(target <= 0.0) or np.any(np.diff(target) <= 0.0)):
        raise ValueError("target frequency grid must be finite, positive, strictly increasing and contain >=3 bins")
    source_f = response.frequency_hz
    if target[0] < source_f[0] or target[-1] > source_f[-1]:
        raise ValueError("complex interpolation does not extrapolate beyond the measured band")

    source_h = response.complex_response
    source_log_f = np.log(source_f)
    target_log_f = np.log(target)
    interpolated = (
        np.interp(target_log_f, source_log_f, source_h.real)
        + 1j * np.interp(target_log_f, source_log_f, source_h.imag)
    )
    if not np.all(np.isfinite(interpolated.real)) or not np.all(np.isfinite(interpolated.imag)):
        raise ValueError("complex interpolation produced a non-finite response")

    right = np.clip(np.searchsorted(source_f, target, side="right"), 1, len(source_f) - 1)
    left = right - 1
    endpoint_scale = np.maximum(np.abs(source_h[left]), np.abs(source_h[right]))
    if np.any(np.abs(interpolated) <= float(minimum_relative_amplitude) * endpoint_scale):
        raise ValueError("complex interpolation approaches a response null; phase is ill-conditioned")

    return FrequencyResponse(
        target,
        20.0 * np.log10(np.abs(interpolated)),
        np.rad2deg(np.angle(interpolated)),
        source_name=response.source_name,
    )
