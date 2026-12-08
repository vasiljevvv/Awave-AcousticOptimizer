"""Complex-FRF prediction for proposed A10D state changes.

Predictions are mathematical overlays on imported REW measurements. They are
not a substitute for re-measurement: acoustic non-linearity, changed gains,
filters, cabin/occupant movement and undocumented DSP behavior are outside
this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from .alignment import PhaseRotationTransferModel, delay_phase_transfer
from .models import A10DEmitterState, FrequencyResponse
from .numeric import complex_float_array, real_float_array


def _complex_magnitude_db(response: np.ndarray) -> np.ndarray:
    """Convert complex pressure to dB without an arbitrary -300 dB floor."""
    magnitude = np.hypot(response.real, response.imag)
    minimum = np.nextafter(0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return 20.0 * np.log10(np.maximum(magnitude, minimum))


@dataclass(frozen=True)
class PredictedResponse:
    """Immutable predicted response on the exact source REW frequency grid."""

    frequency_hz: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray
    complex_response: np.ndarray

    def __post_init__(self) -> None:
        try:
            arrays = (
                real_float_array(self.frequency_hz, "predicted frequency"),
                real_float_array(self.magnitude_db, "predicted magnitude"),
                real_float_array(self.phase_deg, "predicted phase"),
                complex_float_array(self.complex_response, "predicted complex response"),
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("predicted response arrays must retain real/complex numeric types") from exc
        if any(value.ndim != 1 for value in arrays):
            raise ValueError("predicted response arrays must be one-dimensional")
        if any(value.shape != arrays[0].shape for value in arrays[1:]):
            raise ValueError("predicted response arrays must share one frequency grid")
        if len(arrays[0]) < 3 or not all(
            np.all(np.isfinite(value.real)) and np.all(np.isfinite(value.imag))
            for value in arrays
        ):
            raise ValueError("predicted response arrays must contain finite values")
        if np.any(arrays[0] <= 0.0) or np.any(np.diff(arrays[0]) <= 0.0):
            raise ValueError("predicted frequency grid must be positive and increasing")
        if np.any(np.abs(arrays[2] / 360.0) >= 2.0 ** 52):
            raise ValueError("predicted phase exceeds resolvable float64 cycle count")
        expected_magnitude = _complex_magnitude_db(arrays[3])
        if not np.allclose(arrays[1], expected_magnitude, rtol=0.0, atol=1e-8):
            raise ValueError("predicted magnitude must match the complex response")
        # Compare phase modulo one turn. Reducing the supplied phase first
        # avoids inaccurate trigonometric argument reduction for large valid
        # unwrapped phase values.
        predicted_wrapped = np.remainder(arrays[2], 360.0)
        complex_phase = np.angle(arrays[3], deg=True)
        phase_error = np.remainder(
            predicted_wrapped - complex_phase + 180.0, 360.0
        ) - 180.0
        if np.any(np.abs(phase_error) > 1e-7):
            raise ValueError("predicted phase must match the complex response")
        for value in arrays:
            value.setflags(write=False)
        for name, value in zip(
            ("frequency_hz", "magnitude_db", "phase_deg", "complex_response"), arrays
        ):
            object.__setattr__(self, name, value)


def predict_emitter_response(
    measured: FrequencyResponse,
    *,
    baseline_state: A10DEmitterState,
    proposed_state: A10DEmitterState,
    phase_rotation_model: PhaseRotationTransferModel | None = None,
) -> PredictedResponse:
    """Apply only the relative complex transfer of changed DSP controls.

    Positive delay delta is represented as exp(-j*2*pi*f*delta), matching
    the optimizer's correction convention. Polarity is applied as a relative
    sign change. Phase Rotation requires a measured model covering both
    requested settings; no constant-angle approximation is made.
    Magnitude-only source files are rejected.
    """
    if not isinstance(measured, FrequencyResponse) or not measured.has_phase:
        raise ValueError("prediction requires a complex REW response with phase")
    if not isinstance(baseline_state, A10DEmitterState):
        raise TypeError("baseline_state must be A10DEmitterState")
    if not isinstance(proposed_state, A10DEmitterState):
        raise TypeError("proposed_state must be A10DEmitterState")

    f = measured.frequency_hz
    transfer = delay_phase_transfer(
        f, proposed_state.delay_ms - baseline_state.delay_ms
    )
    if proposed_state.polarity_deg != baseline_state.polarity_deg:
        transfer = -transfer

    if proposed_state.phase_rotation_deg != baseline_state.phase_rotation_deg:
        if phase_rotation_model is None:
            raise ValueError("changed Phase Rotation requires a measured transfer model")
        if not phase_rotation_model.validated:
            raise ValueError("Phase Rotation transfer model is not validated")
        if not np.array_equal(f, phase_rotation_model.frequency_hz):
            raise ValueError("Phase Rotation model and REW response must share the exact frequency grid")
        baseline = phase_rotation_model.relative_response(baseline_state.phase_rotation_deg)
        proposed = phase_rotation_model.relative_response(proposed_state.phase_rotation_deg)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            rotation_delta = proposed / baseline
        if (not np.all(np.isfinite(rotation_delta.real))
                or not np.all(np.isfinite(rotation_delta.imag))
                or np.any(np.abs(rotation_delta) == 0.0)):
            raise ValueError(
                "relative Phase Rotation change is not numerically representable"
            )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            transfer = transfer * rotation_delta
        if (not np.all(np.isfinite(transfer.real))
                or not np.all(np.isfinite(transfer.imag))
                or np.any(np.abs(transfer) == 0.0)):
            raise ValueError("combined DSP transfer is not numerically representable")

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        predicted = measured.complex_response * transfer
    if not np.all(np.isfinite(predicted.real)) or not np.all(np.isfinite(predicted.imag)):
        raise ValueError("predicted complex response exceeds float64 representability")
    magnitude = _complex_magnitude_db(predicted)
    phase = np.angle(predicted, deg=True)
    return PredictedResponse(f, magnitude, phase, predicted)


def sum_predicted_responses(
    responses: Mapping[int, PredictedResponse],
) -> PredictedResponse:
    """Coherently sum emitters on one identical frequency grid.

    The result is a complex pressure sum, not an SPL arithmetic sum.
    """
    if not isinstance(responses, Mapping):
        raise TypeError("responses must be a mapping of physical emitter indices")
    if not responses:
        raise ValueError("at least one predicted emitter response is required")
    if any(type(index) is not int or not 0 <= index < 7 for index in responses):
        raise ValueError("emitter keys must be physical A10D indices in range 0..6")
    items = tuple(responses.values())
    if any(not isinstance(item, PredictedResponse) for item in items):
        raise TypeError("all responses must be PredictedResponse instances")
    f = items[0].frequency_hz
    if any(not np.array_equal(item.frequency_hz, f) for item in items[1:]):
        raise ValueError("coherent sum requires an identical frequency grid; resampling is not implicit")
    source_arrays = tuple(item.complex_response for item in items)
    scale = max(float(np.max(np.hypot(values.real, values.imag))) for values in source_arrays)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("coherent sum has no finite non-zero source amplitude")
    # Normalize before summation: finite source pressures can overflow during
    # an intermediate addition even when the final coherent sum is representable.
    normalized = np.stack([values / scale for values in source_arrays])
    normalized_total = np.sum(normalized, axis=0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total = normalized_total * scale
    if (not np.all(np.isfinite(total.real))
            or not np.all(np.isfinite(total.imag))
            or np.any((np.abs(normalized_total) > 0.0) & (np.abs(total) == 0.0))):
        raise ValueError("coherent sum exceeds float64 representability")
    magnitude = _complex_magnitude_db(total)
    phase = np.angle(total, deg=True)
    return PredictedResponse(f, magnitude, phase, total)
