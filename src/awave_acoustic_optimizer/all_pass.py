"""Optional analytical candidates for the Awave A10D All-Pass controls.

A10D UI observations support first- and second-order controls, but the
firmware transfer functions and parameter limits have not been independently
verified. These functions are therefore exploratory candidates only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .phase_models import first_order_all_pass, second_order_all_pass


@dataclass(frozen=True)
class A10DAllPassSetting:
    """One active AP section candidate; None at call sites means bypassed."""

    order: int
    frequency_hz: float
    q: float | None = None
    invert: bool = False

    def __post_init__(self) -> None:
        if type(self.order) is not int or self.order not in (1, 2):
            raise ValueError("A10D All-Pass order must be 1 or 2")
        if (isinstance(self.frequency_hz, bool)
                or not isinstance(self.frequency_hz, (int, float))
                or not math.isfinite(self.frequency_hz) or self.frequency_hz <= 0):
            raise ValueError("All-Pass frequency must be finite and positive")
        if type(self.invert) is not bool:
            raise TypeError("All-Pass Invert must be boolean")
        if self.order == 1 and self.q is not None:
            raise ValueError("first-order All-Pass does not have a Q parameter")
        if self.order == 2 and (
            isinstance(self.q, bool) or not isinstance(self.q, (int, float))
            or not math.isfinite(self.q) or self.q <= 0
        ):
            raise ValueError("second-order All-Pass requires finite positive Q")


def evaluate_a10d_all_pass(
    frequency_hz: np.ndarray, setting: A10DAllPassSetting
) -> np.ndarray:
    """Evaluate an ideal candidate response; this is not firmware emulation."""
    if not isinstance(setting, A10DAllPassSetting):
        raise TypeError("setting must be an A10DAllPassSetting")
    f = np.asarray(frequency_hz, dtype=np.float64)
    if setting.order == 1:
        response = first_order_all_pass(f, setting.frequency_hz)
    else:
        assert setting.q is not None
        response = second_order_all_pass(f, setting.frequency_hz, setting.q)
    if setting.invert:
        response = -response
    response = np.asarray(response, dtype=np.complex128)
    response.setflags(write=False)
    return response
