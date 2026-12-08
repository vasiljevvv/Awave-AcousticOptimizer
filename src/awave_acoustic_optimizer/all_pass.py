"""Optional digital RBJ-style All-Pass candidates for Awave A10D.

Second order follows the Audio EQ Cookbook biquad coefficients; first order
uses a prewarped bilinear-transform section. This is not proof of A10D firmware
implementation. Results remain exploratory pending hardware transfer tests.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .numeric import finite_real_float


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
        frequency = finite_real_float(self.frequency_hz, "All-Pass frequency")
        if frequency <= 0:
            raise ValueError("All-Pass frequency must be finite and positive")
        object.__setattr__(self, "frequency_hz", frequency)
        if type(self.invert) is not bool:
            raise TypeError("All-Pass Invert must be boolean")
        if self.order == 1 and self.q is not None:
            raise ValueError("first-order All-Pass does not have a Q parameter")
        if self.order == 2:
            if self.q is None:
                raise ValueError("second-order All-Pass requires finite positive Q")
            q = finite_real_float(self.q, "All-Pass Q")
            if q <= 0:
                raise ValueError("second-order All-Pass requires finite positive Q")
            object.__setattr__(self, "q", q)


def all_pass_setting_preference(
    setting: A10DAllPassSetting,
) -> tuple[int, float, float, int]:
    """Canonical ordering for mathematically tied exploratory All-Pass settings."""
    if not isinstance(setting, A10DAllPassSetting):
        raise TypeError("setting must be an A10DAllPassSetting")
    return (
        setting.order,
        setting.frequency_hz,
        -1.0 if setting.q is None else float(setting.q),
        int(setting.invert),
    )


def evaluate_a10d_all_pass(
    frequency_hz: np.ndarray,
    setting: A10DAllPassSetting,
    sample_rate_hz: float,
) -> np.ndarray:
    """Evaluate an RBJ-style digital candidate, not A10D firmware emulation."""
    if not isinstance(setting, A10DAllPassSetting):
        raise TypeError("setting must be an A10DAllPassSetting")
    from .rbj_all_pass import evaluate_rbj_all_pass
    return evaluate_rbj_all_pass(
        frequency_hz, order=setting.order,
        frequency_hz_center=setting.frequency_hz,
        sample_rate_hz=sample_rate_hz, q=setting.q, invert=setting.invert,
    )
