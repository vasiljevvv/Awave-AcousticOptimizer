"""Validated, UI-independent domain models."""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np


A10D_CHANNEL_GROUPS = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))
A10D_REFERENCE_EMITTER = 1
A10D_MAX_DELAY_MS = 15.0


def _finite_real_float(value: object, label: str) -> float:
    """Validate a real scalar and normalize it to an immutable Python float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a real number")
    try:
        normalized = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"{label} must be finite")
    return normalized

def _real_float_array(values: object, label: str) -> np.ndarray:
    """Accept only real numeric array dtypes; never silently coerce bool/text/complex."""
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be a real numeric array") from exc
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{label} must be a real numeric array")
    try:
        return raw.astype(np.float64, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} cannot be represented as float64") from exc


@dataclass(frozen=True)
class DSPProfile:
    """Declared DSP capabilities; unsupported controls are absent, not emulated."""

    profile_id: str
    supports_phase_rotation: bool
    phase_rotation_angles_deg: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str):
            raise TypeError("DSP profile_id must be a string")
        if not self.profile_id.strip():
            raise ValueError("DSP profile_id must not be empty")
        if type(self.supports_phase_rotation) is not bool:
            raise TypeError("supports_phase_rotation must be a boolean")
        try:
            angles = tuple(self.phase_rotation_angles_deg)
        except TypeError as exc:
            raise TypeError("phase_rotation_angles_deg must be an iterable of integer settings") from exc
        if self.supports_phase_rotation:
            if (not angles
                    or angles[0] != 0
                    or any(type(v) is not int or not 0 <= v <= 360 or v % 6
                           for v in angles)
                    or tuple(sorted(set(angles))) != angles):
                raise ValueError("supported Phase Rotation angles must be unique, sorted A10D 6-degree steps")
        elif angles:
            raise ValueError("a DSP without Phase Rotation cannot declare rotation angles")
        object.__setattr__(self, "phase_rotation_angles_deg", angles)


GENERIC_DSP_PROFILE = DSPProfile("generic", False)
AWAVE_A10D_PROFILE = DSPProfile(
    "awave_a10d", True, tuple(range(0, 361, 6))
)


@dataclass(frozen=True)
class FrequencyResponse:
    """One REW-exported response. Phase is optional; magnitude alone is not complex FRF."""

    frequency_hz: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray | None = None
    source_name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.source_name, str):
            raise TypeError("source_name must be a string")
        f = _real_float_array(self.frequency_hz, "frequency")
        mag = _real_float_array(self.magnitude_db, "magnitude")
        phase = (
            None if self.phase_deg is None
            else _real_float_array(self.phase_deg, "phase")
        )
        if f.ndim != 1 or len(f) < 3 or mag.shape != f.shape:
            raise ValueError("frequency and magnitude must be matching 1D arrays with at least 3 bins")
        if not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
            raise ValueError("frequency grid must be finite, positive and strictly increasing")
        if not np.all(np.isfinite(mag)):
            raise ValueError("magnitude values must be finite")
        # A finite dB value can still overflow/underflow when converted to
        # linear pressure. Keep a 10 dB margin from float64 representability
        # limits so complex FRFs remain finite and non-zero after construction.
        max_linear_db = 20.0 * math.log10(np.finfo(np.float64).max) - 10.0
        min_linear_db = 20.0 * math.log10(np.nextafter(0.0, 1.0)) + 10.0
        if np.any(mag > max_linear_db) or np.any(mag < min_linear_db):
            raise ValueError(
                "magnitude values exceed the finite non-zero float64 complex-FRF range"
            )
        if phase is not None:
            if phase.shape != f.shape or not np.all(np.isfinite(phase)):
                raise ValueError("phase must be finite and match the frequency grid")
            if np.any(np.abs(phase / 360.0) >= 2.0 ** 52):
                raise ValueError(
                    "phase contains more than 2^52 cycles; fractional phase is not resolvable in float64"
                )
        f.setflags(write=False)
        mag.setflags(write=False)
        if phase is not None:
            phase.setflags(write=False)
        object.__setattr__(self, "frequency_hz", f)
        object.__setattr__(self, "magnitude_db", mag)
        object.__setattr__(self, "phase_deg", phase)

    @property
    def has_phase(self) -> bool:
        return self.phase_deg is not None

    @property
    def wrapped_phase_deg(self) -> np.ndarray:
        """Return phase in [-180, 180); wrapping does not alter the complex FRF."""
        if self.phase_deg is None:
            raise ValueError("wrapped phase unavailable: imported file has no phase column")
        result = np.remainder(self.phase_deg + 180.0, 360.0) - 180.0
        result.setflags(write=False)
        return result

    @property
    def unwrapped_phase_deg(self) -> np.ndarray:
        """Return shortest-path phase unwrap; assumes adjacent samples differ by <180°."""
        if self.phase_deg is None:
            raise ValueError("unwrapped phase unavailable: imported file has no phase column")
        wrapped = self.wrapped_phase_deg
        result = np.rad2deg(np.unwrap(np.deg2rad(wrapped)))
        result.setflags(write=False)
        return result

    @property
    def complex_response(self) -> np.ndarray:
        if self.phase_deg is None:
            raise ValueError("complex response unavailable: imported file has no phase column")
        amplitude = np.power(10.0, self.magnitude_db / 20.0)
        # Reduce unwrapped degrees before radians conversion. This preserves
        # exact full-turn equivalence (e.g. 0°, 360°, 720°) and avoids feeding
        # unnecessarily large angles to the trigonometric implementation.
        wrapped_phase = np.remainder(self.phase_deg, 360.0)
        result = amplitude * np.exp(1j * np.deg2rad(wrapped_phase))
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class ImpulseResponse:
    """Raw REW impulse response samples with their original time base."""

    start_time_s: float
    sample_interval_s: float
    sample_rate_hz: float
    amplitude: np.ndarray
    timing_reference: str = ""
    source_name: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.timing_reference, str):
            raise TypeError("timing_reference must be a string")
        if not isinstance(self.source_name, str):
            raise TypeError("source_name must be a string")
        values = _real_float_array(self.amplitude, "impulse response amplitude")
        if values.ndim != 1 or len(values) < 3 or not np.all(np.isfinite(values)):
            raise ValueError("impulse response must contain at least three finite 1D samples")
        start_time = _finite_real_float(self.start_time_s, "start_time_s")
        sample_interval = _finite_real_float(self.sample_interval_s, "sample_interval_s")
        sample_rate = _finite_real_float(self.sample_rate_hz, "sample_rate_hz")
        if sample_interval <= 0 or sample_rate <= 0:
            raise ValueError("impulse response sample interval and sample rate must be positive")
        if not math.isclose(
            sample_interval * sample_rate, 1.0, rel_tol=2e-3, abs_tol=2e-3
        ):
            raise ValueError("impulse response sample interval conflicts with sample rate")
        span_s = (len(values) - 1) * sample_interval
        end_time_s = start_time + span_s
        if not math.isfinite(span_s) or not math.isfinite(end_time_s):
            raise ValueError("impulse response time axis exceeds finite float64 range")
        time_scale = max(abs(start_time), abs(end_time_s))
        if time_scale > 0.0 and sample_interval < np.spacing(time_scale):
            raise ValueError(
                "impulse response sample interval is too small to preserve a strictly increasing time axis"
            )
        time_axis_ms = (
            start_time + np.arange(len(values), dtype=np.float64) * sample_interval
        ) * 1000.0
        if not np.all(np.isfinite(time_axis_ms)):
            raise ValueError("impulse response millisecond time axis exceeds finite float64 range")
        if np.any(np.diff(time_axis_ms) <= 0.0):
            raise ValueError("impulse response millisecond time axis must be strictly increasing")
        values.setflags(write=False)
        object.__setattr__(self, "start_time_s", start_time)
        object.__setattr__(self, "sample_interval_s", sample_interval)
        object.__setattr__(self, "sample_rate_hz", sample_rate)
        object.__setattr__(self, "amplitude", values)

    @property
    def time_ms(self) -> np.ndarray:
        values = (self.start_time_s + np.arange(len(self.amplitude)) * self.sample_interval_s) * 1000.0
        values.setflags(write=False)
        return values


@dataclass(frozen=True)
class EmitterAssignment:
    physical_index: int
    name: str
    channel_group: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.physical_index) is not int or not 0 <= self.physical_index < 7:
            raise ValueError("physical_index must be an integer in range 0..6")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("emitter name must be a non-empty string")
        try:
            channels = tuple(self.channel_group)
        except TypeError as exc:
            raise TypeError("channel_group must be an iterable of channel numbers") from exc
        if any(type(channel) is not int for channel in channels):
            raise TypeError("channel_group entries must be integers")
        if channels != A10D_CHANNEL_GROUPS[self.physical_index]:
            raise ValueError("channel group does not match the fixed A10D physical map")
        object.__setattr__(self, "channel_group", channels)



@dataclass(frozen=True)
class AcousticFilterEdge:
    """User-declared acoustic HPF/LPF edge, not the DSP's electrical filter setting."""

    frequency_hz: float
    slope_db_per_octave: float

    def __post_init__(self) -> None:
        frequency = _finite_real_float(self.frequency_hz, "acoustic crossover frequency")
        slope = _finite_real_float(self.slope_db_per_octave, "acoustic slope")
        if frequency <= 0:
            raise ValueError("acoustic crossover frequency must be finite and positive")
        if not 0 < slope <= 96:
            raise ValueError("acoustic slope must be finite and within (0, 96] dB/octave")
        object.__setattr__(self, "frequency_hz", frequency)
        object.__setattr__(self, "slope_db_per_octave", slope)


@dataclass(frozen=True)
class EmitterAcousticCrossover:
    """Acoustic HPF/LPF declaration for one physical emitter; None means explicitly off."""

    physical_index: int
    high_pass: AcousticFilterEdge | None
    low_pass: AcousticFilterEdge | None

    def __post_init__(self) -> None:
        if type(self.physical_index) is not int or not 0 <= self.physical_index < 7:
            raise ValueError("physical_index must be in range 0..6")
        if self.high_pass is not None and not isinstance(self.high_pass, AcousticFilterEdge):
            raise TypeError("high_pass must be AcousticFilterEdge or None (explicitly off)")
        if self.low_pass is not None and not isinstance(self.low_pass, AcousticFilterEdge):
            raise TypeError("low_pass must be AcousticFilterEdge or None (explicitly off)")


@dataclass(frozen=True)
class A10DAcousticCrossoverSet:
    """Complete acoustic crossover declarations for all seven physical emitters."""

    emitters: tuple[EmitterAcousticCrossover, ...]

    def __post_init__(self) -> None:
        try:
            emitters = tuple(self.emitters)
        except TypeError as exc:
            raise TypeError("emitters must be an iterable of crossover declarations") from exc
        if len(emitters) != 7:
            raise ValueError("acoustic crossover declarations are required for all seven emitters")
        if any(not isinstance(item, EmitterAcousticCrossover) for item in emitters):
            raise TypeError("each emitter declaration must be EmitterAcousticCrossover")
        if tuple(item.physical_index for item in emitters) != tuple(range(7)):
            raise ValueError("acoustic crossover declarations must follow the fixed physical emitter order")
        object.__setattr__(self, "emitters", emitters)

    def require_usable(self) -> tuple[EmitterAcousticCrossover, ...]:
        return self.emitters


@dataclass(frozen=True)
class A10DEmitterState:
    delay_ms: float
    polarity_deg: int
    phase_rotation_deg: int

    def __post_init__(self) -> None:
        delay = _finite_real_float(self.delay_ms, "delay")
        if not 0.0 <= delay <= A10D_MAX_DELAY_MS:
            raise ValueError("A10D delay must be finite and within 0..15 ms")
        object.__setattr__(self, "delay_ms", delay)
        if type(self.polarity_deg) is not int or self.polarity_deg not in (0, 180):
            raise ValueError("polarity must be 0 or 180 degrees")
        if (type(self.phase_rotation_deg) is not int
                or not 0 <= self.phase_rotation_deg <= 360
                or self.phase_rotation_deg % 6):
            raise ValueError("Phase Rotation must be 0..360 degrees in 6-degree steps")


@dataclass(frozen=True)
class A10DBaseline:
    """User-entered state; the DSP provides no read-back telemetry."""

    emitters: tuple[A10DEmitterState | None, ...]
    user_confirmed: bool = False

    def __post_init__(self) -> None:
        try:
            emitters = tuple(self.emitters)
        except TypeError as exc:
            raise TypeError("baseline emitters must be an iterable of emitter states") from exc
        if len(emitters) != 7:
            raise ValueError("A10D baseline must contain exactly seven physical emitters")
        if any(value is not None and not isinstance(value, A10DEmitterState)
               for value in emitters):
            raise TypeError("baseline entries must be A10DEmitterState or None")
        if type(self.user_confirmed) is not bool:
            raise TypeError("user_confirmed must be a boolean")
        object.__setattr__(self, "emitters", emitters)

    @property
    def complete(self) -> bool:
        return all(item is not None for item in self.emitters)

    def require_usable(self) -> tuple[A10DEmitterState, ...]:
        if not self.user_confirmed or not self.complete:
            raise ValueError("DSP baseline must be complete and explicitly user-confirmed")
        return tuple(item for item in self.emitters if item is not None)
