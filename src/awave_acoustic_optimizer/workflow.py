"""Staged, dependency-aware alignment workflow for the seven-emitter A10D system.

This module defines the product's approved optimization sequence. It contains
no GUI, audio I/O, REW capture, or DSP write operations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .models import A10DAcousticCrossoverSet, FrequencyResponse
from .numeric import finite_real_float


@dataclass(frozen=True)
class CrossoverPair:
    """A low-band emitter LPF meeting a high-band emitter HPF."""

    low_band_emitter: int
    high_band_emitter: int

    def __post_init__(self) -> None:
        for label, index in (
            ("low_band_emitter", self.low_band_emitter),
            ("high_band_emitter", self.high_band_emitter),
        ):
            if type(index) is not int or not 0 <= index < 7:
                raise ValueError(f"{label} must be an integer physical emitter index in range 0..6")
        if self.low_band_emitter == self.high_band_emitter:
            raise ValueError("crossover pair must reference two different physical emitters")


@dataclass(frozen=True)
class OptimizationStage:
    stage_id: str
    title: str
    required_emitters: tuple[int, ...]
    dependencies: tuple[str, ...]
    fixed_emitters: tuple[int, ...] = ()
    adjustable_emitters: tuple[int, ...] = ()
    crossover_pairs: tuple[CrossoverPair, ...] = ()
    mode: str = "pair"


STAGED_ALIGNMENT_PLAN: tuple[OptimizationStage, ...] = (
    OptimizationStage(
        stage_id="cdt_pair",
        title="CDT ES-02A: left / right",
        required_emitters=(0, 1),
        dependencies=(),
        fixed_emitters=(1,),
        adjustable_emitters=(0,),
        mode="pair",
    ),
    OptimizationStage(
        stage_id="r6_pair",
        title="Best Balance R6: left / right",
        required_emitters=(2, 3),
        dependencies=("cdt_pair",),
        fixed_emitters=(2,),
        adjustable_emitters=(3,),
        mode="pair",
    ),
    OptimizationStage(
        stage_id="front_joint",
        title="Joint front: both CDT + both R6",
        required_emitters=(0, 1, 2, 3),
        dependencies=("cdt_pair", "r6_pair"),
        fixed_emitters=(1,),
        adjustable_emitters=(0, 2, 3),
        crossover_pairs=(CrossoverPair(2, 0), CrossoverPair(3, 1)),
        mode="front_group",
    ),
    OptimizationStage(
        stage_id="sub_front",
        title="Recoil PW10D2 + front system",
        required_emitters=(0, 1, 2, 3, 6),
        dependencies=("front_joint",),
        fixed_emitters=(0, 1, 2, 3),
        adjustable_emitters=(6,),
        crossover_pairs=(CrossoverPair(6, 2), CrossoverPair(6, 3)),
        mode="subwoofer_integration",
    ),
    OptimizationStage(
        stage_id="rear_pair",
        title="Tonemix ICN-6MW: left / right",
        required_emitters=(4, 5),
        dependencies=("sub_front",),
        fixed_emitters=(5,),
        adjustable_emitters=(4,),
        mode="pair",
    ),
    OptimizationStage(
        stage_id="rear_fill",
        title="Rear Fill integration",
        required_emitters=(0, 1, 2, 3, 4, 5, 6),
        dependencies=("rear_pair",),
        fixed_emitters=(0, 1, 2, 3, 6),
        adjustable_emitters=(4, 5),
        mode="rear_fill",
    ),
)

_STAGE_BY_ID = {stage.stage_id: stage for stage in STAGED_ALIGNMENT_PLAN}


def get_stage(stage_id: str) -> OptimizationStage:
    """Return a stage by stable ID, raising KeyError for unknown stages."""
    return _STAGE_BY_ID[stage_id]


@dataclass(frozen=True)
class AlignmentProgress:
    """Immutable record of completed stages; stages cannot be skipped."""

    completed_stage_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if isinstance(self.completed_stage_ids, (str, bytes, Mapping)):
            raise TypeError("completed_stage_ids must be an iterable of stage ID strings")
        try:
            stage_ids = tuple(self.completed_stage_ids)
        except TypeError as exc:
            raise TypeError("completed_stage_ids must be an iterable of stage ID strings") from exc
        if any(not isinstance(stage_id, str) or not stage_id.strip() for stage_id in stage_ids):
            raise TypeError("completed_stage_ids must contain only non-empty strings")
        normalized = frozenset(stage_ids)
        unknown = normalized - _STAGE_BY_ID.keys()
        if unknown:
            raise ValueError(f"unknown completed stages: {sorted(unknown)}")
        object.__setattr__(self, "completed_stage_ids", normalized)

    def can_start(self, stage_id: str) -> bool:
        stage = get_stage(stage_id)
        return (
            stage_id not in self.completed_stage_ids
            and set(stage.dependencies).issubset(self.completed_stage_ids)
        )

    def mark_completed(self, stage_id: str) -> AlignmentProgress:
        stage = get_stage(stage_id)
        if stage_id in self.completed_stage_ids:
            raise ValueError(f"stage {stage_id!r} has already been completed")
        if not self.can_start(stage_id):
            missing = sorted(set(stage.dependencies) - self.completed_stage_ids)
            raise ValueError(f"stage {stage_id!r} is blocked by incomplete stages: {missing}")
        return AlignmentProgress(self.completed_stage_ids | {stage_id})


def validate_stage_measurements(
    stage_id: str,
    responses: Mapping[int, FrequencyResponse],
) -> None:
    """Require phase-bearing, grid-compatible REW FRFs for a stage's emitters."""
    stage = get_stage(stage_id)
    missing = set(stage.required_emitters) - responses.keys()
    if missing:
        raise ValueError(f"stage {stage_id!r} is missing REW responses for emitters: {sorted(missing)}")
    selected = [responses[index] for index in stage.required_emitters]
    if any(not response.has_phase for response in selected):
        raise ValueError("all stage measurements must contain phase; magnitude-only data are insufficient")
    reference_grid = selected[0].frequency_hz
    if any(not np.array_equal(reference_grid, item.frequency_hz) for item in selected[1:]):
        raise ValueError("all measurements in a stage must share the same REW frequency grid")


def declared_crossover_hint_hz(
    crossovers: A10DAcousticCrossoverSet,
    pair: CrossoverPair,
) -> float:
    """Return the geometric-mean search hint from the declared acoustic LPF/HPF.

    This is only a search hint. The measured acoustic junction must be found
    from the REW magnitude responses and is never assumed to equal this value.
    """
    if not isinstance(crossovers, A10DAcousticCrossoverSet):
        raise TypeError("crossovers must be a complete A10DAcousticCrossoverSet")
    if not isinstance(pair, CrossoverPair):
        raise TypeError("pair must be a CrossoverPair")
    low = crossovers.emitters[pair.low_band_emitter].low_pass
    high = crossovers.emitters[pair.high_band_emitter].high_pass
    if low is None or high is None:
        raise ValueError(
            "crossover optimization requires an active low-band LPF and high-band HPF declaration"
        )
    # Separate square roots avoid overflow/underflow in low*high while
    # preserving the geometric mean for the full positive float64 range.
    return float(np.sqrt(low.frequency_hz) * np.sqrt(high.frequency_hz))


@dataclass(frozen=True)
class CrossoverJunction:
    frequency_hz: float
    low_band_level_db: float
    high_band_level_db: float
    bracket_frequency_hz: tuple[float, float]
    hint_offset_octaves: float


def _log2_frequency_offset(frequency_hz: np.ndarray, anchor_hz: float) -> np.ndarray:
    """Compute log2(frequency/anchor) without close-bin cancellation."""
    frequency = np.asarray(frequency_hz, dtype=np.float64)
    result = np.empty_like(frequency)
    above = frequency >= anchor_hz
    relative = np.empty_like(frequency)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        relative[above] = (frequency[above] - anchor_hz) / anchor_hz
        relative[~above] = (anchor_hz - frequency[~above]) / frequency[~above]
    finite = np.isfinite(relative)
    result[above & finite] = np.log1p(relative[above & finite]) / math.log(2.0)
    result[~above & finite] = -np.log1p(relative[~above & finite]) / math.log(2.0)
    fallback = ~finite
    if np.any(fallback):
        result[fallback] = np.log2(frequency[fallback]) - math.log2(anchor_hz)
    if not np.all(np.isfinite(result)):
        raise ValueError("frequency-to-anchor octave distance is not numerically representable")
    return result


def find_measured_acoustic_junction(
    low_band: FrequencyResponse,
    high_band: FrequencyResponse,
    *,
    hint_frequency_hz: float,
    search_half_width_octaves: float = 1.0,
) -> CrossoverJunction | None:
    """Find a measured magnitude intersection near a declared crossover hint.

    Interpolation is linear in dB over log-frequency. If there is no crossing
    in the bounded search region, return None rather than substituting the
    nominal filter frequency.
    """
    if not isinstance(low_band, FrequencyResponse) or not isinstance(high_band, FrequencyResponse):
        raise TypeError("crossover inputs must be FrequencyResponse instances")
    if not np.array_equal(low_band.frequency_hz, high_band.frequency_hz):
        raise ValueError("crossover responses must share the same frequency grid")
    try:
        hint_frequency_hz = finite_real_float(hint_frequency_hz, "junction hint frequency")
        search_half_width_octaves = finite_real_float(
            search_half_width_octaves, "junction search half-width"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("junction hint and search width must be finite real numbers") from exc
    if hint_frequency_hz <= 0.0 or search_half_width_octaves <= 0.0:
        raise ValueError("junction hint and search width must be finite and positive")

    f = low_band.frequency_hz
    log_distance = np.abs(_log2_frequency_offset(f, hint_frequency_hz))
    mask = log_distance <= search_half_width_octaves
    indices = np.flatnonzero(mask)
    if len(indices) < 2:
        return None

    with np.errstate(over="ignore", invalid="ignore"):
        difference = low_band.magnitude_db - high_band.magnitude_db
    if not np.all(np.isfinite(difference)):
        raise ValueError(
            "crossover magnitude difference is outside the representable float64 range"
        )
    candidates: list[tuple[float, float, float, float, float, float]] = []
    for left, right in zip(indices[:-1], indices[1:]):
        y0, y1 = difference[left], difference[right]
        if y0 == 0.0 and y1 == 0.0:
            # Coincident curves over an interval do not define a unique
            # junction frequency.
            continue
        elif y0 == 0.0:
            fraction = 0.0
        elif y1 == 0.0:
            fraction = 1.0
        elif (y0 < 0.0 < y1) or (y1 < 0.0 < y0):
            # Avoid y0*y1: tiny same-sign differences can underflow to zero
            # and be misclassified as a crossing. Normalize magnitudes before
            # interpolation so opposite extreme finite values remain stable.
            scale = max(abs(float(y0)), abs(float(y1)))
            normalized_y0 = abs(float(y0)) / scale
            normalized_y1 = abs(float(y1)) / scale
            fraction = normalized_y0 / (normalized_y0 + normalized_y1)
        else:
            continue
        # log1p preserves adjacent-float spacing that can disappear in
        # log(f[right]) - log(f[left]). Fall back to log differences only
        # when the positive relative interval itself overflows.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            relative_interval = (f[right] - f[left]) / f[left]
        if math.isfinite(float(relative_interval)):
            log_interval = float(np.log1p(relative_interval))
            # expm1 retains a sub-ULP relative increment until it is scaled
            # back into Hz; adding it to log(f[left]) would round it away.
            crossing_hz = float(
                f[left] + f[left] * np.expm1(fraction * log_interval)
            )
        else:
            log_interval = float(np.log(f[right]) - np.log(f[left]))
            crossing_log_hz = float(np.log(f[left]) + fraction * log_interval)
            crossing_hz = float(np.exp(crossing_log_hz))
        offset = float(_log2_frequency_offset(
            np.asarray([crossing_hz], dtype=np.float64), hint_frequency_hz
        )[0])
        low_level = float(
            (1.0 - fraction) * low_band.magnitude_db[left]
            + fraction * low_band.magnitude_db[right]
        )
        high_level = float(
            (1.0 - fraction) * high_band.magnitude_db[left]
            + fraction * high_band.magnitude_db[right]
        )
        candidates.append((abs(offset), crossing_hz, low_level, high_level, float(f[left]), offset))
    if not candidates:
        return None

    _, crossing, low_level, high_level, bracket_low, selected_offset = min(
        candidates, key=lambda item: item[0]
    )
    right_index = int(np.searchsorted(f, bracket_low, side="left")) + 1
    bracket_high = float(f[min(right_index, len(f) - 1)])
    return CrossoverJunction(
        frequency_hz=crossing,
        low_band_level_db=low_level,
        high_band_level_db=high_level,
        bracket_frequency_hz=(bracket_low, bracket_high),
        hint_offset_octaves=selected_offset,
    )


def stage_crossover_junctions(
    stage_id: str,
    responses: Mapping[int, FrequencyResponse],
    crossovers: A10DAcousticCrossoverSet,
) -> dict[CrossoverPair, CrossoverJunction | None]:
    """Resolve each stage crossover from REW data, retaining missing crossings."""
    stage = get_stage(stage_id)
    validate_stage_measurements(stage_id, responses)
    results: dict[CrossoverPair, CrossoverJunction | None] = {}
    for pair in stage.crossover_pairs:
        hint = declared_crossover_hint_hz(crossovers, pair)
        results[pair] = find_measured_acoustic_junction(
            responses[pair.low_band_emitter],
            responses[pair.high_band_emitter],
            hint_frequency_hz=hint,
        )
    return results
