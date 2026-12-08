"""Pairwise complex-FRF alignment search; no audio I/O or DSP writes."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

from .models import DSPProfile, FrequencyResponse, GENERIC_DSP_PROFILE
from .numeric import (
    complex_float_array,
    finite_real_float,
    real_float_array,
    scale_complex_arrays,
    score_drop_exceeds_tolerance,
)


_PHASE_ROTATION_VALIDATION_ISSUER = object()


def _phase_rotation_model_fingerprint(
    frequency_hz: np.ndarray,
    angles_deg: tuple[int, ...],
    transfer: np.ndarray,
) -> str:
    """Stable digest binding validation evidence to the measured transfer matrix."""
    digest = hashlib.sha256()
    for label, values, dtype in (
        (b"frequency_hz", frequency_hz, np.float64),
        (b"angles_deg", angles_deg, np.int64),
        (b"transfer", transfer, np.complex128),
    ):
        array = np.ascontiguousarray(values, dtype=dtype)
        digest.update(label)
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PhaseRotationValidationEvidence:
    """Structured repeatability evidence produced by the hardware validation protocol.

    This is an auditable record of measured validation, not a cryptographic
    signature or proof that the operator entered truthful acquisition metadata.
    """

    run_ids: tuple[str, str]
    emitter_index: int
    reference_emitter_index: int
    measured_angles_deg: tuple[int, ...]
    frequency_bin_count: int
    sample_rate_hz: float
    measurement_ids: tuple[str, ...]
    source_model_sha256: str
    max_complex_nrmse: float
    max_magnitude_delta_rms_db: float
    max_phase_delta_rms_deg: float
    conditions_confirmed_by_user: bool
    protocol: str = "awave-a10d-phase-rotation-repeatability-v1"
    _issuer_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._issuer_token is not _PHASE_ROTATION_VALIDATION_ISSUER:
            raise ValueError("validation evidence can only be issued by the hardware repeatability validator")
        object.__setattr__(self, "_issuer_token", None)
        run_ids = tuple(self.run_ids)
        if (len(run_ids) != 2 or any(
            not isinstance(value, str) or not value.strip() for value in run_ids
        ) or run_ids[0] == run_ids[1]):
            raise ValueError("validation evidence requires two distinct non-empty acquisition run IDs")
        object.__setattr__(self, "run_ids", run_ids)
        if type(self.emitter_index) is not int or self.emitter_index not in (0, 2, 3, 4, 5, 6):
            raise ValueError("validation evidence must identify one non-reference physical emitter")
        if type(self.reference_emitter_index) is not int or self.reference_emitter_index != 1:
            raise ValueError("A10D validation must keep right CDT emitter 1 as the fixed reference")
        measured_angles = tuple(self.measured_angles_deg)
        if measured_angles != tuple(range(0, 361, 6)):
            raise ValueError("validation evidence must cover all 61 A10D Phase Rotation settings")
        object.__setattr__(self, "measured_angles_deg", measured_angles)
        if type(self.frequency_bin_count) is not int or self.frequency_bin_count < 8:
            raise ValueError("validation evidence requires at least eight common frequency bins")
        if (isinstance(self.sample_rate_hz, bool)
                or not isinstance(self.sample_rate_hz, (int, float))
                or not math.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0.0):
            raise ValueError("validation evidence requires a finite positive sample rate")
        measurement_ids = tuple(self.measurement_ids)
        if (len(measurement_ids) != 122
                or any(not isinstance(value, str) or not value.strip() for value in measurement_ids)
                or len(set(measurement_ids)) != len(measurement_ids)):
            raise ValueError("validation evidence requires 122 unique REW measurement IDs")
        object.__setattr__(self, "measurement_ids", measurement_ids)
        object.__setattr__(self, "sample_rate_hz", float(self.sample_rate_hz))
        if (not isinstance(self.source_model_sha256, str)
                or len(self.source_model_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.source_model_sha256)):
            raise ValueError("validation evidence requires a lowercase SHA-256 model fingerprint")
        metrics = (
            self.max_complex_nrmse,
            self.max_magnitude_delta_rms_db,
            self.max_phase_delta_rms_deg,
        )
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value < 0.0 for value in metrics):
            raise ValueError("validation metrics must be finite non-negative real numbers")
        if self.max_complex_nrmse > 0.10:
            raise ValueError("repeatability complex NRMSE exceeds the 0.10 validation limit")
        if self.max_magnitude_delta_rms_db > 0.5:
            raise ValueError("repeatability magnitude deviation exceeds the 0.5 dB validation limit")
        if self.max_phase_delta_rms_deg > 10.0:
            raise ValueError("repeatability phase deviation exceeds the 10 degree validation limit")
        if type(self.conditions_confirmed_by_user) is not bool or not self.conditions_confirmed_by_user:
            raise ValueError("validation requires explicit confirmation of unchanged reference and DSP conditions")
        if self.protocol != "awave-a10d-phase-rotation-repeatability-v1":
            raise ValueError("unsupported Phase Rotation validation protocol")


@dataclass(frozen=True)
class PhaseRotationTransferModel:
    """Measured complex transfer response of an Awave DSP Phase Rotation control.

    Rows correspond to the listed hardware settings; columns correspond to
    frequency_hz. Values must describe the DSP transfer at each setting.
    The optimizer uses the ratio to the measured 0-degree row, so the input
    REW measurements remain the 0-degree baseline.
    """

    frequency_hz: np.ndarray
    angles_deg: tuple[int, ...]
    transfer: np.ndarray
    validated: bool = False
    provenance: str = ""
    validation_evidence: PhaseRotationValidationEvidence | None = None
    source_model_sha256: str | None = None
    _validation_source_model: PhaseRotationTransferModel | None = field(
        default=None, repr=False, compare=False
    )
    _source_frequency_indices: tuple[int, ...] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        try:
            f = real_float_array(self.frequency_hz, "Phase Rotation frequency")
            h = complex_float_array(self.transfer, "Phase Rotation transfer")
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "Phase Rotation frequency and transfer must use real and complex numeric arrays"
            ) from exc
        angles = tuple(self.angles_deg)
        if type(self.validated) is not bool:
            raise TypeError("validated must be a boolean")
        if not isinstance(self.provenance, str):
            raise TypeError("provenance must be a string")
        if self.validation_evidence is not None and not isinstance(
            self.validation_evidence, PhaseRotationValidationEvidence
        ):
            raise TypeError("validation_evidence must be PhaseRotationValidationEvidence or None")
        if self.validated != (self.validation_evidence is not None):
            raise ValueError(
                "validated Phase Rotation models require structured repeatability evidence; "
                "a provenance string alone is insufficient"
            )
        if self.validated and not self.provenance.strip():
            raise ValueError("a validated Phase Rotation model requires non-empty provenance")
        if self.validated and angles != tuple(range(0, 361, 6)):
            raise ValueError(
                "a validated A10D Phase Rotation model must cover all 61 settings from 0 to 360 degrees"
            )
        if self.validated and self.validation_evidence.measured_angles_deg != angles:
            raise ValueError("validation evidence angles must match the validated transfer model")
        if f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f)):
            raise ValueError("Phase Rotation model needs a finite frequency grid")
        if np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0):
            raise ValueError("Phase Rotation model frequency grid must be positive and increasing")
        if (not angles or 0 not in angles
                or any(type(a) is not int or not 0 <= a <= 360 or a % 6
                       for a in angles)
                or len(set(angles)) != len(angles)):
            raise ValueError("Phase Rotation model angles must include unique 6-degree settings and 0")
        if h.shape != (len(angles), len(f)):
            raise ValueError("transfer matrix shape must be (angle_count, frequency_count)")
        if not np.all(np.isfinite(h.real)) or not np.all(np.isfinite(h.imag)):
            raise ValueError("Phase Rotation transfer values must be finite")
        if np.any((h.real == 0.0) & (h.imag == 0.0)):
            raise ValueError("Phase Rotation transfer values must be non-zero")
        if self.validated:
            source_model = self._validation_source_model
            source_indices = self._source_frequency_indices
            if source_model is None:
                if source_indices is not None:
                    raise ValueError("root Phase Rotation models cannot declare source frequency indices")
                fingerprint = _phase_rotation_model_fingerprint(f, angles, h)
                source_fingerprint = fingerprint
                if (self.source_model_sha256 is not None
                        and self.source_model_sha256 != fingerprint):
                    raise ValueError("Phase Rotation transfer matrix does not match its supplied source fingerprint")
                if fingerprint != self.validation_evidence.source_model_sha256:
                    raise ValueError("Phase Rotation transfer matrix does not match its validation evidence fingerprint")
            else:
                if (not isinstance(source_model, PhaseRotationTransferModel)
                        or not source_model.validated
                        or source_model._validation_source_model is not None):
                    raise ValueError("derived Phase Rotation model requires its validated root source model")
                if source_indices is None:
                    raise ValueError("derived Phase Rotation model requires source frequency indices")
                source_indices = tuple(source_indices)
                if (len(source_indices) != len(f)
                        or any(type(index) is not int for index in source_indices)
                        or any(index < 0 or index >= len(source_model.frequency_hz)
                               for index in source_indices)
                        or any(right <= left for left, right in zip(source_indices, source_indices[1:]))):
                    raise ValueError("derived Phase Rotation source frequency indices are invalid")
                if (source_model.validation_evidence != self.validation_evidence
                        or source_model.source_model_sha256 != self.source_model_sha256
                        or not np.array_equal(f, source_model.frequency_hz[list(source_indices)])
                        or not np.array_equal(h, source_model.transfer[:, list(source_indices)])):
                    raise ValueError("derived Phase Rotation transfer does not match its validated source model")
                object.__setattr__(self, "_source_frequency_indices", source_indices)
                source_fingerprint = source_model.source_model_sha256
            object.__setattr__(self, "source_model_sha256", source_fingerprint)
        elif (self.source_model_sha256 is not None
              or self._validation_source_model is not None
              or self._source_frequency_indices is not None):
            raise ValueError("unvalidated Phase Rotation models cannot carry validation lineage")
        f.setflags(write=False)
        h.setflags(write=False)
        object.__setattr__(self, "frequency_hz", f)
        object.__setattr__(self, "angles_deg", angles)
        object.__setattr__(self, "transfer", h)

    def restrict_frequency(self, mask: np.ndarray) -> PhaseRotationTransferModel:
        """Return a frequency subset while preserving verifiable validation lineage.

        A validated subset is accepted only when its bins and complex transfer
        values exactly match the corresponding bins of the original validated
        model. This prevents callers from reusing a source digest with altered
        transfer data.
        """
        selection = np.asarray(mask)
        if selection.dtype != np.bool_ or selection.ndim != 1 or selection.shape != self.frequency_hz.shape:
            raise ValueError("Phase Rotation frequency mask must be a boolean vector matching the model grid")
        indices = np.flatnonzero(selection)
        if len(indices) < 3 or np.any(np.diff(indices) != 1):
            raise ValueError("Phase Rotation frequency subset must contain at least three contiguous bins")
        if not self.validated:
            return PhaseRotationTransferModel(
                frequency_hz=self.frequency_hz[selection],
                angles_deg=self.angles_deg,
                transfer=self.transfer[:, selection],
                provenance=self.provenance,
            )
        root = self._validation_source_model or self
        current_indices = (
            np.arange(len(self.frequency_hz), dtype=np.int64)
            if self._source_frequency_indices is None
            else np.asarray(self._source_frequency_indices, dtype=np.int64)
        )
        root_indices = tuple(int(index) for index in current_indices[indices])
        return PhaseRotationTransferModel(
            frequency_hz=self.frequency_hz[selection],
            angles_deg=self.angles_deg,
            transfer=self.transfer[:, selection],
            validated=True,
            provenance=self.provenance,
            validation_evidence=self.validation_evidence,
            source_model_sha256=self.source_model_sha256,
            _validation_source_model=root,
            _source_frequency_indices=root_indices,
        )

    def relative_response(self, angle_deg: int) -> np.ndarray:
        """Return the complex change from the 0-degree DSP setting."""
        if (not isinstance(angle_deg, (int, np.integer))
                or isinstance(angle_deg, (bool, np.bool_))):
            raise TypeError("Phase Rotation angle must be an integer DSP setting")
        angle_deg = int(angle_deg)
        try:
            row = self.angles_deg.index(angle_deg)
            zero_row = self.angles_deg.index(0)
        except ValueError as exc:
            raise ValueError(f"Phase Rotation model has no {angle_deg}-degree row") from exc
        # Finite, non-zero matrix entries do not guarantee a representable
        # relative transfer: division can overflow or underflow at extreme
        # but finite magnitudes. Reject such a model response explicitly
        # rather than letting NaN/Inf poison the optimizer's score ordering.
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            result = self.transfer[row] / self.transfer[zero_row]
        if (not np.all(np.isfinite(result.real))
                or not np.all(np.isfinite(result.imag))
                or np.any((result.real == 0.0) & (result.imag == 0.0))):
            raise ValueError(
                "Phase Rotation relative response is not numerically representable"
            )
        result.setflags(write=False)
        return result


@dataclass(frozen=True)
class PairAlignmentResult:
    delay_correction_ms: float
    polarity_deg: int
    phase_rotation_deg: int | None
    score: float
    overlap_bins: int
    evaluated_candidates: int
    phase_model_verified: bool = False
    phase_rotation_optimized: bool = False
    optimization_method: str = "exhaustive_pair_grid"
    crossover_priority_hz: float | None = None
    delay_score_spread: float = 0.0
    nonlocal_delay_margin: float | None = None
    alternative_delay_ms: float | None = None
    delay_resolution_ms: float = 0.0
    delay_alias_period_ms: float | None = None
    frequency_step_relative_deviation: float | None = None
    delay_boundary_peak: bool = False
    delay_local_peak_count: int = 0
    competing_local_peak_margin: float | None = None
    frequency_span_octaves: float | None = None
    median_frequency_step_hz: float | None = None
    maximum_frequency_gap_hz: float | None = None
    maximum_gap_to_median_ratio: float | None = None
    median_log_frequency_step_octaves: float | None = None
    maximum_log_frequency_gap_octaves: float | None = None
    bins_per_octave: float | None = None
    crossover_priority_multiplier: float = 8.0


def _stable_positive_median(values: np.ndarray) -> float:
    """Median positive finite values without overflowing an even midpoint."""
    try:
        ordered = np.sort(real_float_array(values, "median values"))
    except (TypeError, ValueError) as exc:
        raise ValueError("median values must be real numeric values") from exc
    if ordered.ndim != 1 or len(ordered) == 0:
        raise ValueError("median requires a non-empty one-dimensional array")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        result = float(ordered[middle])
    else:
        lower = float(ordered[middle - 1])
        upper = float(ordered[middle])
        result = lower + 0.5 * (upper - lower)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("positive frequency-step median is not representable")
    return result


def _delay_frequency_diagnostics(
    frequency_hz: np.ndarray,
) -> tuple[float, float | None, float | None]:
    """Estimate delay resolution and uniform-grid alias period from bandwidth.

    1000 / bandwidth_hz is the first-null scale for a rectangular frequency
    aperture, not a confidence interval. A discrete alias period is reported
    only when frequency spacing is numerically uniform; it is not inferred
    from logarithmic or irregular grids. Unrepresentable diagnostics fail
    closed instead of returning infinity in an otherwise valid result object.
    """
    try:
        f = real_float_array(frequency_hz, "frequency grid")
    except (TypeError, ValueError) as exc:
        raise ValueError("frequency grid must contain real numeric values") from exc
    if (f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("delay diagnostics require a finite positive increasing frequency grid")
    bandwidth = float(f[-1] - f[0])
    if not math.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("frequency bandwidth must be finite and positive")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        resolution_ms = float(1000.0 / bandwidth)
    if not math.isfinite(resolution_ms) or resolution_ms <= 0.0:
        raise ValueError("delay resolution is outside the representable float64 range")
    steps = np.diff(f)
    median_step = _stable_positive_median(steps)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        relative_steps = steps / median_step
        relative_deviation = float(np.max(np.abs(relative_steps - 1.0)))
    if not math.isfinite(relative_deviation):
        raise ValueError("frequency-step deviation is outside the representable float64 range")
    alias_period_ms = None
    if relative_deviation <= 1e-6:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            alias_period_ms = float(1000.0 / median_step)
        if not math.isfinite(alias_period_ms) or alias_period_ms <= 0.0:
            raise ValueError("delay alias period is outside the representable float64 range")
    return resolution_ms, alias_period_ms, relative_deviation


def _frequency_support_diagnostics(
    frequency_hz: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """Describe actual contiguous frequency support without bridging gaps."""
    try:
        f = real_float_array(frequency_hz, "frequency support grid")
    except (TypeError, ValueError) as exc:
        raise ValueError("frequency support grid must contain real numeric values") from exc
    if (f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency support must be finite, positive and increasing")
    steps = np.diff(f)
    median_step = _stable_positive_median(steps)
    maximum_gap = float(np.max(steps))
    # REW PPO grids are geometrically spaced: absolute Hz steps grow with
    # frequency even when sampling is uniform in log frequency. Measure gaps
    # in octaves, using log1p to preserve adjacent float64 bins.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        relative_steps = steps / f[:-1]
    log_steps = np.empty_like(relative_steps)
    finite_relative = np.isfinite(relative_steps)
    log_steps[finite_relative] = np.log1p(relative_steps[finite_relative]) / math.log(2.0)
    if np.any(~finite_relative):
        log_steps[~finite_relative] = (
            np.log2(f[1:][~finite_relative]) - np.log2(f[:-1][~finite_relative])
        )
    median_log_step = _stable_positive_median(log_steps)
    maximum_log_gap = float(np.max(log_steps))
    # Sum adjacent log2 intervals rather than subtracting rounded endpoint logs;
    # this preserves octave span when the endpoints are neighboring float64 bins.
    span_octaves = float(math.fsum(float(value) for value in log_steps))
    bins_per_octave = float((len(f) - 1) / span_octaves)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        gap_ratio = float(maximum_log_gap / median_log_step)
    if (not math.isfinite(span_octaves) or span_octaves <= 0.0
            or not math.isfinite(bins_per_octave) or bins_per_octave <= 0.0
            or not math.isfinite(gap_ratio) or gap_ratio < 1.0):
        raise ValueError("frequency support diagnostics are outside the representable float64 range")
    return (
        span_octaves, median_step, maximum_gap, gap_ratio, bins_per_octave,
        median_log_step, maximum_log_gap,
    )


def _delay_ambiguity_diagnostics(
    delays_ms: np.ndarray, best_by_delay: np.ndarray, best_delay_ms: float
) -> tuple[float, float | None, float | None]:
    """Quantify tested-grid flatness and the strongest nonlocal alternative.

    Alternatives must be at least two minimum grid steps from the selected
    delay, avoiding the immediate neighboring samples of the same peak.
    These are search-grid diagnostics, not statistical confidence estimates.
    """
    try:
        scores = real_float_array(best_by_delay, "delay scores")
        delays = real_float_array(delays_ms, "delay candidates")
    except (TypeError, ValueError) as exc:
        raise ValueError("delay scores and candidates must be real numeric arrays") from exc
    if (scores.ndim != 1 or delays.ndim != 1 or scores.shape != delays.shape
            or len(delays) == 0 or not np.all(np.isfinite(scores))
            or not np.all(np.isfinite(delays)) or np.any(np.diff(delays) <= 0.0)):
        raise ValueError("delay scores and candidates must be finite matching vectors with increasing delays")
    spread = float(np.max(scores) - np.min(scores))
    if len(delays) < 3:
        return spread, None, None
    minimum_step = float(np.min(np.diff(delays)))
    # Delay is measured in milliseconds: a fixed absolute tolerance can
    # exceed the entire candidate spacing for very fine grids. Use one ULP
    # below the two-step boundary and always exclude the selected candidate.
    separation = np.nextafter(2.0 * minimum_step, 0.0)
    distances = np.abs(delays - best_delay_ms)
    alternatives = (delays != best_delay_ms) & (distances >= separation)
    if not np.any(alternatives):
        return spread, None, None
    indices = np.flatnonzero(alternatives)
    alternative_index = int(indices[np.argmax(scores[indices])])
    alternative_score = float(scores[alternative_index])
    return (
        spread,
        max(0.0, float(np.max(scores)) - alternative_score),
        float(delays[alternative_index]),
    )



def _delay_peak_topology(
    delays_ms: np.ndarray, scores: np.ndarray
) -> tuple[bool, int, float | None]:
    """Describe boundary maxima and separated interior local peaks.

    Equal-score plateaus are treated as one peak. Endpoints are not counted as
    interior peaks; a best endpoint is separately flagged because the search
    interval may have truncated the optimum.
    """
    try:
        delays = real_float_array(delays_ms, "delay candidates")
        values = real_float_array(scores, "delay scores")
    except (TypeError, ValueError) as exc:
        raise ValueError("delay candidates and scores must be real numeric arrays") from exc
    if (delays.ndim != 1 or values.ndim != 1 or delays.shape != values.shape
            or len(delays) == 0 or not np.all(np.isfinite(delays))
            or not np.all(np.isfinite(values)) or np.any(np.diff(delays) <= 0.0)):
        raise ValueError("delay candidates and scores must be finite matching vectors with increasing delays")
    # A one-point search is valid when the caller's feasible A10D interval
    # collapses to the unchanged baseline (for example, at a 0 or 15 ms
    # hardware limit). It cannot establish an interior peak or alternatives,
    # but it must not invalidate an otherwise valid baseline evaluation.
    if len(delays) == 1:
        return True, 0, None
    peak_value = float(np.max(values))
    boundary_peak = bool(
        not score_drop_exceeds_tolerance(peak_value, float(values[0]), 1e-12)
        or not score_drop_exceeds_tolerance(peak_value, float(values[-1]), 1e-12)
    )
    runs: list[tuple[int, int, float]] = []
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or score_drop_exceeds_tolerance(
            max(float(values[index]), float(values[start])),
            min(float(values[index]), float(values[start])),
            1e-12,
        ):
            runs.append((start, index - 1, float(values[start])))
            start = index
    local_peaks: list[tuple[float, float]] = []
    for start, end, value in runs:
        if start == 0 or end == len(values) - 1:
            continue
        left = float(values[start - 1])
        right = float(values[end + 1])
        if (
            not score_drop_exceeds_tolerance(left, value, 1e-12)
            and not score_drop_exceeds_tolerance(right, value, 1e-12)
            and (
                score_drop_exceeds_tolerance(value, left, 1e-12)
                or score_drop_exceeds_tolerance(value, right, 1e-12)
            )
        ):
            center = 0.5 * (float(delays[start]) + float(delays[end]))
            local_peaks.append((value, center))
    local_peaks.sort(reverse=True)
    competing_margin = None
    if len(local_peaks) >= 2:
        competing_margin = max(
            0.0, math.fsum((local_peaks[0][0], -local_peaks[1][0]))
        )
    return boundary_peak, len(local_peaks), competing_margin


def _log_frequency_weights(frequency_hz: np.ndarray) -> np.ndarray:
    """Trapezoidal integration weights in log2-frequency.

    Compute adjacent log intervals with log1p(relative_delta), preserving
    narrow frequency spacing that can disappear when subtracting two rounded
    log2 values. Fall back to log differences only when the relative ratio
    itself is outside float64 range.
    """
    try:
        f = real_float_array(frequency_hz, "log-frequency grid")
    except (TypeError, ValueError) as exc:
        raise ValueError("log-frequency grid must contain real numeric values") from exc
    if (f.ndim != 1 or len(f) < 2 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("log-frequency grid must be finite, positive and increasing")
    delta = np.diff(f)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        relative = delta / f[:-1]
    intervals = np.empty_like(delta)
    finite_relative = np.isfinite(relative)
    intervals[finite_relative] = np.log1p(relative[finite_relative]) / math.log(2.0)
    if np.any(~finite_relative):
        intervals[~finite_relative] = (
            np.log2(f[1:][~finite_relative]) - np.log2(f[:-1][~finite_relative])
        )
    if not np.all(np.isfinite(intervals)) or np.any(intervals <= 0.0):
        raise ValueError("log-frequency intervals are not numerically resolvable")
    weights = np.empty_like(f)
    weights[0] = 0.5 * intervals[0]
    weights[-1] = 0.5 * intervals[-1]
    if len(f) > 2:
        weights[1:-1] = 0.5 * (intervals[:-1] + intervals[1:])
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("log-frequency quadrature weights are not representable")
    return weights



def _log2_frequency_ratio(frequency_hz: np.ndarray, anchor_hz: float) -> np.ndarray:
    """Compute log2(frequency / anchor) without ratio overflow or close-bin cancellation."""
    try:
        f = real_float_array(frequency_hz, "log-frequency ratio grid")
    except (TypeError, ValueError) as exc:
        raise ValueError("log-frequency ratio grid must contain real numeric values") from exc
    result = np.empty_like(f)
    above = f >= anchor_hz
    relative = np.empty_like(f)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        relative[above] = (f[above] - anchor_hz) / anchor_hz
        relative[~above] = (anchor_hz - f[~above]) / f[~above]
    finite = np.isfinite(relative)
    above_finite = above & finite
    below_finite = ~above & finite
    result[above_finite] = np.log1p(relative[above_finite]) / math.log(2.0)
    result[below_finite] = -np.log1p(relative[below_finite]) / math.log(2.0)
    fallback = ~finite
    if np.any(fallback):
        result[fallback] = np.log2(f[fallback]) - math.log2(anchor_hz)
    if not np.all(np.isfinite(result)):
        raise ValueError("log-frequency anchor distance is not numerically representable")
    return result


def crossover_weighted_log_frequency_weights(
    frequency_hz: np.ndarray,
    crossover_frequencies_hz: tuple[float, ...] | list[float] = (),
    *,
    multiplier: float = 8.0,
    sigma_octaves: float = 0.5,
    allow_outside_support: bool = False,
) -> np.ndarray:
    """Build normalized-in-shape log-frequency weights with additive anchors.

    Each declared acoustic junction contributes one Gaussian emphasis term.
    allow_outside_support is intended for sub-band diagnostics retaining a
    globally declared anchor; normal optimization keeps strict in-band checks.
    Contributions are added, not multiplied, so overlapping junctions cannot
    cause exponential weight amplification as the number of junctions grows.
    A single anchor preserves the previous single-crossover weighting curve.
    """
    try:
        f = real_float_array(frequency_hz, "crossover weighting frequency grid")
    except (TypeError, ValueError) as exc:
        raise ValueError("frequency grid must contain real numeric values") from exc
    if (f.ndim != 1 or len(f) < 3 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0)):
        raise ValueError("frequency grid must be finite, positive and increasing")
    if (isinstance(multiplier, bool) or not isinstance(multiplier, (int, float))
            or not math.isfinite(multiplier) or multiplier < 0.0):
        raise ValueError("crossover multiplier must be finite and non-negative")
    if (isinstance(sigma_octaves, bool) or not isinstance(sigma_octaves, (int, float))
            or not math.isfinite(sigma_octaves) or sigma_octaves <= 0.0):
        raise ValueError("crossover sigma must be finite and positive")
    anchors = tuple(crossover_frequencies_hz)
    if any(isinstance(anchor, bool) or not isinstance(anchor, (int, float))
           or not math.isfinite(anchor) or anchor <= 0.0 for anchor in anchors):
        raise ValueError("crossover frequencies must be finite and positive")
    if type(allow_outside_support) is not bool:
        raise TypeError("allow_outside_support must be a bool")
    if (not allow_outside_support
            and any(float(anchor) < f[0] or float(anchor) > f[-1] for anchor in anchors)):
        raise ValueError(
            "every crossover anchor must lie inside the measured frequency support"
        )
    base_weights = _log_frequency_weights(f)
    if not anchors or multiplier == 0.0:
        weights = base_weights
    else:
        gaussian_sum = np.zeros(f.shape, dtype=np.float64)
        for anchor in anchors:
            distance = _log2_frequency_ratio(f, float(anchor))
            gaussian_sum += np.exp(
                -0.5 * np.square(distance / float(sigma_octaves))
            )
        # Scale the emphasis before multiplication. The objective is a ratio,
        # so a common positive scale has no effect on its value.
        multiplier_scale = max(1.0, float(multiplier))
        anchor_count = float(len(anchors))
        emphasis = (
            (1.0 / multiplier_scale) / anchor_count
            + (float(multiplier) / multiplier_scale)
            * (gaussian_sum / anchor_count)
        )
        weights = base_weights * emphasis
    total = float(np.sum(weights))
    if (not np.all(np.isfinite(weights)) or np.any(weights <= 0.0)
            or not math.isfinite(total) or total <= 0.0):
        raise ValueError("crossover weights are not numerically representable")
    return weights / total



def delay_phase_transfer(
    frequency_hz: np.ndarray,
    delay_ms: float,
) -> np.ndarray:
    """Return exp(-j·2π·f·delay) with guarded float64 phase reduction.

    Rejects invalid grids, non-finite delays, overflow and cycle counts whose
    fractional part is no longer representable in float64. Shared by search,
    prediction and all group optimizers so every path uses the same convention.
    """
    try:
        f = real_float_array(frequency_hz, "delay phase frequency grid")
    except (TypeError, ValueError) as exc:
        raise ValueError("delay phase frequency grid must be a real numeric array") from exc
    if (f.ndim != 1 or len(f) < 1 or not np.all(np.isfinite(f))
            or np.any(f <= 0.0)):
        raise ValueError("delay phase frequency grid must be finite and positive")
    if (isinstance(delay_ms, (bool, np.bool_))
            or not isinstance(delay_ms, (int, float, np.integer, np.floating))
            or not math.isfinite(float(delay_ms))):
        raise ValueError("delay must be a finite real number")
    with np.errstate(over="ignore", invalid="ignore"):
        cycles = f * (float(delay_ms) / 1000.0)
    if (not np.all(np.isfinite(cycles))
            or np.any(np.abs(cycles) >= 2.0 ** 52)):
        raise ValueError(
            "delay candidate produces an unresolvable float64 phase advance"
        )
    phase_cycles = np.remainder(cycles, 1.0)
    return np.exp(-2j * np.pi * phase_cycles)




def scaled_complex_sum(
    responses: tuple[np.ndarray, ...] | list[np.ndarray],
) -> np.ndarray:
    """Sum finite complex pressure arrays after common scaling.

    Scaling prevents intermediate overflow when the final sum is representable.
    An all-zero input set is a valid all-zero pressure sum.
    """
    scale, normalized_items = scale_complex_arrays(
        responses, "coherent response"
    )
    if scale == 0.0:
        return np.zeros(normalized_items[0].shape, dtype=np.complex128)
    normalized = np.sum(np.stack(normalized_items), axis=0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total = normalized * scale
    lost_real = (normalized.real != 0.0) & (total.real == 0.0)
    lost_imag = (normalized.imag != 0.0) & (total.imag == 0.0)
    if (not np.all(np.isfinite(total.real))
            or not np.all(np.isfinite(total.imag))
            or np.any(lost_real) or np.any(lost_imag)):
        raise ValueError("coherent sum exceeds float64 representability")
    return total


def coherent_energy_ratio(
    responses: tuple[np.ndarray, ...] | list[np.ndarray],
    weights: np.ndarray,
) -> float:
    """Return weighted coherent-energy ratio without scale-induced overflow.

    The ratio is invariant to a common positive scale applied to every
    response. A shared normalization is therefore performed before summing
    complex pressure and incoherent magnitude bounds.
    """
    try:
        w = real_float_array(weights, "energy weights")
        scale, normalized = scale_complex_arrays(responses, "coherent response")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "coherent responses must be numeric real/complex arrays and "
            "energy weights must be real numeric arrays"
        ) from exc
    if (w.ndim != 1 or len(w) < 1 or not np.all(np.isfinite(w))
            or np.any(w < 0.0) or not np.any(w > 0.0)):
        raise ValueError("energy weights must be finite, non-negative and non-zero")
    w = w / float(np.max(w))
    if any(item.shape != w.shape for item in normalized):
        raise ValueError("all complex responses must match the energy weight grid")
    if scale <= 0.0:
        raise ValueError("complex responses have no usable energy")
    coherent = np.sum(np.stack(normalized), axis=0)
    magnitude_bound = np.sum(np.stack([np.abs(item) for item in normalized]), axis=0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        numerator = float(np.sum(w * np.square(np.abs(coherent))))
        denominator = float(np.sum(w * np.square(magnitude_bound)))
    if (not math.isfinite(numerator) or not math.isfinite(denominator)
            or denominator <= 0.0):
        raise ValueError("coherent energy ratio is not numerically representable")
    score = numerator / denominator
    if not math.isfinite(score):
        raise ValueError("coherent energy ratio is not numerically representable")
    return min(1.0, max(0.0, float(score)))


def apply_phase_rotation_transfer(
    response: np.ndarray,
    model: PhaseRotationTransferModel,
    angle_deg: int,
) -> np.ndarray:
    """Apply a measured relative Phase Rotation response with range checks."""
    try:
        values = complex_float_array(response, "source response")
    except (TypeError, ValueError) as exc:
        raise ValueError("source response must be a numeric real/complex array") from exc
    if (values.ndim != 1 or not np.all(np.isfinite(values.real))
            or not np.all(np.isfinite(values.imag))):
        raise ValueError("source response must be a finite complex vector")
    relative = model.relative_response(angle_deg)
    if relative.shape != values.shape:
        raise ValueError("Phase Rotation model response must match source response shape")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        adjusted = values * relative
    if (not np.all(np.isfinite(adjusted.real))
            or not np.all(np.isfinite(adjusted.imag))
            or np.any(((values.real != 0.0) | (values.imag != 0.0))
                      & (adjusted.real == 0.0) & (adjusted.imag == 0.0))):
        raise ValueError("Phase Rotation application is not numerically representable")
    return adjusted


def optimize_pair(
    reference: FrequencyResponse,
    target: FrequencyResponse,
    *,
    delay_candidates_ms: np.ndarray,
    dsp_profile: DSPProfile = GENERIC_DSP_PROFILE,
    phase_rotation_model: PhaseRotationTransferModel | None = None,
    measurement_phase_rotation_deg: int = 0,
    crossover_priority_hz: float | None = None,
    crossover_priority_multiplier: float = 8.0,
) -> PairAlignmentResult:
    """Find delay/polarity and, when supported and modeled, Phase Rotation.

    REW input FRFs are treated as the measured baseline. For Awave A10D the
    baseline Phase Rotation is 0 degrees; the optimizer may search the
    discrete hardware settings only when a frequency-dependent complex DSP
    transfer model is supplied. No constant-phase approximation is used.

    Generic DSP profiles do not expose or optimize Phase Rotation. Without a
    transfer model, A10D Phase Rotation remains at 0 degrees and is explicitly
    reported as not optimized. The supplied delay grid is explicit because
    the A10D delay increment is not assumed here.

    When crossover_priority_hz is supplied, the objective gives the
    crossover neighborhood additional weight (Gaussian in log-frequency,
    0.5-octave sigma, with the supplied multiplier at the center). Broadband
    agreement remains in the objective as a secondary constraint. The
    crossover anchor must come from the user-declared acoustic crossover
    configuration; it is not inferred from DSP electrical filter settings.
    """
    if not isinstance(reference, FrequencyResponse) or not isinstance(target, FrequencyResponse):
        raise TypeError("reference and target must be FrequencyResponse instances")
    if not isinstance(dsp_profile, DSPProfile):
        raise TypeError("dsp_profile must be a DSPProfile")
    if phase_rotation_model is not None and not isinstance(
        phase_rotation_model, PhaseRotationTransferModel
    ):
        raise TypeError("phase_rotation_model must be a PhaseRotationTransferModel or None")
    if not reference.has_phase or not target.has_phase:
        raise ValueError("both REW exports must contain phase; magnitude-only data cannot be aligned")
    f = reference.frequency_hz
    if not np.array_equal(f, target.frequency_hz):
        raise ValueError("pair FRFs must use the same frequency grid; resampling is not implicit")
    try:
        delays = real_float_array(delay_candidates_ms, "delay candidates")
    except (TypeError, ValueError) as exc:
        raise ValueError("delay candidates must be a real numeric array") from exc
    if (delays.ndim != 1 or len(delays) == 0 or not np.all(np.isfinite(delays))
            or np.any(np.diff(delays) <= 0.0)):
        raise ValueError("delay candidates must be finite and strictly increasing")
    if not np.any(delays == 0.0):
        raise ValueError("delay candidate grid must include zero exactly (exact zero baseline)")
    if crossover_priority_hz is not None:
        try:
            crossover_priority_hz = finite_real_float(
                crossover_priority_hz, "crossover priority frequency"
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("crossover priority frequency must be finite and positive") from exc
        if crossover_priority_hz <= 0:
            raise ValueError("crossover priority frequency must be finite and positive")
    try:
        crossover_priority_multiplier = finite_real_float(
            crossover_priority_multiplier, "crossover priority multiplier"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "crossover priority multiplier must be finite and non-negative"
        ) from exc
    if crossover_priority_multiplier < 0:
        raise ValueError("crossover priority multiplier must be finite and non-negative")

    if type(measurement_phase_rotation_deg) is not int or measurement_phase_rotation_deg != 0:
        raise ValueError("REW baseline must have been measured with Phase Rotation at 0 degrees")
    if phase_rotation_model is not None and not dsp_profile.supports_phase_rotation:
        raise ValueError("selected DSP profile does not support Phase Rotation")
    if phase_rotation_model is not None:
        if not phase_rotation_model.validated:
            raise ValueError("Phase Rotation model must be validated before optimization")
        if not np.array_equal(f, phase_rotation_model.frequency_hz):
            raise ValueError("Phase Rotation model must use the same frequency grid as the REW FRFs")
        missing_angles = set(dsp_profile.phase_rotation_angles_deg) - set(phase_rotation_model.angles_deg)
        if missing_angles:
            raise ValueError("Phase Rotation model must cover every supported A10D setting")
        rotation_angles = dsp_profile.phase_rotation_angles_deg
    elif dsp_profile.supports_phase_rotation:
        rotation_angles = (0,)
    else:
        rotation_angles = ()

    h_ref = reference.complex_response
    h_target = target.complex_response
    usable = (
        np.isfinite(h_ref.real) & np.isfinite(h_ref.imag)
        & np.isfinite(h_target.real) & np.isfinite(h_target.imag)
        & ((h_ref.real != 0.0) | (h_ref.imag != 0.0))
        & ((h_target.real != 0.0) | (h_target.imag != 0.0))
    )
    if np.count_nonzero(usable) < 3:
        raise ValueError("pair has fewer than three common non-zero complex FRF bins")
    indices = np.flatnonzero(usable)
    if np.any(np.diff(indices) != 1):
        raise ValueError("pair overlap contains gaps; split or explicitly qualify valid bands first")
    f = f[usable]
    a = h_ref[usable]
    b = h_target[usable]
    # The score is homogeneous in a common positive amplitude scale.
    # Normalize both FRFs before squaring so valid finite REW levels near
    # float64 limits cannot overflow the energy sums (or underflow them).
    amplitude_scale, (a, b) = scale_complex_arrays((a, b), "pair responses")
    if not math.isfinite(amplitude_scale) or amplitude_scale <= 0.0:
        raise ValueError("pair overlap has no numerically usable amplitude")
    weights = crossover_weighted_log_frequency_weights(
        f, () if crossover_priority_hz is None else (float(crossover_priority_hz),),
        multiplier=float(crossover_priority_multiplier),
    )
    # Keep the true global maximum separate from the selected candidate.
    # A tolerance-based tie relation is not transitive: comparing each new
    # score only with the previously selected (possibly slightly lower) score
    # can chain many sub-tolerance losses into a materially worse result.
    maximum_score = -1.0
    best_score = -1.0
    best_delay = 0.0
    best_polarity = 0
    best_rotation: int | None = 0 if dsp_profile.supports_phase_rotation else None
    best_preference: tuple[float, int, int, int] | None = None
    evaluated = 0
    delay_best_scores = np.full(len(delays), -np.inf, dtype=np.float64)
    polarities = (0, 180)
    for delay_index, delay_ms in enumerate(delays):
        delayed = b * delay_phase_transfer(f, float(delay_ms))
        for polarity_deg in polarities:
            polarity_factor = -1.0 if polarity_deg == 180 else 1.0
            for rotation_deg in rotation_angles or (None,):
                if rotation_deg is None or phase_rotation_model is None:
                    rotation_response = 1.0
                else:
                    rotation_response = phase_rotation_model.relative_response(rotation_deg)[usable]
                adjusted = delayed * polarity_factor * rotation_response
                # The measured Phase Rotation transfer can include a small
                # magnitude deviation from unity. Normalize each candidate by
                # its own incoherent energy bound rather than the unrotated
                # target magnitude; otherwise a candidate can exceed 1 and be
                # clipped into a false tie with a genuinely coherent solution.
                score = coherent_energy_ratio((a, adjusted), weights)
                evaluated += 1
                delay_best_scores[delay_index] = max(
                    delay_best_scores[delay_index], score
                )
                rotation_preference = 0 if rotation_deg is None else rotation_deg
                # Canonical tie-break: zero, smallest magnitude, then positive correction.
                # This avoids grid-order-dependent recommendations for symmetric optima.
                preference = (
                    abs(float(delay_ms)),
                    0 if float(delay_ms) >= 0.0 else 1,
                    polarity_deg,
                    rotation_preference,
                )
                if score > maximum_score:
                    maximum_score = score
                # Only candidates within tolerance of the true global maximum
                # participate in canonical tie-breaking. Never compare against
                # the selected candidate's score: that would permit tolerance
                # chaining as the candidate grid grows.
                eligible = not score_drop_exceeds_tolerance(maximum_score, score, 1e-12)
                if eligible and (
                    best_preference is None or preference < best_preference
                    or score_drop_exceeds_tolerance(maximum_score, best_score, 1e-12)
                ):
                    best_score = score
                    best_delay = float(delay_ms)
                    best_polarity = polarity_deg
                    best_preference = preference
                    if rotation_deg is not None:
                        best_rotation = rotation_deg

    delay_spread, delay_margin, alternative_delay = _delay_ambiguity_diagnostics(
        delays, delay_best_scores, best_delay
    )
    delay_resolution, alias_period, frequency_step_deviation = (
        _delay_frequency_diagnostics(f)
    )
    boundary_peak, local_peak_count, competing_peak_margin = _delay_peak_topology(
        delays, delay_best_scores
    )
    (span_octaves, median_step_hz, maximum_gap_hz,
     maximum_gap_ratio, bins_per_octave, median_log_step_octaves,
     maximum_log_gap_octaves) = _frequency_support_diagnostics(f)

    return PairAlignmentResult(
        delay_correction_ms=best_delay,
        polarity_deg=best_polarity,
        phase_rotation_deg=best_rotation,
        score=best_score,
        overlap_bins=len(f),
        evaluated_candidates=evaluated,
        phase_model_verified=bool(phase_rotation_model and phase_rotation_model.validated),
        phase_rotation_optimized=bool(phase_rotation_model),
        crossover_priority_hz=crossover_priority_hz,
        crossover_priority_multiplier=float(crossover_priority_multiplier),
        delay_score_spread=delay_spread,
        nonlocal_delay_margin=delay_margin,
        alternative_delay_ms=alternative_delay,
        delay_resolution_ms=delay_resolution,
        delay_alias_period_ms=alias_period,
        frequency_step_relative_deviation=frequency_step_deviation,
        delay_boundary_peak=boundary_peak,
        delay_local_peak_count=local_peak_count,
        competing_local_peak_margin=competing_peak_margin,
        frequency_span_octaves=span_octaves,
        median_frequency_step_hz=median_step_hz,
        maximum_frequency_gap_hz=maximum_gap_hz,
        maximum_gap_to_median_ratio=maximum_gap_ratio,
        median_log_frequency_step_octaves=median_log_step_octaves,
        maximum_log_frequency_gap_octaves=maximum_log_gap_octaves,
        bins_per_octave=bins_per_octave,
    )
