"""Read-only adapter for importing measurements from a running REW instance.

REW loads its native .mdat files itself. This adapter reads the resulting
measurement list and raw (unsmoothed) frequency-response arrays over REW's
localhost HTTP API; it never invokes measurement, processing, or write commands.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, build_opener

import numpy as np

from .numeric import finite_real_float

from .models import FrequencyResponse, ImpulseResponse


class _RejectRedirectHandler(HTTPRedirectHandler):
    """Keep the loopback-only REW client from following redirects off-host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None




@dataclass(frozen=True)
class RewMeasurementSummary:
    uuid: str
    title: str
    sample_rate_hz: float | None
    rew_version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.uuid, str) or not self.uuid.strip():
            raise ValueError("REW measurement UUID must be a non-empty string")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("REW measurement title must be a non-empty string")
        if self.sample_rate_hz is not None:
            try:
                sample_rate = finite_real_float(self.sample_rate_hz, "REW sample rate")
            except (TypeError, ValueError) as exc:
                raise ValueError("REW sample rate must be finite and positive when supplied") from exc
            if sample_rate <= 0:
                raise ValueError("REW sample rate must be finite and positive when supplied")
            object.__setattr__(self, "sample_rate_hz", sample_rate)
        if self.rew_version is not None and (
            not isinstance(self.rew_version, str) or not self.rew_version.strip()
        ):
            raise ValueError("REW version must be a non-empty string when supplied")


def _decode_float32_array(encoded: str, *, label: str) -> np.ndarray:
    if not isinstance(encoded, str) or not encoded:
        raise ValueError(f"REW API response is missing {label} float data")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError(f"REW API returned invalid Base64 for {label}") from exc
    if len(raw) % 4:
        raise ValueError(f"REW API {label} byte count is not divisible by four")
    values = np.frombuffer(raw, dtype=">f4").astype(np.float64)
    if len(values) < 3 or not np.all(np.isfinite(values)):
        raise ValueError(f"REW API {label} must contain at least three finite float samples")
    return values


def frequency_response_from_api(payload: dict, *, source_name: str = "REW API") -> FrequencyResponse:
    """Decode one REW FrequencyResponse object without resampling or smoothing."""
    if not isinstance(payload, dict):
        raise TypeError("REW frequency response payload must be an object")
    smoothing = payload.get("smoothing")
    if not isinstance(smoothing, str) or smoothing.strip().casefold() not in {
        "none", "no smoothing", "off"
    }:
        raise ValueError(
            f"REW response is not explicitly unsmoothed (reported smoothing: {smoothing!r}); "
            "disable smoothing in REW and retry"
        )
    magnitude_data = payload.get("magnitude", payload.get("magnitudes"))
    phase_data = payload.get("phase", payload.get("phases"))
    magnitude = _decode_float32_array(magnitude_data, label="magnitude")
    phase = _decode_float32_array(phase_data, label="phase")
    if magnitude.shape != phase.shape:
        raise ValueError("REW magnitude and phase arrays have different lengths")

    try:
        start_hz = finite_real_float(payload["startFreq"], "REW startFreq")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("REW frequency response has no valid startFreq") from exc
    if start_hz <= 0:
        raise ValueError("REW startFreq must be finite and positive")

    ppo = payload.get("ppo")
    if ppo is not None:
        try:
            ppo_value = finite_real_float(ppo, "REW ppo")
        except (TypeError, ValueError) as exc:
            raise ValueError("REW ppo must be a finite real number") from exc
        if ppo_value <= 0:
            raise ValueError("REW ppo must be finite and positive")
        with np.errstate(over="ignore", invalid="ignore"):
            frequency = start_hz * np.power(2.0, np.arange(len(magnitude)) / ppo_value)
    else:
        try:
            step_hz = finite_real_float(payload["freqStep"], "REW freqStep")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("REW response requires a finite real ppo or freqStep") from exc
        if step_hz <= 0:
            raise ValueError("REW freqStep must be finite and positive")
        with np.errstate(over="ignore", invalid="ignore"):
            frequency = start_hz + np.arange(len(magnitude)) * step_hz

    return FrequencyResponse(
        frequency_hz=frequency,
        magnitude_db=magnitude,
        phase_deg=phase,
        source_name=f"{source_name} [smoothing=None]",
    )


def impulse_response_from_api(payload: dict, *, source_name: str = "REW API") -> ImpulseResponse:
    """Decode REW's raw impulse-response object without resampling or time shifting."""
    if not isinstance(payload, dict):
        raise TypeError("REW impulse response payload must be an object")
    encoded = payload.get("response", payload.get("data"))
    values = _decode_float32_array(encoded, label="impulse response")
    try:
        start_time_s = finite_real_float(payload["startTime"], "REW startTime")
        sample_interval_s = finite_real_float(payload["timeStep"], "REW timeStep")
        sample_rate_hz = finite_real_float(payload["sampleRate"], "REW sampleRate")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "REW impulse response requires finite real startTime, timeStep and sampleRate"
        ) from exc
    timing_reference = payload.get("timingRef", payload.get("timingReference", ""))
    if timing_reference is not None and not isinstance(timing_reference, str):
        raise ValueError("REW timing reference metadata must be a string")
    return ImpulseResponse(
        start_time_s=start_time_s,
        sample_interval_s=sample_interval_s,
        sample_rate_hz=sample_rate_hz,
        amplitude=values,
        timing_reference=str(timing_reference or ""),
        source_name=source_name,
    )


class RewApiClient:
    """Read-only client restricted to REW's loopback API."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 4735, timeout_s: float = 2.5):
        if not isinstance(host, str) or host not in {"127.0.0.1", "localhost"}:
            raise ValueError("REW API client may connect only to localhost")
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError("REW API port must be an integer in range 1024..65535")
        try:
            timeout = finite_real_float(timeout_s, "timeout_s")
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout_s must be finite and positive") from exc
        if timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.base_url = f"http://{host}:{port}"
        self.timeout_s = timeout
        self._opener = build_opener(_RejectRedirectHandler())

    def _get_json(self, path: str) -> object:
        request_url = f"{self.base_url}{path}"
        try:
            with self._opener.open(request_url, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                "Не удалось прочитать REW API на localhost:4735. "
                "Запустите REW и включите API в Preferences → API."
            ) from exc

    def list_measurements(self) -> tuple[RewMeasurementSummary, ...]:
        payload = self._get_json("/measurements")
        if isinstance(payload, dict):
            payload = payload.get("measurements", payload.get("items"))
        if not isinstance(payload, list):
            raise ValueError("REW API /measurements did not return a measurement list")
        summaries = []
        seen_uuids: set[str] = set()
        for index, item in enumerate(payload):
            if not isinstance(item, dict):
                raise ValueError(
                    f"REW API measurement entry at index {index} is not an object"
                )
            measurement_uuid = item.get("uuid")
            if not isinstance(measurement_uuid, str) or not measurement_uuid.strip():
                raise ValueError(
                    f"REW API measurement entry at index {index} has no valid UUID"
                )
            if measurement_uuid in seen_uuids:
                raise ValueError(
                    f"REW API returned duplicate measurement UUID {measurement_uuid!r}"
                )
            seen_uuids.add(measurement_uuid)
            title = item.get("title")
            if title is None or title == "":
                title = measurement_uuid
            if not isinstance(title, str):
                raise ValueError("REW API measurement title must be a string")
            sample_rate = item.get("sampleRate")
            try:
                sample_rate_hz = (
                    None if sample_rate is None
                    else finite_real_float(sample_rate, "REW sample rate")
                )
            except (TypeError, ValueError):
                # Sample rate is optional display metadata; preserve it as
                # unknown rather than coercing malformed API values.
                sample_rate_hz = None
            if sample_rate_hz is not None and sample_rate_hz <= 0:
                sample_rate_hz = None
            rew_version = item.get("rewVersion")
            if rew_version is not None and not isinstance(rew_version, str):
                raise ValueError("REW API version metadata must be a string")
            summaries.append(RewMeasurementSummary(
                uuid=measurement_uuid,
                title=title,
                sample_rate_hz=sample_rate_hz,
                rew_version=rew_version or None,
            ))
        return tuple(summaries)

    def fetch_frequency_response(self, measurement_uuid: str) -> FrequencyResponse:
        if not isinstance(measurement_uuid, str) or not measurement_uuid.strip():
            raise ValueError("measurement UUID must not be empty")
        choices = self._get_json("/measurements/frequency-response/smoothing-choices")
        if isinstance(choices, dict):
            choices = choices.get("choices", choices.get("smoothingChoices", []))
        if not isinstance(choices, list):
            raise ValueError("REW API returned an invalid smoothing-choice list")
        no_smoothing = None
        for choice in choices:
            if isinstance(choice, str):
                candidate = choice
            elif isinstance(choice, dict):
                if "value" in choice:
                    candidate = choice["value"]
                    if not isinstance(candidate, str) or not candidate.strip():
                        continue
                else:
                    candidate = choice.get("name")
            else:
                continue
            if (
                isinstance(candidate, str)
                and candidate.strip().casefold() in {"none", "no smoothing", "off"}
            ):
                no_smoothing = candidate
                break
        if no_smoothing is None:
            raise ValueError("REW API does not expose a no-smoothing option")
        query = urlencode({"smoothing": no_smoothing})
        payload = self._get_json(
            f"/measurements/{quote(measurement_uuid, safe='')}/frequency-response?{query}"
        )
        if not isinstance(payload, dict):
            raise ValueError("REW API frequency response is not an object")
        return frequency_response_from_api(payload, source_name=f"REW:{measurement_uuid}")
    def fetch_impulse_response(self, measurement_uuid: str) -> ImpulseResponse:
        """Fetch the measurement's original impulse response from REW."""
        if not isinstance(measurement_uuid, str) or not measurement_uuid.strip():
            raise ValueError("measurement UUID must not be empty")
        payload = self._get_json(
            f"/measurements/{quote(measurement_uuid, safe='')}/impulse-response"
            "?unit=Percent&windowed=false&normalised=false"
        )
        if not isinstance(payload, dict):
            raise ValueError("REW impulse response is not an object")
        return impulse_response_from_api(
            payload, source_name=f"REW:{measurement_uuid} [raw IR, Percent]"
        )

