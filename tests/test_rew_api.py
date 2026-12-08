import base64

import numpy as np
import pytest

from awave_acoustic_optimizer.rew_api import (
    RewApiClient,
    RewMeasurementSummary,
    frequency_response_from_api,
    impulse_response_from_api,
)


def api_payload(*, smoothing="None", ppo=2):
    magnitude = np.asarray([70.0, 71.0, 72.0, 73.0], dtype=">f4")
    phase = np.asarray([10.0, 20.0, 30.0, 40.0], dtype=">f4")
    return {
        "smoothing": smoothing,
        "startFreq": 100.0,
        "ppo": ppo,
        "magnitude": base64.b64encode(magnitude.tobytes()).decode("ascii"),
        "phase": base64.b64encode(phase.tobytes()).decode("ascii"),
    }


def test_rew_api_decodes_big_endian_complex_frequency_response():
    response = frequency_response_from_api(api_payload(), source_name="fixture")
    np.testing.assert_allclose(response.frequency_hz, [100.0, 141.421356, 200.0, 282.842712])
    np.testing.assert_allclose(response.magnitude_db, [70.0, 71.0, 72.0, 73.0])
    np.testing.assert_allclose(response.phase_deg, [10.0, 20.0, 30.0, 40.0])
    assert "smoothing=None" in response.source_name


def test_rew_api_supports_linear_frequency_grid():
    payload = api_payload()
    payload.pop("ppo")
    payload["freqStep"] = 25.0
    response = frequency_response_from_api(payload)
    np.testing.assert_allclose(response.frequency_hz, [100.0, 125.0, 150.0, 175.0])


@pytest.mark.parametrize("smoothing", ["1/48", "1/12", None, ""])
def test_rew_api_rejects_smoothed_or_unreported_response(smoothing):
    with pytest.raises(ValueError, match="not explicitly unsmoothed"):
        frequency_response_from_api(api_payload(smoothing=smoothing))


def test_rew_api_rejects_magnitude_only_and_mismatched_arrays():
    payload = api_payload()
    payload.pop("phase")
    with pytest.raises(ValueError, match="missing phase"):
        frequency_response_from_api(payload)
    payload = api_payload()
    payload["phase"] = base64.b64encode(np.asarray([1.0, 2.0, 3.0], dtype=">f4").tobytes()).decode()
    with pytest.raises(ValueError, match="different lengths"):
        frequency_response_from_api(payload)


def test_rew_api_redirect_handler_refuses_redirect_targets():
    from urllib.request import Request
    from awave_acoustic_optimizer.rew_api import _RejectRedirectHandler

    handler = _RejectRedirectHandler()
    request = Request("http://127.0.0.1:4735/measurements")
    assert handler.redirect_request(
        request, None, 302, "Found", {}, "https://example.com/collect"
    ) is None


def test_rew_api_client_is_loopback_only_and_uses_stable_measurement_uuids():
    with pytest.raises(ValueError, match="localhost"):
        RewApiClient(host="192.168.1.10")
    client = RewApiClient()
    responses = {
        "/measurements": [{
            "uuid": "measurement-uuid",
            "title": "CDT Left",
            "sampleRate": 48000,
            "rewVersion": "V5.40",
        }],
        "/measurements/frequency-response/smoothing-choices": ["None", "1/48"],
        "/measurements/measurement-uuid/frequency-response?smoothing=None": api_payload(),
    }
    requested = []

    def fake_get(path):
        requested.append(path)
        return responses[path]

    client._get_json = fake_get
    summaries = client.list_measurements()
    assert summaries[0].uuid == "measurement-uuid"
    assert summaries[0].sample_rate_hz == 48000
    result = client.fetch_frequency_response(summaries[0].uuid)
    assert result.has_phase
    assert requested == [
        "/measurements",
        "/measurements/frequency-response/smoothing-choices",
        "/measurements/measurement-uuid/frequency-response?smoothing=None",
    ]



def test_rew_impulse_api_preserves_start_time_reference_and_sample_clock():
    samples = np.asarray([0.0, 0.5, 1.0, 0.25], dtype=">f4")
    payload = {
        "startTime": -0.0125,
        "timeStep": 1.0 / 48000.0,
        "sampleRate": 48000,
        "timingRef": "Acoustic timing reference",
        "response": base64.b64encode(samples.tobytes()).decode("ascii"),
    }
    impulse = impulse_response_from_api(payload, source_name="timed REW IR")
    assert impulse.start_time_s == pytest.approx(-0.0125)
    assert impulse.timing_reference == "Acoustic timing reference"
    assert impulse.sample_rate_hz == pytest.approx(48000)
    assert impulse.sample_interval_s == pytest.approx(1.0 / 48000.0)
    np.testing.assert_allclose(impulse.time_ms, [-12.5, -12.4791666667, -12.4583333333, -12.4375])
    np.testing.assert_allclose(impulse.amplitude, [0.0, 0.5, 1.0, 0.25])



def test_rew_impulse_api_accepts_timing_reference_description_alias():
    samples = np.asarray([0.0, 0.5, 1.0], dtype=">f4")
    payload = {
        "startTime": 0.0,
        "timeStep": 1.0 / 44100.0,
        "sampleRate": 44100,
        "timingReference": "Acoustic timing reference",
        "response": base64.b64encode(samples.tobytes()).decode("ascii"),
    }
    impulse = impulse_response_from_api(payload)
    assert impulse.timing_reference == "Acoustic timing reference"


def test_impulse_response_rejects_time_axis_that_cannot_resolve_sample_steps():
    from awave_acoustic_optimizer.models import ImpulseResponse

    with pytest.raises(ValueError, match="strictly increasing time axis"):
        ImpulseResponse(
            start_time_s=1e15,
            sample_interval_s=1.0 / 48000.0,
            sample_rate_hz=48000.0,
            amplitude=np.ones(8),
        )


def test_impulse_response_rejects_non_finite_total_time_span():
    from awave_acoustic_optimizer.models import ImpulseResponse

    with pytest.raises(ValueError, match="time axis exceeds finite"):
        ImpulseResponse(
            start_time_s=1.7e308,
            sample_interval_s=1e308,
            sample_rate_hz=1e-308,
            amplitude=np.ones(8),
        )



@pytest.mark.parametrize("field,invalid", [
    ("startFreq", True),
    ("startFreq", "100"),
    ("startFreq", 100.0 + 0j),
    ("ppo", False),
    ("ppo", "2"),
    ("ppo", 2.0 + 0j),
])
def test_rew_frequency_api_rejects_non_real_numeric_metadata(field, invalid):
    payload = api_payload()
    payload[field] = invalid
    with pytest.raises(ValueError):
        frequency_response_from_api(payload)


@pytest.mark.parametrize("field,invalid", [
    ("startTime", True),
    ("startTime", "0"),
    ("timeStep", False),
    ("timeStep", "0.00002"),
    ("sampleRate", True),
    ("sampleRate", "48000"),
])
def test_rew_impulse_api_rejects_non_real_numeric_metadata(field, invalid):
    samples = np.asarray([0.0, 0.5, 1.0], dtype=">f4")
    payload = {
        "startTime": 0.0,
        "timeStep": 1.0 / 48000.0,
        "sampleRate": 48000.0,
        "response": base64.b64encode(samples.tobytes()).decode("ascii"),
    }
    payload[field] = invalid
    with pytest.raises(ValueError, match="finite real"):
        impulse_response_from_api(payload)


def test_rew_impulse_api_rejects_non_string_timing_reference():
    samples = np.asarray([0.0, 0.5, 1.0], dtype=">f4")
    payload = {
        "startTime": 0.0,
        "timeStep": 1.0 / 48000.0,
        "sampleRate": 48000.0,
        "timingRef": 123,
        "response": base64.b64encode(samples.tobytes()).decode("ascii"),
    }
    with pytest.raises(ValueError, match="timing reference metadata"):
        impulse_response_from_api(payload)


@pytest.mark.parametrize("timeout", [True, "2.5", 2.5 + 0j])
def test_rew_api_client_rejects_non_real_timeout(timeout):
    with pytest.raises(ValueError, match="timeout_s"):
        RewApiClient(timeout_s=timeout)


def test_rew_api_client_rejects_non_string_host():
    with pytest.raises(ValueError, match="localhost"):
        RewApiClient(host=["localhost"])



@pytest.mark.parametrize("sample_rate", [True, np.bool_(False), "48000", 48000 + 0j, float("inf"), 0.0])
def test_rew_measurement_summary_rejects_invalid_sample_rate(sample_rate):
    with pytest.raises(ValueError, match="sample rate"):
        RewMeasurementSummary("uuid", "title", sample_rate)


def test_rew_measurement_summary_normalizes_numpy_real_sample_rate():
    summary = RewMeasurementSummary("uuid", "title", np.float32(48000.0))
    assert summary.sample_rate_hz == 48000.0
    assert type(summary.sample_rate_hz) is float


@pytest.mark.parametrize("sample_rate", [True, "48000", 48000 + 0j, 0.0, float("inf")])
def test_rew_measurement_list_keeps_invalid_optional_sample_rate_unknown(sample_rate):
    client = RewApiClient()
    client._get_json = lambda path: [{
        "uuid": "measurement-uuid",
        "title": "CDT Left",
        "sampleRate": sample_rate,
    }]
    summary = client.list_measurements()[0]
    assert summary.sample_rate_hz is None


@pytest.mark.parametrize(
    "measurements, message",
    [
        ([{"uuid": "same", "title": "first"}, {"uuid": "same", "title": "second"}], "duplicate measurement UUID"),
        ([{"uuid": "valid", "title": "first"}, {"title": "missing UUID"}], "no valid UUID"),
        ([{"uuid": "valid", "title": "first"}, None], "is not an object"),
    ],
)
def test_rew_measurement_list_rejects_ambiguous_or_malformed_entries(measurements, message):
    client = RewApiClient()
    client._get_json = lambda path: measurements
    with pytest.raises(ValueError, match=message):
        client.list_measurements()


@pytest.mark.parametrize(
    "choices",
    [
        [None, {"value": None, "name": "1/48"}],
        [{"value": 0, "name": "1/12"}],
        [{"value": 0, "name": "None"}],
        [123, {"name": "1/24"}],
    ],
)
def test_rew_api_does_not_treat_malformed_smoothing_metadata_as_none(choices):
    client = RewApiClient()
    client._get_json = lambda path: choices
    with pytest.raises(ValueError, match="does not expose a no-smoothing option"):
        client.fetch_frequency_response("measurement-uuid")


def test_rew_api_accepts_explicit_no_smoothing_choice_object():
    client = RewApiClient()
    requested = []

    def fake_get(path):
        requested.append(path)
        if path == "/measurements/frequency-response/smoothing-choices":
            return [{"value": "None", "name": "No smoothing"}]
        return api_payload()

    client._get_json = fake_get
    response = client.fetch_frequency_response("measurement-uuid")
    assert response.has_phase
    assert requested[1].endswith("smoothing=None")
