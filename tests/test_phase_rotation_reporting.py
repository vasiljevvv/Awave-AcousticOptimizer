import json

import numpy as np
import pytest

from awave_acoustic_optimizer.phase_identification import (
    RotationMeasurement,
    identify_phase_rotation,
)
from awave_acoustic_optimizer.phase_models import first_order_all_pass
from awave_acoustic_optimizer.phase_rotation_reporting import (
    build_phase_rotation_report_payload,
    render_phase_rotation_json,
    render_phase_rotation_markdown,
)
from awave_acoustic_optimizer.rew_api import RewMeasurementSummary


def test_phase_rotation_report_preserves_provenance_and_preliminary_status():
    frequency = np.geomspace(40.0, 16000.0, 60)
    baseline = np.ones_like(frequency, dtype=complex)
    transfers = {
        0: baseline,
        90: first_order_all_pass(frequency, 800.0),
        180: first_order_all_pass(frequency, 1200.0),
        270: first_order_all_pass(frequency, 1800.0),
        360: baseline,
    }
    measurements = [
        RotationMeasurement(
            angle_deg=angle,
            frequency_hz=frequency,
            magnitude_db=20.0 * np.log10(np.abs(transfer)),
            phase_deg=np.angle(transfer, deg=True),
            timing_reference_id="common-reference",
        )
        for angle, transfer in transfers.items()
    ]
    report = identify_phase_rotation(measurements)
    sources = {
        angle: RewMeasurementSummary(
            uuid=f"uuid-{angle}",
            title=f"measurement-{angle}",
            sample_rate_hz=48000.0,
            rew_version="V5.40",
        )
        for angle in transfers
    }
    payload = build_phase_rotation_report_payload(
        report,
        emitter_index=2,
        emitter_name="Best Balance R6 — левый",
        sample_rate_hz=48000.0,
        magnitude_tolerance_db=0.5,
        conditions_confirmed_by_user=True,
        measurement_sources=sources,
    )
    decoded = json.loads(render_phase_rotation_json(payload))
    markdown = render_phase_rotation_markdown(payload)
    assert decoded["status"] == "preliminary_only"
    assert decoded["hardware_model_validated"] is False
    assert decoded["phase_rotation_optimization_allowed"] is False
    assert decoded["experiment"]["conditions_confirmed_by_user"] is True
    with pytest.raises(ValueError, match="explicitly confirmed"):
        build_phase_rotation_report_payload(
            report,
            emitter_index=2,
            emitter_name="Best Balance R6 — левый",
            sample_rate_hz=48000.0,
            magnitude_tolerance_db=0.5,
            conditions_confirmed_by_user=False,
            measurement_sources=sources,
        )
    assert decoded["experiment"]["emitter_index"] == 2
    assert decoded["experiment"]["measurement_sources"][3]["uuid"] == "uuid-270"
    assert decoded["frequency_grid"]["resampling_performed"] is False
    assert decoded["raw_frequency_response_arrays_included"] is False
    assert "uuid-360" in markdown
    assert "не валидирует промежуточные положения" in markdown


def test_phase_rotation_report_rejects_missing_source_provenance():
    frequency = np.geomspace(50.0, 12000.0, 30)
    baseline = RotationMeasurement(0, frequency, np.zeros(30), np.zeros(30), "ref")
    other = RotationMeasurement(90, frequency, np.zeros(30), np.ones(30), "ref")
    third = RotationMeasurement(180, frequency, np.zeros(30), np.full(30, 2.0), "ref")
    report = identify_phase_rotation([baseline, other, third])
    with pytest.raises(ValueError, match="source metadata"):
        build_phase_rotation_report_payload(
            report,
            emitter_index=2,
            emitter_name="R6 L",
            sample_rate_hz=48000.0,
            magnitude_tolerance_db=0.5,
            conditions_confirmed_by_user=True,
            measurement_sources={0: RewMeasurementSummary("u0", "m0", 48000.0)},
        )
