import json

import numpy as np
import pytest

from awave_acoustic_optimizer.models import (
    A10DAcousticCrossoverSet,
    A10DEmitterState,
    EmitterAcousticCrossover,
    FrequencyResponse,
)
from awave_acoustic_optimizer.project_engine import ProjectEngine
from awave_acoustic_optimizer.reporting import (
    build_project_report,
    render_json_report,
    render_markdown_report,
    save_report,
)
from awave_acoustic_optimizer.validation import MeasurementEvidence


def make_engine():
    states = tuple(A10DEmitterState(0.0, 0, 0) for _ in range(7))
    crossovers = A10DAcousticCrossoverSet(tuple(
        EmitterAcousticCrossover(index, None, None) for index in range(7)
    ))
    return ProjectEngine.create(
        "Reporting test", states, crossovers, baseline_user_confirmed=True
    )


def measurement(index, *, clipped=False, drift=0.0):
    f = np.geomspace(30.0, 20000.0, 20)
    return MeasurementEvidence(
        index, f"source-{index}",
        FrequencyResponse(f, np.zeros(len(f)), np.zeros(len(f)),
                          source_name=f"emitter-{index}.txt"),
        "report-ref", 48000, reference_drift_ms=drift, clipped=clipped,
    )


def test_report_contains_all_physical_emitters_and_correct_dsp_channel_mapping():
    report = build_project_report(make_engine().snapshot)
    assert len(report.emitters) == 7
    assert report.emitters[0].dsp_outputs == (1,)
    assert report.emitters[1].dsp_outputs == (2,)
    assert report.emitters[6].dsp_outputs == (7, 8)
    assert report.emitters[6].name.startswith("Recoil PW10D2")
    assert report.completed_stage_count == 0
    assert report.next_stage_id == "cdt_pair"


def test_report_tracks_accepted_stage_pending_measurements_and_fixed_states():
    engine = make_engine()
    engine.attach_measurements("cdt_pair", {0: measurement(0), 1: measurement(1)})
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.25, 180, 0)},
        source_measurement_ids=("source-0", "source-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="CDT pair accepted after REW review.",
    )
    engine.attach_measurements("r6_pair", {2: measurement(2), 3: measurement(3)})
    report = build_project_report(engine.snapshot)
    stages = {item.stage_id: item for item in report.stages}
    assert stages["cdt_pair"].status == "accepted"
    assert stages["cdt_pair"].result_summary == "CDT pair accepted after REW review."
    assert stages["r6_pair"].status == "ready_for_acceptance"
    assert stages["front_joint"].status == "blocked"
    assert report.next_stage_id == "r6_pair"
    assert report.emitters[0].current_state.delay_ms == 1.25
    assert report.emitters[0].changed_parameters == ("Delay", "Polarity")
    assert report.emitters[1].changed_parameters == ()


def test_measurement_report_contains_provenance_and_quality_warnings():
    engine = make_engine()
    engine.attach_measurements(
        "cdt_pair",
        {0: measurement(0, clipped=None, drift=None),
         1: measurement(1, clipped=None, drift=None)},
    )
    report = build_project_report(engine.snapshot)
    item = report.measurement_sets[0]
    assert item.measurement_count == 2
    assert item.measurement_ids == ("source-0", "source-1")
    assert item.emitter_indices == (0, 1)
    assert item.common_timing_reference_id == "report-ref"
    assert item.sample_rates_hz == (48000.0,)
    assert item.common_frequency_band_hz == pytest.approx((30.0, 20000.0))
    assert item.common_valid_bin_count == 20
    assert any("clipping status is unavailable" in warning for warning in item.warnings)
    assert report.warnings


def test_markdown_and_json_reports_are_deterministic_and_factual():
    engine = make_engine()
    engine.attach_measurements("cdt_pair", {0: measurement(0), 1: measurement(1)})
    report = build_project_report(engine.snapshot)
    markdown = render_markdown_report(report)
    parsed = json.loads(render_json_report(report))
    assert "# Отчёт проекта: Reporting test" in markdown
    assert "Recoil PW10D2" in markdown
    assert "7+8" in markdown
    assert "не записывает их в устройство" in markdown
    assert parsed["project_name"] == "Reporting test"
    assert parsed["emitters"][6]["dsp_outputs"] == [7, 8]
    assert parsed["stages"][0]["status"] == "ready_for_acceptance"
    assert "optimizer_score" not in parsed


def test_report_files_save_atomically_and_reject_unknown_extensions(tmp_path):
    report = build_project_report(make_engine().snapshot)
    md_path = save_report(report, tmp_path / "reports" / "summary.md")
    json_path = save_report(report, tmp_path / "reports" / "summary.json")
    assert md_path.exists() and json_path.exists()
    assert not (md_path.parent / "summary.md.tmp").exists()
    assert json.loads(json_path.read_text(encoding="utf-8"))["project_id"] == report.project_id
    with pytest.raises(ValueError, match=r"\.md or \.json"):
        save_report(report, tmp_path / "summary.txt")
