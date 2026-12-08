import json
from dataclasses import replace

import numpy as np
import pytest

from awave_acoustic_optimizer.models import (
    A10DAcousticCrossoverSet,
    A10DEmitterState,
    AcousticFilterEdge,
    EmitterAcousticCrossover,
    FrequencyResponse,
)
from awave_acoustic_optimizer.project_engine import (
    ProjectEngine,
    ProjectSnapshot,
    StageAcceptance,
    StageMeasurementSet,
    PROJECT_SCHEMA_VERSION,
)
from awave_acoustic_optimizer.validation import MeasurementEvidence, ValidationPolicy


def make_crossovers():
    return A10DAcousticCrossoverSet(tuple(
        EmitterAcousticCrossover(index, None, None) for index in range(7)
    ))


def make_states():
    return tuple(A10DEmitterState(0.0, 0, 0) for _ in range(7))


def make_measurement(index, *, measurement_id=None, clipped=False, magnitude_offset=0.0):
    f = np.geomspace(30.0, 20000.0, 20)
    response = FrequencyResponse(f, np.full(len(f), magnitude_offset), np.zeros(len(f)),
                                 source_name=f"emitter-{index}.txt")
    return MeasurementEvidence(
        emitter_index=index,
        measurement_id=measurement_id or f"measurement-{index}",
        response=response,
        timing_reference_id="independent-project-ref",
        sample_rate_hz=48000,
        phase_rotation_deg=0,
        reference_drift_ms=0.0,
        clipped=clipped,
    )


def make_engine():
    return ProjectEngine.create(
        "UNI-S SQ",
        make_states(),
        make_crossovers(),
        baseline_user_confirmed=True,
    )


def attach_cdt(engine, *, ids=None):
    ids = ids or {0: "measurement-0", 1: "measurement-1"}
    return engine.attach_measurements(
        "cdt_pair",
        {index: make_measurement(index, measurement_id=ids[index]) for index in (0, 1)},
        validation_policy=ValidationPolicy(maximum_reference_drift_ms=0.01),
    )


def test_project_creation_requires_explicit_baseline_confirmation():
    with pytest.raises(ValueError, match="explicitly confirmed"):
        ProjectEngine.create("test", make_states(), make_crossovers(),
                             baseline_user_confirmed=False)
    engine = make_engine()
    assert engine.snapshot.project_name == "UNI-S SQ"
    assert engine.snapshot.dsp_profile_id == "awave_a10d"
    assert len(engine.snapshot.current_states) == 7
    assert engine.snapshot.progress.completed_stage_ids == frozenset()


def test_stage_cannot_be_accepted_without_measurements_or_confirmation():
    engine = make_engine()
    with pytest.raises(ValueError, match="no validated REW measurement set"):
        engine.accept_stage(
            "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=(),
            user_confirmed=True, result_summary="test",
        )
    attach_cdt(engine)
    with pytest.raises(ValueError, match="explicit user confirmation"):
        engine.accept_stage(
            "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
            user_confirmed=False, result_summary="test",
        )


def test_stage_acceptance_updates_only_adjustable_emitter_and_history():
    engine = make_engine()
    attach_cdt(engine)
    before = engine.snapshot.current_states
    after = engine.accept_stage(
        "cdt_pair",
        {0: A10DEmitterState(1.25, 180, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True,
        result_summary="Pair score improved from 0.62 to 0.91.",
    )
    assert after.current_states[0] == A10DEmitterState(1.25, 180, 0)
    assert after.current_states[1] == before[1]
    assert len(after.stage_records) == 1
    assert after.stage_records[0].before_states == before
    assert after.stage_records[0].after_states == after.current_states
    assert after.stage_records[0].evidence_fingerprints == engine.measurement_fingerprint("cdt_pair")
    assert after.progress.completed_stage_ids == frozenset({"cdt_pair"})


def test_workflow_blocks_skipping_and_accepts_stages_in_dependency_order():
    engine = make_engine()
    with pytest.raises(ValueError, match="blocked"):
        engine.attach_measurements(
            "front_joint", {index: make_measurement(index) for index in (0, 1, 2, 3)}
        )
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="CDT pair accepted.",
    )
    engine.attach_measurements("r6_pair", {2: make_measurement(2), 3: make_measurement(3)})
    engine.accept_stage(
        "r6_pair", {3: A10DEmitterState(2.0, 180, 0)},
        source_measurement_ids=("measurement-2", "measurement-3"),
        source_measurement_fingerprints=engine.measurement_fingerprint("r6_pair"),
        user_confirmed=True, result_summary="R6 pair accepted.",
    )
    assert engine.snapshot.progress.can_start("front_joint")
    assert engine.snapshot.current_states[0].delay_ms == 1.0
    assert engine.snapshot.current_states[3].delay_ms == 2.0


def test_measurement_attachment_is_validated_and_replaceable_before_acceptance():
    engine = make_engine()
    with pytest.raises(ValueError, match="measurement validation failed"):
        engine.attach_measurements("cdt_pair", {0: make_measurement(0, clipped=True),
                                                1: make_measurement(1)})
    attach_cdt(engine)
    report = attach_cdt(engine, ids={0: "cdt-left-repeat", 1: "cdt-right-repeat"})
    assert report.valid
    stored = engine.snapshot.measurement_sets[0]
    assert tuple(item.measurement_id for item in stored.measurements) == (
        "cdt-left-repeat", "cdt-right-repeat"
    )


def test_stage_acceptance_rejects_result_from_replaced_measurement_set():
    engine = make_engine()
    attach_cdt(engine)
    attach_cdt(engine, ids={0: "replacement-left", 1: "replacement-right"})
    with pytest.raises(ValueError, match="optimization result is stale"):
        engine.accept_stage(
            "cdt_pair",
            {0: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
            user_confirmed=True,
            result_summary="candidate calculated from old REW data",
        )
    accepted = engine.accept_stage(
        "cdt_pair",
        {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("replacement-left", "replacement-right"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True,
        result_summary="candidate recalculated from active REW data",
    )
    assert accepted.stage_records[0].measurement_ids == (
        "replacement-left", "replacement-right"
    )



def test_stage_acceptance_rejects_same_ids_when_frf_contents_change():
    engine = make_engine()
    attach_cdt(engine)
    original_fingerprints = engine.measurement_fingerprint("cdt_pair")
    engine.attach_measurements(
        "cdt_pair",
        {
            0: make_measurement(0, measurement_id="measurement-0", magnitude_offset=0.25),
            1: make_measurement(1, measurement_id="measurement-1"),
        },
        validation_policy=ValidationPolicy(maximum_reference_drift_ms=0.01),
    )
    with pytest.raises(ValueError, match="source measurement evidence fingerprints"):
        engine.accept_stage(
            "cdt_pair",
            {0: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=original_fingerprints,
            user_confirmed=True,
            result_summary="candidate calculated before FRF content changed",
        )




@pytest.mark.parametrize("field,value", [
    ("timing_reference_id", "replacement-independent-ref"),
    ("sample_rate_hz", 44100.0),
    ("reference_drift_ms", 0.001),
    ("coherence", np.full(20, 0.8)),
    ("valid_mask", np.array([True] * 19 + [False])),
    ("clipped", None),
])
def test_stage_acceptance_rejects_changed_measurement_metadata_with_same_ids(field, value):
    engine = make_engine()
    attach_cdt(engine)
    original_fingerprints = engine.measurement_fingerprint("cdt_pair")
    active = {
        item.emitter_index: item
        for item in engine.snapshot.measurement_sets[0].measurements
    }
    replacements = {
        index: replace(item, **{field: value})
        for index, item in active.items()
    }
    engine.attach_measurements(
        "cdt_pair",
        replacements,
        validation_policy=ValidationPolicy(maximum_reference_drift_ms=0.01),
    )
    with pytest.raises(ValueError, match="source measurement evidence fingerprints"):
        engine.accept_stage(
            "cdt_pair",
            {0: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=original_fingerprints,
            user_confirmed=True,
            result_summary="candidate calculated before acquisition metadata changed",
        )



def test_stage_acceptance_rejects_changed_validation_policy_with_same_measurement_ids():
    engine = make_engine()
    attach_cdt(engine)
    original_fingerprints = engine.measurement_fingerprint("cdt_pair")
    active = {
        item.emitter_index: item
        for item in engine.snapshot.measurement_sets[0].measurements
    }
    engine.attach_measurements(
        "cdt_pair",
        active,
        validation_policy=ValidationPolicy(maximum_reference_drift_ms=0.02),
    )
    with pytest.raises(ValueError, match="source measurement evidence fingerprints"):
        engine.accept_stage(
            "cdt_pair",
            {0: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=original_fingerprints,
            user_confirmed=True,
            result_summary="candidate calculated under a different validation policy",
        )

def test_acceptance_rejects_wrong_adjustable_set_and_duplicate_stage():
    engine = make_engine()
    attach_cdt(engine)
    with pytest.raises(ValueError, match="adjustable emitters"):
        engine.accept_stage(
            "cdt_pair", {1: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
            user_confirmed=True, result_summary="invalid",
        )
    engine.accept_stage(
        "cdt_pair", {0: make_states()[0]},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    with pytest.raises(ValueError, match="already been accepted"):
        engine.accept_stage(
            "cdt_pair", {0: make_states()[0]},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
            user_confirmed=True, result_summary="duplicate",
        )


def test_json_round_trip_preserves_measurements_states_and_progress():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.5, 180, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="Accepted after listening confirmation.",
    )
    engine.attach_measurements("r6_pair", {2: make_measurement(2), 3: make_measurement(3)})
    payload = engine.to_json()
    restored = ProjectEngine.from_json(payload)
    assert restored.to_json() == engine.to_json()
    assert restored.snapshot.current_states[0] == A10DEmitterState(1.5, 180, 0)
    assert restored.snapshot.progress == engine.snapshot.progress
    assert restored.snapshot.measurement_sets[-1].stage_id == "r6_pair"


def test_project_rejects_reusing_same_emitter_frf_in_a_later_stage():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair",
        {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True,
        result_summary="CDT pair accepted.",
    )
    engine.attach_measurements(
        "r6_pair", {2: make_measurement(2), 3: make_measurement(3)}
    )
    engine.accept_stage(
        "r6_pair",
        {3: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-2", "measurement-3"),
        source_measurement_fingerprints=engine.measurement_fingerprint("r6_pair"),
        user_confirmed=True,
        result_summary="R6 pair accepted.",
    )
    with pytest.raises(ValueError, match="reuses the same REW FRF"):
        engine.attach_measurements(
            "front_joint",
            {index: make_measurement(index) for index in (0, 1, 2, 3)},
        )


def test_project_save_and_load_uses_atomic_file_replacement(tmp_path):
    engine = make_engine()
    attach_cdt(engine)
    destination = tmp_path / "projects" / "test.awaveopt"
    saved = engine.save(destination)
    assert saved.exists()
    assert not (destination.parent / (destination.name + ".tmp")).exists()
    restored = ProjectEngine.load(destination)
    assert restored.snapshot.project_name == engine.snapshot.project_name
    assert restored.to_json() == engine.to_json()


def test_schema_version_and_corrupt_json_are_rejected():
    engine = make_engine()
    data = json.loads(engine.to_json())
    data["schema_version"] = PROJECT_SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="schema version"):
        ProjectEngine.from_json(json.dumps(data))
    with pytest.raises(ValueError, match="valid JSON"):
        ProjectEngine.from_json("{broken")

def test_schema_v1_migration_marks_existing_acceptance_provenance_unverified():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="legacy accepted stage",
    )
    legacy = json.loads(engine.to_json())
    legacy["schema_version"] = 1
    for record in legacy["stage_records"]:
        record.pop("evidence_fingerprints")
        record.pop("provenance_status")
    restored = ProjectEngine.from_json(json.dumps(legacy))
    record = restored.snapshot.stage_records[0]
    assert restored.snapshot.schema_version == PROJECT_SCHEMA_VERSION
    assert record.evidence_fingerprints is None
    assert record.provenance_status == "legacy_unverified"
    migrated = json.loads(restored.to_json())
    assert migrated["schema_version"] == PROJECT_SCHEMA_VERSION
    assert migrated["stage_records"][0]["evidence_fingerprints"] is None
    assert migrated["stage_records"][0]["provenance_status"] == "legacy_unverified"


def test_schema_v3_rejects_missing_or_tampered_acceptance_fingerprints():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    data = json.loads(engine.to_json())
    missing = json.loads(json.dumps(data))
    missing["stage_records"][0].pop("evidence_fingerprints")
    with pytest.raises(ValueError, match="missing required fields"):
        ProjectEngine.from_json(json.dumps(missing))
    null_fingerprint = json.loads(json.dumps(data))
    null_fingerprint["stage_records"][0]["evidence_fingerprints"] = None
    with pytest.raises(ValueError, match="provenance_status must agree"):
        ProjectEngine.from_json(json.dumps(null_fingerprint))
    tampered = json.loads(json.dumps(data))
    tampered["stage_records"][0]["evidence_fingerprints"][0][1] = "0" * 64
    with pytest.raises(ValueError, match="measurement evidence provenance"):
        ProjectEngine.from_json(json.dumps(tampered))


def test_project_rejects_nonzero_initial_rotation_and_tampered_fixed_state():
    states = list(make_states())
    states[0] = A10DEmitterState(0.0, 0, 6)
    with pytest.raises(ValueError, match="initial project baseline"):
        ProjectEngine.create("invalid", states, make_crossovers(), baseline_user_confirmed=True)

    engine = make_engine()
    attach_cdt(engine)
    accepted = engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    record = accepted.stage_records[0]
    tampered_after = list(record.after_states)
    tampered_after[1] = A10DEmitterState(2.0, 0, 0)
    tampered_record = StageAcceptance(
        record.stage_id, record.before_states, tuple(tampered_after),
        record.measurement_ids, record.result_summary,
        provenance_status="legacy_unverified",
    )
    with pytest.raises(ValueError, match="changed non-adjustable emitter"):
        ProjectSnapshot(
            project_id=accepted.project_id,
            project_name=accepted.project_name,
            dsp_profile_id=accepted.dsp_profile_id,
            initial_states=accepted.initial_states,
            current_states=tuple(tampered_after),
            crossovers=accepted.crossovers,
            progress=accepted.progress,
            measurement_sets=accepted.measurement_sets,
            stage_records=(tampered_record,),
        )


def test_project_crossovers_can_be_updated_only_before_measurement_starts():
    engine = make_engine()
    edge = AcousticFilterEdge(400.0, 24.0)
    configured = A10DAcousticCrossoverSet(tuple(
        EmitterAcousticCrossover(
            index,
            high_pass=edge if index in (0, 1) else None,
            low_pass=edge if index in (2, 3) else None,
        )
        for index in range(7)
    ))
    updated = engine.update_crossovers(configured)
    assert updated.crossovers == configured
    attach_cdt(engine)
    with pytest.raises(ValueError, match="locked"):
        engine.update_crossovers(make_crossovers())



def test_project_records_normalize_mutable_sequences_to_tuples():
    source_measurements = [make_measurement(0), make_measurement(1)]
    measurement_set = StageMeasurementSet(
        "cdt_pair", source_measurements, ValidationPolicy()
    )
    source_measurements.clear()
    assert isinstance(measurement_set.measurements, tuple)
    assert len(measurement_set.measurements) == 2

    before = list(make_states())
    after = list(make_states())
    ids = ["cdt-left", "cdt-right"]
    acceptance = StageAcceptance(
        "cdt_pair", before, after, ids, "accepted", user_confirmed=True,
        provenance_status="legacy_unverified",
    )
    before.clear()
    after.clear()
    ids.clear()
    assert isinstance(acceptance.before_states, tuple)
    assert isinstance(acceptance.after_states, tuple)
    assert isinstance(acceptance.measurement_ids, tuple)
    assert len(acceptance.before_states) == 7
    assert acceptance.measurement_ids == ("cdt-left", "cdt-right")


def test_project_snapshot_normalizes_mutable_history_sequences():
    engine = make_engine()
    attach_cdt(engine)
    original = engine.snapshot
    snapshot = replace(
        original,
        initial_states=list(original.initial_states),
        current_states=list(original.current_states),
        measurement_sets=list(original.measurement_sets),
        stage_records=list(original.stage_records),
    )
    assert isinstance(snapshot.initial_states, tuple)
    assert isinstance(snapshot.current_states, tuple)
    assert isinstance(snapshot.measurement_sets, tuple)
    assert isinstance(snapshot.stage_records, tuple)


@pytest.mark.parametrize("ids", [
    ["valid", ""],
    ["duplicate", "duplicate"],
    ["valid", 123],
])
def test_stage_acceptance_rejects_invalid_measurement_id_provenance(ids):
    with pytest.raises(ValueError, match="unique non-empty source measurement IDs"):
        StageAcceptance(
            "cdt_pair",
            make_states(),
            make_states(),
            ids,
            "accepted",
            user_confirmed=True,
            provenance_status="legacy_unverified",
        )


def test_project_snapshot_rejects_wrong_record_collection_members():
    engine = make_engine()
    with pytest.raises(TypeError, match="measurement_sets must contain"):
        replace(engine.snapshot, measurement_sets=(object(),))
    with pytest.raises(TypeError, match="stage_records must contain"):
        replace(engine.snapshot, stage_records=(object(),))



@pytest.mark.parametrize("field,invalid", [
    ("frequency_hz", True),
    ("frequency_hz", "100"),
    ("magnitude_db", False),
    ("magnitude_db", "70"),
    ("phase_deg", True),
])
def test_project_json_load_rejects_coerced_measurement_array_values(field, invalid):
    engine = make_engine()
    attach_cdt(engine)
    data = json.loads(engine.to_json())
    data["measurement_sets"][0]["measurements"][0][field][0] = invalid
    with pytest.raises(TypeError, match="real numeric array"):
        ProjectEngine.from_json(json.dumps(data))


@pytest.mark.parametrize("field,invalid", [
    ("coherence", [True] * 20),
    ("coherence", ["0.9"] * 20),
    ("valid_mask", [0] * 20),
    ("valid_mask", [1.0] * 20),
])
def test_project_json_load_rejects_coerced_quality_array_values(field, invalid):
    engine = make_engine()
    attach_cdt(engine)
    data = json.loads(engine.to_json())
    data["measurement_sets"][0]["measurements"][0][field] = invalid
    with pytest.raises(TypeError):
        ProjectEngine.from_json(json.dumps(data))


def test_project_json_load_rejects_nonstandard_nan_constant():
    engine = make_engine()
    data = json.loads(engine.to_json())
    data["initial_states"][0]["delay_ms"] = float("nan")
    with pytest.raises(ValueError, match="not valid JSON"):
        ProjectEngine.from_json(json.dumps(data))



@pytest.mark.parametrize("mutate,label", [
    (lambda data: data.update({"unexpected": 1}), "project root"),
    (lambda data: data["initial_states"][0].update({"unexpected": 1}), "emitter state"),
    (lambda data: data["crossovers"][0].update({"unexpected": 1}), "acoustic crossover"),
    (lambda data: data["crossovers"][0].update({"high_pass": {"frequency_hz": 80, "slope_db_per_octave": 24, "extra": 1}}), "high-pass edge"),
    (lambda data: data["measurement_sets"][0]["measurements"][0].update({"unexpected": 1}), "measurement evidence"),
    (lambda data: data["measurement_sets"][0]["validation_policy"].update({"unexpected": 1}), "validation policy"),
    (lambda data: data["measurement_sets"][0].update({"unexpected": 1}), "stage measurement set"),
    (lambda data: data["stage_records"][0].update({"unexpected": 1}), "stage acceptance"),
])
def test_project_json_load_rejects_unknown_schema_fields(mutate, label):
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    data = json.loads(engine.to_json())
    mutate(data)
    with pytest.raises(ValueError, match=f"{label} contains unknown fields"):
        ProjectEngine.from_json(json.dumps(data))


@pytest.mark.parametrize("mutate,label", [
    (lambda data: data.pop("project_name"), "project root is missing"),
    (lambda data: data["initial_states"][0].pop("delay_ms"), "emitter state is missing"),
    (lambda data: data["measurement_sets"][0]["measurements"][0].pop("frequency_hz"), "measurement evidence is missing"),
])
def test_project_json_load_rejects_missing_required_schema_fields(mutate, label):
    engine = make_engine()
    attach_cdt(engine)
    data = json.loads(engine.to_json())
    mutate(data)
    with pytest.raises(ValueError, match=label):
        ProjectEngine.from_json(json.dumps(data))



@pytest.mark.parametrize("payload", [
    '{"schema_version":1,"schema_version":1}',
    '{"schema_version":1,"project":{"x":1,"x":2}}',
])
def test_project_json_load_rejects_duplicate_object_keys(payload):
    with pytest.raises(ValueError, match="project payload is not valid JSON"):
        ProjectEngine.from_json(payload)


@pytest.mark.parametrize("invalid", [
    "cdt_pair", {"cdt_pair": True}, None, [""], ["cdt_pair", 1],
    ["unknown_stage"], ["cdt_pair", "cdt_pair"],
])
def test_project_json_load_rejects_invalid_completed_stage_ids(invalid):
    engine = make_engine()
    data = json.loads(engine.to_json())
    data["completed_stage_ids"] = invalid
    with pytest.raises((TypeError, ValueError)):
        ProjectEngine.from_json(json.dumps(data))


def test_project_json_load_rejects_boolean_schema_version():
    engine = make_engine()
    data = json.loads(engine.to_json())
    data["schema_version"] = True
    with pytest.raises(ValueError, match="schema version"):
        ProjectEngine.from_json(json.dumps(data))


def test_schema_v2_null_fingerprint_migrates_to_explicit_legacy_status():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    legacy = json.loads(engine.to_json())
    legacy["schema_version"] = 2
    legacy["stage_records"][0]["evidence_fingerprints"] = None
    legacy["stage_records"][0].pop("provenance_status")
    restored = ProjectEngine.from_json(json.dumps(legacy))
    record = restored.snapshot.stage_records[0]
    assert record.evidence_fingerprints is None
    assert record.provenance_status == "legacy_unverified"


@pytest.mark.parametrize("fingerprints", [[[]], [[0]], [[0, "bad", "extra"]], [None], "bad"])
def test_project_json_load_rejects_malformed_fingerprint_pairs(fingerprints):
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    data = json.loads(engine.to_json())
    data["stage_records"][0]["evidence_fingerprints"] = fingerprints
    with pytest.raises(ValueError, match="fingerprint"):
        ProjectEngine.from_json(json.dumps(data))


@pytest.mark.parametrize("fingerprints", [((0,),), ((0, "0" * 64, "extra"),), (None,), "invalid"])
def test_stage_acceptance_rejects_malformed_fingerprint_entries(fingerprints):
    with pytest.raises(ValueError, match="evidence_fingerprints"):
        StageAcceptance(
            "cdt_pair",
            make_states(),
            make_states(),
            ("left", "right"),
            "accepted",
            evidence_fingerprints=fingerprints,
        )


def test_new_stage_acceptance_requires_verified_fingerprints_by_default():
    with pytest.raises(ValueError, match="provenance_status must agree"):
        StageAcceptance(
            "cdt_pair",
            make_states(),
            make_states(),
            ("left", "right"),
            "new acceptance without captured evidence",
        )


def test_schema_v2_rejects_missing_required_fingerprint_field():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    legacy = json.loads(engine.to_json())
    legacy["schema_version"] = 2
    legacy["stage_records"][0].pop("provenance_status")
    legacy["stage_records"][0].pop("evidence_fingerprints")
    with pytest.raises(ValueError, match="missing required fields"):
        ProjectEngine.from_json(json.dumps(legacy))


def test_schema_v1_rejects_schema_v2_provenance_fields():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    legacy = json.loads(engine.to_json())
    legacy["schema_version"] = 1
    legacy["stage_records"][0].pop("provenance_status")
    with pytest.raises(ValueError, match="unknown fields"):
        ProjectEngine.from_json(json.dumps(legacy))


def test_schema_v2_migration_preserves_verified_fingerprints():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    legacy = json.loads(engine.to_json())
    legacy["schema_version"] = 2
    legacy["stage_records"][0].pop("provenance_status")
    restored = ProjectEngine.from_json(json.dumps(legacy))
    record = restored.snapshot.stage_records[0]
    assert record.provenance_status == "verified"
    assert record.evidence_fingerprints == engine.measurement_fingerprint("cdt_pair")


@pytest.mark.parametrize("indices", [(0,), (0, 1, 2)])
def test_stage_measurement_set_rejects_missing_or_extra_emitters(indices):
    measurements = tuple(make_measurement(index) for index in indices)
    with pytest.raises(ValueError, match="must contain exactly emitters"):
        StageMeasurementSet("cdt_pair", measurements, ValidationPolicy())


@pytest.mark.parametrize("extra_index", [2, 6])
def test_stage_attachment_rejects_measurements_for_non_required_emitters(extra_index):
    engine = make_engine()
    measurements = {
        0: make_measurement(0),
        1: make_measurement(1),
        extra_index: make_measurement(extra_index),
    }
    with pytest.raises(ValueError, match="requires exactly measurements"):
        engine.attach_measurements("cdt_pair", measurements)


@pytest.mark.parametrize("emitter_key", [False, np.int64(0)])
def test_stage_acceptance_rejects_non_python_integer_emitter_keys(emitter_key):
    engine = make_engine()
    attach_cdt(engine)
    with pytest.raises(TypeError, match="Python integers"):
        engine.accept_stage(
            "cdt_pair",
            {emitter_key: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids=("measurement-0", "measurement-1"),
            source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
            user_confirmed=True,
            result_summary="invalid emitter key type",
        )


def test_project_snapshot_rejects_pending_measurements_out_of_workflow_order():
    engine = make_engine()
    r6_measurements = StageMeasurementSet(
        "r6_pair",
        (make_measurement(2), make_measurement(3)),
        ValidationPolicy(),
    )
    with pytest.raises(ValueError, match="pending measurements.*workflow dependencies"):
        replace(engine.snapshot, measurement_sets=(r6_measurements,))

    cdt_measurements = StageMeasurementSet(
        "cdt_pair",
        (make_measurement(0), make_measurement(1)),
        ValidationPolicy(),
    )
    with pytest.raises(ValueError, match="at most one unaccepted workflow stage"):
        replace(
            engine.snapshot,
            measurement_sets=(cdt_measurements, r6_measurements),
        )


def test_stage_acceptance_rejects_text_as_measurement_id_sequence():
    with pytest.raises(TypeError, match="not text"):
        StageAcceptance(
            "cdt_pair", make_states(), make_states(), "measurement-id", "accepted",
            provenance_status="legacy_unverified",
        )


def test_project_json_load_rejects_textual_measurement_ids_field():
    engine = make_engine()
    attach_cdt(engine)
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("measurement-0", "measurement-1"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="accepted",
    )
    data = json.loads(engine.to_json())
    data["stage_records"][0]["measurement_ids"] = "measurement-0"
    with pytest.raises(ValueError, match="measurement_ids must be a JSON array"):
        ProjectEngine.from_json(json.dumps(data))


@pytest.mark.parametrize("emitter_key", [False, np.int64(0)])
def test_measurement_attachment_rejects_non_python_integer_emitter_keys(emitter_key):
    engine = make_engine()
    measurements = {
        emitter_key: make_measurement(0),
        1: make_measurement(1),
    }
    with pytest.raises(TypeError, match="Python integer physical emitter indices"):
        engine.attach_measurements("cdt_pair", measurements)


def test_stage_acceptance_rejects_text_as_source_measurement_id_sequence():
    engine = make_engine()
    attach_cdt(engine, ids={0: "a", 1: "b"})
    with pytest.raises(TypeError, match="not text"):
        engine.accept_stage(
            "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
            source_measurement_ids="ab",
            source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
            user_confirmed=True, result_summary="invalid scalar ID sequence",
        )


def test_stage_acceptance_deep_freezes_mutable_evidence_fingerprint_pairs():
    fingerprints = [[0, "a" * 64], [1, "b" * 64]]
    acceptance = StageAcceptance(
        "cdt_pair", make_states(), make_states(), ["left", "right"], "accepted",
        evidence_fingerprints=fingerprints,
    )
    fingerprints[0][1] = "0" * 64
    fingerprints.append([2, "c" * 64])
    assert acceptance.evidence_fingerprints == (
        (0, "a" * 64),
        (1, "b" * 64),
    )
    assert all(type(item) is tuple for item in acceptance.evidence_fingerprints)


def test_project_rejects_reused_rew_measurement_ids_across_stages():
    engine = make_engine()
    attach_cdt(engine, ids={0: "rew-shared-id", 1: "cdt-right"})
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("rew-shared-id", "cdt-right"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="CDT pair accepted.",
    )
    with pytest.raises(ValueError, match="REW measurement ID.*is reused"):
        engine.attach_measurements(
            "r6_pair",
            {
                2: make_measurement(2, measurement_id="rew-shared-id", magnitude_offset=1.0),
                3: make_measurement(3, measurement_id="r6-right"),
            },
        )


def test_project_json_load_rejects_reused_rew_measurement_ids_across_stages():
    engine = make_engine()
    attach_cdt(engine, ids={0: "rew-shared-id", 1: "cdt-right"})
    engine.accept_stage(
        "cdt_pair", {0: A10DEmitterState(1.0, 0, 0)},
        source_measurement_ids=("rew-shared-id", "cdt-right"),
        source_measurement_fingerprints=engine.measurement_fingerprint("cdt_pair"),
        user_confirmed=True, result_summary="CDT pair accepted.",
    )
    engine.attach_measurements(
        "r6_pair",
        {
            2: make_measurement(2, measurement_id="r6-left"),
            3: make_measurement(3, measurement_id="r6-right"),
        },
    )
    data = json.loads(engine.to_json())
    data["measurement_sets"][1]["measurements"][0]["measurement_id"] = "rew-shared-id"
    with pytest.raises(ValueError, match="REW measurement ID.*is reused"):
        ProjectEngine.from_json(json.dumps(data))
