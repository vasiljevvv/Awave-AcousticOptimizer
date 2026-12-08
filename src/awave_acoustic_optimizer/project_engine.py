"""Immutable project state and explicit stage-acceptance engine.

The engine is UI-independent. It stores source REW evidence and accepted DSP
states, but never communicates with or writes settings to the DSP.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping
from uuid import uuid4

import numpy as np

from .models import (
    A10DAcousticCrossoverSet,
    A10DEmitterState,
    AcousticFilterEdge,
    EmitterAcousticCrossover,
    FrequencyResponse,
)
from .validation import (
    MeasurementEvidence,
    ValidationPolicy,
    validate_measurement_set,
)
from .workflow import AlignmentProgress, get_stage


PROJECT_SCHEMA_VERSION = 3
LEGACY_PROJECT_SCHEMA_VERSIONS = (1, 2)
SUPPORTED_DSP_PROFILE = "awave_a10d"


def _measurement_fingerprint(item: MeasurementEvidence) -> tuple[int, str]:
    """Stable identity for one emitter's imported FRF, independent of stage labels."""
    digest = hashlib.sha256()
    response = item.response
    for values in (response.frequency_hz, response.magnitude_db, response.phase_deg):
        if values is None:
            digest.update(b"phase:none")
        else:
            digest.update(np.asarray(values, dtype="<f8").tobytes(order="C"))
    return item.emitter_index, digest.hexdigest()


def _measurement_evidence_fingerprint(
    item: MeasurementEvidence, policy: ValidationPolicy
) -> tuple[int, str]:
    """Fingerprint REW evidence together with the policy that qualifies its usable bins."""
    digest = hashlib.sha256()
    emitter_index, frf_digest = _measurement_fingerprint(item)
    digest.update(b"frf\0")
    digest.update(bytes.fromhex(frf_digest))

    def add_field(name: str, marker: bytes, payload: bytes = b"") -> None:
        encoded_name = name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        digest.update(marker)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)

    for name, value in (
        ("timing_reference_id", item.timing_reference_id),
        ("sample_rate_hz", item.sample_rate_hz),
        ("phase_rotation_deg", item.phase_rotation_deg),
        ("reference_drift_ms", item.reference_drift_ms),
        ("clipped", item.clipped),
    ):
        if value is None:
            add_field(name, b"N")
        elif isinstance(value, str):
            add_field(name, b"S", value.encode("utf-8"))
        elif isinstance(value, bool):
            add_field(name, b"B", b"1" if value else b"0")
        else:
            add_field(name, b"F", np.asarray([value], dtype="<f8").tobytes())

    for name, values, dtype in (
        ("coherence", item.coherence, "<f8"),
        ("valid_mask", item.valid_mask, "u1"),
    ):
        if values is None:
            add_field(name, b"N")
        else:
            array = np.asarray(values, dtype=dtype)
            shape = np.asarray(array.shape, dtype="<u8").tobytes()
            add_field(name, b"A", shape + array.tobytes(order="C"))

    for name, value in (
        ("policy.minimum_common_bins", policy.minimum_common_bins),
        ("policy.maximum_reference_drift_ms", policy.maximum_reference_drift_ms),
        ("policy.minimum_coherence", policy.minimum_coherence),
        ("policy.require_phase_rotation_zero", policy.require_phase_rotation_zero),
    ):
        if value is None:
            add_field(name, b"N")
        elif isinstance(value, bool):
            add_field(name, b"B", b"1" if value else b"0")
        else:
            add_field(name, b"F", np.asarray([value], dtype="<f8").tobytes())
    return emitter_index, digest.hexdigest()


@dataclass(frozen=True)
class StageMeasurementSet:
    stage_id: str
    measurements: tuple[MeasurementEvidence, ...]
    validation_policy: ValidationPolicy

    def __post_init__(self) -> None:
        if not isinstance(self.stage_id, str):
            raise TypeError("stage_id must be a string")
        get_stage(self.stage_id)
        try:
            measurements = tuple(self.measurements)
        except TypeError as exc:
            raise TypeError("stage measurements must be an iterable") from exc
        object.__setattr__(self, "measurements", measurements)
        if any(not isinstance(item, MeasurementEvidence) for item in measurements):
            raise TypeError("stage measurements must be MeasurementEvidence instances")
        indices = tuple(item.emitter_index for item in self.measurements)
        if not self.measurements or len(set(indices)) != len(indices):
            raise ValueError("stage measurement set must contain unique physical emitters")
        if tuple(sorted(indices)) != indices:
            raise ValueError("stage measurements must be stored in ascending physical-emitter order")
        expected_indices = tuple(sorted(get_stage(self.stage_id).required_emitters))
        if indices != expected_indices:
            raise ValueError(
                f"stage {self.stage_id!r} measurement set must contain exactly emitters "
                f"{expected_indices}; received {indices}"
            )
        if not isinstance(self.validation_policy, ValidationPolicy):
            raise TypeError("validation_policy must be a ValidationPolicy")


@dataclass(frozen=True)
class StageAcceptance:
    stage_id: str
    before_states: tuple[A10DEmitterState, ...]
    after_states: tuple[A10DEmitterState, ...]
    measurement_ids: tuple[str, ...]
    result_summary: str
    user_confirmed: bool = True
    evidence_fingerprints: tuple[tuple[int, str], ...] | None = None
    provenance_status: str = "verified"

    def __post_init__(self) -> None:
        if not isinstance(self.stage_id, str):
            raise TypeError("stage_id must be a string")
        get_stage(self.stage_id)
        if isinstance(self.measurement_ids, (str, bytes)):
            raise TypeError("measurement_ids must be an iterable of measurement ID strings, not text")
        try:
            before_states = tuple(self.before_states)
            after_states = tuple(self.after_states)
            measurement_ids = tuple(self.measurement_ids)
            evidence_fingerprints = (None if self.evidence_fingerprints is None else tuple(self.evidence_fingerprints))
        except TypeError as exc:
            raise TypeError("stage acceptance states and measurement IDs must be iterable") from exc
        if evidence_fingerprints is not None:
            evidence_fingerprints = tuple(
                tuple(entry) if isinstance(entry, (tuple, list)) else entry
                for entry in evidence_fingerprints
            )
        object.__setattr__(self, "before_states", before_states)
        object.__setattr__(self, "after_states", after_states)
        object.__setattr__(self, "measurement_ids", measurement_ids)
        object.__setattr__(self, "evidence_fingerprints", evidence_fingerprints)
        status = self.provenance_status
        if status not in ("verified", "legacy_unverified"):
            raise ValueError("provenance_status must be 'verified' or 'legacy_unverified'")
        if (status == "verified") != (evidence_fingerprints is not None):
            raise ValueError("provenance_status must agree with evidence_fingerprints")
        if len(before_states) != 7 or len(after_states) != 7:
            raise ValueError("stage acceptance must preserve all seven physical-emitter states")
        if any(not isinstance(state, A10DEmitterState) for state in (*before_states, *after_states)):
            raise TypeError("stage acceptance states must be A10DEmitterState instances")
        if (not measurement_ids
                or any(not isinstance(item, str) or not item.strip() for item in measurement_ids)
                or len(set(measurement_ids)) != len(measurement_ids)):
            raise ValueError("stage acceptance must reference unique non-empty source measurement IDs")
        if evidence_fingerprints is not None and (
            not evidence_fingerprints
            or any(
                not isinstance(entry, (tuple, list)) or len(entry) != 2
                or type(entry[0]) is not int or not 0 <= entry[0] < 7
                or not isinstance(entry[1], str) or len(entry[1]) != 64
                or any(ch not in "0123456789abcdef" for ch in entry[1])
                for entry in evidence_fingerprints
            )
            or len({entry[0] for entry in evidence_fingerprints}) != len(evidence_fingerprints)
        ):
            raise ValueError("evidence_fingerprints must contain unique physical emitters and SHA-256 digests")
        if not isinstance(self.result_summary, str) or not self.result_summary.strip():
            raise ValueError("result_summary must not be empty")
        if self.user_confirmed is not True:
            raise ValueError("a stage can only be recorded after explicit user confirmation")


@dataclass(frozen=True)
class ProjectSnapshot:
    project_id: str
    project_name: str
    dsp_profile_id: str
    initial_states: tuple[A10DEmitterState, ...]
    current_states: tuple[A10DEmitterState, ...]
    crossovers: A10DAcousticCrossoverSet
    progress: AlignmentProgress
    measurement_sets: tuple[StageMeasurementSet, ...] = ()
    stage_records: tuple[StageAcceptance, ...] = ()
    schema_version: int = PROJECT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in (
            "initial_states", "current_states", "measurement_sets", "stage_records"
        ):
            try:
                normalized = tuple(getattr(self, field_name))
            except TypeError as exc:
                raise TypeError(f"{field_name} must be an iterable") from exc
            object.__setattr__(self, field_name, normalized)
        if not isinstance(self.project_id, str) or not self.project_id.strip():
            raise ValueError("project_id must not be empty")
        if not isinstance(self.project_name, str) or not self.project_name.strip():
            raise ValueError("project_name must not be empty")
        if not isinstance(self.dsp_profile_id, str):
            raise TypeError("dsp_profile_id must be a string")
        if self.dsp_profile_id != SUPPORTED_DSP_PROFILE:
            raise ValueError(f"unsupported DSP profile: {self.dsp_profile_id!r}")
        if (type(self.schema_version) is not int
                or self.schema_version != PROJECT_SCHEMA_VERSION):
            raise ValueError(f"unsupported project schema version: {self.schema_version}")
        if (len(self.initial_states) != 7 or len(self.current_states) != 7
                or any(not isinstance(state, A10DEmitterState)
                       for state in (*self.initial_states, *self.current_states))):
            raise ValueError("project must contain seven valid initial and current emitter states")
        if any(state.phase_rotation_deg != 0 for state in self.initial_states):
            raise ValueError("initial project baseline must use Phase Rotation 0° on all emitters")
        if not isinstance(self.crossovers, A10DAcousticCrossoverSet):
            raise TypeError("project requires a complete A10DAcousticCrossoverSet")
        if not isinstance(self.progress, AlignmentProgress):
            raise TypeError("progress must be AlignmentProgress")
        if any(not isinstance(item, StageMeasurementSet) for item in self.measurement_sets):
            raise TypeError("measurement_sets must contain StageMeasurementSet instances")
        if any(not isinstance(item, StageAcceptance) for item in self.stage_records):
            raise TypeError("stage_records must contain StageAcceptance instances")
        measurement_stage_ids = tuple(item.stage_id for item in self.measurement_sets)
        if len(set(measurement_stage_ids)) != len(measurement_stage_ids):
            raise ValueError("only one active measurement set may be stored per stage")
        seen_measurements: dict[tuple[int, str], str] = {}
        for measurement_set in self.measurement_sets:
            for evidence in measurement_set.measurements:
                identity = _measurement_fingerprint(evidence)
                previous_stage = seen_measurements.get(identity)
                if previous_stage is not None and previous_stage != measurement_set.stage_id:
                    raise ValueError(
                        f"emitter {evidence.emitter_index} reuses the same REW FRF in stages "
                        f"{previous_stage!r} and {measurement_set.stage_id!r}; remeasure after DSP changes"
                    )
                seen_measurements[identity] = measurement_set.stage_id
        seen_measurement_ids: dict[str, tuple[str, int]] = {}
        for measurement_set in self.measurement_sets:
            for evidence in measurement_set.measurements:
                previous = seen_measurement_ids.get(evidence.measurement_id)
                if previous is not None:
                    previous_stage, previous_emitter = previous
                    raise ValueError(
                        f"REW measurement ID {evidence.measurement_id!r} is reused by "
                        f"stage {measurement_set.stage_id!r}, emitter {evidence.emitter_index}; "
                        f"already assigned to stage {previous_stage!r}, emitter {previous_emitter}"
                    )
                seen_measurement_ids[evidence.measurement_id] = (
                    measurement_set.stage_id, evidence.emitter_index
                )
        record_stage_ids = tuple(item.stage_id for item in self.stage_records)
        if len(set(record_stage_ids)) != len(record_stage_ids):
            raise ValueError("a stage may be accepted only once")
        if set(record_stage_ids) != set(self.progress.completed_stage_ids):
            raise ValueError("completed stages must exactly match accepted stage records")

        replay_progress = AlignmentProgress()
        replay_states = self.initial_states
        measurement_sets = {item.stage_id: item for item in self.measurement_sets}
        for measurement_set in self.measurement_sets:
            stage = get_stage(measurement_set.stage_id)
            measurement_map = {
                item.emitter_index: item for item in measurement_set.measurements
            }
            validate_measurement_set(
                measurement_map,
                required_emitters=stage.required_emitters,
                policy=measurement_set.validation_policy,
            ).require_valid()
        for record in self.stage_records:
            stage = get_stage(record.stage_id)
            if not replay_progress.can_start(record.stage_id):
                raise ValueError(f"accepted stage {record.stage_id!r} violates workflow dependencies")
            if record.before_states != replay_states:
                raise ValueError(f"stage {record.stage_id!r} does not continue from the prior accepted state")
            if record.stage_id not in measurement_sets:
                raise ValueError(f"accepted stage {record.stage_id!r} has no retained measurement set")
            ids = tuple(item.measurement_id for item in measurement_sets[record.stage_id].measurements)
            if ids != record.measurement_ids:
                raise ValueError(f"stage {record.stage_id!r} measurement provenance does not match")
            if record.evidence_fingerprints is not None:
                expected = tuple(
                    _measurement_evidence_fingerprint(item, measurement_sets[record.stage_id].validation_policy)
                    for item in measurement_sets[record.stage_id].measurements
                )
                if record.evidence_fingerprints != expected:
                    raise ValueError(f"stage {record.stage_id!r} measurement evidence provenance does not match")
            for index in range(7):
                if index not in stage.adjustable_emitters and record.after_states[index] != replay_states[index]:
                    raise ValueError(
                        f"stage {record.stage_id!r} changed non-adjustable emitter {index}"
                    )
            replay_states = record.after_states
            replay_progress = replay_progress.mark_completed(record.stage_id)
        if replay_progress != self.progress:
            raise ValueError("project progress does not match the ordered accepted-stage history")
        pending_measurement_stages = set(measurement_sets) - set(record_stage_ids)
        if len(pending_measurement_stages) > 1:
            raise ValueError(
                "project may retain measurements for at most one unaccepted workflow stage"
            )
        if pending_measurement_stages:
            pending_stage_id = next(iter(pending_measurement_stages))
            if not replay_progress.can_start(pending_stage_id):
                raise ValueError(
                    f"pending measurements for stage {pending_stage_id!r} violate workflow dependencies"
                )
        if replay_states != self.current_states:
            raise ValueError("current DSP state does not match the accepted-stage history")


class ProjectEngine:
    """Stateful façade over immutable project snapshots."""

    def __init__(self, snapshot: ProjectSnapshot):
        if not isinstance(snapshot, ProjectSnapshot):
            raise TypeError("snapshot must be a ProjectSnapshot")
        self._snapshot = snapshot

    @property
    def snapshot(self) -> ProjectSnapshot:
        return self._snapshot

    def measurement_fingerprint(self, stage_id: str) -> tuple[tuple[int, str], ...]:
        """Return the ordered full-evidence fingerprint token for a stage's active evidence."""
        if not isinstance(stage_id, str):
            raise TypeError("stage_id must be a string")
        measurement_set = next(
            (item for item in self._snapshot.measurement_sets if item.stage_id == stage_id),
            None,
        )
        if measurement_set is None:
            raise ValueError(f"stage {stage_id!r} has no validated REW measurement set")
        return tuple(
            _measurement_evidence_fingerprint(item, measurement_set.validation_policy)
            for item in measurement_set.measurements
        )

    @classmethod
    def create(
        cls,
        project_name: str,
        initial_states: tuple[A10DEmitterState, ...] | list[A10DEmitterState],
        crossovers: A10DAcousticCrossoverSet,
        *,
        baseline_user_confirmed: bool,
    ) -> ProjectEngine:
        if baseline_user_confirmed is not True:
            raise ValueError("initial DSP baseline must be explicitly confirmed by the user")
        states = tuple(initial_states)
        if len(states) != 7 or any(not isinstance(state, A10DEmitterState) for state in states):
            raise ValueError("project creation requires exactly seven A10DEmitterState values")
        snapshot = ProjectSnapshot(
            project_id=str(uuid4()),
            project_name=project_name,
            dsp_profile_id=SUPPORTED_DSP_PROFILE,
            initial_states=states,
            current_states=states,
            crossovers=crossovers,
            progress=AlignmentProgress(),
        )
        return cls(snapshot)

    def update_crossovers(self, crossovers: A10DAcousticCrossoverSet) -> ProjectSnapshot:
        """Update acoustic crossover declarations before any measurement stage begins."""
        if not isinstance(crossovers, A10DAcousticCrossoverSet):
            raise TypeError("crossovers must be a complete A10DAcousticCrossoverSet")
        if self._snapshot.measurement_sets or self._snapshot.stage_records:
            raise ValueError("acoustic crossovers are locked after the first measurement set is attached")
        self._snapshot = replace(self._snapshot, crossovers=crossovers)
        return self._snapshot

    def attach_measurements(
        self,
        stage_id: str,
        measurements: Mapping[int, MeasurementEvidence],
        *,
        validation_policy: ValidationPolicy = ValidationPolicy(),
    ):
        """Validate and retain REW evidence for the next eligible stage."""
        stage = get_stage(stage_id)
        if stage_id in self._snapshot.progress.completed_stage_ids:
            raise ValueError(f"stage {stage_id!r} has already been accepted")
        if not self._snapshot.progress.can_start(stage_id):
            raise ValueError(f"stage {stage_id!r} is blocked by incomplete dependencies")
        if not isinstance(measurements, Mapping):
            raise TypeError("measurements must be a mapping of physical emitter indices to evidence")
        supplied_indices = tuple(measurements)
        if any(type(index) is not int or not 0 <= index < 7 for index in supplied_indices):
            raise TypeError("measurement mapping keys must be Python integer physical emitter indices in range 0..6")
        expected_emitters = set(stage.required_emitters)
        supplied_emitters = set(supplied_indices)
        if supplied_emitters != expected_emitters:
            raise ValueError(
                f"stage {stage_id!r} requires exactly measurements for emitters "
                f"{tuple(sorted(expected_emitters))}; received {tuple(sorted(supplied_emitters, key=str))}"
            )
        report = validate_measurement_set(
            measurements,
            required_emitters=stage.required_emitters,
            policy=validation_policy,
        ).require_valid()
        ordered = tuple(measurements[index] for index in sorted(stage.required_emitters))
        measurement_set = StageMeasurementSet(stage_id, ordered, validation_policy)
        remaining = tuple(item for item in self._snapshot.measurement_sets if item.stage_id != stage_id)
        self._snapshot = replace(
            self._snapshot,
            measurement_sets=remaining + (measurement_set,),
        )
        return report

    def accept_stage(
        self,
        stage_id: str,
        proposed_adjustable_states: Mapping[int, A10DEmitterState],
        *,
        source_measurement_ids: tuple[str, ...],
        source_measurement_fingerprints: tuple[tuple[int, str], ...],
        user_confirmed: bool,
        result_summary: str,
    ) -> ProjectSnapshot:
        """Commit a stage only against the exact REW set used by its optimizer."""
        stage = get_stage(stage_id)
        if user_confirmed is not True:
            raise ValueError("stage acceptance requires explicit user confirmation")
        if not self._snapshot.progress.can_start(stage_id):
            raise ValueError(f"stage {stage_id!r} is blocked by incomplete dependencies")
        if stage_id in self._snapshot.progress.completed_stage_ids:
            raise ValueError(f"stage {stage_id!r} has already been accepted")
        if not isinstance(proposed_adjustable_states, Mapping):
            raise TypeError("proposed_adjustable_states must be a mapping of physical emitter indices to states")
        proposed_indices = tuple(proposed_adjustable_states)
        if any(type(index) is not int or not 0 <= index < 7 for index in proposed_indices):
            raise TypeError("proposed emitter indices must be Python integers in range 0..6")
        if set(proposed_indices) != set(stage.adjustable_emitters):
            raise ValueError(
                f"stage {stage_id!r} accepts proposed states only for adjustable emitters "
                f"{stage.adjustable_emitters}"
            )
        if any(not isinstance(state, A10DEmitterState)
               for state in proposed_adjustable_states.values()):
            raise TypeError("all proposed states must be A10DEmitterState instances")
        measurement_sets = {item.stage_id: item for item in self._snapshot.measurement_sets}
        if stage_id not in measurement_sets:
            raise ValueError(f"stage {stage_id!r} has no validated REW measurement set")
        measurement_set = measurement_sets[stage_id]
        if isinstance(source_measurement_ids, (str, bytes)):
            raise TypeError("source_measurement_ids must be an iterable of measurement IDs, not text")
        try:
            source_ids = tuple(source_measurement_ids)
        except TypeError as exc:
            raise TypeError("source_measurement_ids must be an iterable of measurement IDs") from exc
        if (
            not source_ids
            or any(not isinstance(item, str) or not item.strip() for item in source_ids)
            or len(set(source_ids)) != len(source_ids)
        ):
            raise ValueError("source_measurement_ids must contain unique non-empty measurement IDs")
        active_ids = tuple(item.measurement_id for item in measurement_set.measurements)
        if source_ids != active_ids:
            raise ValueError(
                "optimization result is stale: source measurement IDs do not match the active REW set; recalculate"
            )
        try:
            source_fingerprints = tuple(
                (emitter_index, digest)
                for emitter_index, digest in source_measurement_fingerprints
            )
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "source_measurement_fingerprints must be an iterable of (emitter_index, SHA-256) pairs"
            ) from exc
        if (
            not source_fingerprints
            or any(
                type(emitter_index) is not int
                or not 0 <= emitter_index < 7
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                for emitter_index, digest in source_fingerprints
            )
            or len({emitter_index for emitter_index, _ in source_fingerprints})
            != len(source_fingerprints)
        ):
            raise ValueError(
                "source_measurement_fingerprints must contain unique physical emitters and SHA-256 digests"
            )
        active_fingerprints = tuple(
            _measurement_evidence_fingerprint(item, measurement_set.validation_policy)
            for item in measurement_set.measurements
        )
        if source_fingerprints != active_fingerprints:
            raise ValueError(
                "optimization result is stale: source measurement evidence fingerprints do not match the active REW set; recalculate"
            )
        measurement_map = {item.emitter_index: item for item in measurement_set.measurements}
        validate_measurement_set(
            measurement_map,
            required_emitters=stage.required_emitters,
            policy=measurement_set.validation_policy,
        ).require_valid()

        before = self._snapshot.current_states
        after = list(before)
        for index, state in proposed_adjustable_states.items():
            after[index] = state
        after_states = tuple(after)
        record = StageAcceptance(
            stage_id=stage_id,
            before_states=before,
            after_states=after_states,
            measurement_ids=tuple(item.measurement_id for item in measurement_set.measurements),
            result_summary=result_summary,
            evidence_fingerprints=active_fingerprints,
            user_confirmed=True,
        )
        self._snapshot = replace(
            self._snapshot,
            current_states=after_states,
            progress=self._snapshot.progress.mark_completed(stage_id),
            stage_records=self._snapshot.stage_records + (record,),
        )
        return self._snapshot

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the full project, including raw imported FRF arrays, as JSON."""
        return json.dumps(_snapshot_to_dict(self._snapshot), ensure_ascii=False,
                          allow_nan=False, indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> ProjectEngine:
        """Load and fully validate a versioned project JSON payload."""
        def reject_nonstandard_constant(value: str):
            raise ValueError(f"non-standard JSON numeric constant: {value}")

        def reject_duplicate_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate JSON object key: {key!r}")
                result[key] = value
            return result

        try:
            data = json.loads(
                payload,
                parse_constant=reject_nonstandard_constant,
                object_pairs_hook=reject_duplicate_keys,
            )
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("project payload is not valid JSON") from exc
        return cls(_snapshot_from_dict(data))

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(self.to_json(), encoding="utf-8")
        temporary.replace(destination)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> ProjectEngine:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def _require_object_keys(
    value: object,
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    label: str,
) -> dict:
    """Validate an exact JSON object shape before reading or constructing values."""
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    keys = set(value)
    missing = required - keys
    unknown = keys - required - optional
    if missing:
        raise ValueError(f"{label} is missing required fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{label} contains unknown fields: {sorted(unknown)}")
    return value


def _state_to_dict(state: A10DEmitterState) -> dict:
    return {
        "delay_ms": state.delay_ms,
        "polarity_deg": state.polarity_deg,
        "phase_rotation_deg": state.phase_rotation_deg,
    }


def _state_from_dict(data: dict) -> A10DEmitterState:
    data = _require_object_keys(
        data,
        required={"delay_ms", "polarity_deg", "phase_rotation_deg"},
        label="emitter state",
    )
    return A10DEmitterState(
        delay_ms=data["delay_ms"],
        polarity_deg=data["polarity_deg"],
        phase_rotation_deg=data["phase_rotation_deg"],
    )


def _crossover_to_dict(config: A10DAcousticCrossoverSet) -> list[dict]:
    result = []
    for item in config.emitters:
        result.append({
            "physical_index": item.physical_index,
            "high_pass": None if item.high_pass is None else {
                "frequency_hz": item.high_pass.frequency_hz,
                "slope_db_per_octave": item.high_pass.slope_db_per_octave,
            },
            "low_pass": None if item.low_pass is None else {
                "frequency_hz": item.low_pass.frequency_hz,
                "slope_db_per_octave": item.low_pass.slope_db_per_octave,
            },
        })
    return result


def _crossover_from_dict(data: list[dict]) -> A10DAcousticCrossoverSet:
    emitters = []
    for item in data:
        item = _require_object_keys(
            item,
            required={"physical_index", "high_pass", "low_pass"},
            label="acoustic crossover",
        )
        high = item["high_pass"]
        low = item["low_pass"]
        if high is not None:
            high = _require_object_keys(
                high, required={"frequency_hz", "slope_db_per_octave"},
                label="high-pass edge",
            )
        if low is not None:
            low = _require_object_keys(
                low, required={"frequency_hz", "slope_db_per_octave"},
                label="low-pass edge",
            )
        emitters.append(EmitterAcousticCrossover(
            physical_index=item["physical_index"],
            high_pass=None if high is None else AcousticFilterEdge(**high),
            low_pass=None if low is None else AcousticFilterEdge(**low),
        ))
    return A10DAcousticCrossoverSet(tuple(emitters))


def _measurement_to_dict(item: MeasurementEvidence) -> dict:
    response = item.response
    return {
        "emitter_index": item.emitter_index,
        "measurement_id": item.measurement_id,
        "timing_reference_id": item.timing_reference_id,
        "sample_rate_hz": item.sample_rate_hz,
        "phase_rotation_deg": item.phase_rotation_deg,
        "reference_drift_ms": item.reference_drift_ms,
        "clipped": item.clipped,
        "coherence": None if item.coherence is None else item.coherence.tolist(),
        "valid_mask": None if item.valid_mask is None else item.valid_mask.tolist(),
        "frequency_hz": response.frequency_hz.tolist(),
        "magnitude_db": response.magnitude_db.tolist(),
        "phase_deg": None if response.phase_deg is None else response.phase_deg.tolist(),
        "source_name": response.source_name,
    }


def _measurement_from_dict(data: dict) -> MeasurementEvidence:
    data = _require_object_keys(
        data,
        required={
            "emitter_index", "measurement_id", "timing_reference_id",
            "sample_rate_hz", "frequency_hz", "magnitude_db", "phase_deg",
        },
        optional={
            "phase_rotation_deg", "reference_drift_ms", "clipped",
            "coherence", "valid_mask", "source_name",
        },
        label="measurement evidence",
    )
    response = FrequencyResponse(
        frequency_hz=data["frequency_hz"],
        magnitude_db=data["magnitude_db"],
        phase_deg=data["phase_deg"],
        source_name=data.get("source_name", ""),
    )
    return MeasurementEvidence(
        emitter_index=data["emitter_index"],
        measurement_id=data["measurement_id"],
        response=response,
        timing_reference_id=data["timing_reference_id"],
        sample_rate_hz=data["sample_rate_hz"],
        phase_rotation_deg=data.get("phase_rotation_deg", 0),
        reference_drift_ms=data.get("reference_drift_ms"),
        clipped=data.get("clipped"),
        coherence=data.get("coherence"),
        valid_mask=data.get("valid_mask"),
    )


def _policy_to_dict(policy: ValidationPolicy) -> dict:
    return {
        "minimum_common_bins": policy.minimum_common_bins,
        "maximum_reference_drift_ms": policy.maximum_reference_drift_ms,
        "minimum_coherence": policy.minimum_coherence,
        "require_phase_rotation_zero": policy.require_phase_rotation_zero,
    }


def _policy_from_dict(data: dict) -> ValidationPolicy:
    data = _require_object_keys(
        data,
        required={
            "minimum_common_bins", "maximum_reference_drift_ms",
            "minimum_coherence", "require_phase_rotation_zero",
        },
        label="validation policy",
    )
    return ValidationPolicy(**data)


def _snapshot_to_dict(snapshot: ProjectSnapshot) -> dict:
    return {
        "schema_version": snapshot.schema_version,
        "project_id": snapshot.project_id,
        "project_name": snapshot.project_name,
        "dsp_profile_id": snapshot.dsp_profile_id,
        "initial_states": [_state_to_dict(item) for item in snapshot.initial_states],
        "current_states": [_state_to_dict(item) for item in snapshot.current_states],
        "crossovers": _crossover_to_dict(snapshot.crossovers),
        "completed_stage_ids": sorted(snapshot.progress.completed_stage_ids),
        "measurement_sets": [{
            "stage_id": item.stage_id,
            "validation_policy": _policy_to_dict(item.validation_policy),
            "measurements": [_measurement_to_dict(m) for m in item.measurements],
        } for item in snapshot.measurement_sets],
        "stage_records": [{
            "stage_id": item.stage_id,
            "before_states": [_state_to_dict(state) for state in item.before_states],
            "after_states": [_state_to_dict(state) for state in item.after_states],
            "measurement_ids": list(item.measurement_ids),
            "result_summary": item.result_summary,
            "evidence_fingerprints": (
                None if item.evidence_fingerprints is None
                else [[index, digest] for index, digest in item.evidence_fingerprints]
            ),
            "provenance_status": item.provenance_status,
            "user_confirmed": item.user_confirmed,
        } for item in snapshot.stage_records],
    }


def _fingerprints_from_dict(value: object) -> tuple[tuple[int, str], ...] | None:
    """Parse persisted fingerprints without leaking IndexError/TypeError on malformed JSON."""
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("evidence_fingerprints must be null or a non-empty JSON array")
    parsed = []
    for entry in value:
        if (not isinstance(entry, list) or len(entry) != 2
                or type(entry[0]) is not int or not isinstance(entry[1], str)):
            raise ValueError("each evidence fingerprint must be a [physical_index, sha256] pair")
        parsed.append((entry[0], entry[1]))
    return tuple(parsed)


def _stage_acceptance_required_keys(version: int) -> set[str]:
    """Return the exact persisted fields for one supported project schema."""
    fields = {
        "stage_id", "before_states", "after_states",
        "measurement_ids", "result_summary", "user_confirmed",
    }
    if version == 2:
        fields.add("evidence_fingerprints")
    elif version == PROJECT_SCHEMA_VERSION:
        fields.update({"evidence_fingerprints", "provenance_status"})
    return fields


def _snapshot_from_dict(data: dict) -> ProjectSnapshot:
    data = _require_object_keys(
        data,
        required={
            "schema_version", "project_id", "project_name", "dsp_profile_id",
            "initial_states", "current_states", "crossovers",
            "completed_stage_ids",
        },
        optional={"measurement_sets", "stage_records"},
        label="project root",
    )
    version = data.get("schema_version")
    if type(version) is not int or version not in (*LEGACY_PROJECT_SCHEMA_VERSIONS, PROJECT_SCHEMA_VERSION):
        raise ValueError(f"unsupported project schema version: {version}")
    completed_stage_ids = data["completed_stage_ids"]
    if not isinstance(completed_stage_ids, list):
        raise ValueError("completed_stage_ids must be a JSON array")
    if any(not isinstance(stage_id, str) or not stage_id.strip()
           for stage_id in completed_stage_ids):
        raise ValueError("completed_stage_ids must contain only non-empty strings")
    if len(set(completed_stage_ids)) != len(completed_stage_ids):
        raise ValueError("completed_stage_ids must not contain duplicates")
    for item in data.get("measurement_sets", []):
        _require_object_keys(
            item,
            required={"stage_id", "validation_policy", "measurements"},
            label="stage measurement set",
        )
    for item in data.get("stage_records", []):
        item = _require_object_keys(
            item,
            required=_stage_acceptance_required_keys(version),
            label="stage acceptance",
        )
        if not isinstance(item["measurement_ids"], list):
            raise ValueError("stage acceptance measurement_ids must be a JSON array")
    measurement_sets = tuple(
        StageMeasurementSet(
            stage_id=_require_object_keys(
                item,
                required={"stage_id", "validation_policy", "measurements"},
                label="stage measurement set",
            )["stage_id"],
            validation_policy=_policy_from_dict(item["validation_policy"]),
            measurements=tuple(_measurement_from_dict(m) for m in item["measurements"]),
        )
        for item in data.get("measurement_sets", [])
    )
    records = tuple(
        StageAcceptance(
            stage_id=_require_object_keys(
                item,
                required=_stage_acceptance_required_keys(version),
                label="stage acceptance",
            )["stage_id"],
            before_states=tuple(_state_from_dict(state) for state in item["before_states"]),
            after_states=tuple(_state_from_dict(state) for state in item["after_states"]),
            measurement_ids=tuple(item["measurement_ids"]),
            result_summary=item["result_summary"],
            evidence_fingerprints=_fingerprints_from_dict(item.get("evidence_fingerprints")),
            provenance_status=(
                item["provenance_status"] if version == PROJECT_SCHEMA_VERSION
                else ("verified" if item.get("evidence_fingerprints") is not None else "legacy_unverified")
            ),
            user_confirmed=item["user_confirmed"],
        )
        for item in data.get("stage_records", [])
    )
    return ProjectSnapshot(
        project_id=data["project_id"],
        project_name=data["project_name"],
        dsp_profile_id=data["dsp_profile_id"],
        initial_states=tuple(_state_from_dict(item) for item in data["initial_states"]),
        current_states=tuple(_state_from_dict(item) for item in data["current_states"]),
        crossovers=_crossover_from_dict(data["crossovers"]),
        progress=AlignmentProgress(frozenset(completed_stage_ids)),
        measurement_sets=measurement_sets,
        stage_records=records,
        schema_version=PROJECT_SCHEMA_VERSION,
    )
