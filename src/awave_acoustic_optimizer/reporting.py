"""Deterministic project status and hand-entry reporting."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .models import A10D_CHANNEL_GROUPS, A10DEmitterState
from .project_engine import ProjectSnapshot
from .validation import validate_measurement_set
from .workflow import STAGED_ALIGNMENT_PLAN, get_stage


EMITTER_NAMES = (
    "CDT ES-02A — левый",
    "CDT ES-02A — правый (опора)",
    "Best Balance R6 — левый",
    "Best Balance R6 — правый",
    "Tonemix ICN-6MW — левый",
    "Tonemix ICN-6MW — правый",
    "Recoil PW10D2 — сабвуфер (один излучатель)",
)


@dataclass(frozen=True)
class EmitterReport:
    physical_index: int
    name: str
    dsp_outputs: tuple[int, ...]
    initial_state: A10DEmitterState
    current_state: A10DEmitterState
    changed_parameters: tuple[str, ...]


@dataclass(frozen=True)
class StageReport:
    stage_id: str
    title: str
    status: str
    dependencies: tuple[str, ...]
    required_emitters: tuple[int, ...]
    adjustable_emitters: tuple[int, ...]
    result_summary: str | None


@dataclass(frozen=True)
class MeasurementSetReport:
    stage_id: str
    measurement_count: int
    measurement_ids: tuple[str, ...]
    emitter_indices: tuple[int, ...]
    common_timing_reference_id: str | None
    sample_rates_hz: tuple[float, ...]
    common_frequency_band_hz: tuple[float, float] | None
    common_valid_bin_count: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ProjectReport:
    project_id: str
    project_name: str
    dsp_profile_id: str
    completed_stage_count: int
    total_stage_count: int
    next_stage_id: str | None
    emitters: tuple[EmitterReport, ...]
    stages: tuple[StageReport, ...]
    measurement_sets: tuple[MeasurementSetReport, ...]
    warnings: tuple[str, ...]


def _changed_parameters(initial: A10DEmitterState, current: A10DEmitterState) -> tuple[str, ...]:
    changed = []
    if initial.delay_ms != current.delay_ms:
        changed.append("Delay")
    if initial.polarity_deg != current.polarity_deg:
        changed.append("Polarity")
    if initial.phase_rotation_deg != current.phase_rotation_deg:
        changed.append("Phase Rotation")
    return tuple(changed)


def build_project_report(snapshot: ProjectSnapshot) -> ProjectReport:
    """Build a report using only facts retained in the validated project snapshot."""
    measurement_sets = {item.stage_id: item for item in snapshot.measurement_sets}
    accepted_records = {item.stage_id: item for item in snapshot.stage_records}
    emitters = tuple(
        EmitterReport(
            physical_index=index,
            name=EMITTER_NAMES[index],
            dsp_outputs=A10D_CHANNEL_GROUPS[index],
            initial_state=snapshot.initial_states[index],
            current_state=snapshot.current_states[index],
            changed_parameters=_changed_parameters(
                snapshot.initial_states[index], snapshot.current_states[index]
            ),
        )
        for index in range(7)
    )

    stage_reports = []
    next_stage_id = None
    for stage in STAGED_ALIGNMENT_PLAN:
        if stage.stage_id in accepted_records:
            status = "accepted"
            summary = accepted_records[stage.stage_id].result_summary
        elif snapshot.progress.can_start(stage.stage_id):
            status = "ready_for_acceptance" if stage.stage_id in measurement_sets else "ready_for_measurements"
            summary = None
            if next_stage_id is None:
                next_stage_id = stage.stage_id
        else:
            status = "blocked"
            summary = None
        stage_reports.append(StageReport(
            stage_id=stage.stage_id,
            title=stage.title,
            status=status,
            dependencies=stage.dependencies,
            required_emitters=stage.required_emitters,
            adjustable_emitters=stage.adjustable_emitters,
            result_summary=summary,
        ))

    measurement_reports = []
    project_warnings = []
    for item in snapshot.measurement_sets:
        stage = get_stage(item.stage_id)
        mapping = {measurement.emitter_index: measurement for measurement in item.measurements}
        validation = validate_measurement_set(
            mapping,
            required_emitters=stage.required_emitters,
            policy=item.validation_policy,
        )
        warnings = tuple(issue.message for issue in validation.warnings)
        project_warnings.extend(
            f"{item.stage_id}: {message}" for message in warnings
        )
        measurement_reports.append(MeasurementSetReport(
            stage_id=item.stage_id,
            measurement_count=len(item.measurements),
            measurement_ids=tuple(measurement.measurement_id for measurement in item.measurements),
            emitter_indices=tuple(measurement.emitter_index for measurement in item.measurements),
            common_timing_reference_id=validation.common_timing_reference_id,
            sample_rates_hz=tuple(sorted({float(m.sample_rate_hz) for m in item.measurements})),
            common_frequency_band_hz=validation.common_frequency_band_hz,
            common_valid_bin_count=validation.common_valid_bin_count,
            warnings=warnings,
        ))

    return ProjectReport(
        project_id=snapshot.project_id,
        project_name=snapshot.project_name,
        dsp_profile_id=snapshot.dsp_profile_id,
        completed_stage_count=len(snapshot.progress.completed_stage_ids),
        total_stage_count=len(STAGED_ALIGNMENT_PLAN),
        next_stage_id=next_stage_id,
        emitters=emitters,
        stages=tuple(stage_reports),
        measurement_sets=tuple(measurement_reports),
        warnings=tuple(project_warnings),
    )


def report_to_dict(report: ProjectReport) -> dict:
    """Return a JSON-compatible report dictionary."""
    return asdict(report)


def render_json_report(report: ProjectReport, *, indent: int = 2) -> str:
    return json.dumps(report_to_dict(report), ensure_ascii=False, allow_nan=False,
                      indent=indent, sort_keys=True)


def _format_state(state: A10DEmitterState) -> str:
    return (
        f"Delay {state.delay_ms:g} ms; "
        f"Polarity {state.polarity_deg}°; "
        f"Phase Rotation {state.phase_rotation_deg}°"
    )


def render_markdown_report(report: ProjectReport) -> str:
    """Render a concise, factual report; no unmeasured performance claims are added."""
    lines = [
        f"# Отчёт проекта: {report.project_name}",
        "",
        f"- Project ID: {report.project_id}",
        f"- DSP profile: {report.dsp_profile_id}",
        f"- Завершено этапов: {report.completed_stage_count}/{report.total_stage_count}",
        f"- Следующий этап: {report.next_stage_id}" if report.next_stage_id else "- Все этапы завершены",
        "",
        "## Последовательность этапов",
        "",
        "| Этап | Статус | Зависимости | Регулируемые излучатели |",
        "|---|---|---|---|",
    ]
    for stage in report.stages:
        dependencies = ", ".join(stage.dependencies) if stage.dependencies else "—"
        adjustable = ", ".join(str(index) for index in stage.adjustable_emitters)
        lines.append(
            f"| {stage.title} ({stage.stage_id}) | {stage.status} | {dependencies} | {adjustable} |"
        )
        if stage.result_summary:
            lines.append(f"\nРезультат **{stage.stage_id}**: {stage.result_summary}\n")

    lines.extend([
        "",
        "## Текущие состояния DSP",
        "",
        "| Излучатель | Выходы | Начальное состояние | Текущее состояние | Изменено |",
        "|---|---:|---|---|---|",
    ])
    for emitter in report.emitters:
        changed = ", ".join(emitter.changed_parameters) if emitter.changed_parameters else "—"
        outputs = "+".join(str(value) for value in emitter.dsp_outputs)
        lines.append(
            f"| {emitter.name} | {outputs} | {_format_state(emitter.initial_state)} | "
            f"{_format_state(emitter.current_state)} | {changed} |"
        )

    lines.extend([
        "",
        "## Импортированные измерения REW",
        "",
        "| Этап | Измерений | Излучатели | Timing reference | Sample rate | Общая полоса | Valid bins |",
        "|---|---:|---|---|---|---|---:|",
    ])
    for item in report.measurement_sets:
        band = (
            f"{item.common_frequency_band_hz[0]:g}–{item.common_frequency_band_hz[1]:g} Hz"
            if item.common_frequency_band_hz else "не определена"
        )
        sample_rates = ", ".join(f"{rate:g}" for rate in item.sample_rates_hz)
        emitters_text = ", ".join(str(index) for index in item.emitter_indices)
        lines.append(
            f"| {item.stage_id} | {item.measurement_count} | {emitters_text} | "
            f"{item.common_timing_reference_id or '—'} | {sample_rates} | "
            f"{band} | {item.common_valid_bin_count} |"
        )
        if item.warnings:
            for warning in item.warnings:
                lines.append(f"\nПредупреждение ({item.stage_id}): {warning}")

    lines.extend([
        "",
        "## Ограничения отчёта",
        "",
        "- Параметры DSP приведены как состояния для ручного ввода; программа не записывает их в устройство.",
        "- Численные оценки качества приводятся только если они сохранены в резюме принятого этапа.",
        "- Отчёт не заменяет контрольные REW-измерения после ручного ввода и прослушивание.",
    ])
    if report.warnings:
        lines.extend(["", "## Предупреждения", ""])
        lines.extend(f"- {warning}" for warning in report.warnings)
    return "\n".join(lines).strip() + "\n"


def save_report(report: ProjectReport, path: str | Path) -> Path:
    """Atomically save Markdown or JSON according to the requested file suffix."""
    destination = Path(path)
    suffix = destination.suffix.lower()
    if suffix == ".md":
        payload = render_markdown_report(report)
    elif suffix == ".json":
        payload = render_json_report(report)
    else:
        raise ValueError("report path must use .md or .json extension")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(destination)
    return destination
