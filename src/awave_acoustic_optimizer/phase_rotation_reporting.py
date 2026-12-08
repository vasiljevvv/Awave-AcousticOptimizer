"""Portable, provenance-aware reports for preliminary Phase Rotation identification."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Mapping

from .phase_identification import PhaseRotationIdentification
from .rew_api import RewMeasurementSummary


def build_phase_rotation_report_payload(
    report: PhaseRotationIdentification,
    *,
    emitter_index: int,
    emitter_name: str,
    sample_rate_hz: float,
    magnitude_tolerance_db: float,
    conditions_confirmed_by_user: bool,
    measurement_sources: Mapping[int, RewMeasurementSummary],
) -> dict:
    """Build a compact report without duplicating raw FRF arrays."""
    if not isinstance(report, PhaseRotationIdentification):
        raise TypeError("report must be PhaseRotationIdentification")
    if type(conditions_confirmed_by_user) is not bool:
        raise TypeError("conditions_confirmed_by_user must be boolean")
    if not conditions_confirmed_by_user:
        raise ValueError("experiment conditions must be explicitly confirmed by the user")
    required_angles = report.measured_angles_deg
    if set(measurement_sources) != set(required_angles):
        raise ValueError("measurement source metadata must match all identified angles")
    diagnostics = []
    for item in report.diagnostics:
        diagnostics.append({
            "angle_deg": item.angle_deg,
            "magnitude_deviation_rms_db": item.magnitude_deviation_rms_db,
            "phase_change_min_deg": item.phase_change_min_deg,
            "phase_change_max_deg": item.phase_change_max_deg,
            "best_candidate": {
                "family": item.best_candidate.family,
                "center_hz": item.best_candidate.center_hz,
                "q": item.best_candidate.q,
                "complex_nrmse": item.best_candidate.complex_nrmse,
                "phase_rmse_deg": item.best_candidate.phase_rmse_deg,
                "magnitude_rmse_db": item.best_candidate.magnitude_rmse_db,
            },
            "alternative_candidate": {
                "family": item.alternative_candidate.family,
                "center_hz": item.alternative_candidate.center_hz,
                "q": item.alternative_candidate.q,
                "complex_nrmse": item.alternative_candidate.complex_nrmse,
                "phase_rmse_deg": item.alternative_candidate.phase_rmse_deg,
                "magnitude_rmse_db": item.alternative_candidate.magnitude_rmse_db,
            },
        })
    sources = []
    for angle in required_angles:
        source = measurement_sources[angle]
        sources.append({
            "angle_deg": angle,
            "uuid": source.uuid,
            "title": source.title,
            "sample_rate_hz": source.sample_rate_hz,
            "rew_version": source.rew_version,
        })
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "preliminary_only",
        "hardware_model_validated": False,
        "intermediate_6_degree_settings_validated": False,
        "phase_rotation_optimization_allowed": False,
        "experiment": {
            "emitter_index": emitter_index,
            "emitter_name": emitter_name,
            "sample_rate_hz": sample_rate_hz,
            "timing_reference_id": report.common_timing_reference_id,
            "magnitude_tolerance_rms_db": magnitude_tolerance_db,
            "measured_angles_deg": list(required_angles),
            "conditions_confirmed_by_user": conditions_confirmed_by_user,
            "measurement_sources": sources,
        },
        "frequency_grid": {
            "bin_count": int(len(report.frequency_hz)),
            "start_hz": float(report.frequency_hz[0]),
            "end_hz": float(report.frequency_hz[-1]),
            "resampling_performed": False,
            "smoothing": "none",
        },
        "zero_to_360": {
            "magnitude_rms_db": report.zero_to_360_magnitude_rms_db,
            "phase_rms_deg": report.zero_to_360_phase_rms_deg,
        },
        "diagnostics": diagnostics,
        "warnings": list(report.warnings),
        "raw_frequency_response_arrays_included": False,
    }


def render_phase_rotation_json(payload: dict) -> str:
    """Render a UTF-8 friendly JSON report."""
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def render_phase_rotation_markdown(payload: dict) -> str:
    """Render a concise human-readable report with explicit validity limits."""
    experiment = payload["experiment"]
    grid = payload["frequency_grid"]
    zero = payload["zero_to_360"]
    lines = [
        "# Awave A10D — Phase Rotation identification",
        "",
        "**Статус: предварительная диагностика. Аппаратная модель не валидирована.**",
        "",
        f"- Излучатель: {experiment['emitter_name']} (index {experiment['emitter_index']})",
        f"- Sample rate: {experiment['sample_rate_hz']:g} Hz",
        f"- Timing reference ID: {experiment['timing_reference_id']}",
        f"- Допуск magnitude RMS: {experiment['magnitude_tolerance_rms_db']:g} dB",
        f"- Углы: {', '.join(str(angle) + '°' for angle in experiment['measured_angles_deg'])}",
        f"- Частотная сетка: {grid['bin_count']} точек, {grid['start_hz']:.3f}–{grid['end_hz']:.3f} Hz",
        "",
        "## REW-измерения",
        "",
        "| Угол | Измерение | UUID | REW | Sample rate |",
        "|---:|---|---|---|---:|",
    ]
    for source in experiment["measurement_sources"]:
        lines.append(
            f"| {source['angle_deg']}° | {source['title']} | {source['uuid']} | "
            f"{source['rew_version'] or '—'} | "
            f"{source['sample_rate_hz'] if source['sample_rate_hz'] is not None else '—'} |"
        )
    lines.extend([
        "",
        "## Сравнение 0° и 360°",
        "",
        f"- Magnitude RMS: {zero['magnitude_rms_db'] if zero['magnitude_rms_db'] is not None else '—'} dB",
        f"- Phase RMS: {zero['phase_rms_deg'] if zero['phase_rms_deg'] is not None else '—'}°",
        "",
        "## Кандидатные модели",
    ])
    for item in payload["diagnostics"]:
        best = item["best_candidate"]
        alt = item["alternative_candidate"]
        lines.extend([
            "",
            f"### {item['angle_deg']}°",
            f"- Magnitude deviation RMS: {item['magnitude_deviation_rms_db']:.5f} dB",
            f"- Phase range: {item['phase_change_min_deg']:.2f}° … {item['phase_change_max_deg']:.2f}°",
            f"- Best: {best['family']}, f0={best['center_hz']:.3f} Hz, Q={best['q']}, "
            f"complex NRMSE={best['complex_nrmse']:.6f}",
            f"- Alternative: {alt['family']}, f0={alt['center_hz']:.3f} Hz, "
            f"complex NRMSE={alt['complex_nrmse']:.6f}",
        ])
    lines.extend(["", "## Ограничения"])
    lines.extend(f"- {warning}" for warning in payload["warnings"])
    lines.extend([
        "",
        "Этот отчёт не подтверждает внутреннюю схему A10D и не валидирует промежуточные положения с шагом 6°. "
        "Он не разрешает оптимизатору использовать Phase Rotation.",
        "",
        "Сырые массивы FRF не включены. Оригинальные измерения остаются в REW и должны храниться отдельно.",
    ])
    return "\n".join(lines)
