"""Strict text importer for REW FRD/TXT exports."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .models import FrequencyResponse


class REWImportError(ValueError):
    """Raised when a REW text export cannot be interpreted safely."""


def parse_rew_text(
    text: str, *, source_name: str = "", magnitude_unit: str = "db"
) -> FrequencyResponse:
    """Parse REW frequency, magnitude and optional phase columns using explicit units.

    Comment/header lines are ignored. Two numeric columns are accepted as
    magnitude-only data; such a response must never enter a phase optimizer.
    magnitude_unit is dB by default or linear pressure amplitude when explicitly requested.
    """
    if not isinstance(magnitude_unit, str) or magnitude_unit not in ("db", "linear"):
        raise REWImportError("magnitude_unit must be explicitly 'db' or 'linear'")
    if not isinstance(text, str) or not text.strip():
        raise REWImportError("file is empty")
    rows: list[tuple[float, ...]] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip().lstrip("\ufeff")
        if not line or line.startswith(("#", "!", "*", "//")):
            continue
        fields = [part for part in re.split(r"[\s,;]+", line) if part]
        try:
            values = tuple(float(part) for part in fields)
        except ValueError as exc:
            # Header/comment text may be skipped, but a row whose first
            # token is numeric is measurement data and must not disappear
            # silently when one of its remaining columns is malformed.
            try:
                float(fields[0])
            except (ValueError, IndexError):
                continue
            raise REWImportError(
                f"malformed numeric row on line {line_number}"
            ) from exc
        if len(values) < 2:
            raise REWImportError(
                f"numeric row on line {line_number} has fewer than two columns"
            )
        if not np.all(np.isfinite(values)):
            raise REWImportError(f"non-finite numeric value on line {line_number}")
        rows.append(values)

    if len(rows) < 3:
        raise REWImportError("fewer than three numeric frequency-response rows found")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise REWImportError("inconsistent number of columns in numeric rows")
    width = widths.pop()
    if width not in (2, 3):
        raise REWImportError("expected 2 columns (Hz, dB) or 3 columns (Hz, dB, phase degrees)")
    data = np.asarray(rows, dtype=np.float64)
    magnitude = data[:, 1]
    if magnitude_unit == "linear":
        if np.any(magnitude <= 0.0):
            raise REWImportError(
                "linear magnitude values must be strictly positive pressure ratios"
            )
        magnitude = 20.0 * np.log10(magnitude)
    try:
        return FrequencyResponse(
            frequency_hz=data[:, 0],
            magnitude_db=magnitude,
            phase_deg=data[:, 2] if width == 3 else None,
            source_name=source_name,
        )
    except ValueError as exc:
        raise REWImportError(str(exc)) from exc


def load_rew_text(
    path: str | Path, *, magnitude_unit: str = "db"
) -> FrequencyResponse:
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise REWImportError("file is not valid UTF-8 text; try exporting REW data as UTF-8") from exc
    except OSError as exc:
        raise REWImportError(f"cannot read file: {exc}") from exc
    return parse_rew_text(
        text, source_name=file_path.name, magnitude_unit=magnitude_unit
    )
