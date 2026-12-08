"""Offscreen Qt smoke test for actual desktop widget construction."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QApplication

from awave_acoustic_optimizer.gui.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication(["awave-acoustic-optimizer-test"])
    yield app


def test_main_window_constructs_all_pages_and_controls_offscreen(qapp):
    window = MainWindow()
    try:
        assert len(window.pages) == 6
        assert window.page_titles[-1] == "Phase Rotation"
        assert window.measurement_table.columnCount() == 7
        assert window.stage_table.rowCount() == 6
        assert window.rotation_table.rowCount() == 5
        assert window.stage_progress.maximum() == 6
        assert not window.rotation_export_json_button.isEnabled()
        assert not window.rotation_export_markdown_button.isEnabled()
        assert window.nav_buttons[5].isEnabled()
        assert not window.nav_buttons[1].isEnabled()
    finally:
        window.close()
