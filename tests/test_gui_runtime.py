"""Offscreen Qt smoke test for actual desktop widget construction."""
from __future__ import annotations

import importlib
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_main_window_constructs_all_pages_and_controls_offscreen():
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")
    main_window_module = importlib.import_module(
        "awave_acoustic_optimizer.gui.main_window"
    )
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication(
        ["awave-acoustic-optimizer-test"]
    )
    window = main_window_module.MainWindow()
    try:
        assert len(window.pages) == 6
        assert window.page_titles[-1] == "Phase Rotation"
        assert window.measurement_table.columnCount() == 7
        assert window.stage_table.rowCount() == 6
        assert window.rotation_table.rowCount() == 5
        assert window.stage_progress.maximum() == 6
        assert not window.rotation_export_json_button.isEnabled()
        assert not window.rotation_export_markdown_button.isEnabled()
        assert not window.front_all_pass_toggle.isChecked()
        assert not window.sub_all_pass_toggle.isChecked()
        assert not window.rear_all_pass_toggle.isChecked()
        assert not window.group_all_pass_frequency_candidates.isEnabled()
        assert not window.rear_all_pass_frequency_candidates.isEnabled()
        assert window.nav_buttons[5].isEnabled()
        assert not window.nav_buttons[1].isEnabled()
    finally:
        window.close()
        app.processEvents()
