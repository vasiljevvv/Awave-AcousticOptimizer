from pathlib import Path


ROOT = Path(__file__).parents[1]
GUI = ROOT / "src" / "awave_acoustic_optimizer" / "gui" / "main_window.py"


def test_measurement_workspace_exposes_three_named_graphs():
    source = GUI.read_text(encoding="utf-8")
    assert 'self.graph_tabs.addTab(self.magnitude_plot, "АЧХ")' in source
    assert 'self.graph_tabs.addTab(self.impulse_plot, "Импульс")' in source
    assert 'self.graph_tabs.addTab(self.phase_plot, "Фаза")' in source
    assert 'self.impulse_plot.setLabel("bottom", "Time", units="ms"' in source
    assert 'self.impulse_plot.setLabel("left", "Amplitude", units="%"' in source


def test_rew_import_fetches_impulse_separately_and_keeps_fr_data_usable():
    source = GUI.read_text(encoding="utf-8")
    assert "self.rew_api_client.fetch_impulse_response(summary.uuid)" in source
    assert "self._plot_response(response, impulse_response)" in source
    assert "Импульсная характеристика недоступна" in source
    assert "self._plot_response(response)" in source


def test_impulse_cursor_uses_original_timebase_and_samples():
    source = GUI.read_text(encoding="utf-8")
    assert 'if source == "impulse":' in source
    assert "times = impulse.time_ms" in source
    assert "index = int(np.argmin(np.abs(times - time_ms)))" in source
    assert 'self._plot_cursor_lines["impulse"].setPos(sample_time)' in source
