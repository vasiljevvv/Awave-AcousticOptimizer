from pathlib import Path


ROOT = Path(__file__).parents[1]
GUI = ROOT / "src" / "awave_acoustic_optimizer" / "gui" / "main_window.py"


def test_measurement_workspace_uses_one_graph_with_three_selectable_views():
    source = GUI.read_text(encoding="utf-8")
    assert 'self.graph_plot = pg.PlotWidget(background="#101720")' in source
    assert 'self.graph_selector.addItem("АЧХ", "magnitude")' in source
    assert 'self.graph_selector.addItem("Импульсная характеристика", "impulse")' in source
    assert 'self.graph_selector.addItem("Фаза", "phase")' in source
    assert "self.graph_tabs" not in source
    assert "self.magnitude_plot" not in source
    assert "self.impulse_plot" not in source
    assert "self.phase_plot" not in source


def test_rew_import_fetches_impulse_separately_and_keeps_frequency_data_usable():
    source = GUI.read_text(encoding="utf-8")
    assert "self.rew_api_client.fetch_impulse_response(summary.uuid)" in source
    assert "self._plot_response(response, impulse_response)" in source
    assert "Импульсная характеристика недоступна" in source
    assert "self._plot_response(response)" in source


def test_selected_graph_cursor_uses_original_timebase_and_nearest_samples():
    source = GUI.read_text(encoding="utf-8")
    assert 'if selected == "impulse":' in source
    assert "times = impulse.time_ms" in source
    assert "index = int(np.argmin(np.abs(times - time_ms)))" in source
    assert "self._plot_cursor_line.setPos(sample_time)" in source
    assert "self._plot_cursor_line.setPos(float(np.log10(frequency)))" in source
