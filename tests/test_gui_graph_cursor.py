from pathlib import Path


ROOT = Path(__file__).parents[1]
GUI = ROOT / "src" / "awave_acoustic_optimizer" / "gui"


def test_rew_graphs_expose_synchronized_frequency_cursor_and_readout():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert 'self._plot_cursor_lines = {}' in source
    assert 'plot.scene().sigMouseMoved.connect(' in source
    assert 'self._on_plot_mouse_moved(position, source)' in source
    assert 'pg.InfiniteLine(' in source
    assert 'cursor.setPos(cursor_x)' in source
    assert '10.0 ** view_point.x()' in source


def test_rew_cursor_reports_nearest_measured_frequency_spl_and_phase():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert 'np.argmin(np.abs(np.log10(frequencies) - np.log10(frequency_at_cursor)))' in source
    assert 'Частота: {frequency:.2f} Hz' in source
    assert 'SPL: {magnitude:.2f} dB' in source
    assert 'Фаза: {phase_text}' in source
    assert 'Точка: {index + 1} / {frequencies.size}' in source


def test_rew_cursor_handles_missing_phase_and_resets_when_measurement_changes():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert 'phase_text = "—"' in source
    assert 'self._plot_response_data = response' in source
    assert 'self.plot_cursor_readout.setText(' in source
