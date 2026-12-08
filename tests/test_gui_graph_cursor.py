from pathlib import Path


ROOT = Path(__file__).parents[1]
GUI = ROOT / "src" / "awave_acoustic_optimizer" / "gui"


def test_rew_measurement_view_uses_one_graph_with_user_selectable_data_type():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert 'self.graph_selector = QComboBox()' in source
    assert 'self.graph_selector.addItem("АЧХ", "magnitude")' in source
    assert 'self.graph_selector.addItem("Импульсная характеристика", "impulse")' in source
    assert 'self.graph_selector.addItem("Фаза", "phase")' in source
    assert 'self.graph_plot = pg.PlotWidget(background="#101720")' in source
    assert "self.graph_tabs" not in source
    assert "self.magnitude_plot" not in source
    assert "self.phase_plot" not in source
    assert "self.impulse_plot" not in source


def test_rew_cursor_reads_nearest_frequency_or_impulse_sample():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "self._plot_cursor_line.setPos(float(np.log10(frequency)))" in source
    assert "self._plot_cursor_line.setPos(sample_time)" in source
    assert "np.argmin(" in source
    assert 'f"Частота: {frequency:.2f} Hz' in source
    assert 'f"Время: {sample_time:.4f} ms' in source
    assert "SPL: {magnitude:.2f} dB" in source
    assert "Фаза: {phase:.2f}°" in source
    assert "Амплитуда: {amplitude:.6g} %" in source


def test_rew_graph_selector_redraws_without_mutating_measurement_data():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "self.graph_selector.currentIndexChanged.connect(self._refresh_active_plot)" in source
    assert "def _refresh_active_plot(self, *_args)" in source
    assert "self._plot_response_data = response" in source
    assert "self._plot_impulse_data = impulse_response" in source
    assert "setLogMode(x=False, y=False)" in source
    assert "setLogMode(x=True, y=False)" in source
    assert "Курсор: наведите на график" in source


def test_single_graph_has_an_explicit_reset_view_control():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    theme = (GUI / "theme.py").read_text(encoding="utf-8")
    assert 'self.graph_reset_button = QPushButton("Сбросить масштаб")' in source
    assert "self.graph_reset_button.clicked.connect(self._reset_graph_view)" in source
    assert "def _reset_graph_view(self)" in source
    assert "autoRange(padding=0.03)" in source
    assert 'QComboBox#MeasurementGraphSelector' in theme
    assert 'QPushButton#GraphReset' in theme


def test_measurement_rows_select_the_emitter_shown_in_the_single_graph():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "self.measurement_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)" in source
    assert "self.measurement_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)" in source
    assert "self.measurement_table.cellClicked.connect(self._select_measurement_row)" in source
    assert "def _select_measurement_row(self, row: int, _column: int)" in source
    assert "self.drafts.get(stage_id, {}).get(emitter_index)" in source
    assert "self.impulse_drafts.get(stage_id, {}).get(emitter_index)" in source


def test_impulse_response_is_cached_per_stage_and_emitter():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "self.impulse_drafts: dict[str, dict[int, object]] = {}" in source
    assert "self.impulse_drafts.setdefault(stage_id, {})[emitter_index] = impulse_response" in source
    assert "self.impulse_drafts.setdefault(stage_id, {}).pop(emitter_index, None)" in source
    assert "self._plot_response(response, impulse)" in source


def test_lr_comparison_uses_the_same_graph_and_only_physical_pairs():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    theme = (GUI / "theme.py").read_text(encoding="utf-8")
    assert 'self.graph_compare_button = QPushButton("Сравнить L/R")' in source
    assert "self.graph_compare_button.setCheckable(True)" in source
    assert "self.graph_compare_button.toggled.connect(self._refresh_active_plot)" in source
    assert "def _paired_emitter_index(emitter_index: int) -> int | None:" in source
    assert "return {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}.get(emitter_index)" in source
    assert "candidate.frequency_hz, candidate.magnitude_db" in source
    assert "candidate.frequency_hz, candidate.phase_deg" in source
    assert "return (emitter_index, paired, 6)" in source
    assert "candidate.time_ms, candidate.amplitude" in source
    assert "plot.addLegend()" in source
    assert 'QPushButton#GraphCompare:checked' in theme
    assert "self.graph_plot = pg.PlotWidget(background=\"#101720\")" in source
    assert "self.comparison_plot" not in source


def test_lr_comparison_is_disabled_when_pair_or_phase_is_unavailable():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "def _update_comparison_control(self, stage_id: str, emitter_index: int) -> None:" in source
    assert "def _comparison_emitter_indices(self, emitter_index: int) -> tuple[int, ...]:" in source
    assert "return (emitter_index, paired, 6)" in source
    assert "impulse_responses_share_timing" in source
    assert "self.graph_compare_button.setEnabled(available)" in source
    assert "self.graph_compare_button.setChecked(False)" in source
    assert "compare_magnitude_responses(response, paired_response)" in source
    assert "Расхождение АЧХ L/R" in source



def test_impulse_comparison_uses_original_rew_time_axes_without_sample_rate_matching():
    source = (ROOT / "src" / "awave_acoustic_optimizer" / "comparison.py").read_text(encoding="utf-8")
    gui = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert '" ".join(first.timing_reference.split()).casefold()' in source
    assert "Different start times and sample clocks are valid" in source
    assert "candidate.time_ms, candidate.amplitude" in gui
    assert "Частоты дискретизации могут различаться" in gui
    assert "одной позиции" in gui
    assert "пересчёт и" in gui



def test_impulse_cursor_reports_nearest_samples_for_every_compared_emitter():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "for paired_index in self._comparison_emitter_indices(self._plot_emitter_index):" in source
    assert "paired_times = paired_impulse.time_ms" in source
    assert "paired_sample_index = int(np.argmin(np.abs(paired_times - time_ms)))" in source
    assert 'self.plot_cursor_readout.setText("\\n".join(rows))' in source
