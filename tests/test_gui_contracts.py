import ast
import tomllib
from pathlib import Path


ROOT = Path(__file__).parents[1]
GUI = ROOT / "src" / "awave_acoustic_optimizer" / "gui"


def test_gui_modules_are_syntactically_valid_without_importing_optional_qt_stack():
    for path in GUI.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_gui_is_an_optional_extra_and_console_entry_point_is_registered():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "PySide6" in project["optional-dependencies"]["gui"][0]
    assert "pyqtgraph" in project["optional-dependencies"]["gui"][1]
    assert project["scripts"]["awave-acoustic-optimizer"] == (
        "awave_acoustic_optimizer.gui.app:main"
    )


def test_gui_uses_zero_phase_rotation_for_the_initial_rew_baseline():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "rotation.setValue(0)" in source
    assert "rotation.setEnabled(False)" in source
    assert "phase_rotation_deg=self.table.cellWidget(index, 4).value()" in source


def test_gui_imports_rew_text_and_does_not_claim_to_control_dsp():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "from ..rew_import import load_rew_text" in source
    assert "self.engine.attach_measurements(stage_id, measurements)" in source
    assert "DSP write" not in source
    core = (ROOT / "src" / "awave_acoustic_optimizer" / "project_engine.py").read_text(
        encoding="utf-8"
    )
    assert "PySide6" not in core
    assert "pyqtgraph" not in core


def test_gui_theme_has_accessible_graphite_palette_and_clear_navigation_states():
    theme = (GUI / "theme.py").read_text(encoding="utf-8")
    window = (GUI / "main_window.py").read_text(encoding="utf-8")
    for token in ("#0e141c", "#141a22", "#53c7d7", "#55c5d5", "#18352f"):
        assert token in theme
    assert 'QPushButton#Navigation:checked' in theme
    assert 'QLabel#BrandMark' in theme
    assert 'QLabel#PageSubtitle' in theme
    assert 'QLabel#LocalStatus' in theme
    assert 'QFrame#FrequencyPlot' in theme
    assert 'self.page_subtitle.setText(subtitles[index])' in window
    assert 'QPushButton#Primary' in theme
    assert 'button.setObjectName("Navigation")' in window
    assert 'self.project_label.setObjectName("ProjectBadge")' in window
    assert 'self.graph_plot = pg.PlotWidget(background="#101720")' in window


def test_gui_plot_styling_uses_antialiasing_and_high_contrast_axes():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    app = (GUI / "app.py").read_text(encoding="utf-8")
    assert 'setObjectName("MeasurementPlot")' in source
    assert 'self.graph_plot.getAxis("left").setPen("#435367")' in source
    assert 'self.graph_plot.getAxis("bottom").setTextPen("#aebfd0")' in source
    assert "antialias=True" in app
    assert 'background="#101720"' in app


def test_gui_pair_optimizer_uses_validated_engine_evidence_and_explicit_acceptance():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "from ..pair_optimizer import optimize_a10d_pair" in source
    assert "measurement_sets[stage_id].measurements" in source
    assert "validation_policy=measurement_sets[stage_id].validation_policy" in source
    assert "delay_corrections_ms=corrections" in source
    assert "user_confirmed=True" in source
    assert "self.engine.accept_stage(" in source
    assert "QMessageBox.StandardButton.No" in source
    assert "DSP не изменён" in source
    assert "np.arange(count, dtype=np.float64)" in source


def test_gui_phase_rotation_report_passes_the_actual_confirmation_checkbox():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    block = source.split("build_phase_rotation_report_payload(", 1)[1].split(
        "except (TypeError, ValueError)", 1
    )[0]
    assert "conditions_confirmed_by_user=self.rotation_confirm.isChecked()" in block


def test_gui_pair_optimizer_disables_unvalidated_phase_rotation_control():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    block = source.split("self.phase_rotation_toggle = QCheckBox", 1)[1].split(
        "feature_controls.addWidget(self.phase_rotation_toggle)", 1
    )[0]
    assert "self.phase_rotation_toggle.setEnabled(False)" in block
    assert "всех 61 положений Phase Rotation A10D" in block
    run_block = source.split("def _run_pair_optimization", 1)[1].split(
        "def _accept_pair_optimization", 1
    )[0]
    assert "phase_rotation_model=" not in run_block
    assert "не оптимизировался" in run_block


def test_gui_captures_and_passes_frF_fingerprints_for_every_acceptance_path():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert source.count("self.engine.measurement_fingerprint(stage_id)") == 3
    assert source.count("source_measurement_fingerprints=self.latest_") == 3
    invalidation = source.split("def _invalidate_pending_optimization_results", 1)[1].split(
        "def _run_pair_optimization", 1
    )[0]
    for token in (
        "latest_pair_source_measurement_fingerprints = None",
        "latest_group_source_measurement_fingerprints = None",
        "latest_rear_source_measurement_fingerprints = None",
    ):
        assert token in invalidation


def test_gui_invalidates_candidates_when_project_or_measurements_change():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    attach_block = source.split("def _attach_measurements", 1)[1].split(
        "def _invalidate_pending_optimization_results", 1
    )[0]
    assert "self._invalidate_pending_optimization_results()" in attach_block
    invalidation = source.split("def _invalidate_pending_optimization_results", 1)[1].split(
        "def _run_pair_optimization", 1
    )[0]
    for token in (
        "latest_pair_source_measurement_ids = None",
        "latest_group_source_measurement_ids = None",
        "latest_rear_source_measurement_ids = None",
        "accept_pair_button.setEnabled(False)",
        "accept_group_button.setEnabled(False)",
        "accept_rear_button.setEnabled(False)",
    ):
        assert token in invalidation
    for stage_method, source_field in (
        ("def _run_pair_optimization", "latest_pair_source_measurement_ids"),
        ("def _run_group_optimization", "latest_group_source_measurement_ids"),
        ("def _run_rear_fill_optimization", "latest_rear_source_measurement_ids"),
    ):
        block = source.split(stage_method, 1)[1]
        assert source_field in block.split("def _accept_", 1)[0]
    assert source.count("source_measurement_ids=self.latest_") == 3


def test_gui_front_and_sub_optimizers_preserve_stage_fixed_emitters():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "from ..front_joint_optimizer import optimize_front_joint" in source
    assert "from ..subwoofer_integration import optimize_subwoofer_integration" in source
    assert "baseline = {index: snapshot.current_states[index] for index in (0, 1, 2, 3)}" in source
    assert "for index in (0, 2, 3)" in source
    assert "baseline = {index: snapshot.current_states[index] for index in (0, 1, 2, 3, 6)}" in source
    assert "candidate_states=candidates" in source
    assert "crossovers=snapshot.crossovers" in source
    assert "for index in stage.adjustable_emitters" in source
    assert "self.engine.accept_stage(" in source


def test_gui_group_optimizer_keeps_rotation_zero_and_requires_explicit_confirmation():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    block = source.split("def _run_group_optimization", 1)[1].split("def _accept_group_optimization", 1)[0]
    assert "phase_rotation_deg=0" in source
    assert "phase_rotation_model=" not in block
    assert "user_confirmed=True" in source
    assert "QMessageBox.StandardButton.No" in source
    assert "не оптимизировался" in block
    assert "DSP не изменён" in block
    assert "Групповая сетка после добавления границ" in source


def test_gui_rear_fill_requires_explicit_user_policy_and_uses_rear_only_candidates():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "from ..rear_fill_optimizer import RearFillPolicy, optimize_rear_fill" in source
    assert "evaluation_band_hz=(" in source
    assert "minimum_rear_to_front_level_db=" in source
    assert "maximum_rear_to_front_level_db=" in source
    assert "maximum_system_score_degradation=" in source
    assert "baseline = {index: snapshot.current_states[index] for index in range(7)}" in source
    assert "for index in (4, 5)" in source
    assert "maximum_candidate_combinations=100_000" in source
    assert "combinations > 100_000" in source
    assert "user_confirmed=True" in source
    assert 'self.engine.accept_stage(\n                "rear_fill"' in source


def test_gui_rear_fill_preserves_front_and_sub_and_does_not_invent_policy_defaults():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    block = source.split("def _run_rear_fill_optimization", 1)[1].split(
        "def _accept_rear_fill_optimization", 1
    )[0]
    assert "RearFillPolicy(" in block
    assert "phase_rotation_models=" not in block
    assert "Phase Rotation не оптимизировался" in block
    assert "self.rear_band_low.text()" in block
    assert "self.rear_level_min.text()" in block
    assert "self.rear_degradation.text()" in block


def test_gui_group_all_pass_controls_are_independent_and_default_off():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert 'self.front_all_pass_toggle = QCheckBox("All-Pass: фронт")' in source
    assert 'self.sub_all_pass_toggle = QCheckBox("All-Pass: саб + фронт")' in source
    assert "self.front_all_pass_toggle.setChecked(False)" in source
    assert "self.sub_all_pass_toggle.setChecked(False)" in source
    block = source.split("def _run_group_optimization", 1)[1].split(
        "def _accept_group_optimization", 1
    )[0]
    assert "enable_all_pass=self.front_all_pass_toggle.isChecked()" in block
    assert "enable_all_pass=self.sub_all_pass_toggle.isChecked()" in block
    assert "self._read_group_all_pass_candidates(stage_id)" in block
    assert "Не подтверждено для A10D; принять результат нельзя." in block
    assert "self.accept_group_button.setEnabled(result.recommendation_ready)" in block


def test_gui_rear_fill_all_pass_is_independent_default_off_and_never_accepted_as_exploratory():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "self.rear_all_pass_toggle = QCheckBox(" in source
    assert "self.rear_all_pass_toggle.setChecked(False)" in source
    block = source.split("def _run_rear_fill_optimization", 1)[1].split(
        "def _accept_rear_fill_optimization", 1
    )[0]
    assert "enable_all_pass=self.rear_all_pass_toggle.isChecked()" in block
    assert "self._read_rear_all_pass_candidates()" in block
    assert "Не подтверждено для A10D; принять результат нельзя." in block
    assert "self.accept_rear_button.setEnabled(result.recommendation_ready)" in block


def test_gui_stage_dashboard_has_progress_and_semantic_status_colors():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    theme = (GUI / "theme.py").read_text(encoding="utf-8")
    assert "self.stage_progress = QProgressBar()" in source
    assert "len(snapshot.progress.completed_stage_ids)" in source
    assert '"Принят": ("#173b32", "#91e1c4")' in source
    assert '"Данные загружены": ("#183747", "#8bd8ee")' in source
    assert '"Заблокирован": ("#392b20", "#e7b77c")' in source
    assert "item.setBackground(QColor(background))" in source
    assert "QProgressBar::chunk" in theme


def test_gui_can_import_from_running_rew_without_direct_mdat_parsing():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "from ..rew_api import RewApiClient" in source
    assert "self.rew_api_client = RewApiClient()" in source
    assert "self.rew_api_client.list_measurements()" in source
    assert "self.rew_api_client.fetch_frequency_response(summary.uuid)" in source
    assert "QInputDialog.getItem(" in source
    assert 'metadata["sample_rate"] = summary.sample_rate_hz' in source
    assert 'sample_rate_hz=float(metadata.get("sample_rate") or self.sample_rate.value())' in source
    assert "self.measurement_table.setColumnCount(7)" in source
    assert "localhost:4735" in source


def test_rew_api_import_is_read_only_and_rejects_non_loopback_hosts():
    source = (ROOT / "src" / "awave_acoustic_optimizer" / "rew_api.py").read_text(encoding="utf-8")
    assert "_opener.open(request_url" in source
    assert "class _RejectRedirectHandler" in source
    assert 'host not in {"127.0.0.1", "localhost"}' in source
    assert 'urlencode({"smoothing": no_smoothing})' in source
    assert "frequency_response_from_api(payload" in source


def test_gui_phase_rotation_identification_requires_all_five_measured_angles():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "from ..phase_identification import RotationMeasurement, identify_phase_rotation" in source
    assert "for row, angle in enumerate((0, 90, 180, 270, 360))" in source
    assert "required_angles = (0, 90, 180, 270, 360)" in source
    assert "self.rotation_emitter_selector.currentData()" in source
    assert "len(set(measurement_uuids)) != len(required_angles)" in source
    assert "Polarity проверяемого излучателя = 0°" in source
    assert "self.rew_api_client.fetch_frequency_response(summary.uuid)" in source
    assert "self.rotation_timing_reference.text().strip()" in source
    assert "self.rotation_confirm.isChecked()" in source
    assert "self.rotation_magnitude_tolerance.text()" in source
    assert "maximum_magnitude_deviation_rms_db=tolerance" in source
    assert "report = identify_phase_rotation(" in source


def test_gui_phase_rotation_identification_never_unlocks_hardware_model():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    block = source.split("def _run_phase_rotation_identification", 1)[1].split(
        "def _plot_response", 1
    )[0]
    assert "Phase Rotation не разблокирован" in block
    assert "61 аппаратное положение" in block
    assert "PhaseRotationTransferModel" not in block
    assert "recommendation_allowed" not in block


def test_gui_exports_phase_rotation_diagnostics_without_creating_a_hardware_model():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "from ..phase_rotation_reporting import" in source
    assert "build_phase_rotation_report_payload(" in source
    assert "self.rotation_export_json_button" in source
    assert "self.rotation_export_markdown_button" in source
    assert 'self._export_phase_rotation_report("json")' in source
    assert 'self._export_phase_rotation_report("markdown")' in source
    assert "renderer = render_phase_rotation_json" in source
    assert "renderer = render_phase_rotation_markdown" in source
    assert "Path(path).write_text(renderer(self.rotation_report_payload)" in source
    assert "PhaseRotationTransferModel(" not in source


def test_gui_invalidates_phase_rotation_report_when_experiment_metadata_changes():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "def _invalidate_phase_rotation_report" in source
    assert "self.rotation_timing_reference.textChanged.connect(self._invalidate_phase_rotation_report)" in source
    assert "self.rotation_magnitude_tolerance.textChanged.connect(self._invalidate_phase_rotation_report)" in source
    assert "self.rotation_confirm.toggled.connect(self._invalidate_phase_rotation_report)" in source
    assert "self.rotation_emitter_selector.currentIndexChanged.connect(" in source
    assert "self.rotation_export_json_button.setEnabled(False)" in source


def test_measurement_page_has_one_plot_and_a_selector_for_all_three_graphs():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    assert "self.graph_plot = pg.PlotWidget(" in source
    assert "self.graph_selector = QComboBox()" in source
    assert 'self.graph_selector.addItem("АЧХ", "magnitude")' in source
    assert 'self.graph_selector.addItem("Импульсная характеристика", "impulse")' in source
    assert 'self.graph_selector.addItem("Фаза", "phase")' in source
    assert "QTabWidget" not in source
    assert "self.graph_tabs" not in source


def test_phase_rotation_experiment_keeps_right_cdt_reference_fixed():
    source = (GUI / "main_window.py").read_text(encoding="utf-8")
    page = source.split("def _build_phase_rotation_page", 1)[1].split(
        "def _invalidate_phase_rotation_report", 1
    )[0]
    run = source.split("def _run_phase_rotation_identification", 1)[1].split(
        "def _export_phase_rotation_report", 1
    )[0]
    assert "канал 2 (правый CDT" in page
    assert "канал 2 (правый CDT, опора) не изменялся" in page
    assert "if emitter_index == 1:" in run
    assert "self, \"Опорный канал\"" in run
