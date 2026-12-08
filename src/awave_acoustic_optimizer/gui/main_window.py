"""Qt desktop shell for project, crossover, REW import, and report workflows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
    QHeaderView,
    QGridLayout,
    QProgressBar,
    QInputDialog,
)

from ..models import (
    A10DAcousticCrossoverSet,
    A10DEmitterState,
    AcousticFilterEdge,
    EmitterAcousticCrossover,
)
from ..project_engine import ProjectEngine
from ..pair_optimizer import optimize_a10d_pair
from ..all_pass import A10DAllPassSetting
from ..front_joint_optimizer import optimize_front_joint
from ..subwoofer_integration import optimize_subwoofer_integration
from ..rear_fill_optimizer import RearFillPolicy, optimize_rear_fill
from ..reporting import build_project_report, render_markdown_report, save_report
from ..rew_import import load_rew_text
from ..rew_api import RewApiClient
from ..comparison import compare_magnitude_responses, impulse_responses_share_timing
from ..phase_identification import RotationMeasurement, identify_phase_rotation
from ..phase_rotation_reporting import (
    build_phase_rotation_report_payload,
    render_phase_rotation_json,
    render_phase_rotation_markdown,
)
from ..validation import MeasurementEvidence
from ..workflow import STAGED_ALIGNMENT_PLAN, get_stage


EMITTER_NAMES = (
    "CDT ES-02A — левый",
    "CDT ES-02A — правый (опора)",
    "Best Balance R6 — левый",
    "Best Balance R6 — правый",
    "Tonemix ICN-6MW — левый",
    "Tonemix ICN-6MW — правый",
    "Recoil PW10D2 — сабвуфер (7+8)",
)
DSP_OUTPUTS = ((1,), (2,), (3,), (4,), (5,), (6,), (7, 8))


def _readonly_item(value: str) -> QTableWidgetItem:
    item = QTableWidgetItem(value)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


def _spinbox(minimum: float, maximum: float, value: float, decimals: int = 1) -> QDoubleSpinBox:
    control = QDoubleSpinBox()
    control.setRange(minimum, maximum)
    control.setDecimals(decimals)
    control.setValue(value)
    control.setKeyboardTracking(False)
    return control


class NewProjectDialog(QDialog):
    """Create a project only after the user confirms the current DSP baseline."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Новый проект Awave AcousticOptimizer")
        self.resize(760, 500)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Название проекта"))
        self.name_edit = QLineEdit("Awave A10D — акустическая настройка")
        layout.addWidget(self.name_edit)

        layout.addWidget(QLabel("Текущие настройки DSP A10D"))
        self.table = QTableWidget(7, 5)
        self.table.setHorizontalHeaderLabels(
            ["Физический излучатель", "Выходы", "Delay, ms", "Polarity", "Phase Rotation"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        for index in range(7):
            self.table.setItem(index, 0, _readonly_item(EMITTER_NAMES[index]))
            self.table.setItem(index, 1, _readonly_item("+".join(map(str, DSP_OUTPUTS[index]))))
            delay = _spinbox(0.0, 15.0, 0.0, 3)
            polarity = QComboBox()
            polarity.addItems(["0°", "180°"])
            rotation = QSpinBox()
            rotation.setRange(0, 360)
            rotation.setSingleStep(6)
            rotation.setValue(0)
            rotation.setEnabled(False)
            rotation.setToolTip("Исходные REW-измерения заданы при Phase Rotation = 0°")
            self.table.setCellWidget(index, 2, delay)
            self.table.setCellWidget(index, 3, polarity)
            self.table.setCellWidget(index, 4, rotation)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table)

        self.confirm = QCheckBox(
            "Подтверждаю: значения выше соответствуют фактическим настройкам DSP."
        )
        layout.addWidget(self.confirm)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.ok_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_button.setEnabled(False)
        self.confirm.toggled.connect(self.ok_button.setEnabled)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def project_data(self) -> tuple[str, tuple[A10DEmitterState, ...]]:
        states = []
        for index in range(7):
            states.append(A10DEmitterState(
                delay_ms=self.table.cellWidget(index, 2).value(),
                polarity_deg=180 if self.table.cellWidget(index, 3).currentIndex() else 0,
                phase_rotation_deg=self.table.cellWidget(index, 4).value(),
            ))
        return self.name_edit.text().strip(), tuple(states)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.engine: ProjectEngine | None = None
        self.project_path: Path | None = None
        self.rew_api_client = RewApiClient()
        self.rotation_drafts: dict[int, tuple[object, float | None, object]] = {}
        self.rotation_report = None
        self.rotation_report_payload = None
        self.drafts: dict[str, dict[int, object]] = {}
        self.impulse_drafts: dict[str, dict[int, object]] = {}
        self.draft_metadata: dict[str, dict[int, dict[str, object]]] = {}
        self.latest_pair_decision = None
        self.latest_pair_stage_id: str | None = None
        self.latest_pair_source_measurement_ids: tuple[str, ...] | None = None
        self.latest_pair_source_measurement_fingerprints: tuple[tuple[int, str], ...] | None = None
        self.latest_group_decision = None
        self.latest_group_stage_id: str | None = None
        self.latest_group_source_measurement_ids: tuple[str, ...] | None = None
        self.latest_group_source_measurement_fingerprints: tuple[tuple[int, str], ...] | None = None
        self.latest_rear_decision = None
        self.latest_rear_source_measurement_ids: tuple[str, ...] | None = None
        self.latest_rear_source_measurement_fingerprints: tuple[tuple[int, str], ...] | None = None
        self.setWindowTitle("Awave AcousticOptimizer")
        self.resize(1480, 940)
        self.setMinimumSize(1120, 760)
        self._build_shell()
        self._set_project_enabled(False)

    def _build_shell(self) -> None:
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(224)
        sidebar_layout = QVBoxLayout(sidebar)
        brand_row = QHBoxLayout()
        brand_mark = QLabel("A")
        brand_mark.setObjectName("BrandMark")
        brand_mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_mark.setFixedSize(42, 42)
        brand_text = QVBoxLayout()
        brand = QLabel("AWAVE")
        brand.setObjectName("Brand")
        subtitle = QLabel("ACOUSTIC OPTIMIZER")
        subtitle.setObjectName("BrandAccent")
        brand_text.setSpacing(1)
        brand_text.addWidget(brand)
        brand_text.addWidget(subtitle)
        brand_row.addWidget(brand_mark)
        brand_row.addLayout(brand_text, 1)
        sidebar_layout.addLayout(brand_row)
        sidebar_layout.addSpacing(26)
        nav_caption = QLabel("WORKSPACE")
        nav_caption.setObjectName("SidebarCaption")
        sidebar_layout.addWidget(nav_caption)
        sidebar_layout.addSpacing(7)

        self.stack = QStackedWidget()
        self.pages = [
            self._build_project_page(),
            self._build_crossover_page(),
            self._build_measurement_page(),
            self._build_stage_page(),
            self._build_report_page(),
            self._build_phase_rotation_page(),
        ]
        self.page_titles = (
            "Проект", "Акустические кроссоверы", "Измерения REW",
            "Этапы", "Отчёт", "Phase Rotation",
        )
        self.nav_buttons = []
        for index, title in enumerate(self.page_titles):
            button = QPushButton(f"{index + 1:02d}   {title}")
            button.setObjectName("Navigation")
            button.setCheckable(True)
            button.setMinimumHeight(44)
            button.clicked.connect(lambda checked=False, page=index: self._select_page(page))
            sidebar_layout.addWidget(button)
            self.nav_buttons.append(button)
        sidebar_layout.addStretch(1)
        sidebar_rule = QFrame()
        sidebar_rule.setObjectName("SidebarRule")
        sidebar_rule.setFrameShape(QFrame.Shape.HLine)
        sidebar_layout.addWidget(sidebar_rule)
        sidebar_layout.addSpacing(12)
        local_status = QLabel("●  LOCAL ANALYSIS")
        local_status.setObjectName("LocalStatus")
        sidebar_layout.addWidget(local_status)
        footer = QLabel("REW DATA  ·  MANUAL DSP\nAWAVE A10D  /  DESKTOP")
        footer.setObjectName("SidebarFooter")
        sidebar_layout.addWidget(footer)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(32, 26, 30, 24)
        content_layout.setSpacing(18)
        header = QHBoxLayout()
        title_stack = QVBoxLayout()
        title_stack.setSpacing(3)
        self.page_title = QLabel("Проект")
        self.page_title.setObjectName("PageTitle")
        self.page_subtitle = QLabel("УПРАВЛЕНИЕ ПРОЕКТОМ И ИСХОДНЫМИ ПАРАМЕТРАМИ")
        self.page_subtitle.setObjectName("PageSubtitle")
        title_stack.addWidget(self.page_title)
        title_stack.addWidget(self.page_subtitle)
        header.addLayout(title_stack)
        header.addStretch(1)
        self.project_label = QLabel("ПРОЕКТ НЕ ОТКРЫТ")
        self.project_label.setObjectName("ProjectBadge")
        header.addWidget(self.project_label, 0, Qt.AlignmentFlag.AlignVCenter)
        content_layout.addLayout(header)
        header_rule = QFrame()
        header_rule.setObjectName("HeaderRule")
        header_rule.setFrameShape(QFrame.Shape.HLine)
        content_layout.addWidget(header_rule)
        for page in self.pages:
            self.stack.addWidget(page)
        content_layout.addWidget(self.stack, 1)

        root_layout.addWidget(sidebar)
        root_layout.addWidget(content, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Готово  ·  Awave AcousticOptimizer")
        self._select_page(0)

    def _select_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.page_title.setText(self.page_titles[index])
        subtitles = (
            "УПРАВЛЕНИЕ ПРОЕКТОМ И ИСХОДНЫМИ ПАРАМЕТРАМИ",
            "АКУСТИЧЕСКИЕ ГРАНИЦЫ ИЗЛУЧАТЕЛЕЙ · ТОЛЬКО ИЗМЕРЕННЫЕ ДАННЫЕ",
            "ИМПОРТ И ПРОВЕРКА ИЗМЕРЕНИЙ ROOM EQ WIZARD",
            "ПОСЛЕДОВАТЕЛЬНОЕ СОГЛАСОВАНИЕ С КОНТРОЛЕМ ЗАВИСИМОСТЕЙ",
            "ПРОЗРАЧНЫЙ ОТЧЁТ · ПРОИСХОЖДЕНИЕ ДАННЫХ · ОГРАНИЧЕНИЯ",
            "ЭКСПЕРИМЕНТАЛЬНАЯ ИДЕНТИФИКАЦИЯ АППАРАТНОЙ ФАЗОВОЙ ФУНКЦИИ",
        )
        self.page_subtitle.setText(subtitles[index])
        for button_index, button in enumerate(self.nav_buttons):
            button.setChecked(button_index == index)

    def _set_project_enabled(self, enabled: bool) -> None:
        for index in (1, 2, 3, 4):
            self.nav_buttons[index].setEnabled(enabled)

    def _build_project_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        actions = QHBoxLayout()
        new_button = QPushButton("Новый проект")
        new_button.setObjectName("Primary")
        new_button.clicked.connect(self._new_project)
        open_button = QPushButton("Открыть")
        open_button.clicked.connect(self._open_project)
        save_button = QPushButton("Сохранить")
        save_button.clicked.connect(self._save_project)
        actions.addWidget(new_button)
        actions.addWidget(open_button)
        actions.addWidget(save_button)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.project_info = QLabel(
            "Создайте проект и подтвердите исходные настройки семи физических излучателей."
        )
        self.project_info.setWordWrap(True)
        self.project_info.setObjectName("Hint")
        layout.addWidget(self.project_info)

        self.emitter_table = QTableWidget(7, 7)
        self.emitter_table.setHorizontalHeaderLabels([
            "Излучатель", "DSP outputs", "Начальный Delay", "Текущий Delay",
            "Polarity", "Phase Rotation", "Изменения",
        ])
        self.emitter_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.emitter_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.emitter_table.verticalHeader().setVisible(False)
        self.emitter_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.emitter_table, 1)
        return page

    def _build_crossover_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        info = QLabel(
            "Для каждого из семи излучателей задайте фактические акустические HPF/LPF. "
            "Снятый флажок означает явно выключенную границу."
        )
        info.setWordWrap(True)
        info.setObjectName("Hint")
        layout.addWidget(info)
        self.crossover_table = QTableWidget(7, 7)
        self.crossover_table.setHorizontalHeaderLabels([
            "Излучатель", "HPF", "HPF Hz", "HPF dB/oct",
            "LPF", "LPF Hz", "LPF dB/oct",
        ])
        self.crossover_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.crossover_table.verticalHeader().setVisible(False)
        for index in range(7):
            self.crossover_table.setItem(index, 0, _readonly_item(EMITTER_NAMES[index]))
            hpf = QCheckBox()
            lpf = QCheckBox()
            hpf.setChecked(False)
            lpf.setChecked(False)
            self.crossover_table.setCellWidget(index, 1, hpf)
            self.crossover_table.setCellWidget(index, 2, _spinbox(1.0, 20000.0, 400.0, 1))
            self.crossover_table.setCellWidget(index, 3, _spinbox(0.1, 96.0, 24.0, 1))
            self.crossover_table.setCellWidget(index, 4, lpf)
            self.crossover_table.setCellWidget(index, 5, _spinbox(1.0, 20000.0, 400.0, 1))
            self.crossover_table.setCellWidget(index, 6, _spinbox(0.1, 96.0, 24.0, 1))
        layout.addWidget(self.crossover_table, 1)
        save_button = QPushButton("Сохранить акустическую конфигурацию")
        save_button.setObjectName("Primary")
        save_button.clicked.connect(self._save_crossovers)
        layout.addWidget(save_button, alignment=Qt.AlignmentFlag.AlignRight)
        return page

    def _build_measurement_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        controls = QHBoxLayout()
        self.measurement_stage = QComboBox()
        for stage in STAGED_ALIGNMENT_PLAN:
            self.measurement_stage.addItem(stage.title, stage.stage_id)
        self.measurement_stage.currentIndexChanged.connect(self._rebuild_measurement_table)
        controls.addWidget(QLabel("Этап:"))
        controls.addWidget(self.measurement_stage, 2)
        controls.addWidget(QLabel("Timing reference ID:"))
        self.timing_reference = QLineEdit("REW-independent-reference")
        controls.addWidget(self.timing_reference, 2)
        controls.addWidget(QLabel("Sample rate:"))
        self.sample_rate = QSpinBox()
        self.sample_rate.setRange(8000, 384000)
        self.sample_rate.setValue(48000)
        controls.addWidget(self.sample_rate)
        layout.addLayout(controls)

        api_hint = QLabel(
            "Можно импортировать FRD/TXT или выбрать измерение из открытого REW. "
            "Для .mdat сначала откройте файл в REW и включите Preferences → API (localhost:4735)."
        )
        api_hint.setWordWrap(True)
        api_hint.setObjectName("Hint")
        layout.addWidget(api_hint)
        self.measurement_table = QTableWidget()
        self.measurement_table.setColumnCount(7)
        self.measurement_table.setHorizontalHeaderLabels([
            "Излучатель", "Измерение", "Reference drift, ms", "Clipping", "Статус",
            "Файл FRD/TXT", "Из REW",
        ])
        self.measurement_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.measurement_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.measurement_table.verticalHeader().setVisible(False)
        self.measurement_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.measurement_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.measurement_table.cellClicked.connect(self._select_measurement_row)
        layout.addWidget(self.measurement_table, 1)

        graph_controls = QHBoxLayout()
        graph_controls.addWidget(QLabel("Отображаемый график:"))
        self.graph_selector = QComboBox()
        self.graph_selector.setObjectName("MeasurementGraphSelector")
        self.graph_selector.setMinimumWidth(230)
        self.graph_selector.setToolTip("Выберите представление текущего измерения")
        self.graph_selector.addItem("АЧХ", "magnitude")
        self.graph_selector.addItem("Импульсная характеристика", "impulse")
        self.graph_selector.addItem("Фаза", "phase")
        self.graph_selector.currentIndexChanged.connect(self._refresh_active_plot)
        graph_controls.addWidget(self.graph_selector, 1)
        self.graph_reset_button = QPushButton("Сбросить масштаб")
        self.graph_reset_button.setObjectName("GraphReset")
        self.graph_reset_button.setToolTip("Показать весь диапазон текущего графика")
        self.graph_reset_button.clicked.connect(self._reset_graph_view)
        graph_controls.addWidget(self.graph_reset_button)
        self.graph_compare_button = QPushButton("Сравнить L/R")
        self.graph_compare_button.setObjectName("GraphCompare")
        self.graph_compare_button.setCheckable(True)
        self.graph_compare_button.setToolTip(
            "Наложить на тот же график измерение парного левого/правого излучателя"
        )
        self.graph_compare_button.setEnabled(False)
        self.graph_compare_button.toggled.connect(self._refresh_active_plot)
        graph_controls.addWidget(self.graph_compare_button)
        graph_controls.addStretch(2)
        layout.addLayout(graph_controls)

        self.graph_plot = pg.PlotWidget(background="#101720")
        self.graph_plot.setObjectName("MeasurementPlot")
        self.graph_plot.setMinimumHeight(260)
        self.graph_plot.getAxis("left").setPen("#435367")
        self.graph_plot.getAxis("bottom").setPen("#435367")
        self.graph_plot.getAxis("left").setTextPen("#aebfd0")
        self.graph_plot.getAxis("bottom").setTextPen("#aebfd0")
        self.graph_plot.showGrid(x=True, y=True, alpha=0.22)
        self.graph_plot.getPlotItem().setClipToView(True)
        self.graph_plot.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.graph_plot.setMouseEnabled(x=True, y=True)
        self._plot_response_data = None
        self._plot_impulse_data = None
        self._plot_emitter_index: int | None = None
        self._plot_cursor_line = pg.InfiniteLine(
            angle=90, movable=False,
            pen=pg.mkPen("#75d8e2", width=1, style=Qt.PenStyle.DashLine),
        )
        self.graph_plot.addItem(self._plot_cursor_line, ignoreBounds=True)
        self.graph_plot.scene().sigMouseMoved.connect(
            lambda position: self._on_plot_mouse_moved(position)
        )
        layout.addWidget(self.graph_plot, 2)

        self.plot_cursor_readout = QLabel(
            "Курсор: наведите на график для чтения ближайшей точки измерения"
        )
        self.plot_cursor_readout.setObjectName("CursorReadout")
        self.plot_cursor_readout.setWordWrap(True)
        layout.addWidget(self.plot_cursor_readout)
        self.graph_comparison_readout = QLabel("Метрики сравнения появятся при включении сравнения АЧХ.")
        self.graph_comparison_readout.setObjectName("CursorReadout")
        self.graph_comparison_readout.setWordWrap(True)
        layout.addWidget(self.graph_comparison_readout)
        self.graph_reset_button.setEnabled(False)

        actions = QHBoxLayout()
        attach_button = QPushButton("Проверить и прикрепить набор REW")
        attach_button.setObjectName("Primary")
        attach_button.clicked.connect(self._attach_measurements)
        actions.addStretch(1)
        actions.addWidget(attach_button)
        layout.addLayout(actions)
        self._rebuild_measurement_table()
        return page

    def _build_stage_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        note = QLabel(
            "Порядок этапов фиксирован. Принятие результата выполняется только после "
            "расчёта оптимизатором, ручного ввода в DSP и подтверждения пользователем."
        )
        note.setWordWrap(True)
        note.setObjectName("Muted")
        layout.addWidget(note)
        self.stage_progress = QProgressBar()
        self.stage_progress.setRange(0, 6)
        self.stage_progress.setValue(0)
        self.stage_progress.setFormat("Выполнено этапов: %v / %m")
        self.stage_progress.setTextVisible(True)
        self.stage_progress.setMinimumHeight(22)
        layout.addWidget(self.stage_progress)
        self.stage_table = QTableWidget(6, 5)
        self.stage_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.stage_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.stage_table.setHorizontalHeaderLabels([
            "Этап", "Статус", "Зависимости", "Требуемые излучатели", "Регулируемые",
        ])
        self.stage_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.stage_table.verticalHeader().setVisible(False)
        self.stage_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.stage_table, 1)

        optimizer_title = QLabel("Расчёт парного согласования")
        optimizer_title.setObjectName("SectionTitle")
        layout.addWidget(optimizer_title)
        optimizer_hint = QLabel(
            "Для CDT, R6 и тыловой пары задайте диапазон поправки Delay. "
            "Это численная сетка поиска, а не утверждение о шаге регулировки DSP."
        )
        optimizer_hint.setWordWrap(True)
        optimizer_hint.setObjectName("Hint")
        layout.addWidget(optimizer_hint)

        controls = QHBoxLayout()
        self.pair_stage_selector = QComboBox()
        for stage_id, title in (
            ("cdt_pair", "CDT ES-02A — левый / правый"),
            ("r6_pair", "Best Balance R6 — левый / правый"),
            ("rear_pair", "Tonemix ICN-6MW — левый / правый"),
        ):
            self.pair_stage_selector.addItem(title, stage_id)
        self.delay_min_edit = QLineEdit()
        self.delay_min_edit.setPlaceholderText("От, ms")
        self.delay_max_edit = QLineEdit()
        self.delay_max_edit.setPlaceholderText("До, ms")
        self.delay_step_edit = QLineEdit()
        self.delay_step_edit.setPlaceholderText("Шаг сетки, ms")
        for control in (self.pair_stage_selector, self.delay_min_edit,
                        self.delay_max_edit, self.delay_step_edit):
            control.setMinimumWidth(110)
            controls.addWidget(control)
        self.run_pair_button = QPushButton("Рассчитать пару")
        self.run_pair_button.setObjectName("Primary")
        self.run_pair_button.clicked.connect(self._run_pair_optimization)
        controls.addWidget(self.run_pair_button)
        layout.addLayout(controls)

        feature_controls = QHBoxLayout()
        self.phase_rotation_toggle = QCheckBox("Phase Rotation")
        self.phase_rotation_toggle.setChecked(False)
        self.phase_rotation_toggle.setEnabled(False)
        self.phase_rotation_toggle.setToolTip(
            "Недоступно: предварительный REW-анализ пока не создаёт валидированную "
            "комплексную модель всех 61 положений Phase Rotation A10D."
        )
        feature_controls.addWidget(self.phase_rotation_toggle)
        self.all_pass_toggle = QCheckBox("All-Pass — последний выбор")
        self.all_pass_toggle.setChecked(False)
        feature_controls.addWidget(self.all_pass_toggle)
        self.all_pass_order = QComboBox()
        self.all_pass_order.addItem("1-й порядок", 1)
        self.all_pass_order.addItem("2-й порядок", 2)
        self.all_pass_order.setEnabled(False)
        feature_controls.addWidget(self.all_pass_order)
        self.all_pass_frequency_candidates = QLineEdit()
        self.all_pass_frequency_candidates.setPlaceholderText("Частоты AP, Hz через ;")
        self.all_pass_frequency_candidates.setEnabled(False)
        feature_controls.addWidget(self.all_pass_frequency_candidates, 2)
        self.all_pass_q_candidates = QLineEdit()
        self.all_pass_q_candidates.setPlaceholderText("Q кандидаты (для 2-го порядка)")
        self.all_pass_q_candidates.setEnabled(False)
        feature_controls.addWidget(self.all_pass_q_candidates, 2)
        layout.addLayout(feature_controls)
        self.all_pass_toggle.toggled.connect(self.all_pass_order.setEnabled)
        self.all_pass_toggle.toggled.connect(self.all_pass_frequency_candidates.setEnabled)
        self.all_pass_toggle.toggled.connect(self.all_pass_q_candidates.setEnabled)
        all_pass_hint = QLabel(
            "Оба режима выключены по умолчанию. All-Pass запускается только если Delay/Polarity "
            "не дают заданного улучшения. Диапазоны частоты и Q A10D не подтверждены: "
            "введите только значения, допустимость которых проверена в DSP. AP-кандидат "
            "пока экспериментальный и не может быть принят как готовая настройка."
        )
        all_pass_hint.setWordWrap(True)
        all_pass_hint.setObjectName("Hint")
        layout.addWidget(all_pass_hint)

        self.pair_result_view = QTextBrowser()
        self.pair_result_view.setMinimumHeight(145)
        self.pair_result_view.setMarkdown(
            "Выберите парный этап, укажите диапазон поправки Delay и запустите расчёт."
        )
        layout.addWidget(self.pair_result_view)
        self.accept_pair_button = QPushButton("Принять результат после ручного ввода в DSP")
        self.accept_pair_button.setEnabled(False)
        self.accept_pair_button.clicked.connect(self._accept_pair_optimization)
        layout.addWidget(self.accept_pair_button)

        group_title = QLabel("Совместная оптимизация групп")
        group_title.setObjectName("SectionTitle")
        layout.addWidget(group_title)
        group_hint = QLabel(
            "Фронт и сабвуфер рассчитываются отдельно. Используется та же сетка Delay. "
            "Полярность можно включить в перебор; Phase Rotation остаётся 0°."
        )
        group_hint.setWordWrap(True)
        group_hint.setObjectName("Hint")
        layout.addWidget(group_hint)
        group_controls = QHBoxLayout()
        self.group_stage_selector = QComboBox()
        self.group_stage_selector.addItem("Совместный фронт (CDT + R6)", "front_joint")
        self.group_stage_selector.addItem("Сабвуфер + зафиксированный фронт", "sub_front")
        group_controls.addWidget(self.group_stage_selector)
        self.group_polarity_toggle = QCheckBox("Проверять 0° / 180°")
        self.group_polarity_toggle.setChecked(False)
        group_controls.addWidget(self.group_polarity_toggle)
        self.front_all_pass_toggle = QCheckBox("All-Pass: фронт")
        self.front_all_pass_toggle.setChecked(False)
        self.front_all_pass_toggle.setToolTip("Экспериментальный резервный поиск только для совместного фронта.")
        self.sub_all_pass_toggle = QCheckBox("All-Pass: саб + фронт")
        self.sub_all_pass_toggle.setChecked(False)
        self.sub_all_pass_toggle.setToolTip("Экспериментальный резервный поиск только для сабвуфера; фронт фиксирован.")
        group_controls.addWidget(self.front_all_pass_toggle)
        group_controls.addWidget(self.sub_all_pass_toggle)
        self.run_group_button = QPushButton("Рассчитать группу")
        self.run_group_button.setObjectName("Primary")
        self.run_group_button.clicked.connect(self._run_group_optimization)
        group_controls.addWidget(self.run_group_button)
        layout.addLayout(group_controls)
        group_ap_controls = QHBoxLayout()
        self.group_all_pass_order = QComboBox()
        self.group_all_pass_order.addItem("AP 1-й порядок", 1)
        self.group_all_pass_order.addItem("AP 2-й порядок", 2)
        self.group_all_pass_order.setEnabled(False)
        self.group_all_pass_frequency_candidates = QLineEdit()
        self.group_all_pass_frequency_candidates.setPlaceholderText("Частоты AP, Hz через ;")
        self.group_all_pass_frequency_candidates.setEnabled(False)
        self.group_all_pass_q_candidates = QLineEdit()
        self.group_all_pass_q_candidates.setPlaceholderText("Q для AP 2-го порядка через ;")
        self.group_all_pass_q_candidates.setEnabled(False)
        group_ap_controls.addWidget(self.group_all_pass_order)
        group_ap_controls.addWidget(self.group_all_pass_frequency_candidates, 2)
        group_ap_controls.addWidget(self.group_all_pass_q_candidates, 2)
        layout.addLayout(group_ap_controls)
        self.front_all_pass_toggle.toggled.connect(self._sync_group_all_pass_controls)
        self.sub_all_pass_toggle.toggled.connect(self._sync_group_all_pass_controls)
        group_ap_hint = QLabel(
            "Частоты и Q задаются вручную только по значениям, проверенным на A10D. "
            "All-Pass рассматривается после обычного Delay/Polarity и остаётся исследовательским "
            "кандидатом: его нельзя принять как готовую настройку DSP."
        )
        group_ap_hint.setWordWrap(True)
        group_ap_hint.setObjectName("Hint")
        layout.addWidget(group_ap_hint)
        self.group_result_view = QTextBrowser()
        self.group_result_view.setMinimumHeight(130)
        self.group_result_view.setMarkdown(
            "Групповой расчёт требует завершённых предыдущих этапов и измерений всех участников группы."
        )
        layout.addWidget(self.group_result_view)
        self.accept_group_button = QPushButton("Принять группу после ручного ввода в DSP")
        self.accept_group_button.setEnabled(False)
        self.accept_group_button.clicked.connect(self._accept_group_optimization)
        layout.addWidget(self.accept_group_button)

        rear_title = QLabel("Rear Fill — ограничения пользователя")
        rear_title.setObjectName("SectionTitle")
        layout.addWidget(rear_title)
        rear_hint = QLabel(
            "Все четыре ограничения обязательны. Здесь нет предустановленного «правильного» уровня тыла "
            "или допустимой потери качества фронта."
        )
        rear_hint.setWordWrap(True)
        rear_hint.setObjectName("Hint")
        layout.addWidget(rear_hint)
        rear_grid = QGridLayout()
        self.rear_band_low = QLineEdit()
        self.rear_band_low.setPlaceholderText("Нижняя граница, Hz")
        self.rear_band_high = QLineEdit()
        self.rear_band_high.setPlaceholderText("Верхняя граница, Hz")
        self.rear_level_min = QLineEdit()
        self.rear_level_min.setPlaceholderText("Мин. тыл/фронт, dB")
        self.rear_level_max = QLineEdit()
        self.rear_level_max.setPlaceholderText("Макс. тыл/фронт, dB")
        self.rear_degradation = QLineEdit()
        self.rear_degradation.setPlaceholderText("Макс. потеря score, 0…1")
        rear_fields = (
            ("Полоса оценки", self.rear_band_low),
            ("", self.rear_band_high),
            ("Диапазон тыл/фронт", self.rear_level_min),
            ("", self.rear_level_max),
            ("Допустимое ухудшение", self.rear_degradation),
        )
        for column, (label, control) in enumerate(rear_fields):
            if label:
                rear_grid.addWidget(QLabel(label), 0, column)
            rear_grid.addWidget(control, 1, column)
            control.setMinimumWidth(120)
        layout.addLayout(rear_grid)
        rear_ap_controls = QHBoxLayout()
        self.rear_all_pass_toggle = QCheckBox("All-Pass — экспериментальный последний резерв")
        self.rear_all_pass_toggle.setChecked(False)
        self.rear_all_pass_order = QComboBox()
        self.rear_all_pass_order.addItem("1-й порядок", 1)
        self.rear_all_pass_order.addItem("2-й порядок", 2)
        self.rear_all_pass_frequency_candidates = QLineEdit()
        self.rear_all_pass_frequency_candidates.setPlaceholderText("Частоты AP, Hz через ;")
        self.rear_all_pass_q_candidates = QLineEdit()
        self.rear_all_pass_q_candidates.setPlaceholderText("Q для AP 2-го порядка через ;")
        self.rear_all_pass_order.setEnabled(False)
        self.rear_all_pass_frequency_candidates.setEnabled(False)
        self.rear_all_pass_q_candidates.setEnabled(False)
        self.rear_all_pass_toggle.toggled.connect(self.rear_all_pass_order.setEnabled)
        self.rear_all_pass_toggle.toggled.connect(self.rear_all_pass_frequency_candidates.setEnabled)
        self.rear_all_pass_toggle.toggled.connect(self.rear_all_pass_q_candidates.setEnabled)
        rear_ap_controls.addWidget(self.rear_all_pass_toggle)
        rear_ap_controls.addWidget(self.rear_all_pass_order)
        rear_ap_controls.addWidget(self.rear_all_pass_frequency_candidates, 2)
        rear_ap_controls.addWidget(self.rear_all_pass_q_candidates, 2)
        layout.addLayout(rear_ap_controls)
        rear_ap_hint = QLabel(
            "AP-кандидат проверяется только на тыловых каналах 5/6 при сохранении фронта и сабвуфера. "
            "Параметры должны быть предварительно проверены на A10D. Результат не является "
            "подтверждённой аппаратной рекомендацией и не может быть принят."
        )
        rear_ap_hint.setWordWrap(True)
        rear_ap_hint.setObjectName("Hint")
        layout.addWidget(rear_ap_hint)
        self.run_rear_button = QPushButton("Рассчитать Rear Fill")
        self.run_rear_button.setObjectName("Primary")
        self.run_rear_button.clicked.connect(self._run_rear_fill_optimization)
        layout.addWidget(self.run_rear_button)
        self.rear_result_view = QTextBrowser()
        self.rear_result_view.setMinimumHeight(115)
        self.rear_result_view.setMarkdown(
            "Заполните все ограничения и завершите предыдущие пять этапов."
        )
        layout.addWidget(self.rear_result_view)
        self.accept_rear_button = QPushButton("Принять Rear Fill после ручного ввода в DSP")
        self.accept_rear_button.setEnabled(False)
        self.accept_rear_button.clicked.connect(self._accept_rear_fill_optimization)
        layout.addWidget(self.accept_rear_button)
        return page

    def _sync_group_all_pass_controls(self, *_args) -> None:
        enabled = self.front_all_pass_toggle.isChecked() or self.sub_all_pass_toggle.isChecked()
        self.group_all_pass_order.setEnabled(enabled)
        self.group_all_pass_frequency_candidates.setEnabled(enabled)
        self.group_all_pass_q_candidates.setEnabled(enabled)

    @staticmethod
    def _parse_all_pass_candidates(
        enabled: bool,
        order_control: QComboBox,
        frequency_control: QLineEdit,
        q_control: QLineEdit,
        label: str,
    ) -> tuple[A10DAllPassSetting, ...]:
        """Parse explicit user-supplied AP candidates without assuming A10D limits."""
        if not enabled:
            return ()

        def parse_values(value: str, field: str) -> tuple[float, ...]:
            try:
                values = tuple(float(part.strip().replace(",", ".")) for part in value.split(";"))
            except ValueError as exc:
                raise ValueError(f"{label}: {field}: разделяйте значения точкой с запятой.") from exc
            if not values or any(not np.isfinite(item) or item <= 0 for item in values):
                raise ValueError(f"{label}: {field}: нужны конечные положительные значения.")
            if len(set(values)) != len(values):
                raise ValueError(f"{label}: {field}: значения должны быть уникальными.")
            return values

        frequencies = parse_values(frequency_control.text(), "частоты")
        order = int(order_control.currentData())
        q_values = parse_values(q_control.text(), "Q") if order == 2 else (None,)
        candidates = tuple(
            A10DAllPassSetting(order, frequency, q, invert)
            for frequency in frequencies for q in q_values for invert in (False, True)
        )
        if len(candidates) > 500:
            raise ValueError(f"{label}: максимум 500 All-Pass кандидатов.")
        return candidates

    def _read_group_all_pass_candidates(self, stage_id: str) -> tuple[A10DAllPassSetting, ...]:
        toggle = {
            "front_joint": self.front_all_pass_toggle,
            "sub_front": self.sub_all_pass_toggle,
        }.get(stage_id)
        if toggle is None:
            raise ValueError(f"Unsupported group stage for All-Pass: {stage_id}")
        return self._parse_all_pass_candidates(
            toggle.isChecked(), self.group_all_pass_order,
            self.group_all_pass_frequency_candidates, self.group_all_pass_q_candidates,
            "Групповой All-Pass",
        )

    def _read_rear_all_pass_candidates(self) -> tuple[A10DAllPassSetting, ...]:
        return self._parse_all_pass_candidates(
            self.rear_all_pass_toggle.isChecked(), self.rear_all_pass_order,
            self.rear_all_pass_frequency_candidates, self.rear_all_pass_q_candidates,
            "Rear Fill All-Pass",
        )

    def _build_phase_rotation_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        warning = QLabel(
            "ЭКСПЕРИМЕНТАЛЬНАЯ ИДЕНТИФИКАЦИЯ — результат предварительный. "
            "Пять измеренных углов не подтверждают промежуточные положения 6°…354°."
        )
        warning.setWordWrap(True)
        warning.setObjectName("Hint")
        layout.addWidget(warning)
        instructions = QLabel(
            "Один выбранный излучатель и неподвижный микрофон. Остальные излучатели выключены. "
            "Phase Rotation меняется только на выбранном выходе DSP. Канал 2 (правый CDT, "
            "временная опора) не трогать: его Phase Rotation, Delay и Polarity остаются неизменными. "
            "Polarity проверяемого излучателя = 0°. Не меняйте Delay, EQ, кроссоверы, громкость "
            "и timing reference. Все пять измерений должны иметь общую временную опору."
        )
        instructions.setWordWrap(True)
        instructions.setObjectName("Muted")
        layout.addWidget(instructions)

        emitter_row = QHBoxLayout()
        emitter_row.addWidget(QLabel("Проверяемый излучатель:"))
        self.rotation_emitter_selector = QComboBox()
        self.rotation_emitter_selector.addItem("Выберите физический излучатель", None)
        for index, name in enumerate(EMITTER_NAMES):
            self.rotation_emitter_selector.addItem(name, index)
        emitter_row.addWidget(self.rotation_emitter_selector, 1)
        layout.addLayout(emitter_row)

        timing_row = QHBoxLayout()
        timing_row.addWidget(QLabel("ID независимой временной опоры:"))
        self.rotation_timing_reference = QLineEdit()
        self.rotation_timing_reference.setPlaceholderText("Одинаковый ID для всех пяти измерений")
        self.rotation_timing_reference.textChanged.connect(self._invalidate_phase_rotation_report)
        timing_row.addWidget(self.rotation_timing_reference, 1)
        layout.addLayout(timing_row)
        tolerance_row = QHBoxLayout()
        tolerance_row.addWidget(QLabel("Допуск изменения magnitude RMS, dB:"))
        self.rotation_magnitude_tolerance = QLineEdit()
        self.rotation_magnitude_tolerance.setPlaceholderText("Введите допустимый уровень")
        self.rotation_magnitude_tolerance.textChanged.connect(self._invalidate_phase_rotation_report)
        tolerance_row.addWidget(self.rotation_magnitude_tolerance)
        layout.addLayout(tolerance_row)

        self.rotation_table = QTableWidget(5, 3)
        self.rotation_table.setHorizontalHeaderLabels([
            "Phase Rotation", "Измерение REW", "Импорт",
        ])
        self.rotation_table.verticalHeader().setVisible(False)
        self.rotation_table.setMinimumHeight(5 * 42 + 32)
        for row in range(5):
            self.rotation_table.setRowHeight(row, 42)
        self.rotation_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        for row, angle in enumerate((0, 90, 180, 270, 360)):
            self.rotation_table.setItem(row, 0, _readonly_item(f"{angle}°"))
            self.rotation_table.setItem(row, 1, _readonly_item("Не загружено"))
            button = QPushButton("Выбрать из REW…")
            button.clicked.connect(
                lambda checked=False, selected_angle=angle:
                self._import_rotation_measurement(selected_angle)
            )
            self.rotation_table.setCellWidget(row, 2, button)
        layout.addWidget(self.rotation_table)

        self.rotation_confirm = QCheckBox(
            "Подтверждаю: Phase Rotation менялась только на выбранном излучателе; "
            "канал 2 (правый CDT, опора) не изменялся."
        )
        self.rotation_confirm.toggled.connect(self._invalidate_phase_rotation_report)
        self.rotation_emitter_selector.currentIndexChanged.connect(
            self._invalidate_phase_rotation_report
        )
        layout.addWidget(self.rotation_confirm)
        self.rotation_run_button = QPushButton("Идентифицировать Phase Rotation")
        self.rotation_run_button.setObjectName("Primary")
        self.rotation_run_button.clicked.connect(self._run_phase_rotation_identification)
        layout.addWidget(self.rotation_run_button)
        self.rotation_result_view = QTextBrowser()
        self.rotation_result_view.setMarkdown(
            "Импортируйте пять измерений 0°, 90°, 180°, 270° и 360° из открытого REW."
        )
        layout.addWidget(self.rotation_result_view, 1)
        export_row = QHBoxLayout()
        self.rotation_export_json_button = QPushButton("Экспорт JSON")
        self.rotation_export_json_button.setEnabled(False)
        self.rotation_export_json_button.clicked.connect(
            lambda: self._export_phase_rotation_report("json")
        )
        self.rotation_export_markdown_button = QPushButton("Экспорт Markdown")
        self.rotation_export_markdown_button.setEnabled(False)
        self.rotation_export_markdown_button.clicked.connect(
            lambda: self._export_phase_rotation_report("markdown")
        )
        export_row.addStretch(1)
        export_row.addWidget(self.rotation_export_json_button)
        export_row.addWidget(self.rotation_export_markdown_button)
        layout.addLayout(export_row)
        return page

    def _build_report_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        actions = QHBoxLayout()
        refresh_button = QPushButton("Обновить отчёт")
        refresh_button.clicked.connect(self._refresh_report)
        export_md = QPushButton("Экспорт Markdown")
        export_md.clicked.connect(lambda: self._export_report(".md"))
        export_json = QPushButton("Экспорт JSON")
        export_json.clicked.connect(lambda: self._export_report(".json"))
        actions.addWidget(refresh_button)
        actions.addStretch(1)
        actions.addWidget(export_md)
        actions.addWidget(export_json)
        layout.addLayout(actions)
        self.report_view = QTextBrowser()
        self.report_view.setOpenExternalLinks(False)
        layout.addWidget(self.report_view, 1)
        return page

    def _new_project(self) -> None:
        dialog = NewProjectDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name, states = dialog.project_data()
        if not name:
            QMessageBox.warning(self, "Проект", "Введите название проекта.")
            return
        crossovers = A10DAcousticCrossoverSet(tuple(
            EmitterAcousticCrossover(index, None, None) for index in range(7)
        ))
        try:
            self.engine = ProjectEngine.create(
                name, states, crossovers, baseline_user_confirmed=True
            )
        except (TypeError, ValueError) as exc:
            QMessageBox.critical(self, "Не удалось создать проект", str(exc))
            return
        self._invalidate_pending_optimization_results()
        self.project_path = None
        self.drafts.clear()
        self.draft_metadata.clear()
        self._set_project_enabled(True)
        self._refresh_all()
        self.statusBar().showMessage("Проект создан. Проверьте акустические HPF/LPF до импорта измерений.", 8000)

    def _open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть проект", "", "Awave AcousticOptimizer (*.awaveopt)"
        )
        if not path:
            return
        try:
            self.engine = ProjectEngine.load(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.critical(self, "Ошибка загрузки проекта", str(exc))
            return
        self._invalidate_pending_optimization_results()
        self.project_path = Path(path)
        self._set_project_enabled(True)
        self._refresh_all()
        self.statusBar().showMessage(f"Загружен проект: {path}", 6000)

    def _save_project(self) -> None:
        if self.engine is None:
            return
        path = str(self.project_path) if self.project_path else ""
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "Сохранить проект", "", "Awave AcousticOptimizer (*.awaveopt)"
            )
        if not path:
            return
        if not path.lower().endswith(".awaveopt"):
            path += ".awaveopt"
        try:
            self.project_path = self.engine.save(path)
        except OSError as exc:
            QMessageBox.critical(self, "Ошибка сохранения проекта", str(exc))
            return
        self.statusBar().showMessage(f"Проект сохранён: {path}", 6000)

    def _save_crossovers(self) -> None:
        if self.engine is None:
            return
        declarations = []
        for index in range(7):
            hpf_active = self.crossover_table.cellWidget(index, 1).isChecked()
            lpf_active = self.crossover_table.cellWidget(index, 4).isChecked()
            hpf = None
            lpf = None
            if hpf_active:
                hpf = AcousticFilterEdge(
                    self.crossover_table.cellWidget(index, 2).value(),
                    self.crossover_table.cellWidget(index, 3).value(),
                )
            if lpf_active:
                lpf = AcousticFilterEdge(
                    self.crossover_table.cellWidget(index, 5).value(),
                    self.crossover_table.cellWidget(index, 6).value(),
                )
            declarations.append(EmitterAcousticCrossover(index, hpf, lpf))
        try:
            self.engine.update_crossovers(A10DAcousticCrossoverSet(tuple(declarations)))
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Конфигурация кроссоверов", str(exc))
            return
        self.statusBar().showMessage("Акустические HPF/LPF сохранены.", 5000)

    def _refresh_crossover_table(self) -> None:
        if self.engine is None:
            return
        for index, declaration in enumerate(self.engine.snapshot.crossovers.emitters):
            hpf_active = self.crossover_table.cellWidget(index, 1)
            lpf_active = self.crossover_table.cellWidget(index, 4)
            hpf_active.setChecked(declaration.high_pass is not None)
            lpf_active.setChecked(declaration.low_pass is not None)
            if declaration.high_pass is not None:
                self.crossover_table.cellWidget(index, 2).setValue(declaration.high_pass.frequency_hz)
                self.crossover_table.cellWidget(index, 3).setValue(declaration.high_pass.slope_db_per_octave)
            if declaration.low_pass is not None:
                self.crossover_table.cellWidget(index, 5).setValue(declaration.low_pass.frequency_hz)
                self.crossover_table.cellWidget(index, 6).setValue(declaration.low_pass.slope_db_per_octave)

    def _rebuild_measurement_table(self) -> None:
        stage_id = self.measurement_stage.currentData()
        if not stage_id:
            return
        stage = get_stage(stage_id)
        self.measurement_table.setRowCount(len(stage.required_emitters))
        self.drafts.setdefault(stage_id, {})
        self.impulse_drafts.setdefault(stage_id, {})
        self.draft_metadata.setdefault(stage_id, {})
        for row, index in enumerate(stage.required_emitters):
            self.measurement_table.setItem(row, 0, _readonly_item(
                f"{index}: {EMITTER_NAMES[index]}"
            ))
            response = self.drafts[stage_id].get(index)
            file_name = response.source_name if response is not None else "Не загружен"
            self.measurement_table.setItem(row, 1, _readonly_item(file_name))
            metadata = self.draft_metadata[stage_id].setdefault(
                index, {"drift": "", "clipped": None, "sample_rate": None}
            )
            drift = QLineEdit(str(metadata["drift"]))
            drift.setPlaceholderText("не задан")
            self.measurement_table.setCellWidget(row, 2, drift)
            clipping = QComboBox()
            clipping.addItem("Неизвестно", None)
            clipping.addItem("Нет", False)
            clipping.addItem("Да", True)
            clipping.setCurrentIndex(0 if metadata["clipped"] is None else
                                     2 if metadata["clipped"] is True else 1)
            self.measurement_table.setCellWidget(row, 3, clipping)
            status = "Загружен" if response is not None else "Ожидает файл"
            self.measurement_table.setItem(row, 4, _readonly_item(status))
            button = QPushButton("Файл…")
            button.clicked.connect(lambda checked=False, emitter=index: self._import_measurement(emitter))
            self.measurement_table.setCellWidget(row, 5, button)
            rew_button = QPushButton("Выбрать…")
            rew_button.setToolTip("Выбрать измерение из REW, включая измерения из открытого .mdat")
            rew_button.clicked.connect(
                lambda checked=False, emitter=index: self._import_rew_api_measurement(emitter)
            )
            self.measurement_table.setCellWidget(row, 6, rew_button)
            drift.textChanged.connect(
                lambda value, emitter=index, sid=stage_id: self._store_drift(sid, emitter, value)
            )
            clipping.currentIndexChanged.connect(
                lambda value, emitter=index, sid=stage_id, control=clipping:
                self._store_clipping(sid, emitter, control.currentData())
            )
        self.graph_plot.clear()
        self._plot_response_data = None
        self._plot_impulse_data = None
        self._plot_emitter_index = None
        self.graph_compare_button.setChecked(False)
        self.graph_compare_button.setEnabled(False)
        self.plot_cursor_readout.setText(
            "Выберите строку загруженного измерения, чтобы отобразить его график"
        )

    def _select_measurement_row(self, row: int, _column: int) -> None:
        """Show the selected emitter's measurement in the single shared graph."""
        stage_id = self.measurement_stage.currentData()
        if not stage_id:
            return
        stage = get_stage(stage_id)
        if row < 0 or row >= len(stage.required_emitters):
            return
        emitter_index = stage.required_emitters[row]
        response = self.drafts.get(stage_id, {}).get(emitter_index)
        if response is None:
            self.graph_plot.clear()
            self._plot_response_data = None
            self._plot_impulse_data = None
            self._plot_emitter_index = emitter_index
            self.graph_compare_button.setChecked(False)
            self.graph_compare_button.setEnabled(False)
            self.plot_cursor_readout.setText(
                f"Для {EMITTER_NAMES[emitter_index]} измерение ещё не загружено"
            )
            return
        impulse = self.impulse_drafts.get(stage_id, {}).get(emitter_index)
        self._plot_emitter_index = emitter_index
        self._update_comparison_control(stage_id, emitter_index)
        self._plot_response(response, impulse)
        self.statusBar().showMessage(
            f"График: {EMITTER_NAMES[emitter_index]} · {response.source_name}", 5000
        )

    def _store_drift(self, stage_id: str, emitter: int, value: str) -> None:
        self.draft_metadata.setdefault(stage_id, {}).setdefault(
            emitter, {"drift": "", "clipped": None, "sample_rate": None}
        )["drift"] = value

    def _store_clipping(self, stage_id: str, emitter: int, value) -> None:
        self.draft_metadata.setdefault(stage_id, {}).setdefault(
            emitter, {"drift": "", "clipped": None}
        )["clipped"] = value

    def _import_measurement(self, emitter_index: int) -> None:
        stage_id = self.measurement_stage.currentData()
        path, _ = QFileDialog.getOpenFileName(
            self, "Импорт измерения REW", "", "REW text exports (*.txt *.frd);;All files (*)"
        )
        if not path:
            return
        try:
            response = load_rew_text(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Ошибка импорта REW", str(exc))
            return
        self.drafts.setdefault(stage_id, {})[emitter_index] = response
        self.impulse_drafts.setdefault(stage_id, {}).pop(emitter_index, None)
        metadata = self.draft_metadata.setdefault(stage_id, {}).setdefault(
            emitter_index, {"drift": "", "clipped": None, "sample_rate": None}
        )
        metadata["sample_rate"] = None
        self._rebuild_measurement_table()
        self._plot_emitter_index = emitter_index
        self._update_comparison_control(stage_id, emitter_index)
        self._plot_response(response)
        self.statusBar().showMessage(
            f"Импортировано: {response.source_name} — излучатель {emitter_index}", 5000
        )

    def _import_rew_api_measurement(self, emitter_index: int) -> None:
        """Import one selected measurement from the read-only local REW API."""
        stage_id = self.measurement_stage.currentData()
        try:
            summaries = self.rew_api_client.list_measurements()
            if not summaries:
                raise ValueError("В REW нет загруженных измерений.")
            labels = [
                f"{item.title}  |  {item.uuid}  |  "
                f"{item.sample_rate_hz:g} Hz" if item.sample_rate_hz is not None
                else f"{item.title}  |  {item.uuid}"
                for item in summaries
            ]
            selected, accepted = QInputDialog.getItem(
                self, "Выбор измерения REW",
                f"Назначьте измерение для: {EMITTER_NAMES[emitter_index]}",
                labels, 0, False,
            )
            if not accepted:
                return
            summary = summaries[labels.index(selected)]
            response = self.rew_api_client.fetch_frequency_response(summary.uuid)
            impulse_response = None
            impulse_warning = None
            try:
                impulse_response = self.rew_api_client.fetch_impulse_response(summary.uuid)
            except (RuntimeError, TypeError, ValueError) as impulse_exc:
                impulse_warning = str(impulse_exc)
        except (RuntimeError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Импорт из REW", str(exc))
            return

        self.drafts.setdefault(stage_id, {})[emitter_index] = response
        if impulse_response is None:
            self.impulse_drafts.setdefault(stage_id, {}).pop(emitter_index, None)
        else:
            self.impulse_drafts.setdefault(stage_id, {})[emitter_index] = impulse_response
        metadata = self.draft_metadata.setdefault(stage_id, {}).setdefault(
            emitter_index, {"drift": "", "clipped": None, "sample_rate": None}
        )
        metadata["sample_rate"] = summary.sample_rate_hz
        self._rebuild_measurement_table()
        self._plot_response(response, impulse_response)
        rate_text = (
            f", {summary.sample_rate_hz:g} Hz" if summary.sample_rate_hz is not None else ""
        )
        version_text = f", REW {summary.rew_version}" if summary.rew_version else ""
        status_text = f"Импортировано из REW: {summary.title}{rate_text}{version_text}"
        if impulse_warning:
            status_text += " · Импульсная характеристика недоступна: " + impulse_warning
        self.statusBar().showMessage(status_text, 12000)

    def _invalidate_phase_rotation_report(self, *_args) -> None:
        if self.rotation_report_payload is None:
            return
        self.rotation_report = None
        self.rotation_report_payload = None
        if hasattr(self, "rotation_export_json_button"):
            self.rotation_export_json_button.setEnabled(False)
            self.rotation_export_markdown_button.setEnabled(False)
        if hasattr(self, "rotation_result_view"):
            self.rotation_result_view.setMarkdown(
                "Условия эксперимента изменены. Повторно запустите идентификацию перед экспортом."
            )

    def _import_rotation_measurement(self, angle_deg: int) -> None:
        """Assign a selected REW measurement to one declared hardware angle."""
        try:
            summaries = self.rew_api_client.list_measurements()
            if not summaries:
                raise ValueError("В REW нет загруженных измерений.")
            labels = [
                f"{item.title}  |  {item.uuid}  |  "
                f"{item.sample_rate_hz:g} Hz" if item.sample_rate_hz is not None
                else f"{item.title}  |  {item.uuid}"
                for item in summaries
            ]
            selected, accepted = QInputDialog.getItem(
                self, "Выбор REW-измерения",
                f"Измерение при Phase Rotation {angle_deg}°",
                labels, 0, False,
            )
            if not accepted:
                return
            summary = summaries[labels.index(selected)]
            response = self.rew_api_client.fetch_frequency_response(summary.uuid)
        except (RuntimeError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Импорт Phase Rotation", str(exc))
            return
        self.rotation_drafts[angle_deg] = (response, summary.sample_rate_hz, summary)
        row = (0, 90, 180, 270, 360).index(angle_deg)
        self.rotation_table.setItem(row, 1, _readonly_item(
            f"{summary.title} [{summary.uuid}]"
        ))
        self._invalidate_phase_rotation_report()
        self.rotation_result_view.setMarkdown(
            f"Измерение {angle_deg}° импортировано: **{summary.title}**. "
            "После загрузки всех пяти углов запустите идентификацию."
        )

    def _run_phase_rotation_identification(self) -> None:
        """Run preliminary measured-angle identification; never validate 61 settings."""
        required_angles = (0, 90, 180, 270, 360)
        missing = [angle for angle in required_angles if angle not in self.rotation_drafts]
        if missing:
            QMessageBox.warning(
                self, "Неполный набор Phase Rotation",
                "Не загружены измерения: " + ", ".join(f"{angle}°" for angle in missing),
            )
            return
        timing_id = self.rotation_timing_reference.text().strip()
        if not timing_id:
            QMessageBox.warning(
                self, "Timing reference",
                "Укажите один и тот же ID независимой временной опоры для всех пяти измерений.",
            )
            return
        if not self.rotation_confirm.isChecked():
            QMessageBox.warning(
                self, "Подтверждение условий",
                "Подтвердите, что между измерениями менялась только Phase Rotation.",
            )
            return
        emitter_index = self.rotation_emitter_selector.currentData()
        if emitter_index is None:
            QMessageBox.warning(
                self, "Излучатель не выбран",
                "Укажите один физический излучатель, на котором выполнены все пять измерений.",
            )
            return
        if emitter_index == 1:
            QMessageBox.warning(
                self, "Опорный канал",
                "Канал 2 (правый CDT) является неподвижной временной опорой. "
                "Для идентификации выберите другой физический излучатель; Phase Rotation "
                "канала 2 не изменяйте.",
            )
            return
        measurement_uuids = [
            summary.uuid for _, _, summary in
            (self.rotation_drafts[angle] for angle in required_angles)
        ]
        if len(set(measurement_uuids)) != len(required_angles):
            QMessageBox.warning(
                self, "Повтор измерения",
                "Для каждого угла требуется отдельная REW-запись. Один UUID нельзя назначать нескольким углам.",
            )
            return
        sample_rates = [
            sample_rate for _, sample_rate, _ in
            (self.rotation_drafts[angle] for angle in required_angles)
        ]
        if any(sample_rate is None for sample_rate in sample_rates) or len(set(sample_rates)) != 1:
            QMessageBox.warning(
                self, "Несовпадение sample rate",
                "REW должен предоставить одинаковую частоту дискретизации для всех пяти измерений.",
            )
            return
        try:
            tolerance = float(self.rotation_magnitude_tolerance.text().replace(",", "."))
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError("Допуск magnitude RMS должен быть конечным и неотрицательным.")
            responses = [self.rotation_drafts[angle][0] for angle in required_angles]
            if any(response.phase_deg is None for response in responses):
                raise ValueError("Все пять измерений должны содержать фазу.")
            if len(responses[0].frequency_hz) > 5000:
                raise ValueError(
                    "Частотная сетка содержит более 5000 точек. "
                    "Экспортируйте из REW несглаженные данные с меньшей плотностью PPO."
                )
            measurements = [
                RotationMeasurement(
                    angle_deg=angle,
                    frequency_hz=response.frequency_hz,
                    magnitude_db=response.magnitude_db,
                    phase_deg=response.phase_deg,
                    timing_reference_id=timing_id,
                )
                for angle, response in zip(required_angles, responses)
            ]
            report = identify_phase_rotation(
                measurements,
                maximum_magnitude_deviation_rms_db=tolerance,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            QMessageBox.warning(self, "Идентификация Phase Rotation", str(exc))
            return

        sources = {
            angle: self.rotation_drafts[angle][2]
            for angle in required_angles
        }
        try:
            payload = build_phase_rotation_report_payload(
                report,
                emitter_index=emitter_index,
                emitter_name=EMITTER_NAMES[emitter_index],
                sample_rate_hz=sample_rates[0],
                magnitude_tolerance_db=tolerance,
                conditions_confirmed_by_user=self.rotation_confirm.isChecked(),
                measurement_sources=sources,
            )
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Формирование отчёта", str(exc))
            return
        self.rotation_report = report
        self.rotation_report_payload = payload
        self.rotation_export_json_button.setEnabled(True)
        self.rotation_export_markdown_button.setEnabled(True)
        lines = [
            "### Предварительная идентификация — не аппаратная валидация",
            f"- Измеренные углы: {', '.join(f'{angle}°' for angle in report.measured_angles_deg)}",
            f"- Излучатель: **{EMITTER_NAMES[emitter_index]}**",
            f"- Общая временная опора: **{report.common_timing_reference_id}**",
        ]
        if report.zero_to_360_magnitude_rms_db is not None:
            lines.append(
                f"- 0° ↔ 360°: magnitude RMS **{report.zero_to_360_magnitude_rms_db:.4f} dB**"
            )
        if report.zero_to_360_phase_rms_deg is not None:
            lines.append(
                f"- 0° ↔ 360°: phase RMS **{report.zero_to_360_phase_rms_deg:.4f}°**"
            )
        for diagnostic in report.diagnostics:
            best = diagnostic.best_candidate
            alternative = diagnostic.alternative_candidate
            lines.extend([
                f"#### Угол {diagnostic.angle_deg}°",
                f"- Отклонение magnitude RMS: **{diagnostic.magnitude_deviation_rms_db:.4f} dB**",
                f"- Изменение фазы: **{diagnostic.phase_change_min_deg:.2f}° … "
                f"{diagnostic.phase_change_max_deg:.2f}°**",
                f"- Лучшая модель: **{best.family}**, f₀ **{best.center_hz:.2f} Hz**, "
                f"Q **{best.q if best.q is not None else '—'}**, complex NRMSE **{best.complex_nrmse:.5f}**",
                f"- Альтернатива: **{alternative.family}**, f₀ **{alternative.center_hz:.2f} Hz**, "
                f"complex NRMSE **{alternative.complex_nrmse:.5f}**",
            ])
        lines.extend(["", "**Ограничения**"])
        lines.extend(f"- {warning}" for warning in report.warnings)
        lines.append(
            "\n**Результат не разрешён для управления оптимизатором:** "
            "61 аппаратное положение и промежуточные углы не валидированы."
        )
        self.rotation_result_view.setMarkdown("\n\n".join(lines))
        self.statusBar().showMessage(
            "Идентификация завершена: только предварительный отчёт, Phase Rotation не разблокирован.",
            9000,
        )

    def _export_phase_rotation_report(self, format_name: str) -> None:
        if self.rotation_report_payload is None:
            return
        if format_name == "json":
            path, _ = QFileDialog.getSaveFileName(
                self, "Сохранить отчёт Phase Rotation", "phase-rotation-report.json",
                "JSON report (*.json)",
            )
            renderer = render_phase_rotation_json
        elif format_name == "markdown":
            path, _ = QFileDialog.getSaveFileName(
                self, "Сохранить отчёт Phase Rotation", "phase-rotation-report.md",
                "Markdown report (*.md)",
            )
            renderer = render_phase_rotation_markdown
        else:
            return
        if not path:
            return
        try:
            Path(path).write_text(renderer(self.rotation_report_payload), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Экспорт отчёта", str(exc))
            return
        self.statusBar().showMessage(f"Отчёт Phase Rotation сохранён: {path}", 7000)

    @staticmethod
    def _paired_emitter_index(emitter_index: int) -> int | None:
        """Return the opposite side of a physical L/R pair; subwoofer has no pair."""
        return {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}.get(emitter_index)

    def _comparison_emitter_indices(self, emitter_index: int) -> tuple[int, ...]:
        """Include the physical subwoofer when comparing the front midbass pair."""
        paired = self._paired_emitter_index(emitter_index)
        if paired is None:
            return ()
        if emitter_index in (2, 3):
            return (emitter_index, paired, 6)
        return (emitter_index, paired)

    def _update_comparison_control(self, stage_id: str, emitter_index: int) -> None:
        indices = self._comparison_emitter_indices(emitter_index)
        responses = self.drafts.get(stage_id, {})
        selected_graph = self.graph_selector.currentData()
        selected_response = responses.get(emitter_index)
        selected_phase_available = (
            selected_graph != "phase"
            or (selected_response is not None and selected_response.phase_deg is not None)
        )
        if len(indices) == 3:
            self.graph_compare_button.setText("Сравнить фронт + саб")
            impulses = self.impulse_drafts.get(stage_id, {})
            selected_impulse = impulses.get(emitter_index)
            available = selected_phase_available and all(
                (selected_impulse is not None and impulses.get(index) is not None
                 and impulse_responses_share_timing(selected_impulse, impulses[index]))
                if selected_graph == "impulse"
                else (index in responses and (selected_graph != "phase" or responses[index].phase_deg is not None))
                for index in indices if index != emitter_index
            )
        else:
            self.graph_compare_button.setText("Сравнить L/R")
            paired = indices[1] if len(indices) == 2 else None
            paired_response = responses.get(paired) if paired is not None else None
            available = selected_phase_available and paired_response is not None and (
                selected_graph != "phase" or paired_response.phase_deg is not None
            )
            if selected_graph == "impulse":
                impulses = self.impulse_drafts.get(stage_id, {})
                selected_impulse = impulses.get(emitter_index)
                paired_impulse = impulses.get(paired) if paired is not None else None
                available = (selected_impulse is not None and paired_impulse is not None
                             and impulse_responses_share_timing(selected_impulse, paired_impulse))
        if not available and self.graph_compare_button.isChecked():
            self.graph_compare_button.setChecked(False)
        self.graph_compare_button.setEnabled(available)

    def _reset_graph_view(self) -> None:
        """Fit the current data to the single graph's visible area."""
        if self._plot_response_data is None:
            return
        self.graph_plot.getPlotItem().autoRange(padding=0.03)
        self.plot_cursor_readout.setText(
            "Масштаб сброшен: показан полный диапазон выбранного графика"
        )

    def _refresh_active_plot(self, *_args) -> None:
        """Redraw the single measurement plot using the selected data domain."""
        response = self._plot_response_data
        impulse = self._plot_impulse_data
        if response is not None:
            stage_id = self.measurement_stage.currentData()
            if stage_id and self._plot_emitter_index is not None:
                self._update_comparison_control(stage_id, self._plot_emitter_index)
            self._plot_response(response, impulse)

    def _plot_response(self, response, impulse_response=None) -> None:
        self._plot_response_data = response
        self._plot_impulse_data = impulse_response
        self.graph_comparison_readout.setText("Метрики сравнения появятся при включении сравнения АЧХ.")
        self.graph_reset_button.setEnabled(True)
        plot = self.graph_plot
        plot.clear()
        plot.addItem(self._plot_cursor_line, ignoreBounds=True)
        selected = self.graph_selector.currentData()
        stage_id = self.measurement_stage.currentData()
        emitter_index = self._plot_emitter_index
        comparison_indices = ()
        comparison_responses = {}
        comparison_impulses = {}
        if self.graph_compare_button.isChecked() and stage_id and emitter_index is not None:
            comparison_indices = self._comparison_emitter_indices(emitter_index)
            comparison_responses = self.drafts.get(stage_id, {})
            comparison_impulses = self.impulse_drafts.get(stage_id, {})

        if selected == "impulse":
            plot.setLogMode(x=False, y=False)
            plot.setLabel("left", "Амплитуда", units="%", **{
                "color": "#c3d2e1", "font-size": "10pt"
            })
            plot.setLabel("bottom", "Время", units="ms", **{
                "color": "#c3d2e1", "font-size": "10pt"
            })
            if impulse_response is None:
                plot.setTitle(
                    "Импульсная характеристика недоступна: импортируйте измерение из REW API",
                    color="#d6a85b",
                )
            else:
                plot.addLegend()
                plot.plot(
                    impulse_response.time_ms, impulse_response.amplitude,
                    pen=pg.mkPen("#75d8e2", width=1.8),
                    name=EMITTER_NAMES[emitter_index] if emitter_index is not None else "Выбранный излучатель",
                )
                compatible = bool(self.graph_compare_button.isChecked())
                for index in comparison_indices:
                    if index == emitter_index:
                        continue
                    candidate = comparison_impulses.get(index)
                    if candidate is None or not impulse_responses_share_timing(impulse_response, candidate):
                        compatible = False
                        break
                if compatible:
                    for offset, index in enumerate(comparison_indices):
                        if index == emitter_index:
                            continue
                        candidate = comparison_impulses[index]
                        plot.plot(
                            candidate.time_ms, candidate.amplitude,
                            pen=pg.mkPen("#d6a85b" if offset == 1 else "#8ed6a8",
                                         width=1.5, style=Qt.PenStyle.DashLine),
                            name=EMITTER_NAMES[index],
                        )
                title = ("Импульсы · фронтальные мидбасы + сабвуфер"
                         if len(comparison_indices) == 3 else "Импульсы · сравнение L/R")
                plot.setTitle(
                    title if compatible else
                    f"Импульсная характеристика · {impulse_response.sample_rate_hz:g} Hz",
                    color="#c3d2e1",
                )
                if self.graph_compare_button.isChecked() and compatible:
                    self.graph_comparison_readout.setText(
                        "Импульсы наложены по исходной временной шкале REW. "
                        "Частоты дискретизации могут различаться; пересчёт и "
                        "сдвиг временных данных не выполняются. Для корректного "
                        "сравнения измерения должны быть сделаны с одной позиции "
                        "микрофона и одной настройкой временной опоры."
                    )
                elif self.graph_compare_button.isChecked():
                    self.graph_comparison_readout.setText(
                        "Сравнение импульсов недоступно: проверьте общую временную опору REW."
                    )
        elif selected == "phase":
            plot.setLogMode(x=True, y=False)
            plot.setLabel("left", "Фаза", units="°", **{
                "color": "#c3d2e1", "font-size": "10pt"
            })
            plot.setLabel("bottom", "Частота", units="Hz", **{
                "color": "#c3d2e1", "font-size": "10pt"
            })
            if response.phase_deg is None:
                plot.setTitle("Фаза отсутствует в исходном файле", color="#d6a85b")
            else:
                plot.addLegend()
                plot.plot(
                    response.frequency_hz, response.phase_deg,
                    pen=pg.mkPen("#d6a85b", width=2),
                    name=EMITTER_NAMES[emitter_index] if emitter_index is not None else "Выбранный излучатель",
                )
                for index in comparison_indices:
                    if index == emitter_index:
                        continue
                    candidate = comparison_responses.get(index)
                    if candidate is not None and candidate.phase_deg is not None:
                        plot.plot(
                            candidate.frequency_hz, candidate.phase_deg,
                            pen=pg.mkPen("#8ed6a8" if index == 6 else "#75d8e2",
                                         width=1.5, style=Qt.PenStyle.DashLine),
                            name=EMITTER_NAMES[index],
                        )
                plot.setTitle(
                    "Фаза · фронтальные мидбасы + сабвуфер"
                    if len(comparison_indices) == 3 else
                    "Фаза · сравнение L/R" if comparison_indices else "Фаза",
                    color="#c3d2e1",
                )
        else:
            plot.setLogMode(x=True, y=False)
            plot.setLabel("left", "SPL", units="dB", **{
                "color": "#c3d2e1", "font-size": "10pt"
            })
            plot.setLabel("bottom", "Частота", units="Hz", **{
                "color": "#c3d2e1", "font-size": "10pt"
            })
            plot.addLegend()
            plot.plot(
                response.frequency_hz, response.magnitude_db,
                pen=pg.mkPen("#55b9d5", width=2),
                name=EMITTER_NAMES[emitter_index] if emitter_index is not None else "Выбранный излучатель",
            )
            for index in comparison_indices:
                if index == emitter_index:
                    continue
                candidate = comparison_responses.get(index)
                if candidate is not None:
                    plot.plot(
                        candidate.frequency_hz, candidate.magnitude_db,
                        pen=pg.mkPen("#8ed6a8" if index == 6 else "#d6a85b",
                                     width=1.5, style=Qt.PenStyle.DashLine),
                        name=EMITTER_NAMES[index],
                    )
            plot.setTitle(
                "АЧХ · фронтальные мидбасы + сабвуфер"
                if len(comparison_indices) == 3 else
                "АЧХ · сравнение L/R" if comparison_indices else "АЧХ",
                color="#c3d2e1",
            )
            if comparison_indices:
                paired_response = comparison_responses.get(comparison_indices[1])
                if paired_response is not None:
                    try:
                        metrics = compare_magnitude_responses(response, paired_response)
                        self.graph_comparison_readout.setText(
                            f"Расхождение АЧХ L/R: RMS {metrics.rms_db:.2f} dB · "
                            f"MAE {metrics.mean_absolute_db:.2f} dB · "
                            f"макс. |Δ| {metrics.peak_absolute_db:.2f} dB "
                            f"на {metrics.peak_frequency_hz:.1f} Hz · "
                            f"общая полоса {metrics.lower_frequency_hz:.1f}–"
                            f"{metrics.upper_frequency_hz:.1f} Hz · "
                            f"log10(f), {metrics.sample_count} точек"
                        )
                    except (TypeError, ValueError):
                        self.graph_comparison_readout.setText(
                            "Метрики расхождения АЧХ недоступны: нет общей частотной области."
                        )
            else:
                self.graph_comparison_readout.setText(
                    "Метрики сравнения появятся при включении сравнения АЧХ."
                )

        self._plot_cursor_line.setVisible(True)
        plot.getPlotItem().autoRange(padding=0.03)
        self.plot_cursor_readout.setText(
            "Курсор: наведите на график для чтения ближайшего исходного отсчёта"
        )

    def _on_plot_mouse_moved(self, scene_position) -> None:
        plot = self.graph_plot
        if not plot.sceneBoundingRect().contains(scene_position):
            return
        selected = self.graph_selector.currentData()
        view_point = plot.getPlotItem().getViewBox().mapSceneToView(scene_position)

        if selected == "impulse":
            impulse = self._plot_impulse_data
            if impulse is None:
                return
            time_ms = float(view_point.x())
            if not np.isfinite(time_ms):
                return
            times = impulse.time_ms
            index = int(np.argmin(np.abs(times - time_ms)))
            sample_time = float(times[index])
            amplitude = float(impulse.amplitude[index])
            self._plot_cursor_line.setPos(sample_time)
            if (self.graph_compare_button.isChecked() and self._plot_emitter_index is not None):
                stage_id = self.measurement_stage.currentData()
                impulse_set = self.impulse_drafts.get(stage_id, {}) if stage_id else {}
                rows = [
                    f"{EMITTER_NAMES[self._plot_emitter_index]}: "
                    f"{sample_time:.4f} ms · {amplitude:.6g} %"
                ]
                for paired_index in self._comparison_emitter_indices(self._plot_emitter_index):
                    if paired_index == self._plot_emitter_index:
                        continue
                    paired_impulse = impulse_set.get(paired_index)
                    if paired_impulse is None:
                        continue
                    paired_times = paired_impulse.time_ms
                    paired_sample_index = int(np.argmin(np.abs(paired_times - time_ms)))
                    rows.append(
                        f"{EMITTER_NAMES[paired_index]}: "
                        f"{float(paired_times[paired_sample_index]):.4f} ms · "
                        f"{float(paired_impulse.amplitude[paired_sample_index]):.6g} %"
                    )
                self.plot_cursor_readout.setText("\n".join(rows))
            else:
                self.plot_cursor_readout.setText(
                    f"Время: {sample_time:.4f} ms    |    "
                    f"Амплитуда: {amplitude:.6g} %    |    "
                    f"Отсчёт: {index + 1} / {len(times)}"
                )
            return

        response = self._plot_response_data
        if response is None:
            return
        frequencies = np.asarray(response.frequency_hz, dtype=np.float64)
        if frequencies.size == 0 or np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0):
            return
        frequency_at_cursor = float(10.0 ** view_point.x())
        if not np.isfinite(frequency_at_cursor) or frequency_at_cursor <= 0:
            return
        index = int(np.argmin(
            np.abs(np.log10(frequencies) - np.log10(frequency_at_cursor))
        ))
        frequency = float(frequencies[index])
        if selected == "phase":
            phase_values = response.phase_deg
            if phase_values is None or len(phase_values) != frequencies.size:
                return
            phase = float(phase_values[index])
            if not np.isfinite(phase):
                return
            self._plot_cursor_line.setPos(float(np.log10(frequency)))
            self.plot_cursor_readout.setText(
                f"Частота: {frequency:.2f} Hz    |    Фаза: {phase:.2f}°    "
                f"|    Точка: {index + 1} / {frequencies.size}"
            )
            return

        magnitudes = np.asarray(response.magnitude_db, dtype=np.float64)
        if magnitudes.size != frequencies.size:
            return
        magnitude = float(magnitudes[index])
        self._plot_cursor_line.setPos(float(np.log10(frequency)))
        self.plot_cursor_readout.setText(
            f"Частота: {frequency:.2f} Hz    |    "
            f"SPL: {magnitude:.2f} dB    "
            f"|    Точка: {index + 1} / {frequencies.size}"
        )

    def _attach_measurements(self) -> None:
        if self.engine is None:
            return
        stage_id = self.measurement_stage.currentData()
        stage = get_stage(stage_id)
        drafts = self.drafts.get(stage_id, {})
        missing = [index for index in stage.required_emitters if index not in drafts]
        if missing:
            QMessageBox.warning(
                self, "Неполный набор REW",
                "Не загружены измерения для излучателей: " + ", ".join(map(str, missing)),
            )
            return
        timing_id = self.timing_reference.text().strip()
        if not timing_id:
            QMessageBox.warning(self, "Timing reference", "Укажите ID независимой временной опоры.")
            return
        measurements = {}
        try:
            for index in stage.required_emitters:
                metadata = self.draft_metadata[stage_id][index]
                drift_text = str(metadata["drift"]).strip()
                drift = None if not drift_text else float(drift_text)
                measurements[index] = MeasurementEvidence(
                    emitter_index=index,
                    measurement_id=f"{stage_id}:{index}:{drafts[index].source_name}",
                    response=drafts[index],
                    timing_reference_id=timing_id,
                    sample_rate_hz=float(metadata.get("sample_rate") or self.sample_rate.value()),
                    phase_rotation_deg=0,
                    reference_drift_ms=drift,
                    clipped=metadata["clipped"],
                )
            report = self.engine.attach_measurements(stage_id, measurements)
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Валидация REW", str(exc))
            return
        self._invalidate_pending_optimization_results()
        self._refresh_all()
        warning_count = len(report.warnings)
        self.statusBar().showMessage(
            f"Набор {stage_id} проверен и сохранён. Предупреждений: {warning_count}.", 7000
        )

    def _invalidate_pending_optimization_results(self) -> None:
        """Discard candidates tied to an earlier project state or REW measurement set."""
        self.latest_pair_decision = None
        self.latest_pair_stage_id = None
        self.latest_pair_source_measurement_ids = None
        self.latest_pair_source_measurement_fingerprints = None
        self.latest_group_decision = None
        self.latest_group_stage_id = None
        self.latest_group_source_measurement_ids = None
        self.latest_group_source_measurement_fingerprints = None
        self.latest_rear_decision = None
        self.latest_rear_source_measurement_ids = None
        self.latest_rear_source_measurement_fingerprints = None
        self.accept_pair_button.setEnabled(False)
        self.accept_group_button.setEnabled(False)
        self.accept_rear_button.setEnabled(False)
        self.pair_result_view.setMarkdown("Проект или измерения изменились. Выполните расчёт повторно.")
        self.group_result_view.setMarkdown("Проект или измерения изменились. Выполните расчёт повторно.")
        self.rear_result_view.setMarkdown("Проект или измерения изменились. Выполните расчёт повторно.")

    def _run_pair_optimization(self) -> None:
        """Calculate a validated pair proposal; never communicates with the DSP."""
        if self.engine is None:
            return
        stage_id = self.pair_stage_selector.currentData()
        stage = get_stage(stage_id)
        if stage.mode != "pair" or len(stage.required_emitters) != 2:
            QMessageBox.warning(self, "Парный оптимизатор", "Выбранный этап не является парным.")
            return
        snapshot = self.engine.snapshot
        if not snapshot.progress.can_start(stage_id):
            QMessageBox.warning(
                self, "Этап заблокирован",
                "Сначала завершите предыдущие этапы: " + ", ".join(stage.dependencies),
            )
            return
        measurement_sets = {item.stage_id: item for item in snapshot.measurement_sets}
        if stage_id not in measurement_sets:
            QMessageBox.warning(self, "Нет измерений", "Сначала прикрепите и проверьте набор REW для этого этапа.")
            return
        try:
            lower = float(self.delay_min_edit.text().replace(",", "."))
            upper = float(self.delay_max_edit.text().replace(",", "."))
            step = float(self.delay_step_edit.text().replace(",", "."))
            if not np.isfinite([lower, upper, step]).all() or lower >= upper or step <= 0:
                raise ValueError("Укажите конечные значения: От < До, шаг больше нуля.")
            if lower > 0 or upper < 0:
                raise ValueError("Диапазон поправки должен включать 0 ms.")
            count = int(np.floor((upper - lower) / step + 1e-10)) + 1
            if count > 5001:
                raise ValueError("Сетка слишком большая: максимум 5001 кандидат.")
            corrections = lower + np.arange(count, dtype=np.float64) * step
            if corrections[-1] < upper - 1e-9:
                corrections = np.append(corrections, upper)
            if not np.any(np.isclose(corrections, 0.0, atol=1e-9, rtol=0.0)):
                corrections = np.sort(np.append(corrections, 0.0))
            evidence = {
                item.emitter_index: item
                for item in measurement_sets[stage_id].measurements
            }
            reference_index = stage.fixed_emitters[0]
            target_index = stage.adjustable_emitters[0]
            decision = optimize_a10d_pair(
                reference_emitter_index=reference_index,
                target_emitter_index=target_index,
                measurements=evidence,
                reference_state=snapshot.current_states[reference_index],
                target_state=snapshot.current_states[target_index],
                delay_corrections_ms=corrections,
                enable_phase_rotation=self.phase_rotation_toggle.isChecked(),
                enable_all_pass=self.all_pass_toggle.isChecked(),
                all_pass_candidates=self._read_all_pass_candidates(),
                validation_policy=measurement_sets[stage_id].validation_policy,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            self.latest_pair_decision = None
            self.latest_pair_stage_id = None
            self.latest_pair_source_measurement_ids = None
            self.latest_pair_source_measurement_fingerprints = None
            self.accept_pair_button.setEnabled(False)
            self.pair_result_view.setMarkdown(f"**Расчёт заблокирован**\n\n{exc}")
            return

        self.latest_pair_decision = decision
        self.latest_pair_stage_id = stage_id
        self.latest_pair_source_measurement_ids = tuple(
            item.measurement_id for item in measurement_sets[stage_id].measurements
        )
        self.latest_pair_source_measurement_fingerprints = self.engine.measurement_fingerprint(stage_id)
        proposed = decision.proposed_target_state
        status = "Кандидат найден" if decision.recommendation_ready else "Изменение не рекомендовано"
        self.pair_result_view.setMarkdown(
            f"### {status}\n\n"
            f"- Опорный излучатель: **{EMITTER_NAMES[reference_index]}** — без изменений\n"
            f"- Регулируемый: **{EMITTER_NAMES[target_index]}**\n"
            f"- Delay: **{snapshot.current_states[target_index].delay_ms:.3f} → {proposed.delay_ms:.3f} ms**\n"
            f"- Polarity: **{snapshot.current_states[target_index].polarity_deg}° → {proposed.polarity_deg}°**\n"
            f"- Phase Rotation: **{proposed.phase_rotation_deg}°** (" + ("опция включена" if self.phase_rotation_toggle.isChecked() else "не оптимизировался") + ")\n"
            + (
                f"- Экспериментальный All-Pass: **{decision.exploratory_all_pass_setting}** "
                f"(оценка {decision.exploratory_all_pass_score:.4f}; не готов к применению)\n"
                if decision.exploratory_all_pass_setting is not None else ""
            )
            + f"- Оценка до / после: **{decision.baseline_score:.4f} / {decision.alignment.score:.4f}**\n"
            f"- Изменение оценки: **{decision.improvement:+.4f}**\n\n"
            f"{decision.explanation}\n\n"
            "Настройки в DSP не записывались. Проверьте и введите их вручную."
        )
        self.accept_pair_button.setEnabled(decision.recommendation_ready)
        self.statusBar().showMessage(f"Расчёт {stage_id} завершён; DSP не изменён.", 7000)

    def _read_all_pass_candidates(self) -> tuple[A10DAllPassSetting, ...]:
        """Parse user-entered AP candidate values without guessing DSP limits."""
        if not self.all_pass_toggle.isChecked():
            return ()

        def parse_values(text: str, label: str) -> tuple[float, ...]:
            try:
                values = tuple(float(part.strip().replace(",", ".")) for part in text.split(";"))
            except ValueError as exc:
                raise ValueError(f"{label}: разделяйте значения точкой с запятой.") from exc
            if not values or any(not np.isfinite(value) or value <= 0 for value in values):
                raise ValueError(f"{label}: нужны конечные положительные значения.")
            if len(set(values)) != len(values):
                raise ValueError(f"{label}: значения должны быть уникальными.")
            return values

        frequencies = parse_values(self.all_pass_frequency_candidates.text(), "Частоты All-Pass")
        order = int(self.all_pass_order.currentData())
        q_values = (
            parse_values(self.all_pass_q_candidates.text(), "Q All-Pass")
            if order == 2 else (None,)
        )
        candidates = tuple(
            A10DAllPassSetting(order, frequency, q, invert)
            for frequency in frequencies
            for q in q_values
            for invert in (False, True)
        )
        if len(candidates) > 500:
            raise ValueError("Слишком много All-Pass кандидатов: максимум 500.")
        return candidates

    def _accept_pair_optimization(self) -> None:
        """Record a pair stage only after explicit user confirmation of manual DSP entry."""
        if self.engine is None or self.latest_pair_decision is None or self.latest_pair_stage_id is None:
            return
        decision = self.latest_pair_decision
        stage_id = self.latest_pair_stage_id
        stage = get_stage(stage_id)
        target_index = stage.adjustable_emitters[0]
        state = decision.proposed_target_state
        answer = QMessageBox.question(
            self,
            "Подтверждение настроек DSP",
            f"Вы вручную внесли в Awave A10D следующие настройки для {EMITTER_NAMES[target_index]}?\n\n"
            f"Delay: {state.delay_ms:.3f} ms\n"
            f"Polarity: {state.polarity_deg}°\n"
            f"Phase Rotation: {state.phase_rotation_deg}°\n\n"
            "Только после подтверждения этап будет записан в историю проекта.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.engine.accept_stage(
                stage_id,
                {target_index: state},
                source_measurement_ids=self.latest_pair_source_measurement_ids or (),
                source_measurement_fingerprints=self.latest_pair_source_measurement_fingerprints or (),
                user_confirmed=True,
                result_summary=(
                    f"Pair optimizer score {decision.baseline_score:.6f} -> "
                    f"{decision.alignment.score:.6f}; {decision.explanation}"
                ),
            )
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Не удалось принять этап", str(exc))
            return
        self._invalidate_pending_optimization_results()
        self._refresh_all()
        self.statusBar().showMessage(f"Этап {stage_id} принят по подтверждению пользователя.", 7000)

    def _build_absolute_candidate_grid(self, emitter_index: int, corrections: np.ndarray):
        """Build absolute A10D states from a user-defined Delay correction grid."""
        current = self.engine.snapshot.current_states[emitter_index]
        candidates = {
            A10DEmitterState(
                delay_ms=float(np.clip(current.delay_ms + correction, 0.0, 15.0)),
                polarity_deg=current.polarity_deg,
                phase_rotation_deg=0,
            )
            for correction in corrections
            if 0.0 <= current.delay_ms + correction <= 15.0
        }
        candidates.add(current)
        if self.group_polarity_toggle.isChecked():
            candidates.update(
                A10DEmitterState(
                    delay_ms=state.delay_ms,
                    polarity_deg=180 - state.polarity_deg,
                    phase_rotation_deg=0,
                )
                for state in tuple(candidates)
            )
        return tuple(sorted(
            candidates,
            key=lambda state: (state.delay_ms, state.polarity_deg, state.phase_rotation_deg),
        ))

    def _read_group_delay_grid(self) -> np.ndarray:
        lower = float(self.delay_min_edit.text().replace(",", "."))
        upper = float(self.delay_max_edit.text().replace(",", "."))
        step = float(self.delay_step_edit.text().replace(",", "."))
        if not np.isfinite([lower, upper, step]).all() or lower >= upper or step <= 0:
            raise ValueError("Укажите конечные значения сетки: От < До, шаг больше нуля.")
        if lower > 0 or upper < 0:
            raise ValueError("Диапазон поправки должен включать 0 ms.")
        count = int(np.floor((upper - lower) / step + 1e-10)) + 1
        if count > 1001:
            raise ValueError("Групповая сетка ограничена 1001 значением Delay.")
        values = lower + np.arange(count, dtype=np.float64) * step
        if values[-1] < upper - 1e-9:
            values = np.append(values, upper)
        if not np.any(np.isclose(values, 0.0, atol=1e-9, rtol=0.0)):
            values = np.sort(np.append(values, 0.0))
        if len(values) > 1001:
            raise ValueError("Групповая сетка после добавления границ превышает 1001 значение.")
        return values

    def _run_group_optimization(self) -> None:
        """Run front-joint or subwoofer integration with fixed-stage safeguards."""
        if self.engine is None:
            return
        stage_id = self.group_stage_selector.currentData()
        stage = get_stage(stage_id)
        snapshot = self.engine.snapshot
        if not snapshot.progress.can_start(stage_id):
            QMessageBox.warning(
                self, "Этап заблокирован",
                "Сначала завершите предыдущие этапы: " + ", ".join(stage.dependencies),
            )
            return
        measurement_sets = {item.stage_id: item for item in snapshot.measurement_sets}
        if stage_id not in measurement_sets:
            QMessageBox.warning(self, "Нет измерений", "Сначала прикрепите и проверьте набор REW для этого этапа.")
            return
        try:
            corrections = self._read_group_delay_grid()
            evidence = {
                item.emitter_index: item
                for item in measurement_sets[stage_id].measurements
            }
            if stage_id == "front_joint":
                baseline = {index: snapshot.current_states[index] for index in (0, 1, 2, 3)}
                candidates = {
                    index: self._build_absolute_candidate_grid(index, corrections)
                    for index in (0, 2, 3)
                }
                result = optimize_front_joint(
                    measurements=evidence,
                    baseline_states=baseline,
                    candidate_states=candidates,
                    crossovers=snapshot.crossovers,
                    validation_policy=measurement_sets[stage_id].validation_policy,
                    enable_all_pass=self.front_all_pass_toggle.isChecked(),
                    all_pass_candidates=self._read_group_all_pass_candidates(stage_id),
                )
                adjustable = (0, 2, 3)
                baseline_score = result.baseline_group_score
                proposed_score = result.proposed_group_score
                improvement = result.group_score_improvement
                proposed_states = result.proposed_states
            else:
                baseline = {index: snapshot.current_states[index] for index in (0, 1, 2, 3, 6)}
                candidates = self._build_absolute_candidate_grid(6, corrections)
                result = optimize_subwoofer_integration(
                    measurements=evidence,
                    baseline_states=baseline,
                    candidate_states=candidates,
                    crossovers=snapshot.crossovers,
                    validation_policy=measurement_sets[stage_id].validation_policy,
                    enable_all_pass=self.sub_all_pass_toggle.isChecked(),
                    all_pass_candidates=self._read_group_all_pass_candidates(stage_id),
                )
                adjustable = (6,)
                baseline_score = result.baseline_integration_score
                proposed_score = result.proposed_integration_score
                improvement = result.score_improvement
                proposed_states = result.proposed_states
        except (TypeError, ValueError, OverflowError) as exc:
            self.latest_group_decision = None
            self.latest_group_stage_id = None
            self.latest_group_source_measurement_ids = None
            self.latest_group_source_measurement_fingerprints = None
            self.accept_group_button.setEnabled(False)
            self.group_result_view.setMarkdown(f"**Расчёт заблокирован**\n\n{exc}")
            return

        self.latest_group_decision = result
        self.latest_group_stage_id = stage_id
        self.latest_group_source_measurement_ids = tuple(
            item.measurement_id for item in measurement_sets[stage_id].measurements
        )
        self.latest_group_source_measurement_fingerprints = self.engine.measurement_fingerprint(stage_id)
        changes = []
        for index in adjustable:
            before = snapshot.current_states[index]
            after = proposed_states[index]
            changes.append(
                f"- {EMITTER_NAMES[index]}: Delay {before.delay_ms:.3f} → {after.delay_ms:.3f} ms; "
                f"Polarity {before.polarity_deg}° → {after.polarity_deg}°"
            )
        exploratory_emitter_index = getattr(
            result, "exploratory_all_pass_emitter_index",
            6 if result.exploratory_all_pass_setting is not None else None,
        )
        exploratory_ap = (
            f"\n- Экспериментальный All-Pass: **излучатель {exploratory_emitter_index}, "
            f"{result.exploratory_all_pass_setting}**; оценка **{result.exploratory_all_pass_score:.4f}**. "
            "Не подтверждено для A10D; принять результат нельзя."
            if result.exploratory_all_pass_setting is not None else ""
        )
        self.group_result_view.setMarkdown(
            f"### {'Кандидат найден' if result.recommendation_ready else 'Изменение не рекомендовано'}\n\n"
            f"- Оценка до / после: **{baseline_score:.4f} / {proposed_score:.4f}**\n"
            f"- Изменение: **{improvement:+.4f}**\n"
            + "\n".join(changes)
            + exploratory_ap
            + f"\n\n{result.explanation}\n\nPhase Rotation не оптимизировался. "
              "DSP не изменён; настройки необходимо внести вручную."
        )
        self.accept_group_button.setEnabled(result.recommendation_ready)
        self.statusBar().showMessage(f"Групповой расчёт {stage_id} завершён; DSP не изменён.", 7000)

    def _accept_group_optimization(self) -> None:
        if self.engine is None or self.latest_group_decision is None or self.latest_group_stage_id is None:
            return
        stage_id = self.latest_group_stage_id
        stage = get_stage(stage_id)
        result = self.latest_group_decision
        proposed = {
            index: result.proposed_states[index]
            for index in stage.adjustable_emitters
        }
        details = "\n".join(
            f"{EMITTER_NAMES[index]}: Delay {state.delay_ms:.3f} ms, Polarity {state.polarity_deg}°"
            for index, state in proposed.items()
        )
        answer = QMessageBox.question(
            self,
            "Подтверждение групповых настроек",
            "Вы вручную внесли в Awave A10D все перечисленные настройки?\n\n"
            + details
            + "\n\nПосле подтверждения этап будет записан в историю проекта.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.engine.accept_stage(
                stage_id,
                proposed,
                source_measurement_ids=self.latest_group_source_measurement_ids or (),
                source_measurement_fingerprints=self.latest_group_source_measurement_fingerprints or (),
                user_confirmed=True,
                result_summary=result.explanation,
            )
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Не удалось принять этап", str(exc))
            return
        self._invalidate_pending_optimization_results()
        self._refresh_all()
        self.statusBar().showMessage(f"Групповой этап {stage_id} принят по подтверждению пользователя.", 7000)

    def _run_rear_fill_optimization(self) -> None:
        """Run Rear Fill only with explicitly supplied user constraints."""
        if self.engine is None:
            return
        stage_id = "rear_fill"
        stage = get_stage(stage_id)
        snapshot = self.engine.snapshot
        if not snapshot.progress.can_start(stage_id):
            QMessageBox.warning(
                self, "Rear Fill заблокирован",
                "Сначала завершите предыдущие этапы: " + ", ".join(stage.dependencies),
            )
            return
        measurement_sets = {item.stage_id: item for item in snapshot.measurement_sets}
        if stage_id not in measurement_sets:
            QMessageBox.warning(self, "Нет измерений", "Сначала прикрепите и проверьте полный набор REW для семи излучателей.")
            return
        try:
            corrections = self._read_group_delay_grid()
            policy = RearFillPolicy(
                evaluation_band_hz=(
                    float(self.rear_band_low.text().replace(",", ".")),
                    float(self.rear_band_high.text().replace(",", ".")),
                ),
                minimum_rear_to_front_level_db=float(self.rear_level_min.text().replace(",", ".")),
                maximum_rear_to_front_level_db=float(self.rear_level_max.text().replace(",", ".")),
                maximum_system_score_degradation=float(self.rear_degradation.text().replace(",", ".")),
            )
            evidence = {
                item.emitter_index: item
                for item in measurement_sets[stage_id].measurements
            }
            baseline = {index: snapshot.current_states[index] for index in range(7)}
            candidates = {
                index: self._build_absolute_candidate_grid(index, corrections)
                for index in (4, 5)
            }
            combinations = len(candidates[4]) * len(candidates[5])
            if combinations > 100_000:
                raise ValueError(
                    f"Слишком большая сетка Rear Fill: {combinations} комбинаций. "
                    "Уменьшите диапазон или увеличьте шаг Delay."
                )
            result = optimize_rear_fill(
                measurements=evidence,
                baseline_states=baseline,
                candidate_states=candidates,
                policy=policy,
                validation_policy=measurement_sets[stage_id].validation_policy,
                maximum_candidate_combinations=100_000,
                enable_all_pass=self.rear_all_pass_toggle.isChecked(),
                all_pass_candidates=self._read_rear_all_pass_candidates(),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            self.latest_rear_decision = None
            self.latest_rear_source_measurement_ids = None
            self.latest_rear_source_measurement_fingerprints = None
            self.accept_rear_button.setEnabled(False)
            self.rear_result_view.setMarkdown(f"**Расчёт заблокирован**\n\n{exc}")
            return

        self.latest_rear_decision = result
        self.latest_rear_source_measurement_ids = tuple(
            item.measurement_id for item in measurement_sets[stage_id].measurements
        )
        self.latest_rear_source_measurement_fingerprints = self.engine.measurement_fingerprint(stage_id)
        before = result.baseline_metrics
        after = result.proposed_metrics
        self.rear_result_view.setMarkdown(
            f"### {'Кандидат найден' if result.recommendation_ready else 'Изменение не рекомендовано'}\n\n"
            f"- Тыл/фронт до / после: **{before.rear_to_front_level_db:.2f} / "
            f"{after.rear_to_front_level_db:.2f} dB**\n"
            f"- Потеря score до / после: **{before.system_score_degradation:.4f} / "
            f"{after.system_score_degradation:.4f}**\n"
            f"- Согласованность тыловой пары: **{before.rear_pair_score:.4f} / "
            f"{after.rear_pair_score:.4f}**\n"
            f"- Проверено комбинаций: **{result.evaluated_combinations}**\n\n"
            f"{result.explanation}\n\n"
            + (
                f"**Экспериментальный All-Pass:** излучатель {result.exploratory_all_pass_emitter_index}, "
                f"{result.exploratory_all_pass_setting}; оценка {result.exploratory_all_pass_score:.4f}. "
                "Не подтверждено для A10D; принять результат нельзя.\n\n"
                if result.exploratory_all_pass_setting is not None else ""
            )
            + "Передняя группа и сабвуфер не изменялись. Phase Rotation не оптимизировался. "
            "DSP не изменён; настройки необходимо внести вручную."
        )
        self.accept_rear_button.setEnabled(result.recommendation_ready)
        self.statusBar().showMessage("Расчёт Rear Fill завершён; DSP не изменён.", 7000)

    def _accept_rear_fill_optimization(self) -> None:
        if self.engine is None or self.latest_rear_decision is None:
            return
        result = self.latest_rear_decision
        proposed = {index: result.proposed_states[index] for index in (4, 5)}
        details = "\n".join(
            f"{EMITTER_NAMES[index]}: Delay {state.delay_ms:.3f} ms, Polarity {state.polarity_deg}°"
            for index, state in proposed.items()
        )
        answer = QMessageBox.question(
            self,
            "Подтверждение Rear Fill",
            "Вы вручную внесли в Awave A10D обе настройки тыловых каналов?\n\n"
            + details
            + "\n\nФронт и сабвуфер остаются без изменений. Подтвердить принятие этапа?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.engine.accept_stage(
                "rear_fill",
                proposed,
                source_measurement_ids=self.latest_rear_source_measurement_ids or (),
                source_measurement_fingerprints=self.latest_rear_source_measurement_fingerprints or (),
                user_confirmed=True,
                result_summary=result.explanation,
            )
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Не удалось принять Rear Fill", str(exc))
            return
        self._invalidate_pending_optimization_results()
        self._refresh_all()
        self.statusBar().showMessage("Этап Rear Fill принят по подтверждению пользователя.", 7000)

    def _refresh_all(self) -> None:
        if self.engine is None:
            return
        snapshot = self.engine.snapshot
        self.project_label.setText(f"●  {snapshot.project_name}")
        self.project_info.setText(
            f"Проект {snapshot.project_id} · профиль {snapshot.dsp_profile_id} · "
            f"завершено {len(snapshot.progress.completed_stage_ids)}/6 этапов"
        )
        for index in range(7):
            initial = snapshot.initial_states[index]
            current = snapshot.current_states[index]
            values = (
                EMITTER_NAMES[index],
                "+".join(map(str, DSP_OUTPUTS[index])),
                f"{initial.delay_ms:g}",
                f"{current.delay_ms:g}",
                f"{current.polarity_deg}°",
                f"{current.phase_rotation_deg}°",
                ", ".join(
                    name for name, changed in (
                        ("Delay", initial.delay_ms != current.delay_ms),
                        ("Polarity", initial.polarity_deg != current.polarity_deg),
                        ("Phase Rotation", initial.phase_rotation_deg != current.phase_rotation_deg),
                    ) if changed
                ) or "—",
            )
            for column, value in enumerate(values):
                self.emitter_table.setItem(index, column, _readonly_item(value))
        self._refresh_crossover_table()
        self._refresh_stage_table()
        self._refresh_report()

    def _refresh_stage_table(self) -> None:
        if self.engine is None:
            return
        snapshot = self.engine.snapshot
        measurement_ids = {item.stage_id for item in snapshot.measurement_sets}
        records = {item.stage_id: item for item in snapshot.stage_records}
        self.stage_progress.setValue(len(snapshot.progress.completed_stage_ids))
        self.stage_progress.setFormat(
            f"Выполнено этапов: {len(snapshot.progress.completed_stage_ids)} / 6"
        )
        status_colors = {
            "Принят": ("#173b32", "#91e1c4"),
            "Данные загружены": ("#183747", "#8bd8ee"),
            "Ожидает измерения": ("#252e3a", "#b3c0cf"),
            "Заблокирован": ("#392b20", "#e7b77c"),
        }
        for row, stage in enumerate(STAGED_ALIGNMENT_PLAN):
            if stage.stage_id in records:
                status = "Принят"
            elif snapshot.progress.can_start(stage.stage_id):
                status = "Данные загружены" if stage.stage_id in measurement_ids else "Ожидает измерения"
            else:
                status = "Заблокирован"
            values = (
                stage.title,
                status,
                ", ".join(stage.dependencies) if stage.dependencies else "—",
                ", ".join(map(str, stage.required_emitters)),
                ", ".join(map(str, stage.adjustable_emitters)),
            )
            for column, value in enumerate(values):
                item = _readonly_item(value)
                if column == 1:
                    background, foreground = status_colors[status]
                    item.setBackground(QColor(background))
                    item.setForeground(QColor(foreground))
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.stage_table.setItem(row, column, item)

    def _refresh_report(self) -> None:
        if self.engine is None:
            self.report_view.setMarkdown("Создайте или откройте проект.")
            return
        report = build_project_report(self.engine.snapshot)
        self.report_view.setMarkdown(render_markdown_report(report))

    def _export_report(self, suffix: str) -> None:
        if self.engine is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт отчёта", f"awave-report{suffix}",
            "Markdown (*.md)" if suffix == ".md" else "JSON (*.json)",
        )
        if not path:
            return
        if not path.lower().endswith(suffix):
            path += suffix
        try:
            save_report(build_project_report(self.engine.snapshot), path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))
            return
        self.statusBar().showMessage(f"Отчёт сохранён: {path}", 6000)
