"""Premium graphite interface theme for Awave AcousticOptimizer."""

APP_STYLESHEET = """
* {
    font-family: "Segoe UI";
    font-size: 10pt;
    outline: none;
}
QWidget {
    background: #141a22;
    color: #e6edf5;
    selection-background-color: #28536a;
    selection-color: #ffffff;
}
QMainWindow, QDialog {
    background: #141a22;
}
QFrame#Sidebar {
    background: #0e141c;
    border-right: 1px solid #293747;
}
QLabel#BrandMark {
    color: #07151b;
    background: #53c7d7;
    border: 1px solid #83e0e8;
    border-radius: 12px;
    font-size: 23pt;
    font-weight: 850;
}
QLabel#Brand {
    color: #f5f8fc;
    font-size: 20pt;
    font-weight: 850;
    letter-spacing: 2px;
}
QLabel#BrandAccent {
    color: #59c9d8;
    font-size: 7pt;
    font-weight: 750;
    letter-spacing: 1.8px;
}
QLabel#SidebarCaption {
    color: #718398;
    font-size: 8pt;
    font-weight: 750;
    letter-spacing: 1.7px;
    padding-left: 4px;
}
QFrame#SidebarRule, QFrame#HeaderRule {
    background: #293747;
    border: none;
    max-height: 1px;
}
QLabel#LocalStatus {
    color: #79d5b5;
    background: #172c2b;
    border: 1px solid #28534a;
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 8pt;
    font-weight: 750;
    letter-spacing: 0.6px;
}
QLabel#SidebarFooter {
    color: #718398;
    font-size: 8pt;
    line-height: 1.5;
    padding: 10px 3px 2px 3px;
}
QLabel#PageTitle {
    color: #f4f7fb;
    font-size: 21pt;
    font-weight: 750;
}
QLabel#PageSubtitle {
    color: #8294a8;
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 1.15px;
}
QLabel#ProjectBadge {
    color: #9de4d1;
    background: #18352f;
    border: 1px solid #286454;
    border-radius: 10px;
    padding: 8px 13px;
    font-size: 8pt;
    font-weight: 750;
    letter-spacing: 0.4px;
}
QLabel#Muted {
    color: #91a1b4;
}
QLabel#SectionTitle {
    color: #dce8f4;
    font-size: 12pt;
    font-weight: 700;
}
QLabel#Hint {
    color: #b7c7d8;
    background: #1a2632;
    border: 1px solid #2a4052;
    border-left: 3px solid #48bfd1;
    border-radius: 8px;
    padding: 11px 13px;
}
QPushButton {
    color: #dce6f0;
    background: #222d3a;
    border: 1px solid #3a4b5e;
    border-radius: 8px;
    padding: 9px 15px;
    min-height: 20px;
    font-weight: 600;
}
QPushButton:hover {
    color: #ffffff;
    background: #2b3c4d;
    border-color: #557a94;
}
QPushButton:pressed {
    background: #192633;
    border-color: #4a8298;
}
QPushButton:disabled {
    color: #68798d;
    background: #1a222d;
    border-color: #293645;
}
QPushButton#Primary {
    color: #07151b;
    background: #55c5d5;
    border: 1px solid #78dce5;
    border-radius: 8px;
    font-weight: 800;
}
QPushButton#Primary:hover {
    background: #79d8e2;
    border-color: #a0edf1;
}
QPushButton#Primary:pressed {
    background: #3caabb;
}
QPushButton#Navigation {
    text-align: left;
    color: #aab8c8;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 11px 13px;
    min-height: 22px;
    font-weight: 650;
}
QPushButton#Navigation:hover {
    color: #f0f7fc;
    background: #1b2835;
    border-color: #2b3b4b;
}
QPushButton#Navigation:checked {
    color: #ffffff;
    background: #1a3444;
    border: 1px solid #315c70;
    border-left: 3px solid #4bc4d5;
    padding-left: 11px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextBrowser {
    color: #e6edf5;
    background: #101720;
    border: 1px solid #35465a;
    border-radius: 7px;
    padding: 8px 10px;
    min-height: 20px;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #506b83;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus {
    border: 1px solid #4dbdd0;
    background: #131d28;
}
QComboBox::drop-down {
    border: 0;
    width: 28px;
}
QComboBox QAbstractItemView {
    color: #e6edf5;
    background: #1a2430;
    border: 1px solid #40566d;
    selection-background-color: #28536a;
}
QTableWidget, QTableView {
    color: #dce5ef;
    background: #111923;
    alternate-background-color: #17222e;
    gridline-color: #293747;
    border: 1px solid #2c3b4c;
    border-radius: 9px;
    selection-background-color: #294d64;
    selection-color: #ffffff;
}
QHeaderView::section {
    color: #b9c9d9;
    background: #202c39;
    border: 0;
    border-right: 1px solid #344658;
    border-bottom: 1px solid #3b4d60;
    padding: 10px 9px;
    font-weight: 750;
}
QTableWidget::item {
    padding: 6px;
}
QTableWidget::item:selected {
    background: #294d64;
}
QCheckBox {
    spacing: 9px;
    color: #dce5ef;
    font-weight: 550;
}
QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border: 1px solid #536a80;
    border-radius: 5px;
    background: #111923;
}
QCheckBox::indicator:hover {
    border-color: #62c8d7;
}
QCheckBox::indicator:checked {
    background: #49b9cb;
    border-color: #79d8e2;
}
QTabWidget::pane {
    border: 1px solid #303f50;
    border-radius: 8px;
}
QScrollBar:vertical {
    background: #141c25;
    width: 11px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #394d62;
    min-height: 28px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #55718b;
}
QScrollBar:horizontal {
    background: #141c25;
    height: 11px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background: #394d62;
    min-width: 28px;
    border-radius: 5px;
}
QStatusBar {
    color: #9eafc1;
    background: #0e141c;
    border-top: 1px solid #293747;
    padding-left: 8px;
}
QToolTip {
    color: #f3f7fb;
    background: #263545;
    border: 1px solid #4b667e;
    padding: 7px;
}
QProgressBar {
    color: #e8edf5;
    background: #101720;
    border: 1px solid #35465a;
    border-radius: 7px;
    text-align: center;
    font-weight: 700;
    min-height: 18px;
}
QProgressBar::chunk {
    background: #43b9c9;
    border-radius: 6px;
}
QFrame#FrequencyPlot {
    background: #101720;
    border: 1px solid #2d4052;
    border-radius: 9px;
}

/* Package 20: consistent states for secondary controls and menus. */
QGroupBox { color: #c9d7e5; background: #18222d; border: 1px solid #304355; border-radius: 10px; margin-top: 13px; padding: 14px 10px 10px 10px; font-weight: 700; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #82d8e2; }
QRadioButton { color: #dce5ef; spacing: 9px; }
QRadioButton::indicator { width: 16px; height: 16px; border: 1px solid #536a80; border-radius: 8px; background: #111923; }
QRadioButton::indicator:checked { border: 5px solid #55c5d5; background: #111923; }
QRadioButton::indicator:hover { border-color: #62c8d7; }
QRadioButton:disabled, QCheckBox:disabled { color: #68798d; }
QTableWidget::item:hover { background: #1d3445; }
QTableWidget::item:disabled { color: #718398; }
QMenu { color: #e6edf5; background: #1a2430; border: 1px solid #40566d; padding: 5px; }
QMenu::item { padding: 7px 24px 7px 12px; border-radius: 5px; }
QMenu::item:selected { color: #ffffff; background: #28536a; }
QMenu::separator { height: 1px; background: #344658; margin: 5px 8px; }
QToolButton { color: #dce6f0; background: #222d3a; border: 1px solid #3a4b5e; border-radius: 7px; padding: 6px 9px; }
QToolButton:hover { background: #2b3c4d; border-color: #557a94; }
QToolButton:pressed, QToolButton:checked { color: #ffffff; background: #1a3444; border-color: #4bc4d5; }
QDialogButtonBox QPushButton { min-width: 88px; }
QMessageBox { background: #141a22; }
QMessageBox QLabel { color: #e6edf5; min-width: 280px; }
QComboBox QAbstractItemView::item { min-height: 28px; padding: 5px 8px; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button { width: 20px; border: 0; background: #1b2835; }
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: #29465a; }
QProgressBar:disabled { color: #718398; background: #151d27; border-color: #293645; }
QProgressBar::chunk:disabled { background: #394d62; }

QLabel#CursorReadout {
    color: #c9e6ed;
    background: #182b36;
    border: 1px solid #31566a;
    border-left: 3px solid #55c5d5;
    border-radius: 7px;
    padding: 9px 12px;
    font-size: 9pt;
    font-weight: 650;
}


/* Single measurement graph controls. */
QComboBox#MeasurementGraphSelector {
    color: #eaf7fb;
    background: #192633;
    border: 1px solid #3c6175;
    border-radius: 8px;
    padding: 9px 34px 9px 12px;
    min-height: 22px;
    font-weight: 700;
}
QComboBox#MeasurementGraphSelector:hover {
    background: #203443;
    border-color: #55c5d5;
}
QComboBox#MeasurementGraphSelector:focus {
    border: 1px solid #6bd7e2;
    background: #1b2c39;
}
QPushButton#GraphReset {
    color: #b9dce4;
    background: #1a2b36;
    border: 1px solid #35596b;
    border-radius: 8px;
    padding: 8px 13px;
    min-height: 22px;
    font-weight: 650;
}
QPushButton#GraphReset:hover {
    color: #f0fbff;
    background: #234353;
    border-color: #55c5d5;
}
QPushButton#GraphReset:disabled {
    color: #68798d;
    background: #18212b;
    border-color: #293645;
}


/* Package 25: restrained comparison-mode control states. */
QPushButton#GraphCompare {
    color: #b9c9d9;
    background: #1b2835;
    border: 1px solid #40566d;
    border-radius: 8px;
    padding: 9px 14px;
    font-weight: 700;
}
QPushButton#GraphCompare:hover {
    color: #ffffff;
    background: #263b4e;
    border-color: #5a829b;
}
QPushButton#GraphCompare:checked {
    color: #07151b;
    background: #d6a85b;
    border-color: #f0c77d;
}
QPushButton#GraphCompare:disabled {
    color: #68798d;
    background: #1a222d;
    border-color: #293645;
}
"""
