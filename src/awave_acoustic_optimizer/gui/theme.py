"""Premium graphite dark theme with restrained, functional color accents."""

APP_STYLESHEET = """
* {
    font-family: "Segoe UI";
    font-size: 10pt;
    outline: none;
}
QWidget {
    background: #171a21;
    color: #e8edf5;
    selection-background-color: #315d78;
    selection-color: #ffffff;
}
QMainWindow, QDialog {
    background: #171a21;
}
QFrame#Sidebar {
    background: #11151c;
    border-right: 1px solid #29313d;
}
QLabel#Brand {
    color: #f4f7fb;
    font-size: 21pt;
    font-weight: 800;
    letter-spacing: 2px;
}
QLabel#BrandAccent {
    color: #48c6d9;
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 2px;
}
QLabel#PageTitle {
    color: #f4f7fb;
    font-size: 19pt;
    font-weight: 700;
}
QLabel#ProjectBadge {
    color: #9de4d1;
    background: #18352f;
    border: 1px solid #286454;
    border-radius: 12px;
    padding: 7px 12px;
    font-weight: 600;
}
QLabel#Muted {
    color: #9aa8b9;
}
QLabel#SectionTitle {
    color: #dce8f4;
    font-size: 12pt;
    font-weight: 650;
}
QLabel#Hint {
    color: #a9b7c8;
    background: #1d2732;
    border-left: 3px solid #42b8d0;
    border-radius: 5px;
    padding: 10px 12px;
}
QPushButton {
    color: #e8edf5;
    background: #252e3a;
    border: 1px solid #3a4859;
    border-radius: 7px;
    padding: 9px 14px;
    min-height: 20px;
    font-weight: 550;
}
QPushButton:hover {
    background: #303e4d;
    border-color: #5b829e;
}
QPushButton:pressed {
    background: #1c2631;
}
QPushButton:disabled {
    color: #687789;
    background: #1b222c;
    border-color: #2b3541;
}
QPushButton#Primary {
    color: #07151b;
    background: #55c5d5;
    border: 1px solid #73d9e4;
    font-weight: 750;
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
    color: #aeb9c8;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 11px 13px;
    min-height: 22px;
    font-weight: 600;
}
QPushButton#Navigation:hover {
    color: #f0f7fc;
    background: #202b38;
    border-color: #2c3b4a;
}
QPushButton#Navigation:checked {
    color: #ffffff;
    background: #1d3443;
    border: 1px solid #315c70;
    border-left: 3px solid #4bc4d5;
    padding-left: 11px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextBrowser {
    color: #e8edf5;
    background: #10151c;
    border: 1px solid #354252;
    border-radius: 6px;
    padding: 7px 9px;
    min-height: 20px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus {
    border: 1px solid #4dbdd0;
    background: #131b24;
}
QComboBox::drop-down {
    border: 0;
    width: 25px;
}
QComboBox QAbstractItemView {
    color: #e8edf5;
    background: #1b242f;
    border: 1px solid #405164;
    selection-background-color: #315d78;
}
QTableWidget, QTableView {
    color: #dce4ee;
    background: #111720;
    alternate-background-color: #18212c;
    gridline-color: #293544;
    border: 1px solid #2d3948;
    border-radius: 8px;
    selection-background-color: #294b61;
    selection-color: #ffffff;
}
QHeaderView::section {
    color: #b9c9d9;
    background: #202b38;
    border: 0;
    border-right: 1px solid #344354;
    border-bottom: 1px solid #3b4b5c;
    padding: 9px 8px;
    font-weight: 700;
}
QTableWidget::item {
    padding: 5px;
}
QTableWidget::item:selected {
    background: #294b61;
}
QCheckBox {
    spacing: 8px;
    color: #dce4ee;
}
QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border: 1px solid #53677c;
    border-radius: 4px;
    background: #111720;
}
QCheckBox::indicator:checked {
    background: #49b9cb;
    border-color: #79d8e2;
}
QTabWidget::pane {
    border: 1px solid #303d4c;
    border-radius: 7px;
}
QScrollBar:vertical {
    background: #151b23;
    width: 11px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #3b4c5f;
    min-height: 26px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #55718b;
}
QScrollBar:horizontal {
    background: #151b23;
    height: 11px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background: #3b4c5f;
    min-width: 26px;
    border-radius: 5px;
}
QStatusBar {
    color: #a9b7c8;
    background: #111720;
    border-top: 1px solid #293544;
}
QToolTip {
    color: #f3f7fb;
    background: #263545;
    border: 1px solid #4b667e;
    padding: 6px;
}
"""
QProgressBar {
    color: #e8edf5;
    background: #101720;
    border: 1px solid #354252;
    border-radius: 6px;
    text-align: center;
    font-weight: 650;
    min-height: 18px;
}
QProgressBar::chunk {
    background: #43b9c9;
    border-radius: 5px;
}
