"""Graphite dark theme for the optional Windows desktop interface."""

APP_STYLESHEET = """
QWidget {
    background: #171a1f;
    color: #e6e9ee;
    font-family: "Segoe UI";
    font-size: 10pt;
}
QMainWindow, QDialog {
    background: #171a1f;
}
QFrame#Sidebar {
    background: #20252c;
    border-right: 1px solid #343b45;
}
QLabel#PageTitle {
    font-size: 17pt;
    font-weight: 600;
    color: #f3f5f7;
}
QLabel#Muted {
    color: #9aa4b2;
}
QPushButton {
    background: #2a313a;
    border: 1px solid #3b4652;
    border-radius: 6px;
    padding: 8px 12px;
}
QPushButton:hover {
    background: #343e49;
    border-color: #687889;
}
QPushButton:pressed {
    background: #20262d;
}
QPushButton:disabled {
    color: #69727e;
    background: #22272e;
}
QPushButton#Primary {
    background: #38586a;
    border-color: #4b758c;
    font-weight: 600;
}
QPushButton#Primary:hover {
    background: #426a80;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextBrowser {
    background: #111419;
    border: 1px solid #39424d;
    border-radius: 5px;
    padding: 5px 7px;
    selection-background-color: #426a80;
}
QTableWidget, QTableView {
    background: #111419;
    alternate-background-color: #1b2027;
    gridline-color: #303944;
    border: 1px solid #343d47;
    border-radius: 6px;
}
QHeaderView::section {
    background: #252c34;
    color: #cbd2da;
    border: 0;
    border-right: 1px solid #3a434e;
    border-bottom: 1px solid #3a434e;
    padding: 7px;
    font-weight: 600;
}
QTableWidget::item:selected {
    background: #344d5c;
}
QCheckBox {
    spacing: 7px;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
}
QTabWidget::pane {
    border: 1px solid #343d47;
}
QScrollBar:vertical {
    background: #171a1f;
    width: 11px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #46515e;
    min-height: 24px;
    border-radius: 5px;
}
QStatusBar {
    background: #20252c;
    color: #9aa4b2;
}
"""
