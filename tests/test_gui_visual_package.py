from pathlib import Path


ROOT = Path(__file__).parents[1]
THEME = ROOT / "src" / "awave_acoustic_optimizer" / "gui" / "theme.py"


def test_secondary_controls_have_consistent_dark_theme_states():
    source = THEME.read_text(encoding="utf-8")
    required = (
        "QGroupBox::title",
        "QRadioButton::indicator:checked",
        "QRadioButton:disabled",
        "QTableWidget::item:hover",
        "QMenu::item:selected",
        "QToolButton:pressed",
        "QMessageBox QLabel",
        "QComboBox QAbstractItemView::item",
        "QSpinBox::up-button:hover",
        "QProgressBar:disabled",
    )
    for selector in required:
        assert selector in source


def test_secondary_control_theme_reuses_existing_graphite_accent_palette():
    source = THEME.read_text(encoding="utf-8")
    assert "#141a22" in source
    assert "#55c5d5" in source
    assert "#28536a" in source
    assert "#68798d" in source
