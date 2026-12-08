"""Desktop application entry point."""
from __future__ import annotations

import sys


def main() -> int:
    try:
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise SystemExit(
            "GUI dependencies are missing. Install with: "
            "python -m pip install -e \".[gui]\""
        ) from exc

    from .main_window import MainWindow
    from .theme import APP_STYLESHEET

    application = QApplication(sys.argv)
    application.setApplicationName("Awave AcousticOptimizer")
    application.setOrganizationName("Awave")
    import pyqtgraph as pg

    application.setFont(QFont("Segoe UI", 10))
    application.setStyleSheet(APP_STYLESHEET)
    pg.setConfigOptions(
        antialias=True,
        background="#101720",
        foreground="#c3d2e1",
        useOpenGL=False,
    )
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
