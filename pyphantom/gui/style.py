"""Feuille de style sombre de PyPhantom, inspirée de l'interface web d'OpenWebRX
(fond quasi noir, accents cyan, panneaux latéraux à onglets, grande waterfall).

Module volontairement sans Qt (juste une chaîne QSS) : testable en CI.
"""

OPENWEBRX_QSS = """
QMainWindow, QDialog, QFrame { background: #0b0e14; color: #c9d1d9; }
QWidget { background: #0b0e14; color: #c9d1d9; font-size: 12px; }
QFrame#topbar { background: #11151f; border-bottom: 1px solid #1f2733; }
QLabel#apptitle { color: #17a2b8; font-size: 15px; font-weight: bold; padding-right: 8px; }
QPushButton {
    background: #1a2230; border: 1px solid #2a3547; border-radius: 4px;
    padding: 4px 10px; color: #c9d1d9;
}
QPushButton:hover { background: #232d40; }
QPushButton:checked { background: #0e4d64; border-color: #17a2b8; color: #ffffff; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background: #131926; border: 1px solid #2a3547; color: #c9d1d9; padding: 2px;
}
QListWidget, QPlainTextEdit, QTextEdit {
    background: #0d1117; border: 1px solid #1f2733; color: #c9d1d9;
}
QTabWidget::pane { border: 1px solid #1f2733; background: #0b0e14; }
QTabBar::tab {
    background: #131926; color: #8b98a9; padding: 6px 12px;
    border: 1px solid #1f2733; border-bottom: none;
}
QTabBar::tab:selected { background: #0b0e14; color: #4af; }
QTabBar::tab:hover { color: #c9d1d9; }
QSlider::groove:horizontal { background: #1f2733; height: 6px; border-radius: 3px; }
QSlider::handle:horizontal { background: #17a2b8; width: 12px; margin: -4px 0; border-radius: 6px; }
QCheckBox { color: #c9d1d9; spacing: 5px; }
QLabel { color: #c9d1d9; }
QLCDNumber { background: #000000; color: #33ff66; border: 1px solid #1f2733; border-radius: 4px; }
QProgressBar { background: #131926; border: 1px solid #1f2733; text-align: center; }
QProgressBar::chunk { background: #17a2b8; }
QStatusBar { background: #11151f; color: #8b98a9; border-top: 1px solid #1f2733; }
QDockWidget { color: #c9d1d9; titlebar-close-icon: none; }
QDockWidget::title { background: #11151f; padding: 4px; }
QMenuBar { background: #11151f; color: #c9d1d9; }
QMenu { background: #11151f; color: #c9d1d9; border: 1px solid #1f2733; }
QMenu::item:selected { background: #0e4d64; }
QToolTip { background: #131926; color: #c9d1d9; border: 1px solid #2a3547; }
"""


def apply_openwebrx_style(app) -> None:
    """Applique le thème sombre OpenWebRX à l'application Qt."""
    app.setStyleSheet(OPENWEBRX_QSS)
