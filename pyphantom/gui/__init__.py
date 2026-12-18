"""GUI PyPhantom (active) et point d'entree."""


def main(argv=None):
    import sys
    from PySide6.QtWidgets import QApplication
    from .main_window import MainWindow

    args = list(sys.argv if argv is None else [sys.argv[0]] + list(argv))
    app = QApplication(args)
    win = MainWindow()
    win.show()
    return app.exec()
