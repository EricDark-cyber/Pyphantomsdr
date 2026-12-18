"""GUI PyPhantom (active) et point d'entree."""


def main(argv=None):
    import sys
    try:
        # Verrouille libusb-1.0.dll / pthreadVC2.dll de l'app (par chemin absolu) AVANT
        # tout chargement eventuel de PothosSDR/uhd, pour eviter au lancement de
        # PyPhantom.exe l'erreur "libusb_set_option introuvable dans ... uhd.dll".
        from .. import device as _devmod
        _devmod.preload_airspy_deps()
    except Exception:
        pass
    from PySide6.QtWidgets import QApplication
    from .main_window import MainWindow

    args = list(sys.argv if argv is None else [sys.argv[0]] + list(argv))
    app = QApplication(args)
    win = MainWindow()
    win.show()
    return app.exec()
