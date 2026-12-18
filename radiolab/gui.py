"""Shim de compatibilite : l'ancienne GUI RadioLab est desactivee ici.

Utiliser `python -m pyphantom` (pyphantom.gui) pour l'interface active.
"""


def main(argv=None):
    from pyphantom.gui import main as pyphantom_main
    return pyphantom_main(argv)
