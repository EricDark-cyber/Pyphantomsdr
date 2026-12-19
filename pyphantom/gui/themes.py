"""Thèmes de couleur spectre / waterfall, inspirés des profils OpenWebRX
(Default, Gray, Nuit...). Module volontairement sans Qt : testable en CI.

Chaque thème : fond, couleur de la courbe de spectre, et dégradé (stops RGB)
pour la LUT du waterfall.
"""
from __future__ import annotations

import numpy as np

THEMES = {
    "Default": {
        "bg": "k",
        "pen": "#4af",
        "stops": [(0, 0, 0), (0, 0, 90), (0, 110, 170), (70, 210, 255), (255, 255, 255)],
    },
    "Gris": {
        "bg": "#101010",
        "pen": "#bbbbbb",
        "stops": [(0, 0, 0), (255, 255, 255)],
    },
    "Nuit": {
        "bg": "#000010",
        "pen": "#77aaff",
        "stops": [(0, 0, 0), (0, 0, 70), (0, 60, 150), (0, 140, 230), (190, 240, 255)],
    },
    "Vert": {
        "bg": "#001000",
        "pen": "#7dff8a",
        "stops": [(0, 0, 0), (0, 60, 0), (0, 150, 40), (120, 255, 140), (240, 255, 240)],
    },
    "Ambre": {
        "bg": "#100800",
        "pen": "#ffb347",
        "stops": [(0, 0, 0), (90, 40, 0), (170, 90, 0), (255, 180, 60), (255, 240, 200)],
    },
}


def theme_names() -> list:
    return list(THEMES)


def make_lut(stops, n: int = 256) -> np.ndarray:
    """Dégradé stops = [(r,g,b), ...] (0..255) -> LUT (n, 3) uint8 pour
    QImage/pyqtgraph ImageItem.setLookupTable."""
    stops = np.asarray(stops, dtype=np.float64)
    if stops.ndim != 2 or stops.shape[1] != 3 or len(stops) < 2:
        raise ValueError("stops: liste d'au moins 2 triplets (r,g,b)")
    xs = np.linspace(0.0, 1.0, len(stops))
    t = np.linspace(0.0, 1.0, int(n))
    lut = np.stack([np.interp(t, xs, stops[:, c]) for c in range(3)], axis=1)
    return np.clip(lut, 0, 255).astype(np.uint8)


def theme_lut(name: str, n: int = 256) -> np.ndarray:
    return make_lut(THEMES[name]["stops"], n)
