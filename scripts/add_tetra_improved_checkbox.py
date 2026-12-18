#!/usr/bin/env python3
"""Ajoute la case « TETRA amélioré » dans radiolab/gui.py"""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "radiolab/gui.py"
with open(path, "r", encoding="utf-8") as f:
    content = f.read()

old = '''        self.tetra_demod = QtWidgets.QCheckBox("Demodulator")
        self.tetra_demod.setChecked(True)
        head.addWidget(self.tetra_demod)
        head.addStretch()'''

new = '''        self.tetra_demod = QtWidgets.QCheckBox("Demodulator")
        self.tetra_demod.setChecked(True)
        head.addWidget(self.tetra_demod)
        self.tetra_improved = QtWidgets.QCheckBox("TETRA amélioré")
        self.tetra_improved.setToolTip("Utilise le décodeur amélioré (séquences exactes, AFC, soft Viterbi)")
        self.tetra_improved.setChecked(False)
        head.addWidget(self.tetra_improved)
        head.addStretch()'''

if old not in content:
    print("Motif non trouvé — déjà appliqué ou code différent")
    sys.exit(1)

content = content.replace(old, new, 1)
with open(path, "w", encoding="utf-8") as f:
    f.write(content)
print("Case « TETRA amélioré » ajoutée dans", path)
