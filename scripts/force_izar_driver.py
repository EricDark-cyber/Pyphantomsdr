#!/usr/bin/env python3
"""Force le driver 'izar' pour les trames Diehl dans radiolab/wmbus.py"""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "radiolab/wmbus.py"
with open(path, "r", encoding="utf-8") as f:
    content = f.read()

old = '''    args = start + ["--format=json", frame.hex().upper(), "MonCompteur", "auto", frame_id(frame),
                    "--key=%s" % k if k else "NOKEY"]'''

new = '''    # Diehl IZAR : forcer le driver izar (meilleur que auto pour PRIOS)
    driver = "izar" if manufacturer_letters(frame) in DIEHL else "auto"
    args = start + ["--format=json", frame.hex().upper(), "MonCompteur", driver, frame_id(frame),
                    "--key=%s" % k if k else "NOKEY"]'''

if old not in content:
    print("Motif non trouvé — déjà appliqué ou code différent")
    sys.exit(1)

content = content.replace(old, new, 1)
with open(path, "w", encoding="utf-8") as f:
    f.write(content)
print("Driver izar forcé pour les trames Diehl dans", path)
