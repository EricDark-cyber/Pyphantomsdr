# -*- mode: python ; coding: utf-8 -*-
# Fabrique PyPhantom.exe : pyinstaller PyPhantom.spec
import glob
import os
from PyInstaller.utils.hooks import collect_all

datas = [(os.path.join("radiolab", "assets"), os.path.join("radiolab", "assets"))]      # pages des cartes
# le décodeur JS8 est adapté de JS8Call (GPL v3) : sa licence accompagne le programme
datas += [(os.path.join("radiolab", "dsp", name), os.path.join("radiolab", "dsp")) for name in ("JS8CALL-COPYING.txt", "JS8CALL-NOTICE.md")]
# réseau de neurones de la réduction de bruit (RNNoise, licence BSD) : ses poids et sa licence
datas += [(os.path.join("radiolab", "dsp", name), os.path.join("radiolab", "dsp")) for name in ("rnnoise_v01.npz", "RNNOISE-COPYING.txt")]
binaries = []
hiddenimports = []
for pkg in ("pyqtgraph", "sounddevice", "PySide6"):
    tmp_ret = collect_all(pkg)
    datas += tmp_ret[0]
    binaries += tmp_ret[1]
    hiddenimports += tmp_ret[2]

# DLL de l'Airspy R2 (pilotées en ctypes), à embarquer à côté de l'exe
for dll in ("airspy.dll", "libusb-1.0.dll", "pthreadVC2.dll", "pthreadVCE2.dll", "libwinpthread-1.dll"):
    if os.path.exists(dll):
        binaries.append((dll, "."))

# Bibliothèques de Microsoft absentes d'un Windows neuf, prises sur ce PC et rangées à côté de Python :
#  - msvcr100.dll (Visual C++ 2010) : pthreadVC2.dll en a besoin ; sans elle, l'exe s'ouvre mais ne trouve pas l'Airspy ;
#  - les autres (Visual C++ 2015-2022) : Python et les modules C++ en ont besoin.  PyInstaller les range dans les
#    sous-dossiers de Qt ; par précaution, une copie est mise à côté de Python.
for name in ("msvcr100.dll", "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
    for folder in (".", os.path.join(os.environ.get("SystemRoot", ""), "System32")):
        if os.path.isfile(os.path.join(folder, name)):
            binaries.append((os.path.join(folder, name), "."))
            break

cpp_modules = {}
for library in ("openacelp_adapter.dll", "libopenacelp_adapter.dll"):
    if os.path.isfile(library):
        cpp_modules.setdefault(library, library)
for folder in (os.path.join("cpp_dsp", "build", "Release"), os.path.join("cpp_dsp", "build")):
    for pattern in ("*.pyd", "openacelp_adapter.dll", "libopenacelp_adapter.dll",
                    "libopenacelp_adapter.so", "openacelp_adapter.so", "libopenacelp_adapter.dylib"):
        for library in glob.glob(os.path.join(folder, pattern)):
            cpp_modules.setdefault(os.path.basename(library), library)
for library in cpp_modules.values():
    binaries.append((library, "."))

a = Analysis(
    ["run_pyphantom.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + [
        "radiolab.dsp", "pyphantom.decoders",
        "radiolab.gui", "radiolab.meshmap", "radiolab.mapwindow", "radiolab.meshdirectory", "radiolab.widgets", "radiolab.radio", "radiolab.wmbus",
        "radiolab.netcontrol", "radiolab.planner", "radiolab.scanner", "radiolab.bandplan",
        "radiolab.cli", "radiolab.audio", "radiolab.sources.airspy", "radiolab.sources.iqfile",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PyPhantom",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="PyPhantom",
)
