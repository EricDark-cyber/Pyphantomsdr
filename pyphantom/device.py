"""Sources SDR : Airspy R2 natif (airspy.dll embarquee), SoapySDR (PothosSDR, optionnel,
uniquement sur demande explicite) ou fichier IQ .cf32.

IMPORTANT (Windows) : on n'importe JAMAIS SoapySDR/PothosSDR au demarrage et on ne
modifie JAMAIS le PATH global. Charger SoapySDR fait entrer uhd.dll de PothosSDR dans le
processus ; si le dossier bin de PothosSDR est aussi dans le PATH, cela entre en conflit
avec libusb-1.0.dll (erreur au lancement de PyPhantom.exe : \u00ab point d'entree
libusb_set_option introuvable dans ... uhd.dll \u00bb). Les DLL de l'Airspy
(libusb-1.0.dll, pthreadVC2.dll...) sont donc chargees EN PREMIER, par chemin absolu,
pour verrouiller ces noms de DLL dans le processus avant tout chargement PothosSDR.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time

import numpy as np

POTHOS_ROOTS = (r"C:\Program Files\PothosSDR", r"C:\Program Files (x86)\PothosSDR")

# DLL de l'Airspy R2 embarquees a cote de l'exe (ou dans _internal pour PyInstaller)
AIRSPY_DEP_DLL_NAMES = ("libusb-1.0.dll", "pthreadVC2.dll", "pthreadVCE2.dll", "libwinpthread-1.dll")
AIRSPY_RATES = [2_500_000, 10_000_000]


def _app_dirs() -> list:
    """Dossiers ou chercher airspy.dll et ses dependances (exe, _internal PyInstaller, depot)."""
    dirs = []
    meipass = getattr(sys, "_MEIPASS", None)          # PyInstaller : dossier _internal
    if meipass:
        dirs.append(meipass)
    try:
        dirs.append(os.path.dirname(os.path.abspath(sys.argv[0] or ".")))
    except Exception:
        pass
    try:
        dirs.append(os.path.dirname(os.path.abspath(sys.executable)))
    except Exception:
        pass
    dirs.append(os.getcwd())
    dirs.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du depot
    out, seen = [], set()
    for d in dirs:
        if d and d not in seen and os.path.isdir(d):
            seen.add(d)
            out.append(d)
    return out


def preload_airspy_deps() -> list:
    """Charge libusb-1.0.dll / pthread... par CHEMIN ABSOLU (d'abord ceux de l'app) pour
    que ces noms de DLL soient deja lies a nos copies dans le processus, avant tout
    chargement eventuel de PothosSDR/uhd. Retourne la liste des DLL chargees."""
    loaded = []
    if sys.platform != "win32":
        return loaded
    for d in _app_dirs():
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
        for name in AIRSPY_DEP_DLL_NAMES:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                try:
                    ctypes.CDLL(p)                     # chemin absolu -> dependances resolues depuis d
                    loaded.append(p)
                except OSError:
                    pass
    return loaded


def airspy_available(dll_path=None) -> bool:
    """True si la bibliotheque airspy.dll est chargeable (le dongle lui-meme peut etre absent)."""
    try:
        from radiolab.sources.airspy import load_library
        preload_airspy_deps()
        load_library(dll_path)
        return True
    except Exception:
        return False


def _try_pothos_paths() -> None:
    # NE PAS prependre le dossier bin de PothosSDR au PATH global : cela laisserait
    # uhd.dll / libusb-1.0.dll de PothosSDR entrer en conflit avec celles de l'Airspy
    # (erreur "libusb_set_option introuvable dans uhd.dll" au lancement de l'exe).
    # On se contente d'ajouter le dossier via add_dll_directory, et uniquement quand
    # l'utilisateur demande explicitement la liste des recepteurs SoapySDR.
    for root in POTHOS_ROOTS:
        bin_dir = os.path.join(root, "bin")
        if not os.path.isdir(bin_dir):
            continue
        try:
            os.add_dll_directory(bin_dir)
        except Exception:
            pass
        lib = os.path.join(root, "lib")
        if os.path.isdir(lib):
            for name in os.listdir(lib):
                if name.startswith("python3"):
                    sp = os.path.join(lib, name, "site-packages")
                    if os.path.isdir(sp) and sp not in sys.path:
                        sys.path.insert(0, sp)


def import_soapy():
    """Importe SoapySDR (PothosSDR). A n'appeler qu'a la demande explicite de l'utilisateur."""
    _try_pothos_paths()
    try:
        import SoapySDR

        return SoapySDR
    except Exception as exc:
        raise RuntimeError(
            "Module SoapySDR introuvable. Pour d'autres recepteurs que l'Airspy R2, installez "
            "PothosSDR (https://downloads.pothosware.com/) dans C:\\Program Files\\PothosSDR, "
            "voir README.md. L'Airspy R2, lui, marche sans PothosSDR (airspy.dll embarquee)."
        ) from exc


def _kwargs_dict(d) -> dict:
    try:
        return {k: d[k] for k in d.keys()}
    except Exception:
        try:
            return dict(d)
        except Exception:
            return {}


def list_devices() -> list[dict]:
    SoapySDR = import_soapy()
    out = []
    for d in SoapySDR.Device.enumerate():
        args = _kwargs_dict(d)
        label = args.get("driver", "?")
        for key in ("label", "serial", "product"):
            if args.get(key):
                label = f"{label}: {args[key]}"
                break
        out.append({"label": label, "args": args})
    return out


class SdrDevice:
    def __init__(self, args: dict):
        SoapySDR = import_soapy()
        self.SoapySDR = SoapySDR
        self.dev = SoapySDR.Device(args)
        self.driver = str(args.get("driver", ""))
        self.stream = None
        self.center_freq = 100_000_000.0
        self.sample_rate = 1_000_000.0
        self.lo_offset = 0.0
        self._gain_range = None

    def supported_sample_rates(self, presets: list[float]) -> list[float]:
        try:
            rng = self.dev.getSampleRateRange(self.SoapySDR.SOAPY_SDR_RX, 0)
            lo, hi = float(rng.minimum()), float(rng.maximum())
            rates = [float(r) for r in presets if lo - 1 <= r <= hi + 1]
            if rates:
                return rates
        except Exception:
            pass
        return [float(r) for r in presets]

    def list_gain_elements(self) -> list[str]:
        try:
            return list(self.dev.listGains(self.SoapySDR.SOAPY_SDR_RX, 0))
        except Exception:
            return []

    def set_gain_fraction(self, frac: float) -> None:
        frac = float(min(max(frac, 0.0), 1.0))
        RX = self.SoapySDR.SOAPY_SDR_RX
        elements = self.list_gain_elements()
        try:
            if elements:
                for el in elements:
                    r = self.dev.getGainRange(RX, 0, el)
                    self.dev.setGain(RX, 0, el, float(r.start()) + frac * (float(r.stop()) - float(r.start())))
            else:
                r = self.dev.getGainRange(RX, 0)
                self.dev.setGain(RX, 0, float(r.start()) + frac * (float(r.stop()) - float(r.start())))
        except Exception:
            pass

    def set_bias_tee(self, on: bool) -> bool:
        try:
            self.dev.writeSetting("bias_tee", "true" if on else "false")
            return True
        except Exception:
            return False

    def set_gain_mode(self, mode: str) -> bool:
        RX = self.SoapySDR.SOAPY_SDR_RX
        try:
            if mode == "linearity":
                self.dev.writeSetting("linearity", "true")
                self.dev.writeSetting("sensitivity", "false")
            elif mode == "sensitivity":
                self.dev.writeSetting("sensitivity", "true")
                self.dev.writeSetting("linearity", "false")
            return True
        except Exception:
            return False

    def supports_bias_tee(self) -> bool:
        try:
            return "airspy" in self.driver or "hackrf" in self.driver
        except Exception:
            return False

    def gain_range(self) -> tuple[float, float]:
        if self._gain_range is None:
            try:
                r = self.dev.getGainRange(self.SoapySDR.SOAPY_SDR_RX, 0)
                self._gain_range = (float(r.start()), float(r.stop()))
            except Exception:
                self._gain_range = (0.0, 50.0)
        return self._gain_range

    def setup(self, sample_rate: float, center_freq: float, gain: float | None = None) -> None:
        RX = self.SoapySDR.SOAPY_SDR_RX
        self.dev.setSampleRate(RX, 0, float(sample_rate))
        self.dev.setFrequency(RX, 0, float(center_freq) + self.lo_offset)
        if gain is not None:
            self.set_gain_fraction(gain)
        self.sample_rate = float(self.dev.getSampleRate(RX, 0))
        self.center_freq = float(center_freq)
        self.stream = self.dev.setupStream(RX, "CF32")
        self.dev.activateStream(self.stream)

    def set_center_freq(self, freq: float) -> None:
        self.dev.setFrequency(self.SoapySDR.SOAPY_SDR_RX, 0, float(freq) + self.lo_offset)
        self.center_freq = float(freq)

    def set_gain(self, gain: float) -> None:
        lo, hi = self.gain_range()
        self.set_gain_fraction((float(gain) - lo) / max(hi - lo, 1e-9))

    def set_agc(self, on: bool) -> None:
        try:
            self.dev.setGainMode(self.SoapySDR.SOAPY_SDR_RX, 0, bool(on))
        except Exception:
            pass

    def read(self, n: int) -> np.ndarray:
        buf = np.empty(n, dtype=np.complex64)
        total = 0
        deadline = time.monotonic() + 2.0
        while total < n and time.monotonic() < deadline:
            res = self.dev.readStream(self.stream, [buf[total:]], n - total, 1_000_000)
            sr = res[0] if isinstance(res, tuple) else int(getattr(res, "ret", 0))
            if sr <= 0:
                time.sleep(0.002)
                continue
            total += sr
        return buf[:total]

    def close(self) -> None:
        try:
            if self.stream is not None:
                self.dev.deactivateStream(self.stream)
                self.dev.closeStream(self.stream)
                self.stream = None
        except Exception:
            pass


class AirspyDevice:
    """Airspy R2 pilote en natif (radiolab.sources.airspy, airspy.dll embarquee), avec la
    meme interface "pull" read(n) que SdrDevice / IqFileSource, pour le thread SdrWorker."""

    kind = "airspy"

    def __init__(self, dll_path=None):
        import collections
        import threading

        from radiolab.sources.airspy import AirspySource

        preload_airspy_deps()
        self._src = AirspySource(dll_path)
        self.driver = "airspy"
        self.lo_offset = 0.0                       # SpyVerter : +120 MHz ajoutes a la frequence affichee
        self.center_freq = 100_000_000.0
        self.sample_rate = float(self._src.sample_rate or AIRSPY_RATES[0])
        self._gain_mode = "linearity"
        self._gain_frac = 0.5
        self._agc = False
        self._buf = collections.deque(maxlen=64)    # borne la RAM si le DSP prend du retard (~300-600 ms)
        self._rem = np.empty(0, dtype=np.complex64)  # surplus de la lecture precedente (jamais perdu)
        self.dropped_blocks = 0
        self._cv = threading.Condition()
        self._closed = False
        self._started = False
        # NE PAS demarrer la reception ici : airspy_set_samplerate est interdit pendant
        # le streaming ("arreter la reception avant de changer le debit") -> on demarre
        # dans setup(), APRES avoir regle debit / frequence / gain.

    def _on_block(self, blk) -> None:
        arr = np.array(blk, dtype=np.complex64, copy=True)   # copie HORS du verrou (ne bloque pas le thread C de libairspy)
        with self._cv:
            if len(self._buf) == self._buf.maxlen:
                self.dropped_blocks += 1
            self._buf.append(arr)
            self._cv.notify_all()

    def supported_sample_rates(self, presets) -> list:
        rates = [float(r) for r in (getattr(self._src, "sample_rates", None) or AIRSPY_RATES)]
        ok = [float(p) for p in presets if any(abs(float(p) - r) <= 1.0 for r in rates)]
        return ok or [float(p) for p in presets]

    def list_gain_elements(self) -> list:
        return []

    def gain_range(self) -> tuple:
        return (0.0, 21.0)

    def set_gain_fraction(self, frac: float) -> None:
        self._gain_frac = float(min(max(frac, 0.0), 1.0))
        self._src.set_gain(self._gain_frac * 21.0, mode=self._gain_mode)

    def set_gain(self, gain: float) -> None:
        self.set_gain_fraction(float(gain) / 21.0)

    def set_agc(self, on: bool) -> None:
        self._agc = bool(on)                       # l'Airspy R2 n'a pas d'AGC materiel

    def set_gain_mode(self, mode: str) -> bool:
        if mode in ("linearity", "sensitivity"):
            self._gain_mode = mode
            self.set_gain_fraction(self._gain_frac)   # re-applique le gain au materiel tout de suite
        return True

    def set_bias_tee(self, on: bool) -> bool:
        try:
            self._src.set_bias_tee(bool(on))
            return True
        except Exception:
            return False

    def supports_bias_tee(self) -> bool:
        return True

    def setup(self, sample_rate: float, center_freq: float, gain=None) -> None:
        if self._started:
            self._src.stop()                        # changement de debit = stop RX d'abord
            self._started = False
        self._src.set_sample_rate(float(sample_rate))
        self.sample_rate = float(self._src.sample_rate)
        self.set_center_freq(center_freq)
        if gain is not None:
            self.set_gain_fraction(gain)
        if not self._started:
            self._src.start(self._on_block)         # reception demarree apres le reglage
            self._started = True

    def set_center_freq(self, freq: float) -> None:
        self._src.set_center(float(freq) + self.lo_offset)
        self.center_freq = float(freq)

    def read(self, n: int) -> np.ndarray:
        # Ramasse les blocs USB jusqu'a avoir n echantillons ; le SURPLUS est conserve
        # dans self._rem pour l'appel suivant (aucun echantillon n'est perdu).
        chunks = []
        if len(self._rem) and not self._closed:
            chunks.append(self._rem)
            self._rem = np.empty(0, dtype=np.complex64)
        got = sum(len(c) for c in chunks)
        deadline = time.monotonic() + 2.0
        while got < n and not self._closed and time.monotonic() < deadline:
            with self._cv:
                if not self._buf:
                    self._cv.wait(min(0.05, max(deadline - time.monotonic(), 0.0)))
                if not self._buf:
                    break
                blk = self._buf.popleft()
            chunks.append(blk)                       # concatenation HORS du verrou
            got += len(blk)
        if not chunks:
            return np.empty(0, dtype=np.complex64)
        out = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        if len(out) > n:
            self._rem = out[n:]
            return out[:n]
        return out

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        try:
            self._src.close()
        except Exception:
            pass


class IqFileSource:
    def __init__(self, path: str, sample_rate: float, loop: bool = True, center_freq: float = 100_000_000.0):
        self.path = path
        self.sample_rate = float(sample_rate)
        self.record_center = float(center_freq)
        self.center_freq = float(center_freq)
        self.loop = loop
        self._f = open(path, "rb")
        self._mix_n = 0
        import os

        self._size = os.fstat(self._f.fileno()).st_size
        self._pos = 0

    def set_center_freq(self, freq: float) -> None:
        self.center_freq = float(freq)

    def set_gain(self, gain: float) -> None:
        pass

    def set_agc(self, on: bool) -> None:
        pass

    def gain_range(self) -> tuple[float, float]:
        return (0.0, 0.0)

    def read(self, n: int) -> np.ndarray:
        want = n * 8
        buf = bytearray()
        while len(buf) < want:
            chunk = self._f.read(want - len(buf))
            if not chunk:
                if not self.loop or self._size == 0:
                    break
                self._f.seek(0)
                self._pos = 0
                continue
            buf += chunk
        arr = np.frombuffer(bytes(buf[: (len(buf) // 8) * 8]), dtype=np.complex64).copy()
        offset = self.center_freq - self.record_center
        if offset != 0.0 and len(arr):
            n = self._mix_n + np.arange(len(arr), dtype=np.float64)
            arr = (arr * np.exp(-2j * np.pi * offset * n / self.sample_rate)).astype(np.complex64)
            self._mix_n = n[-1] + 1.0
        time.sleep(len(arr) / self.sample_rate)
        return arr

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass
