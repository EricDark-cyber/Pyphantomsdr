"""
Hybrid wrapper: uses C++ implementations if available, falls back to Python.

Usage:
    from cpp_dsp.python_wrapper import PolyDDC, LDPCDecoder, TetraDemod

    # Drop-in replacements for radiolab.dsp modules
    ddc = PolyDDC(fs_in=2_500_000, decim=10, pass_hz=100_000)
    ldpc = LDPCDecoder()
    tetra = TetraDemod(fs=250_000)
"""
import collections
import os
import sys
import time

import numpy as np

# Try to import the C++ extensions
_CPP_PATH = os.path.join(os.path.dirname(__file__), "build")
if _CPP_PATH not in sys.path:
    sys.path.insert(0, _CPP_PATH)

_HAVE_POLY = False
_HAVE_LDPC = False
_HAVE_TETRA = False
_HAVE_ADSB = False
_HAVE_AIS = False
_HAVE_PACKET = False
_HAVE_ACARS = False
_HAVE_WSPR = False
_HAVE_AUDIOFX = False

try:
    import sdr_dsp_poly as _poly_cpp
    _HAVE_POLY = True
except ImportError:
    pass

try:
    import sdr_dsp_ldpc as _ldpc_cpp
    _HAVE_LDPC = True
except ImportError:
    pass

try:
    import sdr_dsp_tetra as _tetra_cpp
    _HAVE_TETRA = True
except ImportError:
    pass

try:
    import sdr_dsp_adsb as _adsb_cpp
    _HAVE_ADSB = True
except ImportError:
    pass

try:
    import sdr_dsp_ais as _ais_cpp
    _HAVE_AIS = True
except ImportError:
    pass

try:
    import sdr_dsp_packet as _packet_cpp
    _HAVE_PACKET = True
except ImportError:
    pass

try:
    import sdr_dsp_acars as _acars_cpp
    _HAVE_ACARS = True
except ImportError:
    pass

try:
    import sdr_dsp_wspr as _wspr_cpp
    _HAVE_WSPR = True
except ImportError:
    pass

try:
    import sdr_dsp_audiofx as _audiofx_cpp
    _HAVE_AUDIOFX = True
except ImportError:
    pass


# ============================================================================
# PolyDDC
# ============================================================================
if _HAVE_POLY:
    PolyDDC = _poly_cpp.PolyDDC
else:
    from radiolab.dsp.filters import PolyDDC as _PyPolyDDC

    class PolyDDC(_PyPolyDDC):
        """Python fallback with compatible interface."""
        def __init__(self, fs_in, decim, pass_hz):
            super().__init__(fs_in, decim, pass_hz)

        def process(self, x):
            if x.dtype != np.complex64:
                x = x.astype(np.complex64)
            return super().process(x)


# ============================================================================
# LDPC Decoder
# ============================================================================
if _HAVE_LDPC:
    LDPCDecoder = _ldpc_cpp.LDPCDecoder
else:
    from radiolab.dsp.ft8_ldpc import LDPCDecoder as _PyLDPCDecoder

    class LDPCDecoder(_PyLDPCDecoder):
        """Python fallback with compatible interface."""
        def decode(self, llr, iters=30):
            llr = np.atleast_2d(np.asarray(llr, dtype=np.float64))
            return super().decode(llr, iters)

        def decode_single(self, llr, iters=100):
            llr = np.asarray(llr, dtype=np.float64).flatten()
            result = super().decode(llr[None, :], iters)
            if result[0][0]:
                return result[1][0]
            return np.array([])


# ============================================================================
# TETRA Demodulator
# ============================================================================
if _HAVE_TETRA:
    TetraDemod = _tetra_cpp.TetraDemod
else:
    from radiolab.dsp.tetra import TetraDecoder as _PyTetraDecoder

    class TetraDemod:
        """Python fallback wrapping TetraDecoder."""
        def __init__(self, fs, bits_cb=None, status_cb=None):
            self._dec = _PyTetraDecoder(fs, callback=status_cb)
            self._bits_cb = bits_cb
            if bits_cb:
                self._dec._bits = lambda b: (self._bits_cb(b), self._dec._on_bits(b))[1]

        def process(self, z):
            if z.dtype != np.complex64:
                z = z.astype(np.complex64)
            # Convert interleaved to complex if needed
            if z.ndim == 1 and len(z) % 2 == 0 and z.dtype == np.float32:
                z = z[0::2] + 1j * z[1::2]
            self._dec.process(z)

        def reset(self):
            self._dec = _PyTetraDecoder(self._dec.fs, callback=None)

        @property
        def locked(self):
            return self._dec.locked

        @property
        def quality(self):
            return self._dec.quality

        @property
        def freq_error_hz(self):
            return self._dec.freq_error_hz

        def status(self):
            return self._dec.status()

        def get_last_burst(self):
            return self._dec.get_ts_bits()


# ============================================================================
# ADS-B / Mode S
# ============================================================================
class ADSBDecoder:
    """Compatible facade for the Python and C++ ADS-B decoders."""

    def __init__(self, fs, emit=None):
        self.emit = emit
        self._out = collections.deque(maxlen=2000)
        if _HAVE_ADSB:
            self._impl = _adsb_cpp.ADSBDecoder(fs)
            self._cpp = True
        else:
            from radiolab.dsp.adsb import ADSBDecoder as PyADSBDecoder
            self._impl = PyADSBDecoder(fs, emit)
            self._cpp = False

    def start(self):
        # The C++ implementation is synchronous; feed() preserves the GUI API.
        return None

    def stop(self):
        return None

    def process_iq(self, iq, t=None):
        if self._cpp:
            messages = self._impl.process_iq(
                np.asarray(iq, dtype=np.complex64), time.monotonic() if t is None else t)
        else:
            messages = self._impl.process_iq(iq, t=time.monotonic() if t is None else t)
        for message in messages:
            self._out.append(message)
            if self.emit is not None:
                self.emit(message)
        return messages

    def feed(self, iq):
        self.process_iq(iq)

    def take(self):
        out = list(self._out)
        self._out.clear()
        return out

    @property
    def aircraft(self):
        if self._cpp:
            return self._impl.aircraft()
        return self._impl.aircraft

    def status(self):
        if self._cpp:
            return ("ADS-B : %d message(s) valides (dont %d réparés d'un bit), "
                    "%d rejeté(s), %d avion(s)" %
                    (self._impl.count, self._impl.corrected, self._impl.rejected,
                     len(self._impl.aircraft())))
        return self._impl.status()


if not _HAVE_ADSB:
    # Preserve the original threaded Python implementation when C++ is unavailable.
    from radiolab.dsp.adsb import ADSBDecoder


# ============================================================================
# AIS
# ============================================================================
class AISDecoder:
    def __init__(self, fs, emit=None):
        self.emit = emit
        self._shared_vessels = None
        if _HAVE_AIS:
            self._impl = _ais_cpp.AISDecoder(fs)
            self._cpp = True
        else:
            from radiolab.dsp.ais import AISDecoder as PyAISDecoder
            self._impl = PyAISDecoder(fs, emit)
            self._cpp = False

    def process(self, signal):
        if not self._cpp:
            return self._impl.process(signal)
        messages = self._impl.process(np.asarray(signal, dtype=np.float32))
        for message in messages:
            if self.emit is not None:
                self.emit(message)
        if self._shared_vessels is not None:
            self._shared_vessels.update(self._impl.vessels())
        return messages

    @property
    def vessels(self):
        if self._cpp:
            return self._shared_vessels if self._shared_vessels is not None else self._impl.vessels()
        return self._impl.vessels

    @vessels.setter
    def vessels(self, value):
        if self._cpp:
            self._shared_vessels = value
        else:
            self._impl.vessels = value

    @property
    def count(self):
        return self._impl.count

    def status(self):
        if not self._cpp:
            return self._impl.status()
        if not self._impl.ok:
            return "AIS : débit trop faible (il faut au moins 28,8 kHz)"
        return "AIS : %d message(s), %d navire(s)" % (self._impl.count, len(self._impl.vessels()))


if not _HAVE_AIS:
    from radiolab.dsp.ais import AISDecoder


# ============================================================================
# ACARS
# ============================================================================
class ACARSDecoder:
    def __init__(self, fs=48000, emit=None):
        self.emit = emit
        if _HAVE_ACARS:
            self._impl = _acars_cpp.ACARSDecoder(fs)
            self._cpp = True
        else:
            from radiolab.dsp.acars import ACARSDecoder as PyACARSDecoder
            self._impl = PyACARSDecoder(fs, emit)
            self._cpp = False

    def process(self, audio):
        if not self._cpp:
            return self._impl.process(audio)
        messages = self._impl.process(np.asarray(audio, dtype=np.float32))
        for message in messages:
            if self.emit is not None:
                self.emit(message)
        return messages

    @property
    def count(self):
        return self._impl.count

    @property
    def rejected(self):
        return self._impl.rejected

    @property
    def unverified(self):
        return self._impl.unverified

    @property
    def show_unverified(self):
        return self._impl.show_unverified if not self._cpp else False

    @show_unverified.setter
    def show_unverified(self, enabled):
        if self._cpp:
            self._impl.set_show_unverified(bool(enabled))
        else:
            self._impl.show_unverified = bool(enabled)

    def status(self):
        if not self._cpp:
            return self._impl.status()
        return "ACARS : %d message(s), %d trame(s) au contrôle faux" % (
            self._impl.count, self._impl.unverified)


if not _HAVE_ACARS:
    from radiolab.dsp.acars import ACARSDecoder


# ============================================================================
# APRS / packet
# ============================================================================
class AFSKDecoder:
    def __init__(self, fs, baud=1200.0, f_mark=1200.0, f_space=2200.0, emit=None):
        self.emit = emit
        self._stations_cache = None
        if _HAVE_PACKET:
            self._impl = _packet_cpp.PacketDecoder(fs, baud, f_mark, f_space)
            self._cpp = True
        else:
            from radiolab.dsp.packet import AFSKDecoder as PyAFSKDecoder
            self._impl = PyAFSKDecoder(fs, baud, f_mark, f_space, emit)
            self._cpp = False

    def process(self, audio):
        if not self._cpp:
            return self._impl.process(audio)
        messages = self._impl.process(np.asarray(audio, dtype=np.float64))
        for text in messages:
            if self.emit is not None:
                self.emit(text + "\n")
        return []

    @property
    def stations(self):
        if not self._cpp:
            return self._impl.stations
        current = self._impl.stations()
        if self._stations_cache is None:
            self._stations_cache = {}
        for call, position in current.items():
            self._stations_cache[call] = dict(position, call=call)
        return self._stations_cache

    @property
    def frames(self):
        return self._impl.frames


if not _HAVE_PACKET:
    from radiolab.dsp.packet import AFSKDecoder


# ============================================================================
# WSPR
# ============================================================================
from radiolab.dsp.wspr import WSPRDecoder as _PyWSPRDecoder


class WSPRDecoder(_PyWSPRDecoder):
    def __init__(self, fs, callback=None, clock=None):
        self.callback = callback
        self.clock = clock or time.time
        self._threaded = True
        if _HAVE_WSPR:
            self._impl = _wspr_cpp.WSPRDecoder(fs)
            self._cpp = True
        else:
            self._impl = _PyWSPRDecoder(fs, callback, clock)
            self._cpp = False

    def process(self, audio):
        if not self._cpp:
            return self._impl.process(audio)
        x = np.asarray(audio, dtype=np.float32).flatten()
        lines = self._impl.process(x, float(self.clock()))
        out = []
        for line in lines:
            out.append(line)
            if self.callback is not None:
                self.callback(line + "\n")
        return out

    @property
    def threaded(self):
        if self._cpp:
            return self._threaded
        return self._impl.threaded

    @threaded.setter
    def threaded(self, value):
        self._threaded = bool(value)
        if not self._cpp:
            self._impl.threaded = bool(value)

    @property
    def decodes(self):
        return self._impl.decodes

    @property
    def messages(self):
        return self._impl.messages

    @property
    def fs_d(self):
        return self._impl.fs_d

    def status(self):
        return self._impl.status()


if not _HAVE_WSPR:
    from radiolab.dsp.wspr import WSPRDecoder


# ============================================================================
# Audio filters and noise reduction
# ============================================================================
if _HAVE_AUDIOFX:
    class AudioFX:
        def __init__(self, fs, sharp=True):
            self._impl = _audiofx_cpp.AudioFX(fs, sharp)

        @property
        def active(self):
            return self._impl.active

        def configure(self, notches=(), bass_db=0.0, treble_db=0.0):
            self._impl.configure(list(notches), bass_db, treble_db)

        def process(self, x):
            if not self._impl.active:
                return x
            return self._impl.process(np.asarray(x, dtype=np.float32))

    class Contour:
        def __init__(self, fs):
            self._impl = _audiofx_cpp.Contour(fs)

        @property
        def enabled(self):
            return self._impl.enabled

        def configure(self, enabled, freq=1500.0, gain_db=0.0, width_hz=800.0):
            self._impl.configure(enabled, freq, gain_db, width_hz)

        def process(self, x):
            if not self._impl.enabled:
                return x
            return self._impl.process(np.asarray(x, dtype=np.float32))

    class APF:
        def __init__(self, fs):
            self._impl = _audiofx_cpp.APF(fs)

        @property
        def enabled(self):
            return self._impl.enabled

        def configure(self, enabled, center=700.0, width_hz=100.0, gain_db=12.0):
            self._impl.configure(enabled, center, width_hz, gain_db)

        def process(self, x):
            if not self._impl.enabled:
                return x
            return self._impl.process(np.asarray(x, dtype=np.float32))

    class DeepNotch:
        def __init__(self, fs):
            self._impl = _audiofx_cpp.DeepNotch(fs)

        @property
        def enabled(self):
            return self._impl.enabled

        def configure(self, enabled, freq=1000.0, q=30.0):
            self._impl.configure(enabled, freq, q)

        def process(self, x):
            if not self._impl.enabled:
                return x
            return self._impl.process(np.asarray(x, dtype=np.float32))

    class NeuralNR:
        def __init__(self, fs=48000):
            self._impl = _audiofx_cpp.NeuralNR(int(fs))

        @property
        def available(self):
            return True

        @property
        def enabled(self):
            return self._impl.enabled

        @enabled.setter
        def enabled(self, value):
            self._impl.set_enabled(bool(value))

        def set_enabled(self, on):
            self._impl.set_enabled(bool(on))

        def process(self, x):
            if not self._impl.enabled or x is None or len(x) == 0:
                return x
            return self._impl.process(np.asarray(x, dtype=np.float32))
else:
    from radiolab.dsp.audiofx import AudioFX, Contour, APF, DeepNotch
    from radiolab.dsp.neural_nr import NeuralNR


# ============================================================================
# Availability info
# ============================================================================
def get_status():
    """Return which C++ modules are available."""
    return {
        "poly_ddc": _HAVE_POLY,
        "ldpc": _HAVE_LDPC,
        "tetra": _HAVE_TETRA,
        "adsb": _HAVE_ADSB,
        "ais": _HAVE_AIS,
        "packet": _HAVE_PACKET,
        "acars": _HAVE_ACARS,
        "wspr": _HAVE_WSPR,
        "audiofx": _HAVE_AUDIOFX,
    }


def is_fully_accelerated():
    """True if all C++ modules are available."""
    return (_HAVE_POLY and _HAVE_LDPC and _HAVE_TETRA and _HAVE_ADSB
            and _HAVE_AIS and _HAVE_PACKET and _HAVE_ACARS and _HAVE_WSPR and _HAVE_AUDIOFX)


def is_cpp_available():
    """Compatibility helper: true when at least one C++ module is loaded."""
    return (_HAVE_POLY or _HAVE_LDPC or _HAVE_TETRA or _HAVE_ADSB
            or _HAVE_AIS or _HAVE_PACKET or _HAVE_ACARS or _HAVE_WSPR or _HAVE_AUDIOFX)


if __name__ == "__main__":
    status = get_status()
    print("C++ DSP acceleration status:")
    for module, available in status.items():
        icon = "✓" if available else "✗"
        print(f"  {icon} {module}: {'C++' if available else 'Python'}")
    print(f"\nFully accelerated: {is_fully_accelerated()}")
