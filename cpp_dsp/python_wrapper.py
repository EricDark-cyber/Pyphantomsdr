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
# Availability info
# ============================================================================
def get_status():
    """Return which C++ modules are available."""
    return {
        "poly_ddc": _HAVE_POLY,
        "ldpc": _HAVE_LDPC,
        "tetra": _HAVE_TETRA,
        "adsb": _HAVE_ADSB,
    }


def is_fully_accelerated():
    """True if all C++ modules are available."""
    return _HAVE_POLY and _HAVE_LDPC and _HAVE_TETRA and _HAVE_ADSB


def is_cpp_available():
    """Compatibility helper: true when at least one C++ module is loaded."""
    return _HAVE_POLY or _HAVE_LDPC or _HAVE_TETRA or _HAVE_ADSB


if __name__ == "__main__":
    status = get_status()
    print("C++ DSP acceleration status:")
    for module, available in status.items():
        icon = "✓" if available else "✗"
        print(f"  {icon} {module}: {'C++' if available else 'Python'}")
    print(f"\nFully accelerated: {is_fully_accelerated()}")
