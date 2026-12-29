"""Adaptateur Python vers la bibliothèque C optionnelle OpenACELP."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

FRAME_BITS = 137
FRAME_SAMPLES = 240
SAMPLE_RATE = 8000


class OpenACELPUnavailable(RuntimeError):
    pass


class OpenACELPError(RuntimeError):
    pass


def _validated_bits(bits) -> list[int]:
    values = np.asarray(bits).flatten()
    if values.size != FRAME_BITS:
        raise ValueError(f"A TETRA speech frame must contain exactly {FRAME_BITS} bits")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("TETRA speech bits must be binary values")
    return [int(value) for value in values]


def _bits_array(bits) -> ctypes.Array:
    values = _validated_bits(bits)
    return (ctypes.c_uint8 * FRAME_BITS)(*values)


def serial_frame(bits, bfi=0) -> np.ndarray:
    """Return one ETSI serial frame: BFI followed by 137 16-bit bit words."""
    values = _validated_bits(bits)
    return np.asarray([int(bool(bfi))] + values, dtype="<i2")


def _library_candidates(explicit: Optional[str]) -> list[str]:
    if explicit:
        return [str(explicit)]
    configured = os.environ.get("OPENACELP_ADAPTER")
    if configured:
        return [configured]
    root = Path(__file__).resolve().parents[2]
    names = (
        "openacelp_adapter.dll",
        "libopenacelp_adapter.dll",
        "libopenacelp_adapter.so",
        "openacelp_adapter.so",
        "libopenacelp_adapter.dylib",
    )
    directories = [
        root / "cpp_dsp" / "build",
        root / "cpp_dsp" / "build" / "Release",
        root / "cpp_dsp" / "build" / "Debug",
    ]
    if getattr(sys, "frozen", False):
        directories.insert(0, Path(sys.executable).resolve().parent)
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        directories.insert(0, Path(bundle))
    candidates = []
    for directory in directories:
        candidates.extend(str(directory / name) for name in names)
    candidates.extend(names)
    return candidates


def _load_library(explicit: Optional[str] = None) -> ctypes.CDLL:
    errors = []
    for candidate in _library_candidates(explicit):
        try:
            return ctypes.CDLL(candidate)
        except OSError as exc:
            errors.append(f"{candidate}: {exc}")
    detail = "\n".join(errors)
    raise OpenACELPUnavailable(
        "OpenACELP adapter library not found. Build it with OPENACELP_ENABLE=ON "
        f"and OPENACELP_ROOT=/path/to/OpenACELP.\n{detail}"
    )


class OpenACELPDecoder:
    """Stateful OpenACELP decoder; each instance represents one timeslot."""

    def __init__(self, library_path: Optional[str] = None):
        self._lib = _load_library(library_path)
        self._handle = None
        create = self._lib.openacelp_decoder_create
        create.argtypes = []
        create.restype = ctypes.c_void_p
        self._handle = create()
        if not self._handle:
            raise OpenACELPError("OpenACELP decoder allocation failed")
        decode = self._lib.openacelp_decoder_decode
        decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int16),
        ]
        decode.restype = ctypes.c_int
        destroy = self._lib.openacelp_decoder_destroy
        destroy.argtypes = [ctypes.c_void_p]
        destroy.restype = None

    def decode_frame_pcm(self, bits, bfi=0) -> np.ndarray:
        if self._handle is None:
            raise OpenACELPError("OpenACELP decoder is closed")
        bit_array = _bits_array(bits)
        pcm = (ctypes.c_int16 * FRAME_SAMPLES)()
        result = self._lib.openacelp_decoder_decode(
            self._handle, bit_array, int(bool(bfi)), pcm
        )
        if result != 1:
            raise OpenACELPError("OpenACELP rejected the speech frame")
        return np.ctypeslib.as_array(pcm).copy()

    def decode_frame(self, bits, bfi=0) -> np.ndarray:
        pcm = self.decode_frame_pcm(bits, bfi)
        return pcm.astype(np.float32) / 32768.0

    def decode_frames(self, frames: Iterable[tuple]) -> np.ndarray:
        audio = [self.decode_frame(bits, bfi) for bits, bfi in frames]
        if not audio:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(audio)

    def close(self) -> None:
        if self._handle is not None:
            self._lib.openacelp_decoder_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def openacelp_available() -> bool:
    try:
        decoder = OpenACELPDecoder()
    except Exception:
        return False
    decoder.close()
    return True
