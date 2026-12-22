# C++ DSP Accelerator for PyPhantom SDR

Hybrid architecture: C++ for performance-critical DSP, Python for UI and glue logic.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│              Python Application                      │
│  (PySide6 GUI, radiolab/, pyphantom/)               │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│           python_wrapper.py                          │
│  - Tries to import C++ extensions                   │
│  - Falls back to Python if not available            │
└─────────────────────┬───────────────────────────────┘
                      │
        ┌─────────────┼─────────────┐
        │             │             │
        ▼             ▼             ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│  sdr_dsp_poly │ │ sdr_dsp_ldpc  │ │sdr_dsp_tetra  │
│               │ │               │ │               │
│  - PolyDDC    │ │  - LDPC(174,91)│ │  - TETRA      │
│  (5-10x)      │ │  (3-5x)       │ │  Demod        │
│               │ │               │ │  (3-5x)       │
└───────────────┘ └───────────────┘ └───────────────┘
        │             │             │
        └─────────────┼─────────────┘
                      ▼
┌─────────────────────────────────────────────────────┐
│           Fallback: radiolab/dsp/*.py               │
│  (Python implementations, always available)         │
└─────────────────────────────────────────────────────┘
```

## Modules

> The P1/P2 decoder ports listed below have C++ implementations and Python fallbacks. Message
> formatting and application orchestration remain in Python where they are not DSP hot paths.

| Module | Python Source | C++ File | Status |
|--------|--------------|----------|--------|
| PolyDDC | `filters.py` | `poly_ddc.cpp` | ✓ Numerically equivalent; parallel C++ benchmark slightly faster than NumPy at 2.5 MS/s |
| LDPC Decoder | `ft8_ldpc.py` | `ldpc_decoder.cpp` | ✓ Port and FT8/FT4 equivalence tests passed |
| TETRA Demod | `tetra.py` | `tetra_demod.cpp` | ✓ Complete demodulator/BSCH port; synthetic Python equivalence passed; real-signal validation pending |
| ADS-B / Mode S | `adsb.py`, `modes.py`, `adsb_cpr.py` | `adsb_decoder.cpp` | ✓ Port and equivalence tests passed |
| WSPR | `wspr.py` | `wspr_decoder.cpp` | ✓ Port and equivalence tests passed |
| Audio / NR | `audiofx.py`, `neural_nr.py` | `audio_fx.cpp` | ✓ Port and equivalence tests passed |
| HFDL | `hfdl.py` | `hfdl.cpp`, `hfdl_decoder.cpp` | ✓ Complete demodulator: filtering, detection, acquisition, channel tracking, deinterleaving and Viterbi; Python PDU parser and fallback |
| AIS | `ais.py` | `ais_decoder.cpp` | ✓ Port and equivalence tests passed |
| ACARS | `acars.py` | `acars_decoder.cpp` | ✓ Port and equivalence tests passed |
| APRS / packet | `packet.py` | `packet_decoder.cpp` | ✓ Port and equivalence tests passed |
| wireless M-Bus | `wmbus.py` | `wmbus.cpp`, `wmbus_decoder.cpp` | ✓ Complete T1/C1 A/B demodulator, header filter, CRC and threaded worker ported; Python fallback available |
| FAX / SSTV / Hell | `pictures.py` | `pictures.cpp` | ✓ Complete FAX, SSTV and Hell decoders, including VIS, line resynchronization and tape rendering; Python fallback available |
| FineMemory | `cascade.py` | `cascade.cpp` | ✓ FFT, fine/MIP memory, render and threaded worker ported |
| FT8 / FT4 | `ft8.py`, `ft8_crc.py` | `ft8.cpp`, `ft8_decoder.cpp` | ✓ Complete FFT demodulation, candidate search, bit metrics, LDPC and CQ a-priori decoding; Python message formatter and fallback |

## Building

### Prerequisites

- CMake >= 3.15
- C++17 compiler (GCC 7+, Clang 5+, MSVC 2017+)
- pybind11 (`pip install pybind11` then `cmake --find-package`)
- Python 3.9+

### Build steps

```bash
cd cpp_dsp
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
make -j$(nproc)
```

This produces seven Python extension modules in `build/`:
- `sdr_dsp_poly.so` (or `.pyd`)
- `sdr_dsp_ldpc.so`
- `sdr_dsp_tetra.so`
- `sdr_dsp_adsb.so`
- `sdr_dsp_ais.so`
- `sdr_dsp_packet.so`
- `sdr_dsp_acars.so`

### Using the accelerator

```python
import sys
sys.path.insert(0, 'cpp_dsp/build')

from cpp_dsp.python_wrapper import PolyDDC, LDPCDecoder, TetraDemod, ADSBDecoder

# Check what's accelerated
from cpp_dsp.python_wrapper import get_status
print(get_status())
# {'poly_ddc': True, 'ldpc': True, 'tetra': True, 'adsb': True}

# Drop-in replacement for radiolab.dsp.filters.PolyDDC
ddc = PolyDDC(fs_in=2_500_000, decim=10, pass_hz=100_000)
ddc.set_offset(50_000)
output = ddc.process(iq_samples)
```

## Integration into PyPhantom

To use the C++ version in the main application, modify imports:

**Before:**
```python
# radiolab/dsp/receiver.py
from .filters import PolyDDC
```

**After:**
```python
# radiolab/dsp/receiver.py
try:
    from cpp_dsp.python_wrapper import PolyDDC
except ImportError:
    from .filters import PolyDDC
```

The wrapper automatically falls back to Python if C++ modules are not built.
AIS, ACARS and APRS/packet are also wired through `hfdigi.py`, `channels.py` and `radiolab/gui.py`.

## Testing

```bash
cd cpp_dsp
python test_all.py
python -m pytest test_adsb.py test_ais.py test_packet.py test_acars.py -q
```

The decoder tests verify:
- ADS-B equivalence with Python at 2, 2.5 and 10 MS/s, Mode S fields, CPR positions,
  single-bit repair and rejection of noise/invalid frames
- AIS reference messages, noisy bursts and noise rejection
- APRS/AX.25 parsing, APRS positions and complete audio frames
- ACARS reference frames, parity errors, bad block checks and noise rejection

Performance must be measured separately; numerical equivalence does not imply a speedup.

## Performance Notes

- C++ code compiled with `-O3 -march=native -ffast-math`
- SIMD instructions (AVX2) enabled where beneficial
- Pre-allocated buffers, no allocations in hot loops
- Python fallback ensures application works without C++ extension
- Numerical results match Python within float32 precision

## Future Work

1. Validate TETRA against real recordings and measure the remaining decoder benchmarks
2. Optimize PolyDDC and the mixed-radix FT8/FT4 FFT further
3. Extend real-recording coverage for HFDL and the image decoders
