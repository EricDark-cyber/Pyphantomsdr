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

> Work in progress: the ADS-B/Mode S port is implemented and validated. The other P1/P2
> decoder ports remain to be completed; this document does not claim a completed migration.

| Module | Python Source | C++ File | Status |
|--------|--------------|----------|--------|
| PolyDDC | `filters.py` | `poly_ddc.cpp` | Numerically equivalent; performance optimization pending |
| LDPC Decoder | `ft8_ldpc.py` | `ldpc_decoder.cpp` | Initial port; full FT8 validation pending |
| TETRA Demod | `tetra.py` | `tetra_demod.cpp` | Initial port; signal validation pending |
| ADS-B / Mode S | `adsb.py`, `modes.py`, `adsb_cpr.py` | `adsb_decoder.cpp` | ✓ Port and equivalence tests passed |
| WSPR | `wspr.py` | Planned | Pending |
| HFDL | `hfdl.py` | Planned | Pending; real-recording validation required |
| AIS / ACARS | `ais.py`, `acars.py` | Planned | Pending |
| APRS / packet | `packet.py` | Planned | Pending |
| wireless M-Bus | `wmbus.py` | Planned | Pending |
| FAX / SSTV / Hell | `pictures.py` | Planned | Pending |
| FineMemory | `cascade.py` | *(requires FFT)* | Planned |
| FT8 candidates | `ft8.py` | *(requires FFT)* | Planned |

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

This produces four Python extension modules in `build/`:
- `sdr_dsp_poly.so` (or `.pyd`)
- `sdr_dsp_ldpc.so`
- `sdr_dsp_tetra.so`
- `sdr_dsp_adsb.so`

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

## Testing

```bash
cd cpp_dsp
python test_all.py
python -m pytest test_adsb.py -q
```

The ADS-B tests verify:
- Equivalence with Python at 2, 2.5 and 10 MS/s
- Mode S fields and CPR positions
- Single-bit repair and rejection of noise/invalid frames

Performance must be measured separately; numerical equivalence does not imply a speedup.

## Performance Notes

- C++ code compiled with `-O3 -march=native -ffast-math`
- SIMD instructions (AVX2) enabled where beneficial
- Pre-allocated buffers, no allocations in hot loops
- Python fallback ensures application works without C++ extension
- Numerical results match Python within float32 precision

## Future Work

1. Complete FT8/FT4, WSPR and HFDL ports, including FFT and real-recording tests
2. Port AIS, ACARS and APRS/packet
3. Port wireless M-Bus and FAX/SSTV/Hell
4. Optimize PolyDDC and validate LDPC/TETRA performance against Python
5. Add FineMemory/cascade and the remaining P2 audio/NR kernels
