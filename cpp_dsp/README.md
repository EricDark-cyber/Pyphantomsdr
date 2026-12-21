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

| Module | Python Source | C++ File | Expected Speedup | Status |
|--------|--------------|----------|-----------------|--------|
| PolyDDC | `filters.py` | `poly_ddc.cpp` | 5-10x | ✓ Done |
| LDPC Decoder | `ft8_ldpc.py` | `ldpc_decoder.cpp` | 3-5x | ✓ Done |
| TETRA Demod | `tetra.py` | `tetra_demod.cpp` | 3-5x | ✓ Done |
| FineMemory | `cascade.py` | *(requires FFTW)* | 10-20x | Planned |
| FT8 Candidates | `ft8.py` | *(requires FFTW)* | 4-8x | Planned |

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

This produces three Python extension modules in `build/`:
- `sdr_dsp_poly.so` (or `.pyd`)
- `sdr_dsp_ldpc.so`
- `sdr_dsp_tetra.so`

### Using the accelerator

```python
import sys
sys.path.insert(0, 'cpp_dsp/build')

from cpp_dsp.python_wrapper import PolyDDC, LDPCDecoder, TetraDemod

# Check what's accelerated
from cpp_dsp.python_wrapper import get_status
print(get_status())
# {'poly_ddc': True, 'ldpc': True, 'tetra': True}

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
```

This verifies:
- Equivalence between C++ and Python outputs
- No crashes on edge cases (noise, empty input)
- Performance improvements

## Performance Notes

- C++ code compiled with `-O3 -march=native -ffast-math`
- SIMD instructions (AVX2) enabled where beneficial
- Pre-allocated buffers, no allocations in hot loops
- Python fallback ensures application works without C++ extension
- Numerical results match Python within float32 precision

## Future Work

1. **FineMemory (cascade)**: Requires FFTW for large FFTs (262144 points)
2. **FT8 Candidates**: Requires FFTW for STFT and correlation
3. **SIMD optimization**: Explicit AVX2 intrinsics for PolyDDC
4. **Threading**: Parallel processing of LDPC batches
