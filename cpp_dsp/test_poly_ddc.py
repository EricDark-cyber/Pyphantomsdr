"""
Test that C++ PolyDDC produces identical results to Python PolyDDC.

Run after building the C++ extension:
    cd cpp_dsp && mkdir build && cd build && cmake .. && make
    cd .. && python test_poly_ddc.py
"""
import os
import sys
import numpy as np

# Add paths
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from python_wrapper import PolyDDC as WrapperPolyDDC, is_cpp_available
from radiolab.dsp.filters import PolyDDC as PyPolyDDC


def generate_test_signal(fs, duration_s, offset_hz=0.0, noise_db=-40.0):
    """Generate a test signal with a carrier at offset_hz."""
    n = int(fs * duration_s)
    t = np.arange(n) / fs
    # Carrier
    carrier = np.exp(2j * np.pi * offset_hz * t).astype(np.complex64)
    # Add noise
    noise = (np.random.randn(n) + 1j * np.random.randn(n)).astype(np.complex64)
    noise *= 10 ** (noise_db / 20) * 0.1
    return (carrier + noise).astype(np.complex64)


def test_equivalence():
    print("Testing PolyDDC equivalence...")
    print(f"C++ available: {is_cpp_available()}")

    fs_in = 2_500_000
    decim = 10
    pass_hz = 100_000
    offset_hz = 50_000

    # Test parameters
    np.random.seed(42)
    test_signal = generate_test_signal(fs_in, 0.1, offset_hz=offset_hz)

    # Python version
    py_ddc = PyPolyDDC(fs_in, decim, pass_hz)
    py_ddc.set_offset(offset_hz)
    py_output = py_ddc.process(test_signal)

    # C++ version (via wrapper)
    cpp_ddc = WrapperPolyDDC(fs_in, decim, pass_hz)
    cpp_ddc.set_offset(offset_hz)
    cpp_output = cpp_ddc.process(test_signal)

    print(f"Python output shape: {py_output.shape}")
    print(f"C++ output shape: {cpp_output.shape}")

    if py_output.shape != cpp_output.shape:
        print("ERROR: Output shapes differ!")
        print(f"  Python: {py_output.shape}, C++: {cpp_output.shape}")
        return False

    # Compare (allow small numerical differences)
    if len(py_output) > 0:
        max_diff = np.max(np.abs(py_output - cpp_output))
        mean_diff = np.mean(np.abs(py_output - cpp_output))
        print(f"Max difference: {max_diff:.2e}")
        print(f"Mean difference: {mean_diff:.2e}")

        if max_diff > 1e-5:
            print("WARNING: Differences exceed tolerance (1e-5)")
            return False

    print("PASS: C++ and Python outputs match!")
    return True


def test_performance():
    """Compare performance between Python and C++."""
    if not is_cpp_available():
        print("Skipping performance test: C++ not available")
        return

    import time

    fs_in = 2_500_000
    decim = 10
    pass_hz = 100_000
    offset_hz = 50_000

    # Generate 1 second of signal
    np.random.seed(42)
    test_signal = generate_test_signal(fs_in, 1.0, offset_hz=offset_hz)

    # Python timing
    py_ddc = PyPolyDDC(fs_in, decim, pass_hz)
    py_ddc.set_offset(offset_hz)
    start = time.perf_counter()
    for _ in range(10):
        _ = py_ddc.process(test_signal)
    py_time = (time.perf_counter() - start) / 10

    # C++ timing
    cpp_ddc = WrapperPolyDDC(fs_in, decim, pass_hz)
    cpp_ddc.set_offset(offset_hz)
    start = time.perf_counter()
    for _ in range(10):
        _ = cpp_ddc.process(test_signal)
    cpp_time = (time.perf_counter() - start) / 10

    print(f"\nPerformance comparison (1s of signal at {fs_in/1e6} MS/s):")
    print(f"  Python: {py_time*1000:.2f} ms")
    print(f"  C++:    {cpp_time*1000:.2f} ms")
    print(f"  Speedup: {py_time/cpp_time:.1f}x")


if __name__ == "__main__":
    print("=" * 60)
    print("PolyDDC C++ vs Python Equivalence Test")
    print("=" * 60)

    success = test_equivalence()

    if success and is_cpp_available():
        print("\n" + "=" * 60)
        test_performance()

    print("\n" + "=" * 60)
    if success:
        print("ALL TESTS PASSED")
    else:
        print("TESTS FAILED")
    print("=" * 60)
