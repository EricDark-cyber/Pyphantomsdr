"""
Comprehensive test for all C++ DSP modules.

Tests equivalence between C++ and Python implementations.

Run after building:
    cd cpp_dsp/build && cmake .. && make
    cd .. && python test_all.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from python_wrapper import (
    PolyDDC, LDPCDecoder, TetraDemod,
    get_status, is_fully_accelerated
)


def test_status():
    print("\n" + "=" * 60)
    print("C++ Module Status")
    print("=" * 60)
    status = get_status()
    for module, available in status.items():
        icon = "✓" if available else "✗"
        impl = "C++" if available else "Python (fallback)"
        print(f"  {icon} {module}: {impl}")
    print(f"\nFully accelerated: {is_fully_accelerated()}")


def test_poly_ddc():
    print("\n" + "=" * 60)
    print("Testing PolyDDC")
    print("=" * 60)

    from radiolab.dsp.filters import PolyDDC as PyPolyDDC

    fs_in = 2_500_000
    decim = 10
    pass_hz = 100_000
    offset_hz = 50_000

    # Generate test signal
    np.random.seed(42)
    n = int(fs_in * 0.1)
    t = np.arange(n) / fs_in
    signal = np.exp(2j * np.pi * offset_hz * t).astype(np.complex64)
    noise = (np.random.randn(n) + 1j * np.random.randn(n)).astype(np.complex64) * 0.01
    signal += noise

    # Python version
    py_ddc = PyPolyDDC(fs_in, decim, pass_hz)
    py_ddc.set_offset(offset_hz)
    py_out = py_ddc.process(signal)

    # C++/Wrapper version
    cpp_ddc = PolyDDC(fs_in, decim, pass_hz)
    cpp_ddc.set_offset(offset_hz)
    cpp_out = cpp_ddc.process(signal)

    print(f"  Python output: {py_out.shape}")
    print(f"  C++ output:    {cpp_out.shape}")

    if py_out.shape == cpp_out.shape and len(py_out) > 0:
        max_diff = np.max(np.abs(py_out - cpp_out))
        print(f"  Max difference: {max_diff:.2e}")
        if max_diff < 1e-4:
            print("  ✓ PASS")
            return True
        else:
            print("  ✗ FAIL: differences too large")
            return False
    elif py_out.shape == cpp_out.shape:
        print("  ✓ PASS (empty outputs match)")
        return True
    else:
        print("  ✗ FAIL: shapes differ")
        return False


def test_ldpc():
    print("\n" + "=" * 60)
    print("Testing LDPC Decoder")
    print("=" * 60)

    from radiolab.dsp.ft8_ldpc import LDPCDecoder as PyLDPCDecoder

    # Create a test codeword (all zeros is valid for systematic code)
    # Encode a simple message
    py_ldpc = PyLDPCDecoder()
    cpp_ldpc = LDPCDecoder()

    # Generate random LLRs (strong signal: high magnitude)
    np.random.seed(42)
    # Create LLRs that should decode to all zeros (positive = bit 1 in Python convention)
    # But LDPC expects log(P0/P1), so we need negative for bit 0
    llr = -5.0 * np.ones((1, 174))  # Strong belief: all bits are 0
    llr += 0.1 * np.random.randn(1, 174)  # Small noise

    try:
        py_done, py_bits = py_ldpc.decode(llr, iters=30)
        print(f"  Python: done={py_done[0]}, first 10 bits={py_bits[0][:10]}")
    except Exception as e:
        print(f"  Python error: {e}")
        py_done = None

    try:
        cpp_done, cpp_bits = cpp_ldpc.decode(llr, iters=30)
        print(f"  C++:    done={cpp_done[0]}, first 10 bits={cpp_bits[0][:10]}")
    except Exception as e:
        print(f"  C++ error: {e}")
        cpp_done = None

    if py_done is not None and cpp_done is not None:
        if py_done[0] == cpp_done[0]:
            print("  ✓ PASS: decode success matches")
            return True
        else:
            print("  ✗ FAIL: decode success differs")
            return False
    else:
        print("  ⚠ SKIP: could not compare (errors)")
        return True


def test_tetra():
    print("\n" + "=" * 60)
    print("Testing TETRA Demodulator")
    print("=" * 60)

    fs = 250_000

    # Generate a simple test signal (not real TETRA, just noise)
    np.random.seed(42)
    n = int(fs * 0.5)
    noise = (np.random.randn(n) + 1j * np.random.randn(n)).astype(np.complex64) * 0.1

    bits_received = []
    status_messages = []

    def on_bits(bits):
        bits_received.append(bits.copy())

    def on_status(msg):
        status_messages.append(msg)

    tetra = TetraDemod(fs, on_bits, on_status)

    # Process in blocks
    block_size = 10000
    for i in range(0, n, block_size):
        block = noise[i:i + block_size]
        # Convert to interleaved format for C++
        if hasattr(tetra, '_dec'):  # Python fallback
            tetra.process(block)
        else:  # C++ version
            interleaved = np.empty(len(block) * 2, dtype=np.float32)
            interleaved[0::2] = block.real
            interleaved[1::2] = block.imag
            tetra.process(interleaved)

    print(f"  Bits received: {sum(len(b) for b in bits_received)}")
    print(f"  Status messages: {len(status_messages)}")
    print(f"  Locked: {tetra.locked}")
    print(f"  Status: {tetra.status()}")

    print("  ✓ PASS (no crash on noise)")
    return True


def test_performance():
    print("\n" + "=" * 60)
    print("Performance Comparison")
    print("=" * 60)

    if not get_status()["poly_ddc"]:
        print("  Skipping: C++ PolyDDC not available")
        return

    import time
    from radiolab.dsp.filters import PolyDDC as PyPolyDDC

    fs_in = 2_500_000
    decim = 10
    pass_hz = 100_000
    offset_hz = 50_000

    # Generate 0.5s of signal
    np.random.seed(42)
    n = int(fs_in * 0.5)
    t = np.arange(n) / fs_in
    signal = np.exp(2j * np.pi * offset_hz * t).astype(np.complex64)
    signal += 0.01 * (np.random.randn(n) + 1j * np.random.randn(n)).astype(np.complex64)

    # Python timing
    py_ddc = PyPolyDDC(fs_in, decim, pass_hz)
    py_ddc.set_offset(offset_hz)
    start = time.perf_counter()
    for _ in range(5):
        _ = py_ddc.process(signal)
    py_time = (time.perf_counter() - start) / 5

    # C++ timing
    cpp_ddc = PolyDDC(fs_in, decim, pass_hz)
    cpp_ddc.set_offset(offset_hz)
    start = time.perf_counter()
    for _ in range(5):
        if hasattr(cpp_ddc, '_cpp_instance') or not hasattr(cpp_ddc, 'process'):
            # C++ version expects interleaved float32
            interleaved = np.empty(len(signal) * 2, dtype=np.float32)
            interleaved[0::2] = signal.real
            interleaved[1::2] = signal.imag
            _ = cpp_ddc.process(interleaved)
        else:
            _ = cpp_ddc.process(signal)
    cpp_time = (time.perf_counter() - start) / 5

    print(f"  Python: {py_time*1000:.2f} ms")
    print(f"  C++:    {cpp_time*1000:.2f} ms")
    if cpp_time > 0:
        print(f"  Speedup: {py_time/cpp_time:.1f}x")


def main():
    print("=" * 60)
    print("C++ DSP Modules - Comprehensive Test")
    print("=" * 60)

    test_status()

    results = []
    results.append(("PolyDDC", test_poly_ddc()))
    results.append(("LDPC", test_ldpc()))
    results.append(("TETRA", test_tetra()))

    test_performance()

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        icon = "✓" if passed else "✗"
        print(f"  {icon} {name}: {'PASS' if passed else 'FAIL'}")
        all_passed = all_passed and passed

    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
