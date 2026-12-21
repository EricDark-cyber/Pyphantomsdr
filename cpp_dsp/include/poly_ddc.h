#pragma once

#include <vector>
#include <complex>
#include <cstdint>

namespace sdr_dsp {

// Polyphase Digital Down Converter
// Changed frequency + filtering + decimation by M in one pass.
// Works at the receiver sample rate (2.5 MS/s) and must be efficient.
//
// Two optimizations:
// 1. Only compute useful outputs. A filter of L = K*M coefficients
//    followed by decimation by M costs K multiplications per input
//    sample instead of L (polyphase form).
// 2. Instead of shifting the signal (one complex exponential per input
//    sample), shift the FILTER: its coefficients are multiplied once and
//    for all by exp(-j*w*i). A residual phase rotation is applied at the
//    reduced output rate.
class PolyDDC {
public:
    PolyDDC(double fs_in, int decim, double pass_hz);
    ~PolyDDC() = default;

    // Set the frequency (relative to center) to bring to 0 Hz.
    void set_offset(double offset_hz);

    // Process a block of complex samples.
    // Input:  x  (complex64 interleaved: real, imag, real, imag, ...)
    // Output: returned vector (complex64 interleaved)
    std::vector<std::complex<float>> process(
        const std::vector<std::complex<float>>& x);

    int decim() const { return M_; }
    double fs_in() const { return fs_in_; }
    double fs_out() const { return fs_in_ / M_; }

private:
    double fs_in_;
    int M_;
    int K_;  // number of polyphase branches

    std::vector<float> h_;           // prototype filter (real)
    std::vector<std::complex<float>> g_;  // shifted filter coefficients
    std::vector<std::complex<float>> left_;  // history

    double w_;      // angular frequency offset
    double phi_;    // residual phase
    bool real_coeffs_;  // true if no frequency shift (faster path)

    void design_filter(double pass_hz);
};

}  // namespace sdr_dsp
