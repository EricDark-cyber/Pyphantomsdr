#include "spectrum.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sdr_dsp {
namespace {

using Complex = std::complex<double>;
constexpr double PI = 3.14159265358979323846;

void check_fft_size(int n) {
    if (n <= 0 || (n & (n - 1)) != 0) {
        throw std::invalid_argument("FFT size must be a positive power of two");
    }
}

void fft(std::vector<Complex>& values) {
    const int n = static_cast<int>(values.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(values[i], values[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double angle = -2.0 * PI / len;
        const Complex step(std::cos(angle), std::sin(angle));
        for (int i = 0; i < n; i += len) {
            Complex w(1.0, 0.0);
            for (int j = 0; j < len / 2; ++j) {
                const Complex u = values[i + j];
                const Complex v = values[i + j + len / 2] * w;
                values[i + j] = u + v;
                values[i + j + len / 2] = u - v;
                w *= step;
            }
        }
    }
}

void compute_frame(
    const std::vector<std::complex<float>>& samples,
    const std::vector<float>& window,
    size_t start,
    int count,
    int fft_size,
    std::vector<Complex>& values,
    std::vector<double>& power) {
    std::fill(values.begin(), values.end(), Complex(0.0, 0.0));
    for (int i = 0; i < count; ++i) {
        const std::complex<float> framed = samples[start + i] * window[i];
        values[i] = Complex(framed.real(), framed.imag());
    }
    fft(values);
    for (int i = 0; i < fft_size; ++i) {
        power[i] = std::norm(values[(i + fft_size / 2) % fft_size]);
    }
}

}

std::vector<double> fft_power(
    const std::vector<std::complex<float>>& samples,
    const std::vector<float>& window,
    int fft_size) {
    check_fft_size(fft_size);
    if (window.size() != samples.size()) {
        throw std::invalid_argument("window and samples must have the same length");
    }
    const int count = std::min(static_cast<int>(samples.size()), fft_size);
    std::vector<Complex> values(fft_size);
    std::vector<double> power(fft_size);
    compute_frame(samples, window, 0, count, fft_size, values, power);
    return power;
}

std::vector<float> power_spectrum_db(
    const std::vector<std::complex<float>>& iq,
    const std::vector<float>& window,
    int nfft,
    int max_avg) {
    check_fft_size(nfft);
    if (window.size() != static_cast<size_t>(nfft)) {
        throw std::invalid_argument("window must have nfft elements");
    }
    if (iq.size() < static_cast<size_t>(nfft)) {
        return std::vector<float>(nfft, -140.0f);
    }
    const int available = static_cast<int>(iq.size() / nfft);
    const int count = std::max(std::min(available, max_avg), 1);
    const size_t start = iq.size() - static_cast<size_t>(count) * nfft;
    std::vector<Complex> values(nfft);
    std::vector<double> power(nfft);
    std::vector<double> average(nfft, 0.0);
    for (int frame = 0; frame < count; ++frame) {
        compute_frame(iq, window, start + static_cast<size_t>(frame) * nfft,
                      nfft, nfft, values, power);
        for (int i = 0; i < nfft; ++i) average[i] += power[i];
    }
    std::vector<float> out(nfft);
    for (int i = 0; i < nfft; ++i) {
        out[i] = static_cast<float>(10.0 * std::log10(average[i] / count + 1e-20));
    }
    return out;
}

}
