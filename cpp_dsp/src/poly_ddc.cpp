#include "poly_ddc.h"

#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <thread>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {

// Kaiser window beta parameter for ~80 dB attenuation
static constexpr double KAISER_BETA = 8.0;

// Compute the i0 modified Bessel function (Numerical Recipes)
static double bessel_i0(double x) {
    double y, ans;
    if (std::abs(x) < 3.75) {
        y = x / 3.75;
        y = y * y;
        ans = 1.0 + y * (3.5156229 + y * (3.0899424 + y * (1.2067492
             + y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))));
    } else {
        y = 3.75 / std::abs(x);
        ans = (std::exp(std::abs(x)) / std::sqrt(std::abs(x))) *
              (0.39894228 + y * (0.01328592 + y * (0.00225319
              + y * (-0.00157565 + y * (0.00916281 + y * (-0.02057706
              + y * (0.02635519 + y * (-0.01647633 + y * 0.00392377))))))));
    }
    return ans;
}

// Kaiser window
static double kaiser_window(int n, int N, double beta) {
    if (N <= 1) return 1.0;
    double alpha = (N - 1) / 2.0;
    double x = (n - alpha) / alpha;
    double num = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - x * x)));
    double den = bessel_i0(beta);
    return num / den;
}

// Sinc function
static double sinc(double x) {
    if (std::abs(x) < 1e-10) return 1.0;
    return std::sin(M_PI * x) / (M_PI * x);
}

PolyDDC::PolyDDC(double fs_in, int decim, double pass_hz)
    : fs_in_(fs_in), M_(decim), w_(0.0), phi_(0.0), real_coeffs_(true) {
    if (M_ < 1) throw std::invalid_argument("decimation must be >= 1");
    design_filter(pass_hz);
}

void PolyDDC::design_filter(double pass_hz) {
    double fs_out = fs_in_ / M_;
    double stop_hz = fs_out - pass_hz;  // start of aliasing band
    if (stop_hz <= pass_hz) {
        throw std::invalid_argument("passband too wide for decimation factor");
    }

    // Number of taps: enough for the transition band, multiple of M
    int ntaps = static_cast<int>(std::ceil(5.0 * fs_in_ / (stop_hz - pass_hz) / M_)) * M_;
    K_ = ntaps / M_;

    h_.resize(ntaps);
    double fc = (pass_hz + stop_hz) / 2.0;
    double alpha = (ntaps - 1) / 2.0;
    double sum = 0.0;

    for (int n = 0; n < ntaps; ++n) {
        double t = n - alpha;
        double wc = 2.0 * M_PI * fc / fs_in_;
        double w = kaiser_window(n, ntaps, KAISER_BETA);
        h_[n] = (wc / M_PI) * sinc(2.0 * fc * t / fs_in_) * w;
        sum += h_[n];
    }

    // Normalize
    for (auto& v : h_) v /= sum;

    left_.assign(ntaps - M_, {0.0f, 0.0f});
    set_offset(0.0);
}

void PolyDDC::set_offset(double offset_hz) {
    w_ = 2.0 * M_PI * offset_hz / fs_in_;
    phi_ = 0.0;
    real_coeffs_ = (std::abs(w_) < 1e-15);

    int ntaps = static_cast<int>(h_.size());
    g_.resize(ntaps);

    if (real_coeffs_) {
        // No shift: real coefficients, reversed (for convolution)
        for (int i = 0; i < ntaps; ++i) {
            g_[i] = {h_[ntaps - 1 - i], 0.0f};
        }
    } else {
        // Shift filter coefficients by exp(-j*w*i)
        for (int i = 0; i < ntaps; ++i) {
            double phase = -w_ * i;
            float c = static_cast<float>(std::cos(phase));
            float s = static_cast<float>(std::sin(phase));
            g_[i] = {h_[ntaps - 1 - i] * c, h_[ntaps - 1 - i] * s};
        }
    }
}

std::vector<std::complex<float>> PolyDDC::process(
    const std::vector<std::complex<float>>& x) {

    if (x.empty()) return {};

    int L = static_cast<int>(g_.size());
    int total = static_cast<int>(left_.size()) + static_cast<int>(x.size());

    // Build buffer: left history + new samples
    std::vector<std::complex<float>> buf;
    buf.reserve(total);
    buf.insert(buf.end(), left_.begin(), left_.end());
    buf.insert(buf.end(), x.begin(), x.end());

    int n_out = (total >= L) ? (total - L) / M_ + 1 : 0;
    if (n_out <= 0) {
        left_ = buf;
        return {};
    }

    std::vector<std::complex<float>> out(n_out, {0.0f, 0.0f});

    auto work = [&](int begin, int end) {
        for (int n = begin; n < end; ++n) {
            float ar = 0.0f;
            float ai = 0.0f;
            for (int k = 0; k < K_; ++k) {
                const std::complex<float>* g_branch = &g_[k * M_];
                int base = k * M_ + n * M_;
                for (int m = 0; m < M_; ++m) {
                    float br = buf[base + m].real();
                    float bi = buf[base + m].imag();
                    float gr = g_branch[m].real();
                    float gi = g_branch[m].imag();
                    ar += br * gr - bi * gi;
                    ai += br * gi + bi * gr;
                }
            }
            out[n] = {ar, ai};
        }
    };
    unsigned int hardware = std::thread::hardware_concurrency();
    int threads = n_out >= 20000 ? std::max(1, std::min(4, static_cast<int>(hardware))) : 1;
    if (threads <= 1) {
        work(0, n_out);
    } else {
        std::vector<std::thread> pool;
        int block = (n_out + threads - 1) / threads;
        for (int t = 0; t < threads; ++t) {
            int begin = t * block;
            int end = std::min(n_out, begin + block);
            if (begin < end) pool.emplace_back(work, begin, end);
        }
        for (auto& thread : pool) thread.join();
    }

    // Update history: keep remaining samples
    left_.assign(buf.begin() + n_out * M_, buf.end());

    // Apply residual phase rotation if needed
    if (!real_coeffs_) {
        double step = -w_ * M_;
        for (int n = 0; n < n_out; ++n) {
            double phase = phi_ + step * n;
            float c = static_cast<float>(std::cos(phase));
            float s = static_cast<float>(std::sin(phase));
            out[n] *= std::complex<float>(c, s);
        }
        phi_ = std::fmod(phi_ + step * n_out, 2.0 * M_PI);
    }

    return out;
}

}  // namespace sdr_dsp
