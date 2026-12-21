#include "cascade.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

constexpr double STEP_DB = 0.75;
constexpr double FLOOR_DB = -180.0;
constexpr int MIP = 16;
constexpr int MIN_BITS = 12;
constexpr int MAX_BITS = 18;
constexpr std::array<double, 256> LUT = [] {
    std::array<double, 256> value{};
    for (int i = 0; i < 256; ++i) value[i] = std::pow(10.0, (FLOOR_DB + STEP_DB * i) / 10.0);
    return value;
}();

double bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    double y = x * x / 4.0;
    for (int k = 1; k < 60; ++k) {
        term *= y / (static_cast<double>(k) * k);
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

std::vector<float> window_values(const std::string& name, int n) {
    std::vector<double> w(n);
    if (name == "Rectangulaire") {
        std::fill(w.begin(), w.end(), 1.0);
    } else if (name == "Kaiser") {
        double alpha = (n - 1) / 2.0;
        double denom = bessel_i0(8.0);
        for (int i = 0; i < n; ++i) {
            double r = alpha == 0.0 ? 0.0 : (i - alpha) / alpha;
            w[i] = bessel_i0(8.0 * std::sqrt(std::max(0.0, 1.0 - r * r))) / denom;
        }
    } else if (name == "Poisson") {
        for (int i = 0; i < n; ++i) w[i] = std::exp(-2.0 * std::abs(i - n / 2.0) / (n / 2.0));
    } else {
        std::vector<std::vector<double>> coeffs;
        if (name == "Hann") coeffs = {{0.5, 0.5}};
        else if (name == "Hamming") coeffs = {{0.54, 0.46}};
        else if (name == "Blackman") coeffs = {{0.42, 0.5, 0.08}};
        else if (name == "Flat-top") coeffs = {{0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368}};
        else coeffs = {{0.35875, 0.48829, 0.14128, 0.01168}};
        for (int i = 0; i < n; ++i) {
            double x = 2.0 * M_PI * i / n;
            double v = 0.0;
            for (size_t k = 0; k < coeffs[0].size(); ++k) {
                double a = coeffs[0][k];
                v += ((k % 2) ? -1.0 : 1.0) * a * std::cos(k * x);
            }
            w[i] = v;
        }
    }
    double sum = 0.0;
    for (double v : w) sum += v;
    if (sum == 0.0) throw std::runtime_error("empty analysis window");
    std::vector<float> out(n);
    for (int i = 0; i < n; ++i) out[i] = static_cast<float>(w[i] / sum);
    return out;
}

void fft(std::vector<std::complex<double>>& a, bool inverse = false) {
    int n = static_cast<int>(a.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double angle = 2.0 * M_PI / len * (inverse ? 1.0 : -1.0);
        std::complex<double> wlen(std::cos(angle), std::sin(angle));
        for (int i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (int j = 0; j < len / 2; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        for (auto& v : a) v /= n;
    }
}

std::vector<uint8_t> quantize(const std::vector<double>& power) {
    std::vector<uint8_t> out(power.size());
    for (size_t i = 0; i < power.size(); ++i) {
        double db = 10.0 * std::log10(power[i] + 1e-30);
        double q = std::nearbyint((db - FLOOR_DB) / STEP_DB);
        out[i] = static_cast<uint8_t>(std::clamp(q, 0.0, 255.0));
    }
    return out;
}

double interp(double x, const std::vector<double>& xs, const std::vector<double>& ys) {
    if (xs.empty()) return std::numeric_limits<double>::quiet_NaN();
    if (x <= xs.front()) return ys.front();
    if (x >= xs.back()) return ys.back();
    auto it = std::lower_bound(xs.begin(), xs.end(), x);
    size_t hi = static_cast<size_t>(it - xs.begin());
    size_t lo = hi - 1;
    double frac = (x - xs[lo]) / (xs[hi] - xs[lo]);
    return ys[lo] + frac * (ys[hi] - ys[lo]);
}

}  // namespace

int memory_bins(double fs) {
    double value = std::max(fs * 0.1, 2.0);
    int bits = static_cast<int>(std::ceil(std::log2(value)));
    bits = std::clamp(bits, MIN_BITS, MAX_BITS);
    return 1 << bits;
}

FineMemory::FineMemory(int rows, bool threaded)
    : rows_(rows), seq_of_(rows, -1), center_(rows, 0.0), fs_(rows, 0.0), threaded_(threaded) {
    if (rows <= 0) throw std::invalid_argument("FineMemory rows must be positive");
    if (threaded_) worker_ = std::thread(&FineMemory::worker_loop, this);
}

FineMemory::~FineMemory() {
    close();
    if (worker_.joinable()) worker_.join();
}

int64_t FineMemory::push(const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                         const std::string& window) {
    std::unique_lock<std::mutex> lock(mutex_);
    int64_t seq = next_seq_++;
    int n = memory_bins(fs);
    if (n != n_) {
        n_ = n;
        data_.assign(static_cast<size_t>(rows_) * n, 0);
        mip_.assign(static_cast<size_t>(rows_) * (n / MIP), 0);
        seq_of_.assign(rows_, -1);
        waiting_.clear();
    }
    seq_of_[seq % rows_] = -1;
    if (static_cast<int>(iq.size()) < n || closed_) return seq;
    if (threaded_) {
        waiting_.insert(seq);
        while (jobs_.size() >= 2) {
            int64_t old = jobs_.front().seq;
            jobs_.pop();
            waiting_.erase(old);
            ++dropped_;
        }
        jobs_.push(Job{seq, iq, fs, center_hz, window});
        cv_.notify_one();
        return seq;
    }
    lock.unlock();
    try {
        compute(seq, iq, fs, center_hz, window);
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> error_lock(mutex_);
        error_ = e.what();
    }
    return seq;
}

void FineMemory::compute_now(int64_t seq, const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                             const std::string& window) {
    compute(seq, iq, fs, center_hz, window);
}

void FineMemory::compute(int64_t seq, const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                         const std::string& window) {
    auto began = std::chrono::steady_clock::now();
    int n = memory_bins(fs);
    std::vector<float> w = window_values(window, n);
    std::vector<std::complex<double>> spec(n);
    size_t start = iq.size() - n;
    for (int i = 0; i < n; ++i) spec[i] = iq[start + i] * w[i];
    fft(spec);
    std::vector<double> power(n);
    for (int i = 0; i < n; ++i) {
        int j = (i + n / 2) % n;
        power[i] = std::norm(spec[j]);
    }
    auto fine = quantize(power);
    std::vector<double> coarse_power(n / MIP);
    for (int i = 0; i < n / MIP; ++i) {
        double sum = 0.0;
        for (int k = 0; k < MIP; ++k) sum += power[i * MIP + k];
        coarse_power[i] = sum / MIP;
    }
    auto coarse = quantize(coarse_power);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (n != n_ || next_seq_ - seq > rows_) return;
        int slot = static_cast<int>(seq % rows_);
        std::copy(fine.begin(), fine.end(), data_.begin() + static_cast<size_t>(slot) * n);
        std::copy(coarse.begin(), coarse.end(), mip_.begin() + static_cast<size_t>(slot) * (n / MIP));
        center_[slot] = center_hz;
        fs_[slot] = fs;
        seq_of_[slot] = seq;
        last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    }
    cv_.notify_all();
}

void FineMemory::worker_loop() {
    while (true) {
        Job job;
        std::function<void(int64_t, const std::vector<std::complex<float>>&, double, double,
                           const std::string&)> callback;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stop_ || !jobs_.empty(); });
            if (stop_) return;
            job = jobs_.front();
            jobs_.pop();
            callback = compute_callback_;
        }
        try {
            if (callback) {
                callback(job.seq, job.iq, job.fs, job.center_hz, job.window);
            } else {
                compute(job.seq, job.iq, job.fs, job.center_hz, job.window);
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = e.what();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            waiting_.erase(job.seq);
        }
        cv_.notify_all();
    }
}

std::string FineMemory::state(int64_t seq) const {
    if (seq < 0) return "gone";
    std::lock_guard<std::mutex> lock(mutex_);
    int slot = static_cast<int>(seq % rows_);
    if (seq_of_[slot] == seq) return "ready";
    return waiting_.count(seq) ? "waiting" : "gone";
}

std::optional<double> FineMemory::bin_hz(int64_t seq) const {
    if (seq < 0) return std::nullopt;
    std::lock_guard<std::mutex> lock(mutex_);
    int slot = static_cast<int>(seq % rows_);
    if (seq_of_[slot] != seq || n_ == 0) return std::nullopt;
    return fs_[slot] / n_;
}

double FineMemory::megabytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (data_.empty()) return 0.0;
    return static_cast<double>(data_.size() + mip_.size()) / 1e6;
}

void FineMemory::wait(double timeout_s) const {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, std::chrono::duration<double>(timeout_s),
                 [&] { return waiting_.empty() || stop_; });
}

void FineMemory::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::fill(seq_of_.begin(), seq_of_.end(), -1);
    waiting_.clear();
    cv_.notify_all();
}

void FineMemory::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        stop_ = true;
        std::fill(seq_of_.begin(), seq_of_.end(), -1);
        waiting_.clear();
    }
    cv_.notify_all();
}

int FineMemory::n() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return n_;
}

int FineMemory::dropped() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dropped_;
}

double FineMemory::last_ms() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_ms_;
}

std::string FineMemory::error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return error_;
}

std::vector<int64_t> FineMemory::waiting() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::vector<int64_t>(waiting_.begin(), waiting_.end());
}

void FineMemory::set_compute_callback(
    std::function<void(int64_t, const std::vector<std::complex<float>>&, double, double,
                       const std::string&)> callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    compute_callback_ = std::move(callback);
}

std::optional<std::vector<float>> FineMemory::render(int64_t seq, double f_lo, double f_hi, int ncols,
                                                     double rbw_hz) const {
    std::unique_lock<std::mutex> lock(mutex_);
    if (seq < 0) return std::nullopt;
    int slot = static_cast<int>(seq % rows_);
    if (seq_of_[slot] != seq || n_ == 0) return std::nullopt;
    double fs = fs_[slot];
    double center = center_[slot];
    int n = n_;
    double b = fs / n;
    double g = std::max(rbw_hz, 1e-9) / b;
    bool use_mip = g >= 2 * MIP;
    const uint8_t* src = use_mip ? mip_.data() + static_cast<size_t>(slot) * (n / MIP)
                                 : data_.data() + static_cast<size_t>(slot) * n;
    int src_len = use_mip ? n / MIP : n;
    double bs = b * (use_mip ? MIP : 1);
    double f_start = center - fs / 2.0 - b / 2.0;
    long long j0_ll = static_cast<long long>(std::floor((f_lo - f_start) / bs) - 1);
    long long j1_ll = static_cast<long long>(std::ceil((f_hi - f_start) / bs) + 1);
    int j0 = static_cast<int>(std::clamp(j0_ll, 0LL, static_cast<long long>(src_len)));
    int j1 = static_cast<int>(std::clamp(j1_ll, 0LL, static_cast<long long>(src_len)));
    std::vector<uint8_t> part(src + j0, src + j1);
    lock.unlock();
    double p = (f_hi - f_lo) / ncols;
    std::vector<float> out(ncols, std::numeric_limits<float>::quiet_NaN());
    if (part.empty() || p <= 0) return out;
    std::vector<double> x(ncols);
    for (int i = 0; i < ncols; ++i) x[i] = f_lo + (i + 0.5) * p;
    std::vector<double> level;
    std::vector<double> mid;
    double width = 0.0;
    if (g >= 1.0) {
        double gs = rbw_hz / bs;
        int k0 = static_cast<int>(std::floor(j0 / gs));
        int k1 = static_cast<int>(std::ceil(j1 / gs));
        std::vector<int> edges;
        edges.reserve(k1 - k0 + 1);
        for (int k = k0; k <= k1; ++k) {
            long long e = static_cast<long long>(std::nearbyint(k * gs));
            e = std::clamp(e, static_cast<long long>(j0), static_cast<long long>(j1));
            edges.push_back(static_cast<int>(e - j0));
        }
        std::vector<double> csum(part.size() + 1, 0.0);
        double factor = use_mip ? MIP : 1;
        for (size_t i = 0; i < part.size(); ++i) csum[i + 1] = csum[i] + LUT[part[i]] * factor;
        for (size_t i = 0; i + 1 < edges.size(); ++i) {
            int count = edges[i + 1] - edges[i];
            if (count <= 0) continue;
            double total = (csum[edges[i + 1]] - csum[edges[i]]) * (g / (count * factor));
            level.push_back(10.0 * std::log10(total + 1e-30));
            int k = k0 + static_cast<int>(i);
            mid.push_back(f_start + (k + 0.5) * gs * bs);
        }
        width = rbw_hz;
    } else {
        double factor = use_mip ? MIP : 1;
        (void)factor;
        for (size_t i = 0; i < part.size(); ++i) {
            level.push_back(FLOOR_DB + STEP_DB * part[i] + 10.0 * std::log10(g));
            mid.push_back(f_start + (j0 + static_cast<int>(i) + 0.5) * b);
        }
        width = b;
    }
    if (level.empty()) return out;
    if (width <= p) {
        std::vector<int> first(ncols + 1);
        for (int i = 0; i <= ncols; ++i) {
            double edge = f_lo + i * p;
            first[i] = static_cast<int>(std::lower_bound(mid.begin(), mid.end(), edge) - mid.begin());
        }
        std::vector<bool> has(ncols);
        bool any = false;
        for (int i = 0; i < ncols; ++i) {
            has[i] = first[i + 1] > first[i];
            any = any || has[i];
        }
        if (any) {
            int a = 0;
            while (a < ncols && !has[a]) ++a;
            int z = ncols;
            while (z > a && !has[z - 1]) --z;
            for (int i = a; i < z; ++i) {
                int begin = first[i];
                int end = first[i + 1];
                double peak = -std::numeric_limits<double>::infinity();
                for (int k = begin; k < end; ++k) peak = std::max(peak, level[k]);
                out[i] = static_cast<float>(peak);
            }
            bool all = true;
            for (int i = a; i < z; ++i) all = all && has[i];
            if (!all) {
                for (int i = a; i < z; ++i) {
                    if (!has[i]) out[i] = static_cast<float>(interp(x[i], mid, level));
                }
            }
        }
    } else {
        for (int i = 0; i < ncols; ++i) out[i] = static_cast<float>(interp(x[i], mid, level));
    }
    for (int i = 0; i < ncols; ++i) {
        if (x[i] < f_start || x[i] > f_start + n * b) out[i] = std::numeric_limits<float>::quiet_NaN();
    }
    return out;
}

}  // namespace sdr_dsp
