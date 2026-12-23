#include "ft8_decoder.h"

#include <algorithm>
#include <complex>
#include <cmath>
#include <exception>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

#include "ft8.h"
#include "ldpc_decoder.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

using Complex = std::complex<double>;
constexpr int SPS = 32;
constexpr int MAX_CANDIDATES = 160;
constexpr int AP_MAX = 40;
constexpr int AP_ITERS = 100;
constexpr int AP_ERRORS = 36;
constexpr double SYNC_MIN = 1.2;

bool power_of_two(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

std::vector<Complex> fft_raw(const std::vector<Complex>& input, bool inverse);

std::vector<Complex> fft_radix2(const std::vector<Complex>& input, bool inverse) {
    const int n = static_cast<int>(input.size());
    std::vector<Complex> out = input;
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(out[i], out[j]);
    }
    for (int length = 2; length <= n; length <<= 1) {
        const double angle = (inverse ? 2.0 : -2.0) * M_PI / length;
        const Complex root(std::cos(angle), std::sin(angle));
        for (int i = 0; i < n; i += length) {
            Complex factor(1.0, 0.0);
            for (int j = 0; j < length / 2; ++j) {
                const Complex even = out[i + j];
                const Complex odd = out[i + j + length / 2] * factor;
                out[i + j] = even + odd;
                out[i + j + length / 2] = even - odd;
                factor *= root;
            }
        }
    }
    return out;
}

int smallest_factor(int n) {
    for (int p = 2; p * p <= n; ++p) if (n % p == 0) return p;
    return n;
}

std::vector<Complex> fft_bluestein(const std::vector<Complex>& input, bool inverse) {
    const int n = static_cast<int>(input.size());
    int size = 1;
    while (size < 2 * n - 1) size <<= 1;
    const double sign = inverse ? 1.0 : -1.0;
    std::vector<Complex> a(size, Complex(0.0, 0.0)), b(size, Complex(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        const long double phase = sign * M_PI * (static_cast<long double>(i) * i) / n;
        a[i] = input[i] * Complex(std::cos(phase), std::sin(phase));
    }
    for (int i = -(n - 1); i <= n - 1; ++i) {
        const long double phase = -sign * M_PI * (static_cast<long double>(i) * i) / n;
        const Complex value(std::cos(phase), std::sin(phase));
        b[i < 0 ? size + i : i] = value;
    }
    a = fft_radix2(a, false);
    b = fft_radix2(b, false);
    for (int i = 0; i < size; ++i) a[i] *= b[i];
    a = fft_radix2(a, true);
    std::vector<Complex> out(n);
    for (int k = 0; k < n; ++k) {
        const long double phase = sign * M_PI * (static_cast<long double>(k) * k) / n;
        out[k] = a[k] * Complex(std::cos(phase), std::sin(phase)) / static_cast<double>(size);
    }
    return out;
}

std::vector<Complex> fft_raw(const std::vector<Complex>& input, bool inverse) {
    const int n = static_cast<int>(input.size());
    if (n <= 1) return input;
    if (power_of_two(n)) return fft_radix2(input, inverse);
    const int factor = smallest_factor(n);
    if (factor == n) {
        if (n > 512) return fft_bluestein(input, inverse);
        std::vector<Complex> out(n, Complex(0.0, 0.0));
        const double sign = inverse ? 2.0 : -2.0;
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                const double phase = sign * M_PI * j * k / n;
                out[k] += input[j] * Complex(std::cos(phase), std::sin(phase));
            }
        }
        return out;
    }
    const int m = n / factor;
    std::vector<std::vector<Complex>> parts(factor, std::vector<Complex>(m));
    for (int r = 0; r < factor; ++r) {
        for (int j = 0; j < m; ++j) parts[r][j] = input[r + factor * j];
        parts[r] = fft_raw(parts[r], inverse);
    }
    std::vector<Complex> out(n);
    const double sign = inverse ? 2.0 : -2.0;
    for (int k = 0; k < n; ++k) {
        Complex sum(0.0, 0.0);
        for (int r = 0; r < factor; ++r) {
            const double phase = sign * M_PI * r * k / n;
            sum += parts[r][k % m] * Complex(std::cos(phase), std::sin(phase));
        }
        out[k] = sum;
    }
    return out;
}

std::vector<Complex> fft_transform(const std::vector<Complex>& input, bool inverse = false) {
    auto out = fft_raw(input, inverse);
    if (inverse && !out.empty()) {
        for (auto& value : out) value /= static_cast<double>(out.size());
    }
    return out;
}

double percentile(std::vector<double> values, double percent) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = (values.size() - 1) * percent / 100.0;
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = static_cast<size_t>(std::ceil(position));
    if (lower == upper) return values[lower];
    const double fraction = position - lower;
    return values[lower] + fraction * (values[upper] - values[lower]);
}

double parabola(double y0, double y1, double y2) {
    const double denominator = y0 - 2.0 * y1 + y2;
    if (denominator >= 0.0) return 0.0;
    return std::max(-0.5, std::min(0.5, 0.5 * (y0 - y2) / denominator));
}

Complex exp_phase(double phase) {
    return {std::cos(phase), std::sin(phase)};
}

unsigned int worker_count(size_t count) {
    unsigned int workers = std::thread::hardware_concurrency();
    if (workers == 0) workers = 1;
    workers = std::min(4U, workers);
    return static_cast<unsigned int>(std::max<size_t>(1, std::min<size_t>(workers, count)));
}

template <typename Function>
void parallel_for(size_t count, Function&& function, size_t minimum = 32) {
    const unsigned int workers = worker_count(count);
    if (count < minimum || workers == 1) {
        for (size_t i = 0; i < count; ++i) function(i);
        return;
    }
    const size_t block = (count + workers - 1) / workers;
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(workers);
    threads.reserve(workers);
    for (unsigned int worker = 0; worker < workers; ++worker) {
        const size_t begin = worker * block;
        const size_t end = std::min(count, begin + block);
        if (begin >= end) continue;
        threads.emplace_back([&, worker, begin, end] {
            try {
                for (size_t i = begin; i < end; ++i) function(i);
            } catch (...) {
                errors[worker] = std::current_exception();
            }
        });
    }
    for (auto& thread : threads) thread.join();
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
}

}  // namespace

struct FT8Demodulator::Impl {
    struct Mode {
        std::string name;
        int nsym = 79;
        int ntones = 8;
        int bps = 3;
        int min_sync = 7;
        double tsym = 0.16;
        double window = 18.0;
        double slot = 15.0;
        std::vector<int> gray;
        std::map<int, std::vector<int>> sync;
    };

    struct DemodResult {
        int candidate = 0;
        std::vector<Complex> cs;
        double frequency = 0.0;
        double start = 0.0;
    };

    double fs;
    Mode mode;
    int nsym, ntones, bps, min_sync;
    double tsym, tone, window, slot;
    int n_win, hop, nsps, nfft, nframes, nstarts;
    double bin_hz, step, df, fs_d;
    int n_d, i_lo, i_hi, q_lo, q_hi;
    std::vector<int> sync_pos, sync_tone, data_pos, gray, cq_pos;
    std::vector<uint8_t> cq_val;
    std::vector<Complex> sync_ref;
    std::vector<double> taper;
    LDPCDecoder ldpc;
    int last_candidates = 0;

    Impl(double fs_value, std::string mode_name, std::vector<int> cq_positions, std::vector<uint8_t> cq_values)
        : fs(fs_value), cq_pos(std::move(cq_positions)), cq_val(std::move(cq_values)) {
        if (mode_name == "FT4") {
            mode.name = "FT4";
            mode.nsym = 103;
            mode.ntones = 4;
            mode.bps = 2;
            mode.min_sync = 8;
            mode.tsym = 0.048;
            mode.window = 9.6;
            mode.slot = 7.5;
            mode.gray = {0, 1, 3, 2};
            mode.sync = {{0, {0, 1, 3, 2}}, {33, {1, 0, 2, 3}}, {66, {2, 3, 1, 0}}, {99, {3, 2, 0, 1}}};
        } else {
            mode.name = "FT8";
            mode.gray = {0, 1, 3, 2, 5, 6, 4, 7};
            mode.sync = {{0, {3, 1, 4, 0, 6, 5, 2}}, {36, {3, 1, 4, 0, 6, 5, 2}}, {72, {3, 1, 4, 0, 6, 5, 2}}};
        }
        nsym = mode.nsym;
        ntones = mode.ntones;
        bps = mode.bps;
        min_sync = mode.min_sync;
        tsym = mode.tsym;
        tone = 1.0 / tsym;
        window = mode.window;
        slot = mode.slot;
        n_win = static_cast<int>(std::nearbyint(window * fs));
        hop = static_cast<int>(std::nearbyint(3.0 * fs));
        nsps = static_cast<int>(std::nearbyint(tsym * fs));
        nfft = 2 * nsps;
        bin_hz = fs / nfft;
        step = tsym * fs / 4.0;
        nframes = static_cast<int>((n_win - nsps) / step) + 1;
        nstarts = nframes - 4 * (nsym - 1);
        const double f_hi = std::min(3200.0, fs / 2.0 - (ntones + 1) * tone);
        i_lo = static_cast<int>(std::ceil(100.0 / bin_hz));
        i_hi = static_cast<int>(std::floor(f_hi / bin_hz));
        fs_d = SPS / tsym;
        n_d = static_cast<int>(std::nearbyint(window * fs_d));
        df = fs / n_win;
        q_lo = -static_cast<int>(std::nearbyint(1.5 * tone / df));
        q_hi = static_cast<int>(std::nearbyint((ntones + 0.5) * tone / df));
        const int nt = static_cast<int>(std::nearbyint(tone / df));
        taper.assign(q_hi - q_lo + 1, 1.0);
        for (int i = 0; i < nt; ++i) {
            const double ramp = 0.5 - 0.5 * std::cos(M_PI * (i + 0.5) / nt);
            taper[i] = ramp;
            taper[taper.size() - 1 - i] = ramp;
        }
        for (const auto& entry : mode.sync) {
            for (int i = 0; i < static_cast<int>(entry.second.size()); ++i) {
                sync_pos.push_back(entry.first + i);
                sync_tone.push_back(entry.second[i]);
            }
        }
        for (int i = 0; i < nsym; ++i) {
            if (std::find(sync_pos.begin(), sync_pos.end(), i) == sync_pos.end()) data_pos.push_back(i);
        }
        gray = mode.gray;
        for (int symbol = 0; symbol < static_cast<int>(sync_pos.size()); ++symbol) {
            for (int n = 0; n < SPS; ++n) {
                sync_ref.push_back(exp_phase(-2.0 * M_PI * sync_tone[symbol] * n / SPS));
            }
        }
    }

    std::vector<std::pair<double, int>> candidates(const std::vector<float>& x);
    std::vector<std::vector<double>> sync_power(const std::vector<Complex>& z, const std::vector<int>& starts,
                                                 const std::vector<double>& deltas) const;
    bool demodulate(const std::vector<Complex>& spectrum, double f0, int j0, int candidate,
                    DemodResult& result) const;
    std::vector<std::array<double, 174>> bit_metrics(const std::vector<Complex>& cs) const;
    std::pair<std::vector<bool>, std::vector<std::array<uint8_t, 174>>> decode_batch(
        const std::vector<std::array<double, 174>>& metrics, int iters);
    std::vector<int> tones_of(const std::array<uint8_t, 174>& bits) const;
    int snr(const std::vector<Complex>& cs, const std::vector<int>& tones, double noise_sym) const;
    std::vector<FT8DecodeResult> one_pass(const std::vector<float>& audio);
};

std::vector<std::pair<double, int>> FT8Demodulator::Impl::candidates(const std::vector<float>& x) {
    const int columns = i_hi + 2 * ntones + 1;
    const int ni = i_hi - i_lo + 1;
    const int nj = nstarts;
    if (ni <= 0 || nj <= 0 || columns <= 0) return {};
    std::vector<std::vector<double>> power(nframes, std::vector<double>(columns, 0.0));
    parallel_for(static_cast<size_t>(nframes), [&](size_t frame_index) {
        const int frame = static_cast<int>(frame_index);
        const int start = static_cast<int>(std::nearbyint(frame * step));
        std::vector<Complex> row(nfft, Complex(0.0, 0.0));
        for (int j = 0; j < nsps && start + j < static_cast<int>(x.size()); ++j) row[j] = x[start + j];
        const auto spectrum = fft_transform(row);
        for (int k = 0; k < columns && k < static_cast<int>(spectrum.size()); ++k) power[frame][k] = std::norm(spectrum[k]);
    });
    std::vector<std::vector<double>> band(nframes, std::vector<double>(ni, 0.0));
    for (int frame = 0; frame < nframes; ++frame) {
        for (int tone_index = 0; tone_index < ntones; ++tone_index) {
            for (int i = 0; i < ni; ++i) band[frame][i] += power[frame][i_lo + 2 * tone_index + i];
        }
    }
    std::vector<std::vector<double>> sync_power(nj, std::vector<double>(ni, 0.0));
    std::vector<std::vector<double>> total(nj, std::vector<double>(ni, 0.0));
    for (size_t s = 0; s < sync_pos.size(); ++s) {
        const int pos = sync_pos[s];
        const int tone_index = sync_tone[s];
        for (int j = 0; j < nj; ++j) {
            for (int i = 0; i < ni; ++i) {
                sync_power[j][i] += power[4 * pos + j][i_lo + 2 * tone_index + i];
                total[j][i] += band[4 * pos + j][i];
            }
        }
    }
    std::vector<std::vector<double>> sync(nj, std::vector<double>(ni, 0.0));
    for (int j = 0; j < nj; ++j) {
        for (int i = 0; i < ni; ++i) sync[j][i] = sync_power[j][i] / ((total[j][i] - sync_power[j][i]) / (ntones - 1) + 1e-30);
    }
    std::vector<int> best_start(ni, 0);
    std::vector<double> reduced(ni, 0.0);
    for (int i = 0; i < ni; ++i) {
        int best = 0;
        for (int j = 1; j < nj; ++j) if (sync[j][i] > sync[best][i]) best = j;
        best_start[i] = best;
        reduced[i] = sync[best][i];
    }
    const double normalizer = percentile(reduced, 40.0) + 1e-30;
    for (double& value : reduced) value /= normalizer;
    std::vector<bool> peak(ni, false);
    for (int i = 0; i < ni; ++i) peak[i] = reduced[i] >= SYNC_MIN;
    for (int i = 1; i < ni; ++i) peak[i] = peak[i] && reduced[i] >= reduced[i - 1];
    for (int i = 0; i + 1 < ni; ++i) peak[i] = peak[i] && reduced[i] > reduced[i + 1];
    std::vector<int> order;
    for (int i = 0; i < ni; ++i) if (peak[i]) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return reduced[a] > reduced[b]; });
    if (order.size() > MAX_CANDIDATES) order.resize(MAX_CANDIDATES);
    std::vector<std::pair<double, int>> out;
    for (int i : order) out.emplace_back((i_lo + i) * bin_hz, best_start[i]);
    return out;
}

std::vector<std::vector<double>> FT8Demodulator::Impl::sync_power(const std::vector<Complex>& z,
                                                                    const std::vector<int>& starts,
                                                                    const std::vector<double>& deltas) const {
    std::vector<std::vector<double>> out(starts.size(), std::vector<double>(deltas.size(), 0.0));
    for (size_t s = 0; s < starts.size(); ++s) {
        for (size_t d = 0; d < deltas.size(); ++d) {
            double power = 0.0;
            for (size_t symbol = 0; symbol < sync_pos.size(); ++symbol) {
                Complex correlation(0.0, 0.0);
                for (int n = 0; n < SPS; ++n) {
                    const int index = starts[s] + sync_pos[symbol] * SPS + n;
                    if (index < 0 || index >= static_cast<int>(z.size())) continue;
                    const Complex rotation = exp_phase(-2.0 * M_PI * deltas[d] * n / SPS);
                    correlation += z[index] * sync_ref[symbol * SPS + n] * rotation;
                }
                power += std::norm(correlation);
            }
            out[s][d] = power;
        }
    }
    return out;
}

bool FT8Demodulator::Impl::demodulate(const std::vector<Complex>& spectrum, double f0, int j0, int candidate,
                                      DemodResult& result) const {
    const int k0 = static_cast<int>(std::nearbyint(f0 / df));
    if (k0 + q_lo < 0 || k0 + q_hi >= static_cast<int>(spectrum.size())) return false;
    std::vector<Complex> reduced(n_d, Complex(0.0, 0.0));
    for (int q = q_lo; q <= q_hi; ++q) {
        int index = q % n_d;
        if (index < 0) index += n_d;
        reduced[index] = spectrum[k0 + q] * taper[q - q_lo];
    }
    const auto z = fft_transform(reduced, true);
    int start = static_cast<int>(std::nearbyint(j0 * SPS / 4.0));
    std::vector<int> shifts;
    for (int i = -SPS / 4; i <= SPS / 4; ++i) shifts.push_back(i);
    std::vector<double> deltas;
    for (int i = 0; i < 11; ++i) deltas.push_back(-0.4 + 0.08 * i);
    double delta = 0.0;
    for (int iteration = 0; iteration < 2; ++iteration) {
        std::vector<int> shifted;
        for (int shift : shifts) shifted.push_back(start + shift);
        const auto powers = sync_power(z, shifted, {delta});
        int best = 0;
        for (int i = 1; i < static_cast<int>(powers.size()); ++i) if (powers[i][0] > powers[best][0]) best = i;
        start += shifts[best];
        const auto frequency_powers = sync_power(z, {start}, deltas);
        int best_delta = 0;
        for (int i = 1; i < static_cast<int>(deltas.size()); ++i) {
            if (frequency_powers[0][i] > frequency_powers[0][best_delta]) best_delta = i;
        }
        delta = deltas[best_delta];
    }
    std::vector<Complex> cs(nsym * ntones, Complex(0.0, 0.0));
    for (int symbol = 0; symbol < nsym; ++symbol) {
        std::vector<Complex> segment(SPS, Complex(0.0, 0.0));
        for (int n = 0; n < SPS; ++n) {
            const int index = start + symbol * SPS + n;
            if (index < 0 || index >= static_cast<int>(z.size())) continue;
            segment[n] = z[index] * exp_phase(-2.0 * M_PI * delta * n / SPS);
        }
        const auto transformed = fft_transform(segment);
        for (int tone_index = 0; tone_index < ntones; ++tone_index) cs[symbol * ntones + tone_index] = transformed[tone_index];
    }
    int hits = 0;
    for (size_t s = 0; s < sync_pos.size(); ++s) {
        int best = 0;
        for (int tone_index = 1; tone_index < ntones; ++tone_index) {
            if (std::abs(cs[sync_pos[s] * ntones + tone_index]) > std::abs(cs[sync_pos[s] * ntones + best])) best = tone_index;
        }
        if (best == sync_tone[s]) ++hits;
    }
    if (hits < min_sync) return false;
    const double time_step = deltas[1] - deltas[0];
    const auto time_powers = sync_power(z, {start - 1, start, start + 1}, {delta});
    const double fine_t = start + parabola(time_powers[0][0], time_powers[1][0], time_powers[2][0]);
    const auto frequency_powers = sync_power(z, {start}, {delta - time_step, delta, delta + time_step});
    const double fine_d = delta + time_step * parabola(frequency_powers[0][0], frequency_powers[0][1], frequency_powers[0][2]);
    result.candidate = candidate;
    result.cs = std::move(cs);
    result.frequency = k0 * df + fine_d * tone;
    result.start = fine_t / fs_d;
    return true;
}

std::vector<std::array<double, 174>> FT8Demodulator::Impl::bit_metrics(const std::vector<Complex>& cs) const {
    const int values = 1 << bps;
    const int rows = static_cast<int>(data_pos.size());
    std::vector<std::vector<double>> mag(rows, std::vector<double>(values, 0.0));
    for (int row = 0; row < rows; ++row) {
        for (int value = 0; value < values; ++value) {
            mag[row][value] = std::abs(cs[data_pos[row] * ntones + gray[value]]);
        }
    }
    std::vector<std::array<double, 174>> out;
    for (int normalized = 0; normalized < 2; ++normalized) {
        std::array<double, 174> flat{};
        for (int row = 0; row < rows; ++row) {
            double maximum = 0.0;
            for (double value : mag[row]) maximum = std::max(maximum, value);
            for (int bit = 0; bit < bps; ++bit) {
                double zero = -1e300, one = -1e300;
                for (int value = 0; value < values; ++value) {
                    const double measure = normalized ? mag[row][value] / (maximum + 1e-30) : mag[row][value];
                    const bool bit_one = (value >> (bps - 1 - bit)) & 1;
                    if (bit_one) one = std::max(one, measure);
                    else zero = std::max(zero, measure);
                }
                flat[row * bps + bit] = one - zero;
            }
        }
        double mean = std::accumulate(flat.begin(), flat.end(), 0.0) / flat.size();
        double variance = 0.0;
        for (double value : flat) variance += (value - mean) * (value - mean);
        const double deviation = std::sqrt(variance / flat.size());
        if (deviation <= 0.0) continue;
        for (int i = 0; i < 174; ++i) flat[i] = 5.66 * flat[i] / deviation;
        out.push_back(flat);
    }
    return out;
}

std::vector<int> FT8Demodulator::Impl::tones_of(const std::array<uint8_t, 174>& bits) const {
    std::vector<int> tones(nsym, 0);
    for (size_t i = 0; i < sync_pos.size(); ++i) tones[sync_pos[i]] = sync_tone[i];
    for (size_t row = 0; row < data_pos.size(); ++row) {
        int value = 0;
        for (int bit = 0; bit < bps; ++bit) value = (value << 1) | bits[row * bps + bit];
        tones[data_pos[row]] = gray[value];
    }
    return tones;
}

int FT8Demodulator::Impl::snr(const std::vector<Complex>& cs, const std::vector<int>& tones, double noise_sym) const {
    double signal = 0.0;
    for (int symbol = 0; symbol < nsym; ++symbol) signal += std::norm(cs[symbol * ntones + tones[symbol]]);
    signal /= nsym;
    const double ratio = std::max(signal / noise_sym - 1.0, 1e-3);
    return static_cast<int>(std::nearbyint(std::max(10.0 * std::log10(ratio) + 10.0 * std::log10(tone / 2500.0), -30.0)));
}

std::pair<std::vector<bool>, std::vector<std::array<uint8_t, 174>>> FT8Demodulator::Impl::decode_batch(
    const std::vector<std::array<double, 174>>& metrics, int iters) {
    if (metrics.size() < 32) return ldpc.decode(metrics, iters);
    const unsigned int workers = worker_count(metrics.size());
    const size_t block = (metrics.size() + workers - 1) / workers;
    std::vector<std::vector<std::array<double, 174>>> inputs(workers);
    std::vector<std::vector<bool>> done_parts(workers);
    std::vector<std::vector<std::array<uint8_t, 174>>> bits_parts(workers);
    parallel_for(workers, [&](size_t worker) {
        const size_t begin = worker * block;
        const size_t end = std::min(metrics.size(), begin + block);
        inputs[worker] = std::vector<std::array<double, 174>>(metrics.begin() + begin, metrics.begin() + end);
        LDPCDecoder local = ldpc;
        auto result = local.decode(inputs[worker], iters);
        done_parts[worker] = std::move(result.first);
        bits_parts[worker] = std::move(result.second);
    }, 1);
    std::vector<bool> done(metrics.size(), false);
    std::vector<std::array<uint8_t, 174>> bits(metrics.size());
    for (unsigned int worker = 0; worker < workers; ++worker) {
        const size_t begin = worker * block;
        const size_t end = std::min(metrics.size(), begin + block);
        for (size_t i = begin; i < end; ++i) {
            done[i] = done_parts[worker][i - begin];
            bits[i] = bits_parts[worker][i - begin];
        }
    }
    return {done, bits};
}

std::vector<FT8DecodeResult> FT8Demodulator::Impl::one_pass(const std::vector<float>& audio) {
    std::vector<float> x = audio;
    if (static_cast<int>(x.size()) < n_win) x.resize(n_win, 0.0f);
    if (static_cast<int>(x.size()) > n_win) x.resize(n_win);
    double mean = 0.0;
    for (float value : x) mean += value;
    mean /= x.size();
    bool nonzero = false;
    for (float& value : x) {
        value = static_cast<float>(value - mean);
        nonzero = nonzero || value != 0.0f;
    }
    if (!nonzero) {
        last_candidates = 0;
        return {};
    }
    const auto candidate_list = candidates(x);
    last_candidates = static_cast<int>(candidate_list.size());
    if (candidate_list.empty()) return {};
    std::vector<Complex> time(x.begin(), x.end());
    const auto full_spectrum = fft_transform(time);
    std::vector<Complex> spectrum(full_spectrum.begin(), full_spectrum.begin() + n_win / 2 + 1);
    const int band_begin = std::max(0, static_cast<int>(300.0 / df));
    const int band_end = std::min(static_cast<int>(spectrum.size()),
                                  static_cast<int>(std::min(2700.0, fs / 2.0 - 100.0) / df));
    std::vector<double> band;
    for (int i = band_begin; i < band_end; ++i) band.push_back(std::norm(spectrum[i]));
    const double noise_x = percentile(band, 25.0) / 0.2877 + 1e-30;
    const double noise_sym = SPS * noise_x / n_d;
    std::vector<std::array<double, 174>> metrics;
    std::vector<DemodResult> demodulated(candidate_list.size());
    std::vector<std::vector<std::array<double, 174>>> candidate_metrics(candidate_list.size());
    std::vector<uint8_t> valid(candidate_list.size(), 0);
    parallel_for(candidate_list.size(), [&](size_t candidate) {
        DemodResult result;
        if (!demodulate(spectrum, candidate_list[candidate].first, candidate_list[candidate].second,
                        static_cast<int>(candidate), result)) return;
        candidate_metrics[candidate] = bit_metrics(result.cs);
        demodulated[candidate] = std::move(result);
        valid[candidate] = 1;
    });
    std::vector<DemodResult> info;
    for (size_t candidate = 0; candidate < candidate_list.size(); ++candidate) {
        if (!valid[candidate]) continue;
        for (const auto& metric : candidate_metrics[candidate]) {
            metrics.push_back(metric);
            info.push_back(demodulated[candidate]);
        }
    }
    if (metrics.empty()) return {};
    auto decoded = decode_batch(metrics, 100);
    std::vector<bool> ok = decoded.first;
    auto bits = decoded.second;
    std::vector<bool> guessed(metrics.size(), false);
    std::vector<int> read;
    for (size_t k = 0; k < ok.size(); ++k) if (ok[k]) read.push_back(info[k].candidate);
    std::vector<int> todo, candidates_todo;
    for (size_t k = 0; k < ok.size(); ++k) {
        const int candidate = info[k].candidate;
        if (std::find(read.begin(), read.end(), candidate) != read.end()) continue;
        if (std::find(candidates_todo.begin(), candidates_todo.end(), candidate) == candidates_todo.end()) {
            if (static_cast<int>(candidates_todo.size()) >= AP_MAX) break;
            candidates_todo.push_back(candidate);
        }
        todo.push_back(static_cast<int>(k));
    }
    if (!todo.empty()) {
        std::vector<std::array<double, 174>> adjusted;
        for (int k : todo) adjusted.push_back(metrics[k]);
        for (auto& row : adjusted) {
            for (size_t i = 0; i < cq_pos.size(); ++i) row[cq_pos[i]] = cq_val[i] ? 30.0 : -30.0;
        }
        auto second = decode_batch(adjusted, AP_ITERS);
        for (size_t n = 0; n < second.first.size(); ++n) {
            if (!second.first[n]) continue;
            const int k = todo[n];
            int errors = 0;
            for (int i = 0; i < 174; ++i) errors += ((metrics[k][i] > 0.0) != (second.second[n][i] > 0));
            if (errors > AP_ERRORS) continue;
            ok[k] = true;
            bits[k] = second.second[n];
            guessed[k] = true;
        }
    }
    std::vector<FT8DecodeResult> out;
    for (size_t k = 0; k < ok.size(); ++k) {
        if (!ok[k]) continue;
        const auto& codeword = bits[k];
        if (std::none_of(codeword.begin(), codeword.begin() + 77, [](uint8_t bit) { return bit != 0; })) continue;
        const std::vector<uint8_t> with_crc(codeword.begin(), codeword.begin() + 91);
        if (!ft8_check_crc14(with_crc)) continue;
        FT8DecodeResult result;
        result.bits = codeword;
        result.tones = tones_of(codeword);
        result.frequency = info[k].frequency;
        result.start = info[k].start;
        result.guessed = guessed[k];
        const int a = std::max(0, static_cast<int>(std::max(result.frequency - 200.0, 0.0) / df));
        const int z = std::min(static_cast<int>(spectrum.size()),
                               static_cast<int>(std::min(result.frequency + 250.0, fs / 2.0) / df));
        double local = noise_x;
        if (z - a > 100) {
            std::vector<double> powers;
            for (int i = a; i < z; ++i) powers.push_back(std::norm(spectrum[i]));
            local = percentile(powers, 25.0) / 0.2877 + 1e-30;
        }
        result.snr = snr(info[k].cs, result.tones, SPS * std::min(local, noise_x) / n_d);
        out.push_back(std::move(result));
    }
    return out;
}

FT8Demodulator::FT8Demodulator(double fs, std::string mode, std::vector<int> cq_pos, std::vector<uint8_t> cq_val)
    : impl_(std::make_unique<Impl>(fs, std::move(mode), std::move(cq_pos), std::move(cq_val))) {}

FT8Demodulator::~FT8Demodulator() = default;

std::vector<FT8DecodeResult> FT8Demodulator::one_pass(const std::vector<float>& audio) {
    return impl_->one_pass(audio);
}

int FT8Demodulator::candidates() const {
    return impl_->last_candidates;
}

}  // namespace sdr_dsp
