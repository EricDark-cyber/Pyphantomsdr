#include "hfdl_decoder.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "audio_fx.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

using Complex = std::complex<double>;
using Matrix = std::vector<std::vector<Complex>>;

constexpr double BAUD = 1800.0;
constexpr double FS_B = 3600.0;
constexpr double CARRIER_HZ = 1440.0;
constexpr int N_A = 127;
constexpr int N_M = 127;
constexpr int N_M2 = 15;
constexpr int N_T = 15;
constexpr int N_T9 = 9;
constexpr int PREAMBLE = 2 * N_A + N_M + N_M2 + N_T9 * N_T;
constexpr int DATA = 30;
constexpr int FRAME = 45;
constexpr int TAP_LO = -8;
constexpr int TAP_HI = 15;
constexpr int PAD = 40;
constexpr int BEFORE = 13;
constexpr double FORGET = 0.5;
constexpr int PASSES = 2;
constexpr double DETECT_MIN = 0.13;

std::vector<uint8_t> a_bits() {
    const std::array<uint8_t, 16> bytes = {0x5B, 0xBC, 0x74, 0x57, 0x03, 0xD9, 0x89, 0x39,
                                           0xF2, 0x08, 0xD5, 0x36, 0x94, 0x2C, 0x32, 0xFE};
    std::vector<uint8_t> out;
    for (uint8_t value : bytes) {
        for (int bit = 7; bit >= 0; --bit) out.push_back((value >> bit) & 1U);
    }
    out.resize(N_A);
    return out;
}

std::vector<uint8_t> m_bits() {
    const char* text =
        "01110110111101000101100"
        "10111110001000000110011011"
        "00011100111010111000010011"
        "00000101010110100100101001"
        "11100100011010100001111111";
    std::vector<uint8_t> out;
    for (const char* p = text; *p; ++p) out.push_back(*p - '0');
    out.resize(N_M);
    return out;
}

std::vector<uint8_t> rolled_m_bits(int index) {
    static const std::array<int, 8> shifts = {72, 82, 113, 123, 61, 103, 93, 9};
    const auto base = m_bits();
    std::vector<uint8_t> out(N_M);
    for (int i = 0; i < N_M; ++i) out[i] = base[(i + shifts.at(index)) % N_M];
    return out;
}

std::vector<Complex> bpsk(const std::vector<uint8_t>& bits) {
    std::vector<Complex> out;
    out.reserve(bits.size());
    for (uint8_t bit : bits) out.emplace_back(1.0 - 2.0 * bit, 0.0);
    return out;
}

std::vector<Complex> a_symbols() {
    return bpsk(a_bits());
}

std::vector<Complex> t_symbols() {
    const std::array<uint8_t, N_T> bits = {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1};
    return bpsk(std::vector<uint8_t>(bits.begin(), bits.end()));
}

std::vector<Complex> constellation(int bps) {
    const int count = 1 << bps;
    std::vector<Complex> out(count);
    for (int value = 0; value < count; ++value) {
        const int rank = value ^ (value >> 1) ^ (value >> 2);
        const double phase = 2.0 * M_PI * rank / count;
        out[value] = {std::cos(phase), std::sin(phase)};
    }
    return out;
}

std::vector<double> scramble_signs() {
    uint32_t state = 0x4D4B;
    std::vector<double> out;
    for (int i = 0; i < 120; ++i) {
        const uint8_t bit = ((state >> 14) ^ state) & 1U;
        state = ((state << 1) | bit) & 0x7FFF;
        out.push_back(bit ? -1.0 : 1.0);
    }
    return out;
}

void fft_forward(std::vector<Complex>& values) {
    const int n = static_cast<int>(values.size());
    if (n <= 1) return;
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(values[i], values[j]);
    }
    for (int length = 2; length <= n; length <<= 1) {
        const double angle = -2.0 * M_PI / length;
        const Complex root(std::cos(angle), std::sin(angle));
        for (int i = 0; i < n; i += length) {
            Complex factor(1.0, 0.0);
            for (int j = 0; j < length / 2; ++j) {
                const Complex even = values[i + j];
                const Complex odd = values[i + j + length / 2] * factor;
                values[i + j] = even + odd;
                values[i + j + length / 2] = even - odd;
                factor *= root;
            }
        }
    }
}

Complex inner_conj(const std::vector<Complex>& a, const std::vector<Complex>& b) {
    Complex out(0.0, 0.0);
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) out += std::conj(a[i]) * b[i];
    return out;
}

double norm(const std::vector<Complex>& values) {
    double out = 0.0;
    for (const auto& value : values) out += std::norm(value);
    return out;
}

std::vector<Complex> solve_linear(Matrix a, std::vector<Complex> b) {
    const int n = static_cast<int>(b.size());
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        for (int row = col + 1; row < n; ++row) {
            if (std::abs(a[row][col]) > std::abs(a[pivot][col])) pivot = row;
        }
        if (std::abs(a[pivot][col]) < 1e-20) throw std::runtime_error("singular HFDL channel matrix");
        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            std::swap(b[pivot], b[col]);
        }
        for (int row = col + 1; row < n; ++row) {
            const Complex factor = a[row][col] / a[col][col];
            if (factor == Complex(0.0, 0.0)) continue;
            for (int k = col; k < n; ++k) a[row][k] -= factor * a[col][k];
            b[row] -= factor * b[col];
        }
    }
    std::vector<Complex> out(n);
    for (int row = n - 1; row >= 0; --row) {
        Complex value = b[row];
        for (int k = row + 1; k < n; ++k) value -= a[row][k] * out[k];
        out[row] = value / a[row][row];
    }
    return out;
}

Matrix inverse_matrix(const Matrix& input) {
    const int n = static_cast<int>(input.size());
    Matrix a = input;
    Matrix out(n, std::vector<Complex>(n, Complex(0.0, 0.0)));
    for (int i = 0; i < n; ++i) out[i][i] = 1.0;
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        for (int row = col + 1; row < n; ++row) {
            if (std::abs(a[row][col]) > std::abs(a[pivot][col])) pivot = row;
        }
        if (std::abs(a[pivot][col]) < 1e-20) throw std::runtime_error("singular HFDL data matrix");
        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            std::swap(out[pivot], out[col]);
        }
        const Complex divisor = a[col][col];
        for (int k = 0; k < n; ++k) {
            a[col][k] /= divisor;
            out[col][k] /= divisor;
        }
        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            const Complex factor = a[row][col];
            if (factor == Complex(0.0, 0.0)) continue;
            for (int k = 0; k < n; ++k) {
                a[row][k] -= factor * a[col][k];
                out[row][k] -= factor * out[col][k];
            }
        }
    }
    return out;
}

std::vector<Complex> least_squares(const Matrix& design, const std::vector<Complex>& observed,
                                   double ridge_relative = 1e-9) {
    const int n = design.empty() ? 0 : static_cast<int>(design[0].size());
    Matrix normal(n, std::vector<Complex>(n, Complex(0.0, 0.0)));
    std::vector<Complex> rhs(n, Complex(0.0, 0.0));
    for (size_t row = 0; row < design.size(); ++row) {
        for (int i = 0; i < n; ++i) {
            rhs[i] += std::conj(design[row][i]) * observed[row];
            for (int j = 0; j < n; ++j) normal[i][j] += std::conj(design[row][i]) * design[row][j];
        }
    }
    double trace = 0.0;
    for (int i = 0; i < n; ++i) trace += normal[i][i].real();
    const double ridge = ridge_relative * std::max(trace / std::max(n, 1), 1e-12);
    for (int i = 0; i < n; ++i) normal[i][i] += ridge;
    return solve_linear(std::move(normal), std::move(rhs));
}

std::vector<Complex> stuff_symbols(const std::vector<Complex>& symbols) {
    std::vector<Complex> out(2 * symbols.size() + 2 * PAD, Complex(0.0, 0.0));
    for (size_t i = 0; i < symbols.size(); ++i) out[PAD + 2 * i] = symbols[i];
    return out;
}

Matrix design_matrix(const std::vector<Complex>& symbols, const std::vector<int>& rows, int lo, int hi) {
    const auto stuffed = stuff_symbols(symbols);
    Matrix out(rows.size(), std::vector<Complex>(hi - lo + 1));
    for (size_t r = 0; r < rows.size(); ++r) {
        for (int tap = lo; tap <= hi; ++tap) {
            const int index = rows[r] - tap + PAD;
            if (index >= 0 && index < static_cast<int>(stuffed.size())) out[r][tap - lo] = stuffed[index];
        }
    }
    return out;
}

std::vector<Complex> matrix_vector(const Matrix& matrix, const std::vector<Complex>& vector) {
    std::vector<Complex> out(matrix.size(), Complex(0.0, 0.0));
    for (size_t row = 0; row < matrix.size(); ++row) {
        for (size_t col = 0; col < vector.size() && col < matrix[row].size(); ++col) {
            out[row] += matrix[row][col] * vector[col];
        }
    }
    return out;
}

std::vector<std::array<Complex, 16>> corr_segments(const std::vector<std::vector<Complex>>& windows) {
    const auto a = a_symbols();
    std::vector<std::array<Complex, 16>> out(windows.size());
    for (size_t row = 0; row < windows.size(); ++row) {
        out[row].fill(Complex(0.0, 0.0));
        for (int i = 0; i < N_A && i < static_cast<int>(windows[row].size()); ++i) {
            out[row][i / 8] += windows[row][i] * a[i].real();
        }
    }
    return out;
}

}  // namespace

HFDLDemodulator::HFDLDemodulator(double fs, Callback callback)
    : fs_(fs), ok_(fs >= 2.0 * (CARRIER_HZ + 1300.0)), callback_(std::move(callback)) {
    const int ntaps = static_cast<int>(5.5 * fs / 950.0) | 1;
    const auto taps = lowpass_taps(1825.0, fs, ntaps);
    taps_.assign(taps.begin(), taps.end());
    fir_history_.assign(taps_.size() - 1, Complex(0.0, 0.0));
}

void HFDLDemodulator::process(const std::vector<float>& audio) {
    if (audio.empty() || !ok_) return;
    const double w = 2.0 * M_PI * CARRIER_HZ / fs_;
    std::vector<Complex> input = fir_history_;
    input.reserve(fir_history_.size() + audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        const double phase = -(phi_ + w * i);
        input.emplace_back(audio[i] * std::cos(phase), audio[i] * std::sin(phase));
    }
    phi_ = std::fmod(phi_ + w * audio.size(), 2.0 * M_PI);
    if (phi_ < 0) phi_ += 2.0 * M_PI;
    const size_t length = taps_.size();
    std::vector<Complex> filtered(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        Complex sum(0.0, 0.0);
        for (size_t k = 0; k < length; ++k) sum += input[i + k] * static_cast<double>(taps_[length - 1 - k]);
        filtered[i] = sum;
    }
    fir_history_.assign(input.end() - static_cast<std::ptrdiff_t>(length - 1), input.end());
    filtered_buffer_.insert(filtered_buffer_.end(), filtered.begin(), filtered.end());
    const double step = fs_ / FS_B;
    const int count = static_cast<int>(std::ceil((static_cast<double>(filtered_buffer_.size()) - 2.0 -
                                                   resample_position_) / step));
    if (count > 0) {
        std::vector<Complex> output;
        output.reserve(count);
        for (int j = 0; j < count; ++j) {
            const double position = resample_position_ + step * j;
            const int i = static_cast<int>(std::floor(position));
            const double mu = position - i;
            if (i < 1 || i + 2 >= static_cast<int>(filtered_buffer_.size())) continue;
            const auto& f = filtered_buffer_;
            output.push_back(f[i - 1] * (-mu * (mu - 1.0) * (mu - 2.0) / 6.0)
                             + f[i] * ((mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0)
                             + f[i + 1] * (-(mu + 1.0) * mu * (mu - 2.0) / 2.0)
                             + f[i + 2] * ((mu + 1.0) * mu * (mu - 1.0) / 6.0));
        }
        const double next = resample_position_ + step * count;
        const int64_t drop = std::min(static_cast<int64_t>(std::floor(next)) - 1,
                                      static_cast<int64_t>(filtered_buffer_.size()));
        if (drop > 0) filtered_buffer_.erase(filtered_buffer_.begin(), filtered_buffer_.begin() + drop);
        resample_position_ = next - drop;
        baseband_.insert(baseband_.end(), output.begin(), output.end());
        const int keep = static_cast<int>(16 * FS_B);
        if (static_cast<int>(baseband_.size()) > keep) {
            const int remove = static_cast<int>(baseband_.size()) - keep;
            baseband_origin_ += remove;
            baseband_.erase(baseband_.begin(), baseband_.begin() + remove);
        }
    }
    const int64_t end = baseband_origin_ + static_cast<int64_t>(baseband_.size());
    if (end - last_job_ >= static_cast<int64_t>(0.25 * FS_B)) {
        last_job_ = end;
        scan();
    }
}

void HFDLDemodulator::flush() {
    if (!ok_) return;
    process(std::vector<float>(static_cast<size_t>(0.5 * fs_), 0.0f));
    scan();
}

bool HFDLDemodulator::detect(int64_t a, int64_t b, int64_t& n0, double& frequency) const {
    const int64_t segment_start = a - baseband_origin_;
    const int64_t segment_length = b - a + 2 * N_A - 1;
    const int window_count = static_cast<int>(segment_length - (2 * N_A - 1)) + 1;
    if (window_count <= 0) return false;
    std::vector<double> scores(window_count, 0.0);
    std::vector<int> peaks(window_count, 0);
    const auto a_sym = a_symbols();
    for (int window = 0; window < window_count; ++window) {
        const int64_t start = segment_start + window;
        std::vector<Complex> samples;
        samples.reserve(N_A);
        double energy = 0.0;
        for (int i = 0; i < N_A; ++i) {
            const auto value = baseband_[start + 2 * i];
            samples.push_back(value);
            energy += std::norm(value);
        }
        auto correlations = corr_segments({samples})[0];
        std::vector<Complex> spectrum(64, Complex(0.0, 0.0));
        for (int i = 0; i < 16; ++i) spectrum[i] = correlations[i];
        fft_forward(spectrum);
        int best = 0;
        double best_power = -1.0;
        for (int k = 0; k < 64; ++k) {
            const double power = std::norm(spectrum[k]);
            if (power > best_power) {
                best_power = power;
                best = k;
            }
        }
        peaks[window] = best;
        scores[window] = best_power / (N_A * (energy + 1e-20));
    }
    int skip = -1;
    for (int i = 0; i < window_count; ++i) {
        if (scores[i] < DETECT_MIN || i <= skip) continue;
        int best = i;
        const int end = std::min(i + 6, window_count);
        for (int j = i + 1; j < end; ++j) if (scores[j] > scores[best]) best = j;
        skip = best + 3;
        n0 = a + best;
        const int k = peaks[best];
        frequency = (k < 32 ? k : k - 64) * BAUD / (64.0 * 8.0);
        const int64_t second_start = n0 + 2 * N_A - baseband_origin_;
        if (second_start < 0 || second_start + 2 * (N_A - 1) >= static_cast<int64_t>(baseband_.size())) continue;
        Complex sum(0.0, 0.0);
        double energy = 0.0;
        for (int j = 0; j < N_A; ++j) {
            const auto value = baseband_[second_start + 2 * j];
            const double phase = -2.0 * M_PI * frequency * j / BAUD;
            sum += value * a_sym[j] * Complex(std::cos(phase), std::sin(phase));
            energy += std::norm(value);
        }
        const double second_score = std::norm(sum) / (N_A * (energy + 1e-20));
        if (second_score >= DETECT_MIN) return true;
    }
    return false;
}

void HFDLDemodulator::scan() {
    const int64_t end = baseband_origin_ + static_cast<int64_t>(baseband_.size());
    while (true) {
        if (!pending_.active) {
            const int64_t a = std::max(scan_position_, baseband_origin_ + PAD);
            int64_t b = end - (4 * N_A + PAD);
            if (b <= a) return;
            b = std::min(b, a + 2048);
            int64_t n0 = 0;
            double frequency = 0.0;
            if (!detect(a, b, n0, frequency)) {
                scan_position_ = b;
                continue;
            }
            pending_ = Pending{};
            pending_.active = true;
            pending_.n0 = n0;
            pending_.frequency = frequency;
        }
        if (pending_.n0 - PAD < baseband_origin_) {
            pending_ = Pending{};
            scan_position_ = baseband_origin_ + PAD;
            continue;
        }
        if (pending_.mode < 0) {
            if (end < pending_.n0 + 2 * PREAMBLE + PAD) return;
            if (!acquire()) {
                scan_position_ = pending_.n0 + 2 * N_A;
                pending_ = Pending{};
                continue;
            }
        }
        const auto& mode = hfdl_mode(pending_.mode);
        const int total = PREAMBLE + FRAME * mode.frames;
        if (end < pending_.n0 + 2 * total + PAD) return;
        scan_position_ = pending_.n0 + 2 * total - 2 * N_T;
        try {
            demodulate();
        } catch (const std::exception&) {
        }
        pending_ = Pending{};
    }
}

bool HFDLDemodulator::acquire() {
    const int64_t raw_start = pending_.n0 - PAD - baseband_origin_;
    const int raw_length = 2 * PREAMBLE + 2 * PAD;
    if (raw_start < 0 || raw_start + raw_length > static_cast<int64_t>(baseband_.size())) return false;
    std::vector<Complex> raw(baseband_.begin() + raw_start, baseband_.begin() + raw_start + raw_length);
    std::vector<Complex> first_a, second_a;
    for (int i = 0; i < N_A; ++i) {
        first_a.push_back(raw[PAD + 2 * i]);
        second_a.push_back(raw[PAD + 2 * N_A + 2 * i]);
    }
    const auto correlations = corr_segments({first_a, second_a});
    std::vector<double> spectrum_sum(1024, 0.0);
    for (const auto& correlation : correlations) {
        std::vector<Complex> spectrum(1024, Complex(0.0, 0.0));
        for (int i = 0; i < 16; ++i) spectrum[i] = correlation[i];
        fft_forward(spectrum);
        for (int k = 0; k < 1024; ++k) spectrum_sum[k] += std::norm(spectrum[k]);
    }
    const int k = static_cast<int>(std::max_element(spectrum_sum.begin(), spectrum_sum.end()) - spectrum_sum.begin());
    double frequency = (k < 512 ? k : k - 1024) * BAUD / (1024.0 * 8.0);
    const auto a_sym = a_symbols();
    Complex c1(0.0, 0.0), c2(0.0, 0.0);
    for (int i = 0; i < N_A; ++i) {
        const double phase = -2.0 * M_PI * frequency * i / BAUD;
        const Complex rotation(std::cos(phase), std::sin(phase));
        c1 += first_a[i] * a_sym[i] * rotation;
        c2 += second_a[i] * a_sym[i] * rotation;
    }
    c2 *= Complex(std::cos(-2.0 * M_PI * frequency * N_A / BAUD),
                  std::sin(-2.0 * M_PI * frequency * N_A / BAUD));
    double best_delta = 0.0;
    double best_sign = 1.0;
    bool have_best = false;
    for (double sign : {1.0, -1.0}) {
        const double delta = std::arg(sign * c2 * std::conj(c1)) / (2.0 * M_PI * N_A / BAUD);
        if (!have_best || std::abs(delta) < std::abs(best_delta)) {
            best_delta = delta;
            best_sign = sign;
            have_best = true;
        }
    }
    frequency += best_delta;
    const double sign_a2 = best_sign;
    auto rotate = [&](double freq) {
        std::vector<Complex> out(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            const double phase = -2.0 * M_PI * freq * (static_cast<double>(i) - PAD) / FS_B;
            out[i] = raw[i] * Complex(std::cos(phase), std::sin(phase));
        }
        return out;
    };
    std::vector<Complex> r = rotate(frequency);
    std::vector<Complex> known = a_sym;
    for (const auto& value : a_sym) known.push_back(sign_a2 * value);
    std::vector<int> rows;
    for (int row = TAP_HI; row < 2 * static_cast<int>(known.size()) - 1 + TAP_LO; ++row) rows.push_back(row);
    auto observed = [&](const std::vector<int>& indices, const std::vector<Complex>& values) {
        std::vector<Complex> out;
        out.reserve(indices.size());
        for (int row : indices) out.push_back(values[row + PAD]);
        return out;
    };
    Matrix design = design_matrix(known, rows, TAP_LO, TAP_HI);
    std::vector<Complex> channel = least_squares(design, observed(rows, r));

    std::vector<int> rows_m;
    for (int row = 2 * 2 * N_A + TAP_HI; row < 2 * (2 * N_A + N_M + N_M2) - 1 + TAP_LO; ++row) rows_m.push_back(row);
    std::array<double, 8> scores{};
    for (int index = 0; index < 8; ++index) {
        std::vector<Complex> symbols(2 * N_A, Complex(0.0, 0.0));
        const auto m = bpsk(rolled_m_bits(index));
        symbols.insert(symbols.end(), m.begin(), m.end());
        symbols.insert(symbols.end(), m.begin(), m.begin() + N_M2);
        const Matrix model_design = design_matrix(symbols, rows_m, TAP_LO, TAP_HI);
        const auto model = matrix_vector(model_design, channel);
        const auto target = observed(rows_m, r);
        scores[index] = inner_conj(model, target).real() /
                        (std::sqrt(norm(model) * norm(target)) + 1e-20);
    }
    const int index = static_cast<int>(std::max_element(scores.begin(), scores.end(),
        [](double a, double b) { return std::abs(a) < std::abs(b); }) - scores.begin());
    double other_max = 0.0;
    for (int i = 0; i < 8; ++i) if (i != index) other_max = std::max(other_max, std::abs(scores[i]));
    if (std::abs(scores[index]) < 0.3 || std::abs(scores[index]) < 1.6 * other_max) return false;
    const double sign_m = scores[index] > 0.0 ? 1.0 : -1.0;

    std::vector<int> rows_t;
    for (int row = 2 * (PREAMBLE - N_T9 * N_T) + TAP_HI; row < 2 * PREAMBLE - 1 + TAP_LO; ++row) rows_t.push_back(row);
    std::vector<Complex> t_symbols_value = t_symbols();
    std::vector<Complex> t_model_symbols(PREAMBLE - N_T9 * N_T, Complex(0.0, 0.0));
    for (int i = 0; i < N_T9; ++i) t_model_symbols.insert(t_model_symbols.end(), t_symbols_value.begin(), t_symbols_value.end());
    const Matrix t_design = design_matrix(t_model_symbols, rows_t, TAP_LO, TAP_HI);
    const auto t_model = matrix_vector(t_design, channel);
    const double sign_t = inner_conj(t_model, observed(rows_t, r)).real() >= 0.0 ? 1.0 : -1.0;

    pending_.mode = index;
    pending_.signs = {sign_a2, sign_m, sign_t};
    pending_.known = hfdl_preamble_symbols(index, sign_a2, sign_m, sign_t);
    rows.clear();
    for (int row = TAP_HI; row < 2 * PREAMBLE - 1 + TAP_LO; ++row) rows.push_back(row);
    design = design_matrix(pending_.known, rows, TAP_LO, TAP_HI);
    const int block_count = 8;
    for (int iteration = 0; iteration < 3; ++iteration) {
        channel = least_squares(design, observed(rows, r));
        const auto model = matrix_vector(design, channel);
        const int n = static_cast<int>(rows.size());
        std::vector<double> phases;
        std::vector<double> centres;
        int begin = 0;
        for (int block = 0; block < block_count; ++block) {
            const int base = n / block_count;
            const int remainder = n % block_count;
            const int length = base + (block < remainder ? 1 : 0);
            const int finish = begin + length;
            std::vector<Complex> model_block(model.begin() + begin, model.begin() + finish);
            std::vector<Complex> target_block;
            for (int i = begin; i < finish; ++i) target_block.push_back(r[rows[i] + PAD]);
            double phase = std::arg(inner_conj(model_block, target_block));
            if (!phases.empty()) {
                while (phase - phases.back() > M_PI) phase -= 2.0 * M_PI;
                while (phase - phases.back() < -M_PI) phase += 2.0 * M_PI;
            }
            phases.push_back(phase);
            double centre = 0.0;
            for (int i = begin; i < finish; ++i) centre += rows[i];
            centres.push_back(centre / length / FS_B);
            begin = finish;
        }
        double x_mean = std::accumulate(centres.begin(), centres.end(), 0.0) / centres.size();
        double y_mean = std::accumulate(phases.begin(), phases.end(), 0.0) / phases.size();
        double numerator = 0.0, denominator = 0.0;
        for (size_t i = 0; i < centres.size(); ++i) {
            numerator += (centres[i] - x_mean) * (phases[i] - y_mean);
            denominator += (centres[i] - x_mean) * (centres[i] - x_mean);
        }
        const double slope = denominator > 0.0 ? numerator / denominator / (2.0 * M_PI) : 0.0;
        if (std::abs(slope) < 0.02) break;
        frequency += slope;
        r = rotate(frequency);
    }
    channel = least_squares(design, observed(rows, r));
    const auto model = matrix_vector(design, channel);
    const auto target = observed(rows, r);
    double error = 0.0;
    for (size_t i = 0; i < model.size(); ++i) error += std::norm(target[i] - model[i]);
    const double noise = error / model.size() * model.size() / std::max(1, static_cast<int>(model.size() - channel.size()));
    const double signal = norm(model) / model.size();
    if (signal < 0.4 * noise) return false;
    pending_.frequency = frequency;
    pending_.channel = channel;
    pending_.noise = std::max(noise, 1e-12 * signal);
    pending_.signal = signal;
    return true;
}

void HFDLDemodulator::demodulate() {
    const auto& mode = hfdl_mode(pending_.mode);
    const int total = PREAMBLE + FRAME * mode.frames;
    const int64_t raw_start = pending_.n0 - PAD - baseband_origin_;
    const int raw_length = 2 * total + 2 * PAD;
    if (raw_start < 0 || raw_start + raw_length > static_cast<int64_t>(baseband_.size())) return;
    std::vector<Complex> raw(baseband_.begin() + raw_start, baseband_.begin() + raw_start + raw_length);
    std::vector<Complex> r(raw_length);
    for (int i = 0; i < raw_length; ++i) {
        const double phase = -2.0 * M_PI * pending_.frequency * (i - PAD) / FS_B;
        r[i] = raw[i] * Complex(std::cos(phase), std::sin(phase));
    }
    std::vector<Complex> symbols(total, Complex(0.0, 0.0));
    std::copy(pending_.known.begin(), pending_.known.end(), symbols.begin());
    const auto t_sym = t_symbols();
    for (int frame = 0; frame < mode.frames; ++frame) {
        const int k0 = PREAMBLE + FRAME * frame;
        for (int i = 0; i < N_T; ++i) symbols[k0 + DATA + i] = pending_.signs[2] * t_sym[i];
    }

    double max_power = 0.0;
    for (const auto& value : pending_.channel) max_power = std::max(max_power, std::norm(value));
    const double threshold = std::max(0.003 * max_power, 8.0 * pending_.noise / PREAMBLE);
    std::vector<int> strong;
    for (int i = 0; i < static_cast<int>(pending_.channel.size()); ++i) {
        if (std::norm(pending_.channel[i]) > threshold) strong.push_back(i);
    }
    int lo = TAP_LO, hi = TAP_HI;
    if (!strong.empty()) {
        lo = std::max(TAP_LO, TAP_LO + strong.front() - 3);
        hi = std::min(TAP_HI, TAP_LO + strong.back() + 3);
    }
    while (hi - lo < 9) {
        lo = std::max(TAP_LO, lo - 1);
        hi = std::min(TAP_HI, hi + 1);
    }
    const int ntap = hi - lo + 1;
    std::vector<int> rows;
    for (int row = hi; row < 2 * PREAMBLE + lo; ++row) rows.push_back(row);
    const std::vector<Complex> preamble_symbols(symbols.begin(), symbols.begin() + PREAMBLE);
    const Matrix design = design_matrix(preamble_symbols, rows, lo, hi);
    const double weight = (2.0 * FRAME / (1.0 - FORGET)) / rows.size();
    Matrix R(ntap, std::vector<Complex>(ntap, Complex(0.0, 0.0)));
    std::vector<Complex> v(ntap, Complex(0.0, 0.0));
    for (size_t row = 0; row < design.size(); ++row) {
        const Complex observed = r[rows[row] + PAD];
        for (int i = 0; i < ntap; ++i) {
            v[i] += weight * std::conj(design[row][i]) * observed;
            for (int j = 0; j < ntap; ++j) R[i][j] += weight * std::conj(design[row][i]) * design[row][j];
        }
    }
    double trace = 0.0;
    for (int i = 0; i < ntap; ++i) trace += R[i][i].real();
    const double ridge_value = 1e-6 * trace / ntap;
    auto ridged = [&](const Matrix& input) {
        Matrix out = input;
        for (int i = 0; i < ntap; ++i) out[i][i] += ridge_value;
        return out;
    };
    std::vector<Complex> channel = solve_linear(ridged(R), v);
    double noise = pending_.noise;

    std::vector<int> rows_d;
    for (int row = lo; row < 2 * (DATA - 1) + hi + 1; ++row) rows_d.push_back(row);
    std::vector<int> ksym;
    for (int value = -BEFORE; value < FRAME; ++value) ksym.push_back(value);
    const int local_size = BEFORE + FRAME;
    std::vector<std::vector<int>> index_g(rows_d.size(), std::vector<int>(ksym.size(), ntap));
    for (size_t row = 0; row < rows_d.size(); ++row) {
        for (size_t col = 0; col < ksym.size(); ++col) {
            const int tap = rows_d[row] - 2 * ksym[col];
            if (tap >= lo && tap <= hi) index_g[row][col] = tap - lo;
        }
    }
    std::vector<int> known_columns;
    for (int i = 0; i < BEFORE; ++i) known_columns.push_back(i);
    for (int i = BEFORE + DATA; i < local_size; ++i) known_columns.push_back(i);
    std::vector<int> rows_u;
    for (int row = lo; row < 2 * FRAME + lo; ++row) rows_u.push_back(row);
    std::vector<std::vector<int>> index_s(rows_u.size(), std::vector<int>(ntap, local_size));
    for (size_t row = 0; row < rows_u.size(); ++row) {
        for (int tap_index = 0; tap_index < ntap; ++tap_index) {
            const int q = rows_u[row] - (lo + tap_index);
            if (q % 2 == 0 && q / 2 >= -BEFORE && q / 2 < FRAME) index_s[row][tap_index] = q / 2 + BEFORE;
        }
    }

    const auto points = constellation(mode.bps);
    const int point_count = static_cast<int>(points.size());
    std::vector<std::vector<bool>> ones(mode.bps, std::vector<bool>(point_count));
    for (int bit = 0; bit < mode.bps; ++bit) {
        for (int value = 0; value < point_count; ++value) ones[bit][value] = (value >> (mode.bps - 1 - bit)) & 1;
    }
    std::vector<std::vector<double>> llr(mode.frames * DATA, std::vector<double>(mode.bps, 0.0));
    const auto scramble = scramble_signs();

    for (int frame = 0; frame < mode.frames; ++frame) {
        const int k0 = PREAMBLE + FRAME * frame;
        std::vector<Complex> local;
        for (int i = k0 - BEFORE; i < k0 + FRAME; ++i) local.push_back(symbols[i]);
        local.push_back(Complex(0.0, 0.0));
        std::vector<double> scr(DATA);
        for (int i = 0; i < DATA; ++i) scr[i] = scramble[(DATA * frame + i) % 120];
        std::vector<Complex> ru;
        for (int row : rows_u) ru.push_back(r[2 * k0 + row + PAD]);
        std::vector<Complex> channel_now = channel;
        double noise_now = noise;
        Matrix R_new = R;
        std::vector<Complex> v_new = v;
        std::vector<std::vector<double>> probabilities(DATA, std::vector<double>(point_count, 0.0));
        for (int pass = 0; pass < PASSES; ++pass) {
            std::vector<Complex> extended = channel_now;
            extended.push_back(Complex(0.0, 0.0));
            Matrix G(rows_d.size(), std::vector<Complex>(local_size, Complex(0.0, 0.0)));
            for (size_t row = 0; row < rows_d.size(); ++row) {
                for (size_t col = 0; col < local_size; ++col) G[row][col] = extended[index_g[row][col]];
            }
            std::vector<Complex> rx(rows_d.size());
            for (size_t row = 0; row < rows_d.size(); ++row) {
                Complex known_value(0.0, 0.0);
                for (int col : known_columns) known_value += G[row][col] * local[col];
                rx[row] = r[2 * k0 + rows_d[row] + PAD] - known_value;
            }
            Matrix data_design(rows_d.size(), std::vector<Complex>(DATA, Complex(0.0, 0.0)));
            for (size_t row = 0; row < rows_d.size(); ++row) {
                for (int col = 0; col < DATA; ++col) data_design[row][col] = G[row][BEFORE + col];
            }
            Matrix normal(DATA, std::vector<Complex>(DATA, Complex(0.0, 0.0)));
            std::vector<Complex> rhs(DATA, Complex(0.0, 0.0));
            for (size_t row = 0; row < data_design.size(); ++row) {
                for (int i = 0; i < DATA; ++i) {
                    rhs[i] += std::conj(data_design[row][i]) * rx[row];
                    for (int j = 0; j < DATA; ++j) normal[i][j] += std::conj(data_design[row][i]) * data_design[row][j];
                }
            }
            for (int i = 0; i < DATA; ++i) normal[i][i] += noise_now;
            const Matrix inverse = inverse_matrix(normal);
            const auto estimate = matrix_vector(inverse, rhs);
            std::vector<double> gain(DATA), nu(DATA);
            for (int i = 0; i < DATA; ++i) {
                gain[i] = std::max(0.001, std::min(0.999, 1.0 - noise_now * inverse[i][i].real()));
                nu[i] = (1.0 - gain[i]) / gain[i];
            }
            for (int i = 0; i < DATA; ++i) {
                const Complex z = estimate[i] / gain[i] * scr[i];
                double maximum = -1e300;
                std::vector<double> logp(point_count);
                for (int point = 0; point < point_count; ++point) {
                    logp[point] = -std::norm(z - points[point]) / nu[i];
                    maximum = std::max(maximum, logp[point]);
                }
                double sum = 0.0;
                for (int point = 0; point < point_count; ++point) {
                    probabilities[i][point] = std::exp(logp[point] - maximum);
                    sum += probabilities[i][point];
                }
                Complex mean(0.0, 0.0);
                for (int point = 0; point < point_count; ++point) {
                    probabilities[i][point] /= sum;
                    mean += probabilities[i][point] * points[point];
                }
                local[BEFORE + i] = mean * scr[i];
            }
            Matrix S(rows_u.size(), std::vector<Complex>(ntap, Complex(0.0, 0.0)));
            for (size_t row = 0; row < rows_u.size(); ++row) {
                for (int col = 0; col < ntap; ++col) S[row][col] = local[index_s[row][col]];
            }
            R_new.assign(ntap, std::vector<Complex>(ntap, Complex(0.0, 0.0)));
            v_new.assign(ntap, Complex(0.0, 0.0));
            for (int i = 0; i < ntap; ++i) {
                for (int j = 0; j < ntap; ++j) R_new[i][j] = FORGET * R[i][j];
                v_new[i] = FORGET * v[i];
            }
            for (size_t row = 0; row < S.size(); ++row) {
                for (int i = 0; i < ntap; ++i) {
                    v_new[i] += std::conj(S[row][i]) * ru[row];
                    for (int j = 0; j < ntap; ++j) R_new[i][j] += std::conj(S[row][i]) * S[row][j];
                }
            }
            channel_now = solve_linear(ridged(R_new), v_new);
            const auto residual = matrix_vector(S, channel_now);
            double error = 0.0;
            for (size_t i = 0; i < residual.size(); ++i) error += std::norm(ru[i] - residual[i]);
            noise_now = std::max(0.8 * noise_now + 0.2 * error / residual.size(), 1e-9 * pending_.signal);
        }
        for (int i = 0; i < DATA; ++i) {
            for (int bit = 0; bit < mode.bps; ++bit) {
                double zero = 0.0, one = 0.0;
                for (int point = 0; point < point_count; ++point) {
                    if (ones[bit][point]) one += probabilities[i][point];
                    else zero += probabilities[i][point];
                }
                llr[DATA * frame + i][bit] = std::log(one + 1e-30) - std::log(zero + 1e-30);
            }
            symbols[k0 + i] = local[BEFORE + i];
        }
        R = R_new;
        v = v_new;
        channel = channel_now;
        noise = noise_now;
    }

    std::vector<double> flat;
    flat.reserve(llr.size() * mode.bps);
    for (const auto& row : llr) for (double value : row) flat.push_back(std::max(-30.0, std::min(30.0, value)));
    const std::vector<int> permutation = hfdl_interleaver(mode.index);
    std::vector<double> coded(flat.size());
    for (size_t i = 0; i < flat.size(); ++i) coded[i] = flat[permutation[i]];
    if (mode.rep == 2) {
        std::vector<double> repeated;
        for (size_t i = 0; i + 1 < coded.size(); i += 2) repeated.push_back(coded[i] + coded[i + 1]);
        coded = std::move(repeated);
    }
    const auto bits = hfdl_viterbi(coded);
    std::vector<uint8_t> data;
    for (size_t i = 0; i + 7 < bits.size(); i += 8) {
        uint8_t value = 0;
        for (int bit = 0; bit < 8; ++bit) value |= bits[i + bit] << bit;
        data.push_back(value);
    }
    ++bursts_;
    HFDLPDU pdu;
    pdu.data = std::move(data);
    pdu.mode = mode.index;
    pdu.rate = mode.rate;
    pdu.snr = 10.0 * std::log10(pending_.signal / pending_.noise);
    pdu.offset = pending_.frequency;
    pdu.start = pending_.n0 / FS_B;
    pdu.taps_lo = lo;
    pdu.taps_hi = hi;
    pdu.signs = pending_.signs;
    pdu.simple = mode.simple;
    if (callback_ && callback_(pdu)) ++good_;
}

}  // namespace sdr_dsp
