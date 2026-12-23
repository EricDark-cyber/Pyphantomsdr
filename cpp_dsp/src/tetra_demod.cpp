#include "tetra_demod.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <tuple>
#include <utility>

namespace sdr_dsp {
namespace {

using ComplexDouble = std::complex<double>;

constexpr double PI = 3.14159265358979323846;
constexpr int MAX_MISSED_BURSTS = 40;
constexpr std::array<double, 4> STEPS = {PI / 4, 3 * PI / 4, -3 * PI / 4, -PI / 4};
constexpr std::array<std::array<int8_t, 2>, 4> BIT_MAP = {{
    {{0, 0}}, {{0, 1}}, {{1, 1}}, {{1, 0}}
}};

std::array<int8_t, TetraDemod::BSCH_LEN> make_scrambling() {
    constexpr std::array<int, 14> taps = {32, 26, 23, 22, 16, 12, 11, 10, 8, 7, 5, 4, 2, 1};
    std::array<int8_t, TetraDemod::BSCH_LEN> out{};
    uint32_t state = 3;
    for (size_t i = 0; i < out.size(); ++i) {
        int bit = 0;
        for (int tap : taps) bit ^= static_cast<int>((state >> (32 - tap)) & 1U);
        out[i] = static_cast<int8_t>(bit);
        state = (state >> 1) | (static_cast<uint32_t>(bit) << 31);
    }
    return out;
}

std::array<int, TetraDemod::BSCH_LEN> make_order() {
    std::array<int, TetraDemod::BSCH_LEN> out{};
    for (int i = 1; i <= TetraDemod::BSCH_LEN; ++i) out[i - 1] = (11 * i) % TetraDemod::BSCH_LEN;
    return out;
}

std::array<int, TetraDemod::BSCH_LEN> make_depuncture_index() {
    constexpr std::array<int, 4> puncture = {0, 1, 2, 5};
    std::array<int, TetraDemod::BSCH_LEN> out{};
    for (int i = 1; i <= TetraDemod::BSCH_LEN; ++i) {
        const int k = 8 * ((i - 1) / 3) + puncture[i - 3 * ((i - 1) / 3)];
        out[i - 1] = k - 1;
    }
    return out;
}

uint16_t crc16_raw(const std::vector<int8_t>& bits) {
    uint16_t crc = 0xFFFF;
    const size_t count = std::min<size_t>(bits.size(), 76);
    for (size_t i = 0; i < count; ++i) {
        const int x = ((crc >> 15) & 1) ^ static_cast<int>(bits[i]);
        crc = static_cast<uint16_t>((crc << 1) & 0xFFFF);
        if (x) crc ^= 0x1021;
    }
    return crc;
}

bool crc16_ok(const std::vector<int8_t>& bits) {
    return bits.size() >= 76 && crc16_raw(bits) == 0x1D0F;
}

int get_bits(const std::vector<int8_t>& bits, size_t start, size_t count) {
    int value = 0;
    for (size_t i = 0; i < count; ++i) value = (value << 1) | static_cast<int>(bits[start + i]);
    return value;
}

struct ViterbiResult {
    std::vector<int8_t> bits;
    double distance = 0.0;
};

int trellis_output(int state, int bit, int index) {
    const int h0 = state & 1;
    const int h1 = (state >> 1) & 1;
    const int h2 = (state >> 2) & 1;
    const int h3 = (state >> 3) & 1;
    switch (index) {
        case 0: return bit ^ h0 ^ h3;
        case 1: return bit ^ h1 ^ h2 ^ h3;
        case 2: return bit ^ h0 ^ h1 ^ h3;
        default: return bit ^ h0 ^ h2 ^ h3;
    }
}

ViterbiResult viterbi(const std::vector<double>& mother, const std::vector<uint8_t>& present, bool soft) {
    constexpr int N_IN = 80;
    const double inf = 1e30;
    std::array<double, 16> pm;
    pm.fill(inf);
    pm[0] = 0.0;
    std::array<std::array<int, 16>, N_IN> decisions{};
    for (int t = 0; t < N_IN; ++t) {
        std::array<std::array<double, 2>, 16> branch{};
        for (int state = 0; state < 16; ++state) {
            for (int bit = 0; bit < 2; ++bit) {
                double cost = 0.0;
                for (int j = 0; j < 4; ++j) {
                    const int index = 4 * t + j;
                    if (!present[index]) continue;
                    const int expected = trellis_output(state, bit, j);
                    if (soft) {
                        const double observation = std::max(-1.0, std::min(1.0, mother[index]));
                        const double expected_soft = expected == 0 ? 1.0 : -1.0;
                        const double delta = observation - expected_soft;
                        cost += delta * delta;
                    } else {
                        cost += static_cast<int>(mother[index]) != expected;
                    }
                }
                branch[state][bit] = cost;
            }
        }
        std::array<double, 16> next;
        std::array<int, 16> decision{};
        for (int next_state = 0; next_state < 16; ++next_state) {
            const int low = next_state >> 1;
            const int high = low + 8;
            const int bit = next_state & 1;
            const double cost_low = pm[low] + branch[low][bit];
            const double cost_high = pm[high] + branch[high][bit];
            if (cost_low <= cost_high) {
                next[next_state] = cost_low;
                decision[next_state] = low;
            } else {
                next[next_state] = cost_high;
                decision[next_state] = high;
            }
        }
        pm = next;
        decisions[t] = decision;
    }
    int end = 0;
    for (int state = 1; state < 16; ++state) if (pm[state] < pm[end]) end = state;
    ViterbiResult result;
    result.bits.resize(N_IN);
    int state = end;
    for (int t = N_IN - 1; t >= 0; --t) {
        result.bits[t] = static_cast<int8_t>(state & 1);
        state = decisions[t][state];
    }
    result.distance = pm[end];
    return result;
}

TetraCellInfo make_cell(const std::vector<int8_t>& decoded, double distance) {
    TetraCellInfo cell;
    cell.system_code = get_bits(decoded, 0, 4);
    cell.colour = get_bits(decoded, 4, 6);
    cell.timeslot = get_bits(decoded, 10, 2) + 1;
    cell.frame = get_bits(decoded, 12, 5);
    cell.multiframe = get_bits(decoded, 17, 6);
    cell.sharing_mode = get_bits(decoded, 23, 2);
    cell.ts_reserved_frames = get_bits(decoded, 25, 3);
    cell.uplane_dtx = get_bits(decoded, 28, 1);
    cell.frame18_extension = get_bits(decoded, 29, 1);
    cell.mcc = get_bits(decoded, 31, 10);
    cell.mnc = get_bits(decoded, 41, 14);
    cell.neighbour_cell_broadcast = get_bits(decoded, 55, 2);
    cell.cell_service_level = get_bits(decoded, 57, 2);
    cell.late_entry_info = get_bits(decoded, 59, 1);
    cell.corrected = static_cast<int>(std::nearbyint(distance));
    return cell;
}

struct BschMother {
    std::vector<double> values;
    std::vector<uint8_t> present;
};

BschMother make_bsch_mother(const std::vector<int8_t>& block) {
    static const auto scrambling = make_scrambling();
    static const auto order = make_order();
    static const auto depuncture = make_depuncture_index();
    BschMother out;
    out.values.assign(320, 0.0);
    out.present.assign(320, 0);
    for (size_t i = 0; i < block.size(); ++i) {
        const size_t j = static_cast<size_t>(order[i]);
        const size_t index = static_cast<size_t>(depuncture[i]);
        out.values[index] = static_cast<double>(block[j] ^ scrambling[j]);
        out.present[index] = 1;
    }
    return out;
}

BschMother make_bsch_mother(const std::vector<float>& llr) {
    static const auto scrambling = make_scrambling();
    static const auto order = make_order();
    static const auto depuncture = make_depuncture_index();
    BschMother out;
    out.values.assign(320, 0.0);
    out.present.assign(320, 0);
    for (size_t i = 0; i < llr.size(); ++i) {
        const size_t j = static_cast<size_t>(order[i]);
        const size_t index = static_cast<size_t>(depuncture[i]);
        const double sign = scrambling[j] == 0 ? 1.0 : -1.0;
        out.values[index] = static_cast<double>(llr[j]) * sign;
        out.present[index] = 1;
    }
    return out;
}

std::optional<TetraCellInfo> decode_bsch(const std::vector<int8_t>& block) {
    if (block.size() != TetraDemod::BSCH_LEN) return std::nullopt;
    const auto mother = make_bsch_mother(block);
    const auto decoded = viterbi(mother.values, mother.present, false);
    if (!crc16_ok(decoded.bits)) return std::nullopt;
    return make_cell(decoded.bits, decoded.distance);
}

std::optional<TetraCellInfo> decode_bsch_soft(const std::vector<float>& llr) {
    if (llr.size() != TetraDemod::BSCH_LEN) return std::nullopt;
    const auto mother = make_bsch_mother(llr);
    const auto decoded = viterbi(mother.values, mother.present, true);
    if (!crc16_ok(decoded.bits)) return std::nullopt;
    return make_cell(decoded.bits, decoded.distance);
}

std::string format_zero_decimals(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.0f", value);
    return buffer;
}

}  // namespace

const std::vector<int8_t> TetraDemod::TRAIN_NORMAL_1 = {
    1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0
};
const std::vector<int8_t> TetraDemod::TRAIN_NORMAL_2 = {
    0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0
};
const std::vector<int8_t> TetraDemod::TRAIN_SYNC = {
    1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0,
    0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1
};

double TetraDemod::wrap(double a) {
    while (a > PI) a -= 2 * PI;
    while (a < -PI) a += 2 * PI;
    return a;
}

std::vector<double> TetraDemod::make_rrc_taps(double sps) {
    constexpr double alpha = 0.35;
    constexpr int span = 8;
    const int n = std::max(static_cast<int>(span * sps), 3);
    std::vector<double> h(n);
    for (int i = 0; i < n; ++i) {
        const double t = (i - (n - 1) / 2.0) / sps;
        if (std::abs(t) < 1e-9) {
            h[i] = 1 - alpha + 4 * alpha / PI;
        } else if (std::abs(std::abs(t) - 1.0 / (4 * alpha)) < 1e-9) {
            h[i] = alpha / std::sqrt(2.0) *
                   ((1 + 2 / PI) * std::sin(PI / (4 * alpha)) +
                    (1 - 2 / PI) * std::cos(PI / (4 * alpha)));
        } else {
            h[i] = (std::sin(PI * t * (1 - alpha)) +
                    4 * alpha * t * std::cos(PI * t * (1 + alpha))) /
                   (PI * t * (1 - std::pow(4 * alpha * t, 2)));
        }
    }
    double energy = 0.0;
    for (double value : h) energy += value * value;
    const double scale = std::sqrt(energy);
    for (double& value : h) value /= scale;
    return h;
}

TetraDemod::TetraDemod(double fs, BitsCallback bits_cb, StatusCallback status_cb)
    : fs_(fs), sps_(fs / BAUD), bits_cb_(std::move(bits_cb)), status_cb_(std::move(status_cb)) {
    taps_ = make_rrc_taps(sps_);
    y_.reserve(static_cast<size_t>(fs_ * 30));
    p4_buffer_.reserve(20000);
    residuals_.reserve(20000);
    all_bits_.reserve(600000);
    soft_all_.reserve(600000);
    reset();
}

void TetraDemod::reset() {
    hist_.assign(taps_.size() - 1, Complex(0.0, 0.0));
    y_.clear();
    have_sym_pos_ = false;
    sym_pos_ = 0.0;
    have_prev_ = false;
    prev_sample_ = Complex(0.0, 0.0);
    residuals_.clear();
    p4_buffer_.clear();
    points_.clear();
    cfo_phase_ = 0.0;
    rotation_ = 0.0;
    freq_error_hz_ = 0.0;
    quality_ = 0.0;
    all_bits_.clear();
    soft_all_.clear();
    next_burst_ = -1;
    total_bits_dropped_ = 0;
    slot_phase_.reset();
    locked_ = false;
    burst_index_ = 0;
    counts_ = {{"normale 1", 0}, {"normale 2", 0}, {"synchro", 0}};
    slot_counts_ = {{1, 0}, {2, 0}, {3, 0}, {4, 0}};
    current_slot_.reset();
    last_pdu_.reset();
    bsch_ok_ = 0;
    bsch_bad_ = 0;
    cell_.reset();
    timeslot_.reset();
    frame_.reset();
    multiframe_.reset();
    timeslot_filter_ = 0;
    missed_ = 0;
    messages_.clear();
    cell_sent_.reset();
    history_.clear();
    bursts_.clear();
}

void TetraDemod::reset_acquisition() {
    total_bits_dropped_ += static_cast<std::int64_t>(all_bits_.size());
    locked_ = false;
    next_burst_ = -1;
    slot_phase_.reset();
    have_sym_pos_ = false;
    sym_pos_ = 0.0;
    have_prev_ = false;
    prev_sample_ = Complex(0.0, 0.0);
    y_.clear();
    all_bits_.clear();
    soft_all_.clear();
    residuals_.clear();
    p4_buffer_.clear();
    points_.clear();
    cfo_phase_ = 0.0;
    rotation_ = 0.0;
    freq_error_hz_ = 0.0;
    quality_ = 0.0;
    counts_ = {{"normale 1", 0}, {"normale 2", 0}, {"synchro", 0}};
    slot_counts_ = {{1, 0}, {2, 0}, {3, 0}, {4, 0}};
    burst_index_ = 0;
    current_slot_.reset();
    last_pdu_.reset();
    bsch_ok_ = 0;
    bsch_bad_ = 0;
    cell_.reset();
    timeslot_.reset();
    frame_.reset();
    multiframe_.reset();
    missed_ = 0;
    bursts_.clear();
    cell_sent_.reset();
}

void TetraDemod::process(const std::vector<std::complex<float>>& z) {
    if (z.empty()) return;
    for (size_t i = 0; i < z.size(); i += 8) {
        const double level = 20.0 * std::log10(std::abs(z[i]) + 1e-12);
        history_.push_back(level);
        if (history_.size() > 1500) history_.pop_front();
    }

    std::vector<Complex> buffer = hist_;
    buffer.reserve(hist_.size() + z.size());
    for (const auto& sample : z) buffer.emplace_back(sample.real(), sample.imag());
    const size_t length = taps_.size();
    std::vector<Complex> filtered(z.size());
    for (size_t j = 0; j < z.size(); ++j) {
        const size_t index = length - 1 + j;
        Complex sum(0.0, 0.0);
        for (size_t k = 0; k < length; ++k) sum += buffer[index - k] * taps_[k];
        filtered[j] = sum;
    }
    hist_.assign(buffer.end() - static_cast<std::ptrdiff_t>(length - 1), buffer.end());
    y_.insert(y_.end(), filtered.begin(), filtered.end());

    const size_t max_len = static_cast<size_t>(fs_ * 30);
    if (y_.size() > max_len) {
        const size_t drop = y_.size() - max_len;
        y_.erase(y_.begin(), y_.begin() + static_cast<std::ptrdiff_t>(drop));
        if (have_sym_pos_) sym_pos_ -= static_cast<double>(drop);
    }
    demod();
    if (have_sym_pos_) {
        const double consumed = sym_pos_ - sps_;
        if (consumed > 0.0) {
            const size_t drop = std::min(y_.size(), static_cast<size_t>(consumed));
            y_.erase(y_.begin(), y_.begin() + static_cast<std::ptrdiff_t>(drop));
            sym_pos_ -= static_cast<double>(drop);
        }
    }
    scan_bursts();
}

void TetraDemod::demod() {
    const size_t n = y_.size();
    if (!have_sym_pos_) {
        const double phi = search_timing();
        if (phi < 0) return;
        sym_pos_ = phi;
        have_sym_pos_ = true;
        have_prev_ = false;
    }

    std::vector<int8_t> new_bits;
    std::vector<float> new_soft;
    while (sym_pos_ + sps_ <= static_cast<double>(n)) {
        long long index = static_cast<long long>(std::nearbyint(sym_pos_));
        if (index < 0) index = 0;
        if (index >= static_cast<long long>(n)) index = static_cast<long long>(n) - 1;
        const Complex sample = y_[static_cast<size_t>(index)];
        if (have_prev_) {
            const Complex dc = sample * std::conj(prev_sample_);
            if (std::abs(dc) > 1e-12) {
                points_.push_back(dc / std::abs(dc));
                if (points_.size() > 1500) points_.pop_front();
            }
            const double raw = std::arg(dc);
            const double phase = wrap(raw + rotation_ - cfo_phase_);
            int best = 0;
            double best_error = std::numeric_limits<double>::infinity();
            for (int k = 0; k < 4; ++k) {
                const double error = std::abs(wrap(phase - STEPS[k]));
                if (error < best_error) {
                    best_error = error;
                    best = k;
                }
            }
            const double residual = wrap(phase - STEPS[best]);
            residuals_.push_back(residual);
            new_bits.push_back(BIT_MAP[best][0]);
            new_bits.push_back(BIT_MAP[best][1]);
            const double confidence = std::max(0.0, 1.0 - std::abs(residual) / (PI / 4));
            const float magnitude = static_cast<float>(4.0 * confidence);
            new_soft.push_back(BIT_MAP[best][0] == 0 ? magnitude : -magnitude);
            new_soft.push_back(BIT_MAP[best][1] == 0 ? magnitude : -magnitude);
            ComplexDouble dc_double(dc.real(), dc.imag());
            p4_buffer_.push_back(dc_double * dc_double * dc_double * dc_double);
        }
        prev_sample_ = sample;
        have_prev_ = true;
        sym_pos_ += sps_;
    }

    if (!new_bits.empty()) {
        all_bits_.insert(all_bits_.end(), new_bits.begin(), new_bits.end());
        soft_all_.insert(soft_all_.end(), new_soft.begin(), new_soft.end());
        if (all_bits_.size() > 600000) {
            const size_t drop = all_bits_.size() - 600000;
            total_bits_dropped_ += static_cast<std::int64_t>(drop);
            all_bits_.erase(all_bits_.begin(), all_bits_.begin() + static_cast<std::ptrdiff_t>(drop));
            if (next_burst_ >= 0) {
                next_burst_ -= static_cast<int>(drop);
                if (next_burst_ < 0) {
                    next_burst_ += ((-next_burst_ + BURST_BITS - 1) / BURST_BITS) * BURST_BITS;
                }
            }
            if (soft_all_.size() > all_bits_.size()) {
                soft_all_.erase(soft_all_.begin(), soft_all_.end() - static_cast<std::ptrdiff_t>(all_bits_.size()));
            }
        }
        if (bits_cb_) bits_cb_(new_bits);
    }

    if (residuals_.size() > 200) {
        if (p4_buffer_.size() > 200) {
            const size_t count = std::min<size_t>(p4_buffer_.size(), 20000);
            ComplexDouble mean(0.0, 0.0);
            for (size_t i = p4_buffer_.size() - count; i < p4_buffer_.size(); ++i) mean += p4_buffer_[i];
            mean /= static_cast<double>(count);
            const double target = wrap(std::arg(mean) - PI) / 4.0;
            double delta = wrap(target - cfo_phase_);
            delta = std::fmod(delta + PI / 4, PI / 2);
            if (delta < 0) delta += PI / 2;
            delta -= PI / 4;
            cfo_phase_ = wrap(cfo_phase_ + 0.5 * delta);
            freq_error_hz_ = cfo_phase_ / (2 * PI) * BAUD;
        }
        const size_t count = std::min<size_t>(residuals_.size(), 20000);
        double sum = 0.0;
        for (size_t i = residuals_.size() - count; i < residuals_.size(); ++i) sum += std::abs(residuals_[i]);
        quality_ = std::max(0.0, std::min(1.0, 1.0 - (sum / count) / (PI / 4)));
    }
    if (residuals_.size() > 100000) {
        residuals_.erase(residuals_.begin(), residuals_.end() - 50000);
    }
    if (p4_buffer_.size() > 100000) {
        p4_buffer_.erase(p4_buffer_.begin(), p4_buffer_.end() - 50000);
    }
}

double TetraDemod::search_timing() {
    const size_t n = y_.size();
    if (n < sps_) return -1.0;
    int nsym = static_cast<int>((n - sps_) / sps_);
    if (nsym < 700) return -1.0;
    nsym = std::min(nsym, 4000);

    auto index_at = [&](double phi, int i) {
        long long index = static_cast<long long>(std::nearbyint(phi + sps_ * i));
        if (index < 0) index = 0;
        if (index >= static_cast<long long>(n)) index = static_cast<long long>(n) - 1;
        return static_cast<size_t>(index);
    };
    auto metric = [&](double phi) {
        double sum = 0.0;
        for (int i = 1; i < nsym; ++i) {
            const Complex dc = y_[index_at(phi, i)] * std::conj(y_[index_at(phi, i - 1)]);
            const double phase = std::arg(dc);
            double best = std::numeric_limits<double>::infinity();
            for (double step : STEPS) best = std::min(best, std::abs(wrap(phase - step)));
            sum += best;
        }
        return sum / static_cast<double>(nsym - 1);
    };

    double best_phi = 0.0;
    double best_value = std::numeric_limits<double>::infinity();
    for (int k = 0; k < 48; ++k) {
        const double phi = k * sps_ / 48.0;
        const double value = metric(phi);
        if (value < best_value) {
            best_value = value;
            best_phi = phi;
        }
    }
    for (int k = -6; k <= 6; ++k) {
        double phi = std::fmod(best_phi + k * sps_ / 96.0, sps_);
        if (phi < 0) phi += sps_;
        const double value = metric(phi);
        if (value < best_value) {
            best_value = value;
            best_phi = phi;
        }
    }

    auto bits_for_rotation = [&](double rotation) {
        std::vector<int8_t> bits;
        bits.reserve(static_cast<size_t>(2 * (nsym - 1)));
        for (int i = 1; i < nsym; ++i) {
            const Complex dc = y_[index_at(best_phi, i)] * std::conj(y_[index_at(best_phi, i - 1)]);
            const double phase = wrap(std::arg(dc) + rotation);
            int best = 0;
            double best_error = std::numeric_limits<double>::infinity();
            for (int k = 0; k < 4; ++k) {
                const double error = std::abs(wrap(phase - STEPS[k]));
                if (error < best_error) {
                    best_error = error;
                    best = k;
                }
            }
            bits.push_back(BIT_MAP[best][0]);
            bits.push_back(BIT_MAP[best][1]);
        }
        return bits;
    };
    const double rotations[] = {0.0, PI / 2, PI, -PI / 2};
    double best_rotation = 0.0;
    int best_score = -1;
    for (double rotation : rotations) {
        const int score = train_score(bits_for_rotation(rotation));
        if (score > best_score) {
            best_score = score;
            best_rotation = rotation;
        }
    }
    if (best_score < 5) return -1.0;
    rotation_ = best_rotation;
    return best_phi;
}

int TetraDemod::train_score(const std::vector<int8_t>& bits) const {
    int score = 0;
    const std::vector<int8_t>* trains[] = {&TRAIN_NORMAL_1, &TRAIN_NORMAL_2, &TRAIN_SYNC};
    for (const auto* training : trains) {
        const size_t length = training->size();
        if (bits.size() < length) continue;
        for (size_t start = 0; start + length <= bits.size(); ++start) {
            int matches = 0;
            for (size_t j = 0; j < length; ++j) matches += bits[start + j] == (*training)[j];
            if (matches >= static_cast<int>(length) - 2) ++score;
        }
    }
    return score;
}

std::optional<std::tuple<int, int, std::string>> TetraDemod::find_training(size_t start, size_t end) const {
    if (end < start) return std::nullopt;
    end = std::min(end, all_bits_.size());
    if (end <= start) return std::nullopt;
    const std::vector<int8_t>* trains[] = {&TRAIN_SYNC, &TRAIN_NORMAL_1, &TRAIN_NORMAL_2};
    const int offsets[] = {SYNC_TRAIN_START, NORMAL_TRAIN_START, NORMAL_TRAIN_START};
    const char* kinds[] = {"synchro", "normale 1", "normale 2"};
    std::optional<std::tuple<int, int, std::string>> best;
    for (size_t k = 0; k < 3; ++k) {
        const auto& training = *trains[k];
        const size_t length = training.size();
        if (end - start < length) continue;
        for (size_t i = start; i + length <= end; ++i) {
            int matches = 0;
            for (size_t j = 0; j < length; ++j) matches += all_bits_[i + j] == training[j];
            if (matches >= static_cast<int>(length) - 1) {
                auto candidate = std::make_tuple(static_cast<int>(i), offsets[k], std::string(kinds[k]));
                if (!best || std::get<0>(candidate) < std::get<0>(*best)) best = candidate;
                break;
            }
        }
    }
    return best;
}

void TetraDemod::scan_bursts() {
    const size_t n = all_bits_.size();
    if (n < 300) return;
    if (next_burst_ < 0) {
        const auto found = find_training(0, n);
        if (!found) return;
        const int position = std::get<0>(*found);
        const int offset = std::get<1>(*found);
        int start = position - offset;
        if (start < 0) start += ((-start + BURST_BITS - 1) / BURST_BITS) * BURST_BITS;
        next_burst_ = start;
        slot_phase_ = start % BURST_BITS;
    }

    while (next_burst_ >= 0) {
        const int start = next_burst_;
        if (start < 0 || static_cast<size_t>(start) + BURST_BITS > n) break;
        const size_t sync_pos = static_cast<size_t>(start) + SYNC_TRAIN_START;
        const size_t normal_pos = static_cast<size_t>(start) + NORMAL_TRAIN_START;
        std::string kind;
        int sync_matches = 0;
        for (size_t j = 0; j < 38; ++j) sync_matches += all_bits_[sync_pos + j] == TRAIN_SYNC[j];
        if (sync_matches >= 36) {
            kind = "synchro";
        } else {
            int normal1 = 0;
            int normal2 = 0;
            for (size_t j = 0; j < 22; ++j) {
                normal1 += all_bits_[normal_pos + j] == TRAIN_NORMAL_1[j];
                normal2 += all_bits_[normal_pos + j] == TRAIN_NORMAL_2[j];
            }
            if (std::max(normal1, normal2) >= 21) kind = normal1 >= normal2 ? "normale 1" : "normale 2";
        }
        if (kind.empty()) {
            ++missed_;
            if (locked_ && missed_ >= MAX_MISSED_BURSTS) {
                reset_acquisition();
                emit_status("Perte de porteuse TETRA");
                return;
            }
            next_burst_ = start + BURST_BITS;
            continue;
        }

        ++counts_[kind];
        ++burst_index_;
        const int slot = (burst_index_ % 4) + 1;
        current_slot_ = slot;
        ++slot_counts_[slot];
        last_pdu_ = TetraPduInfo{kind, slot, BURST_BITS};
        int total = 0;
        for (const auto& item : counts_) total += item.second;
        if (!locked_ && total >= 3) {
            locked_ = true;
            emit_status("Porteuse TETRA verrouillée (" + std::to_string(total) + " salves)");
        }
        bool bsch_valid = false;
        if (kind == "synchro") {
            const int bsch_start = start + BSCH_START;
            if (bsch_start >= 0 && static_cast<size_t>(bsch_start) + BSCH_LEN <= n) {
                const size_t bs = static_cast<size_t>(bsch_start);
                std::optional<TetraCellInfo> info;
                if (soft_all_.size() >= bs + BSCH_LEN) {
                    const std::vector<float> soft(soft_all_.begin() + static_cast<std::ptrdiff_t>(bs),
                                                  soft_all_.begin() + static_cast<std::ptrdiff_t>(bs + BSCH_LEN));
                    info = decode_bsch_soft(soft);
                }
                if (!info) {
                    const std::vector<int8_t> hard(all_bits_.begin() + static_cast<std::ptrdiff_t>(bs),
                                                   all_bits_.begin() + static_cast<std::ptrdiff_t>(bs + BSCH_LEN));
                    info = decode_bsch(hard);
                }
                if (!info) {
                    ++bsch_bad_;
                } else {
                    ++bsch_ok_;
                    bsch_valid = true;
                    timeslot_ = info->timeslot;
                    frame_ = info->frame;
                    multiframe_ = info->multiframe;
                    cell_ = info;
                    const auto key = std::make_tuple(info->mcc, info->mnc, info->colour);
                    if (cell_sent_ != key) {
                        cell_sent_ = key;
                        emit_status("Cellule TETRA identifiée : pays " + std::to_string(info->mcc) +
                                    ", réseau " + std::to_string(info->mnc) +
                                    ", code couleur " + std::to_string(info->colour));
                    }
                }
            }
        }
        TetraBurst event;
        event.kind = kind;
        event.slot = slot;
        event.start = total_bits_dropped_ + static_cast<std::int64_t>(start);
        event.bsch_valid = bsch_valid;
        event.bits = std::vector<int8_t>(
            all_bits_.begin() + static_cast<std::ptrdiff_t>(start),
            all_bits_.begin() + static_cast<std::ptrdiff_t>(start + BURST_BITS));
        if (soft_all_.size() >= static_cast<size_t>(start + BURST_BITS)) {
            event.soft = std::vector<float>(
                soft_all_.begin() + static_cast<std::ptrdiff_t>(start),
                soft_all_.begin() + static_cast<std::ptrdiff_t>(start + BURST_BITS));
        }
        if (cell_) event.cell = cell_;
        if (frame_) event.frame = frame_;
        if (multiframe_) event.multiframe = multiframe_;
        bursts_.push_back(std::move(event));
        if (bursts_.size() > 256) bursts_.pop_front();
        missed_ = 0;
        next_burst_ = start + BURST_BITS;
    }
}

void TetraDemod::emit_status(const std::string& text) {
    const std::string line = text + "\n";
    const size_t first = messages_.size() > 10 ? messages_.size() - 10 : 0;
    if (std::find(messages_.begin() + static_cast<std::ptrdiff_t>(first), messages_.end(), line) != messages_.end()) return;
    messages_.push_back(line);
    if (status_cb_) status_cb_(line);
}

std::string TetraDemod::status() const {
    if (!locked_) return "Pas de porteuse TETRA";
    int total = 0;
    for (const auto& item : counts_) total += item.second;
    std::string cell = "cellule inconnue, ";
    if (cell_) {
        cell = "cellule pays " + std::to_string(cell_->mcc) + ", réseau " +
               std::to_string(cell_->mnc) + ", code couleur " + std::to_string(cell_->colour) + ", ";
    }
    return "Porteuse TETRA verrouillée : " + cell + std::to_string(total) +
           " salves (trame " + std::to_string(BURST_BITS) + " bits), qualité " +
           format_zero_decimals(100 * quality_) + "%, erreur de fréquence " +
           format_zero_decimals(freq_error_hz_) + " Hz";
}

std::vector<int8_t> TetraDemod::get_last_burst() const {
    if (all_bits_.size() < static_cast<size_t>(BURST_BITS)) return {};
    return std::vector<int8_t>(all_bits_.end() - BURST_BITS, all_bits_.end());
}

std::vector<TetraBurst> TetraDemod::take_bursts() {
    std::vector<TetraBurst> out;
    out.reserve(bursts_.size());
    while (!bursts_.empty()) {
        out.push_back(std::move(bursts_.front()));
        bursts_.pop_front();
    }
    return out;
}

std::map<std::string, double> TetraDemod::burst_rates() const {
    const double total_bits = static_cast<double>(total_bits_dropped_) + static_cast<double>(all_bits_.size());
    const double seconds = std::max(total_bits / (2.0 * BAUD), 1e-9);
    std::map<std::string, double> rates;
    for (const auto& item : counts_) rates[item.first] = item.second / seconds;
    return rates;
}

}  // namespace sdr_dsp
