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
constexpr std::array<double, 4> STEPS = {PI / 4, 3 * PI / 4, -3 * PI / 4, -PI / 4};
constexpr std::array<std::array<int8_t, 2>, 4> BIT_MAP = {{
    {{0, 0}}, {{0, 1}}, {{1, 1}}, {{1, 0}}
}};

int parity16(uint32_t value) {
    int result = 0;
    while (value) {
        result ^= static_cast<int>(value & 1U);
        value >>= 1;
    }
    return result;
}

std::array<int8_t, TetraDemod::BSCH_LEN> make_scrambling() {
    std::array<int8_t, TetraDemod::BSCH_LEN> out{};
    uint32_t state = 0x1ACE;
    for (size_t i = 0; i < out.size(); ++i) {
        const int bit = parity16(state & 0xFFFFU);
        out[i] = static_cast<int8_t>(bit);
        state = ((state << 1) | static_cast<uint32_t>(bit)) & 0xFFFFU;
    }
    return out;
}

std::array<int, TetraDemod::BSCH_LEN> make_order() {
    std::array<int, TetraDemod::BSCH_LEN> out{};
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<int>((i * 67) % out.size());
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

std::pair<std::vector<int8_t>, double> viterbi(const std::vector<double>& coded, bool soft) {
    constexpr int N_IN = 80;
    std::vector<int> g1_index;
    std::vector<int> g2_index;
    int position = 0;
    for (int t = 0; t < N_IN; ++t) {
        g1_index.push_back(position++);
        if (t % 2 == 0) g2_index.push_back(position++);
        else g2_index.push_back(-1);
    }
    const double inf = soft ? 1e12 : 1e9;
    std::array<double, 16> pm;
    pm.fill(inf);
    pm[0] = 0.0;
    std::array<std::array<int, 16>, N_IN> decisions{};
    for (int t = 0; t < N_IN; ++t) {
        std::array<double, 16> next;
        next.fill(inf);
        std::array<int, 16> decision{};
        const int i1 = g1_index[t];
        const int i2 = g2_index[t];
        for (int state = 0; state < 16; ++state) {
            const int h0 = state & 1;
            const int h1 = (state >> 1) & 1;
            const int h2 = (state >> 2) & 1;
            const int h3 = (state >> 3) & 1;
            const double base = pm[state];
            if (base >= inf) continue;
            for (int bit = 0; bit < 2; ++bit) {
                const int g1 = bit ^ h0 ^ h3;
                const int g2 = bit ^ h1 ^ h2 ^ h3;
                double cost = base;
                if (soft) {
                    const double d1 = coded[i1] - (g1 == 0 ? 1.0 : -1.0);
                    cost += d1 * d1;
                    if (i2 >= 0) {
                        const double d2 = coded[i2] - (g2 == 0 ? 1.0 : -1.0);
                        cost += d2 * d2;
                    }
                } else {
                    cost += static_cast<int>(coded[i1]) != g1;
                    if (i2 >= 0) cost += static_cast<int>(coded[i2]) != g2;
                }
                const int next_state = ((state << 1) | bit) & 0xF;
                if (cost < next[next_state]) {
                    next[next_state] = cost;
                    decision[next_state] = state;
                }
            }
        }
        pm = next;
        decisions[t] = decision;
    }
    int end = 0;
    for (int state = 1; state < 16; ++state) if (pm[state] < pm[end]) end = state;
    std::vector<int8_t> bits(N_IN);
    int state = end;
    for (int t = N_IN - 1; t >= 0; --t) {
        bits[t] = static_cast<int8_t>(state & 1);
        state = decisions[t][state];
    }
    return {bits, pm[end]};
}

TetraCellInfo make_cell(const std::vector<int8_t>& decoded, double distance) {
    TetraCellInfo cell;
    cell.colour = get_bits(decoded, 4, 6);
    cell.timeslot = get_bits(decoded, 10, 2) + 1;
    cell.frame = get_bits(decoded, 12, 5);
    cell.multiframe = get_bits(decoded, 17, 6);
    cell.mcc = get_bits(decoded, 31, 10);
    cell.mnc = get_bits(decoded, 41, 14);
    cell.corrected = static_cast<int>(std::nearbyint(distance));
    return cell;
}

std::optional<TetraCellInfo> decode_bsch(const std::vector<int8_t>& block) {
    if (block.size() != TetraDemod::BSCH_LEN) return std::nullopt;
    static const auto scrambling = make_scrambling();
    static const auto order = make_order();
    std::vector<double> coded(block.size());
    for (size_t i = 0; i < block.size(); ++i) {
        const size_t j = static_cast<size_t>(order[i]);
        coded[i] = static_cast<double>(block[j] ^ scrambling[j]);
    }
    auto decoded = viterbi(coded, false);
    if (!crc16_ok(decoded.first)) return std::nullopt;
    return make_cell(decoded.first, decoded.second);
}

std::optional<TetraCellInfo> decode_bsch_soft(const std::vector<float>& llr) {
    if (llr.size() != TetraDemod::BSCH_LEN) return std::nullopt;
    static const auto scrambling = make_scrambling();
    static const auto order = make_order();
    std::vector<double> coded(llr.size());
    for (size_t i = 0; i < llr.size(); ++i) {
        const size_t j = static_cast<size_t>(order[i]);
        const double sign = scrambling[j] == 0 ? 1.0 : -1.0;
        coded[i] = static_cast<double>(llr[j]) * sign;
    }
    auto decoded = viterbi(coded, true);
    if (!crc16_ok(decoded.first)) return std::nullopt;
    return make_cell(decoded.first, decoded.second);
}

std::string format_zero_decimals(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.0f", value);
    return buffer;
}

}  // namespace

const std::vector<int8_t> TetraDemod::TRAIN_NORMAL_1 = {
    1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0
};
const std::vector<int8_t> TetraDemod::TRAIN_NORMAL_2 = {
    0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1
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
    cfo_phase_ = 0.0;
    freq_error_hz_ = 0.0;
    quality_ = 0.0;
    all_bits_.clear();
    soft_all_.clear();
    next_train_ = -1;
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
            const double raw = std::arg(dc);
            const double phase = wrap(raw - cfo_phase_);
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
            all_bits_.erase(all_bits_.begin(), all_bits_.begin() + static_cast<std::ptrdiff_t>(drop));
            if (next_train_ >= 0) next_train_ -= static_cast<int>(drop);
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
            cfo_phase_ = wrap(cfo_phase_ + 0.5 * wrap(target - cfo_phase_));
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

    std::vector<int8_t> bits;
    bits.reserve(static_cast<size_t>(2 * (nsym - 1)));
    for (int i = 1; i < nsym; ++i) {
        const Complex dc = y_[index_at(best_phi, i)] * std::conj(y_[index_at(best_phi, i - 1)]);
        const double phase = std::arg(dc);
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
    if (train_score(bits) < 5) return -1.0;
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

int TetraDemod::find_train(size_t start, size_t end) const {
    if (end < start) return -1;
    end = std::min(end, all_bits_.size());
    if (end - start < 38) return -1;
    const std::vector<int8_t>* trains[] = {&TRAIN_SYNC, &TRAIN_NORMAL_1, &TRAIN_NORMAL_2};
    for (const auto* training : trains) {
        const size_t length = training->size();
        if (end - start < length) continue;
        for (size_t i = start; i + length <= end; ++i) {
            int matches = 0;
            for (size_t j = 0; j < length; ++j) matches += all_bits_[i + j] == (*training)[j];
            if (matches >= static_cast<int>(length) - 1) return static_cast<int>(i);
        }
    }
    return -1;
}

void TetraDemod::scan_bursts() {
    const size_t n = all_bits_.size();
    if (n < 300) return;
    if (next_train_ < 0) {
        const std::vector<int8_t>* trains[] = {&TRAIN_SYNC, &TRAIN_NORMAL_1, &TRAIN_NORMAL_2};
        for (const auto* training : trains) {
            const size_t length = training->size();
            if (n < length) continue;
            for (size_t i = 0; i + length <= n; ++i) {
                int matches = 0;
                for (size_t j = 0; j < length; ++j) matches += all_bits_[i + j] == (*training)[j];
                if (matches >= static_cast<int>(length) - 1) {
                    next_train_ = static_cast<int>(i);
                    slot_phase_ = next_train_ % BURST_BITS;
                    break;
                }
            }
            if (next_train_ >= 0) break;
        }
        if (next_train_ < 0) return;
    }

    while (next_train_ >= 0 && static_cast<size_t>(next_train_) + 38 <= n) {
        const size_t p = static_cast<size_t>(next_train_);
        int sync_matches = 0;
        for (size_t j = 0; j < 38; ++j) sync_matches += all_bits_[p + j] == TRAIN_SYNC[j];
        std::string kind;
        if (sync_matches >= 36) {
            kind = "synchro";
        } else {
            int normal1 = 0;
            int normal2 = 0;
            for (size_t j = 0; j < 22; ++j) {
                normal1 += all_bits_[p + j] == TRAIN_NORMAL_1[j];
                normal2 += all_bits_[p + j] == TRAIN_NORMAL_2[j];
            }
            if (std::max(normal1, normal2) >= 21) kind = normal1 >= normal2 ? "normale 1" : "normale 2";
        }

        if (!kind.empty()) {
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
            if (kind == "synchro") {
                const int start = static_cast<int>(p) - SYNC_TRAIN_START + BSCH_START;
                if (start >= 0 && static_cast<size_t>(start) + BSCH_LEN <= n) {
                    const size_t bs = static_cast<size_t>(start);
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
                        timeslot_ = info->timeslot;
                        frame_ = info->frame;
                        multiframe_ = info->multiframe;
                        const auto key = std::make_tuple(info->mcc, info->mnc, info->colour);
                        if (cell_sent_ != key) {
                            cell_sent_ = key;
                            cell_ = info;
                            emit_status("Cellule TETRA identifiée : pays " + std::to_string(info->mcc) +
                                        ", réseau " + std::to_string(info->mnc) +
                                        ", code couleur " + std::to_string(info->colour));
                        }
                    }
                }
            }
        }

        if (kind.empty()) {
            const int next = find_train(p + 1, std::min(n, p + 2 * BURST_BITS));
            ++missed_;
            if (next >= 0) {
                next_train_ = next;
                continue;
            }
        } else {
            missed_ = 0;
        }
        next_train_ = static_cast<int>(p) + BURST_BITS;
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

std::map<std::string, double> TetraDemod::burst_rates() const {
    const double seconds = std::max(static_cast<double>(y_.size()) / fs_, 1e-9);
    std::map<std::string, double> rates;
    for (const auto& item : counts_) rates[item.first] = item.second / seconds;
    return rates;
}

}  // namespace sdr_dsp
