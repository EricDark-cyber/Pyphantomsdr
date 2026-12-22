#include "tetra_channel.h"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace sdr_dsp {
namespace {

constexpr int SPEECH_BITS = 137;
constexpr int TCH_SLOT_BITS = 432;
constexpr int TCH_HALF_BITS = 216;
constexpr std::array<int, 3> GENERATORS = {0x1F, 0x1B, 0x15};
constexpr std::array<int, 3> P2_3 = {1, 2, 4};
constexpr std::array<int, 9> P8_18 = {1, 2, 3, 4, 5, 7, 8, 10, 11};
constexpr std::array<int, 17> P8_17 = {1, 2, 3, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23};
constexpr std::array<int, SPEECH_BITS> SPEECH_ORDER = {
    34, 35, 36, 37, 38, 39, 40, 41, 42, 46, 47, 55, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 73, 74,
    82, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 100, 101, 109, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 127, 128, 136, 57, 84, 111, 53, 80, 107, 134, 49, 76, 103, 130, 44, 71, 98, 125, 54, 81,
    108, 135, 4, 12, 33, 7, 15, 16, 21, 22, 23, 24, 25, 5, 13, 6, 14, 59, 86, 113, 45, 72, 99, 126,
    43, 70, 97, 124, 32, 48, 75, 102, 129, 58, 85, 112, 56, 83, 110, 17, 18, 19, 20, 30, 31, 52, 79,
    106, 133, 0, 1, 2, 3, 8, 9, 10, 11, 26, 27, 28, 29, 51, 78, 105, 132, 50, 77, 104, 131,
};

int parity(unsigned value) {
    int result = 0;
    while (value) {
        result ^= static_cast<int>(value & 1U);
        value >>= 1;
    }
    return result;
}

struct SpeechTrellis {
    std::array<std::array<std::array<int, 3>, 2>, 16> outputs{};
    std::array<std::array<int, 2>, 16> next{};

    SpeechTrellis() {
        for (int state = 0; state < 16; ++state) {
            for (int bit = 0; bit < 2; ++bit) {
                const int reg = (bit << 4) | state;
                for (int j = 0; j < 3; ++j) outputs[state][bit][j] = parity(reg & GENERATORS[j]);
                next[state][bit] = ((bit << 3) | (state >> 1)) & 0xF;
            }
        }
    }
};

const SpeechTrellis& speech_trellis() {
    static const SpeechTrellis trellis;
    return trellis;
}

template <size_t N>
int punct_index(int j, const std::array<int, N>& pattern, int step, int period) {
    const int q = (j - 1) / step;
    return period * q + pattern[(j - 1) - step * q] - 1;
}

std::vector<double> normalize_soft_values(const std::vector<double>& values, bool soft) {
    if (soft) return values;
    bool binary = true;
    for (double value : values) {
        if (value != 0.0 && value != 1.0) {
            binary = false;
            break;
        }
    }
    if (!binary) return values;
    std::vector<double> out(values.size());
    for (size_t i = 0; i < values.size(); ++i) out[i] = (values[i] * 2.0 - 1.0) * 64.0;
    return out;
}

std::vector<uint8_t> viterbi_speech(const std::vector<double>& mother, int k2) {
    const SpeechTrellis& trellis = speech_trellis();
    const double inf = -1e300;
    std::array<double, 16> metrics;
    metrics.fill(inf);
    metrics[0] = 0.0;
    std::vector<std::array<int, 16>> previous(k2);
    std::vector<std::array<uint8_t, 16>> decisions(k2);
    for (int k = 0; k < k2; ++k) {
        previous[k].fill(-1);
        decisions[k].fill(0);
        std::array<double, 16> next_metrics;
        next_metrics.fill(inf);
        const double* observed = mother.data() + 3 * k;
        for (int state = 0; state < 16; ++state) {
            if (metrics[state] == inf) continue;
            for (int bit = 0; bit < 2; ++bit) {
                double metric = metrics[state];
                for (int j = 0; j < 3; ++j) {
                    metric += trellis.outputs[state][bit][j] ? observed[j] : -observed[j];
                }
                const int next_state = trellis.next[state][bit];
                if (metric > next_metrics[next_state]) {
                    next_metrics[next_state] = metric;
                    previous[k][next_state] = state;
                    decisions[k][next_state] = static_cast<uint8_t>(bit);
                }
            }
        }
        metrics = next_metrics;
    }
    std::vector<uint8_t> output(k2, 0);
    int state = 0;
    for (int k = k2 - 1; k >= 0; --k) {
        if (previous[k][state] < 0) throw std::invalid_argument("no Viterbi path");
        output[k] = decisions[k][state];
        state = previous[k][state];
    }
    return output;
}

int speech_crc(const std::vector<uint8_t>& bits, int start, int count, int parity_bits, int polynomial) {
    int reg = 0;
    const int mask = (1 << parity_bits) - 1;
    for (int i = count - 1; i >= 0; --i) {
        const int feedback = (static_cast<int>(bits[start + i]) ^ (reg >> (parity_bits - 1))) & 1;
        reg = (reg << 1) & mask;
        if (feedback) reg ^= polynomial;
    }
    return reg;
}

bool check_parity(const std::vector<uint8_t>& bits, int start, int class2_bits, int parity_bits,
                  int polynomial, bool overall) {
    const int crc = speech_crc(bits, start, class2_bits, parity_bits, polynomial);
    int parity_value = 0;
    for (int i = 0; i < parity_bits; ++i) {
        const int expected = (crc >> i) & 1;
        if (static_cast<int>(bits[start + class2_bits + i]) != expected) return false;
        parity_value ^= expected;
    }
    if (overall) {
        for (int i = 0; i < class2_bits; ++i) parity_value ^= static_cast<int>(bits[start + i]);
        if (static_cast<int>(bits[start + class2_bits + parity_bits]) != parity_value) return false;
    }
    return true;
}

std::vector<double> deinterleave_half_values(const std::vector<double>& type4) {
    std::vector<double> output(TCH_HALF_BITS, 0.0);
    int index = 0;
    for (int i = 0; i < TCH_HALF_BITS; ++i) {
        index = (index + 101) % TCH_HALF_BITS;
        output[i] = type4[index];
    }
    return output;
}

TetraSpeechFrame make_half_frame(const std::vector<double>& type4, bool soft) {
    if (type4.size() != TCH_HALF_BITS) throw std::invalid_argument("a half TCH/S slot must contain 216 bits");
    const std::vector<double> values = normalize_soft_values(type4, soft);
    const std::vector<double> type3 = deinterleave_half_values(values);
    constexpr int class0 = 51;
    constexpr int class1 = 56;
    constexpr int k2 = 94;
    constexpr int n_class1 = 84;
    constexpr int n_class2 = 81;
    std::vector<double> mother(3 * k2, 0.0);
    for (int j = 1; j <= n_class1; ++j) {
        mother[punct_index(j, P2_3, 3, 6)] = type3[class0 + j - 1];
    }
    const int offset = 3 * class1;
    for (int j = 1; j <= n_class2; ++j) {
        mother[offset + punct_index(j, P8_17, 17, 24)] = type3[class0 + n_class1 + j - 1];
    }
    const std::vector<uint8_t> decoded = viterbi_speech(mother, k2);
    std::vector<uint8_t> t2(145, 0);
    for (int i = 0; i < class0; ++i) t2[i] = type3[i] > 0.0 ? 1 : 0;
    for (int i = 0; i < k2; ++i) t2[class0 + i] = decoded[i];
    TetraSpeechFrame frame;
    frame.bits.assign(SPEECH_BITS, 0);
    frame.index = 1;
    for (int i = 0; i < SPEECH_BITS; ++i) frame.bits[SPEECH_ORDER[i]] = t2[i];
    frame.crc_ok = check_parity(t2, 107, 30, 4, 0x03, false);
    return frame;
}

}

std::vector<TetraSpeechFrame> decode_tch_slot(const std::vector<double>& type4, bool soft) {
    if (type4.size() != TCH_SLOT_BITS) throw std::invalid_argument("a full TCH/S slot must contain 432 bits");
    const std::vector<double> values = normalize_soft_values(type4, soft);
    std::vector<double> type3(TCH_SLOT_BITS, 0.0);
    for (int i = 0; i < 18; ++i) {
        for (int j = 0; j < 24; ++j) type3[j * 18 + i] = values[i * 24 + j];
    }
    constexpr int class0 = 102;
    constexpr int class1 = 112;
    constexpr int k2 = 184;
    constexpr int n_class1 = 168;
    constexpr int n_class2 = 162;
    std::vector<double> mother(3 * k2, 0.0);
    for (int j = 1; j <= n_class1; ++j) {
        mother[punct_index(j, P2_3, 3, 6)] = type3[class0 + j - 1];
    }
    const int offset = 3 * class1;
    for (int j = 1; j <= n_class2; ++j) {
        mother[offset + punct_index(j, P8_18, 9, 12)] = type3[class0 + n_class1 + j - 1];
    }
    const std::vector<uint8_t> decoded = viterbi_speech(mother, k2);
    std::vector<uint8_t> t2(286, 0);
    for (int i = 0; i < class0; ++i) t2[i] = type3[i] > 0.0 ? 1 : 0;
    for (int i = 0; i < k2; ++i) t2[class0 + i] = decoded[i];
    TetraSpeechFrame first;
    TetraSpeechFrame second;
    first.bits.assign(SPEECH_BITS, 0);
    second.bits.assign(SPEECH_BITS, 0);
    first.index = 0;
    second.index = 1;
    for (int i = 0; i < SPEECH_BITS; ++i) {
        first.bits[SPEECH_ORDER[i]] = t2[2 * i];
        second.bits[SPEECH_ORDER[i]] = t2[2 * i + 1];
    }
    const bool crc_ok = check_parity(t2, 214, 60, 7, 0x09, true);
    first.crc_ok = crc_ok;
    second.crc_ok = crc_ok;
    return {std::move(first), std::move(second)};
}

TetraSpeechFrame decode_tch_half(const std::vector<double>& type4, bool soft) {
    return make_half_frame(type4, soft);
}

}
