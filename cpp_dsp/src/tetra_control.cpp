#include "tetra_control.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace sdr_dsp {
namespace {

constexpr std::array<int, 4> GENERATORS = {0x19, 0x17, 0x1D, 0x1B};
constexpr std::array<int, 4> PUNCTURE = {0, 1, 2, 5};

int parity(unsigned value) {
    int result = 0;
    while (value) {
        result ^= static_cast<int>(value & 1U);
        value >>= 1;
    }
    return result;
}

uint16_t control_crc(const std::vector<int8_t>& bits) {
    uint16_t crc = 0xFFFF;
    for (int8_t bit : bits) {
        const int value = static_cast<int>(bit) ^ (crc & 1U);
        crc = static_cast<uint16_t>(crc >> 1);
        if (value) crc ^= 33800;
    }
    return crc;
}

std::vector<int8_t> deinterleave(const std::vector<int8_t>& source, int step) {
    const int n = static_cast<int>(source.size());
    std::vector<int8_t> output(n);
    for (int i = 1; i <= n; ++i) output[i - 1] = source[(step * i) % n];
    return output;
}

std::vector<int8_t> depuncture(const std::vector<int8_t>& source) {
    const int n = static_cast<int>(source.size());
    std::vector<int8_t> output(n * 8 / 3, 0);
    for (int i = 1; i <= n; ++i) {
        const int q = (i - 1) / 3;
        const int position = 8 * q + PUNCTURE[i - 3 * q] - 1;
        output[position] = source[i - 1] ? 1 : -1;
    }
    return output;
}

std::vector<int8_t> mother_decode(const std::vector<int8_t>& source) {
    const int count = static_cast<int>(source.size() / 4) - 4;
    std::array<int, 32> previous{};
    std::array<int, 16> current{};
    std::vector<std::array<uint8_t, 16>> decisions(count);
    for (int k = 0; k < count; ++k) {
        std::array<int, 32> hamming{};
        for (int j = 0; j < 32; ++j) {
            int cost = 0;
            for (int g = 0; g < 4; ++g) {
                const int expected = parity(static_cast<unsigned>(j & GENERATORS[g]));
                const int received = source[4 * k + g];
                if (received == 0) {
                    cost += 1;
                } else if (received != (expected ? 1 : -1)) {
                    cost += 2;
                }
            }
            hamming[j] = cost;
        }
        for (int state = 0; state < 16; ++state) {
            const int low = 2 * state;
            const int high = low + 1;
            const int low_metric = hamming[low] + previous[low];
            const int high_metric = hamming[high] + previous[high];
            if (high_metric > low_metric) {
                current[state] = low_metric;
                decisions[k][state] = static_cast<uint8_t>(low);
            } else {
                current[state] = high_metric;
                decisions[k][state] = static_cast<uint8_t>(high);
            }
        }
        for (int state = 0; state < 16; ++state) {
            previous[state] = current[state];
            previous[state + 16] = current[state];
        }
    }
    int state = 0;
    for (int candidate = 1; candidate < 16; ++candidate) {
        if (current[candidate] < current[state]) state = candidate;
    }
    std::vector<int8_t> output(count);
    for (int k = count - 1; k >= 0; --k) {
        output[k] = state < 8 ? 0 : 1;
        state = decisions[k][state] & 15;
    }
    return output;
}

}

std::optional<std::vector<int8_t>> decode_tetra_control_block(
    const std::vector<int8_t>& raw, int mcc, int mnc, int colour, bool paired) {
    const size_t expected = paired ? 432U : 216U;
    if (raw.size() != expected) return std::nullopt;
    uint32_t state = ((static_cast<uint32_t>(mcc) & 0x3FFU) << 22)
        | ((static_cast<uint32_t>(mnc) & 0x3FFFU) << 8)
        | ((static_cast<uint32_t>(colour) & 0x3FU) << 2) | 3U;
    std::vector<int8_t> scrambled = raw;
    for (int8_t& bit : scrambled) {
        const int value = parity(state & 0xDB710641U);
        state = (state >> 1) | (static_cast<uint32_t>(value) << 31);
        bit ^= static_cast<int8_t>(value);
    }
    const int step = paired ? 103 : 101;
    const auto mother = depuncture(deinterleave(scrambled, step));
    const auto decoded = mother_decode(mother);
    if (control_crc(decoded) != 0xF0B8) return std::nullopt;
    return std::vector<int8_t>(decoded.begin(), decoded.end() - 16);
}

}
