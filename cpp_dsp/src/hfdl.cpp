#include "hfdl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

constexpr int BAUD = 1800;
constexpr int PREKEY = 448;
constexpr int N_A = 127;
constexpr int N_M = 127;
constexpr int N_M2 = 15;
constexpr int N_T = 15;
constexpr int N_T9 = 9;
constexpr int PREAMBLE = 2 * N_A + N_M + N_M2 + N_T9 * N_T;
constexpr int DATA = 30;
constexpr int FRAME = 45;
constexpr uint8_t POLY0 = 0x6D;
constexpr uint8_t POLY1 = 0x4F;
constexpr std::array<int, 8> M_SHIFTS = {72, 82, 113, 123, 61, 103, 93, 9};
constexpr std::array<uint8_t, 16> A_BYTES = {
    0x5B, 0xBC, 0x74, 0x57, 0x03, 0xD9, 0x89, 0x39,
    0xF2, 0x08, 0xD5, 0x36, 0x94, 0x2C, 0x32, 0xFE
};
constexpr char M_BITS_TEXT[] =
    "01110110111101000101100"
    "10111110001000000110011011"
    "00011100111010111000010011"
    "00000101010110100100101001"
    "11100100011010100001111111";
constexpr std::array<uint8_t, N_T> T_BITS = {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1};
constexpr std::array<HFDLMode, 8> MODES = {{
    {0, 1, 2, 72, 17, 300, true},
    {1, 1, 1, 72, 17, 600, true},
    {2, 2, 1, 72, 17, 1200, true},
    {3, 3, 1, 72, 17, 1800, true},
    {4, 1, 2, 168, 23, 300, false},
    {5, 1, 1, 168, 23, 600, false},
    {6, 2, 1, 168, 23, 1200, false},
    {7, 3, 1, 168, 23, 1800, false},
}};

int parity(uint32_t value) {
    int p = 0;
    while (value) {
        p ^= value & 1U;
        value >>= 1;
    }
    return p;
}

std::vector<uint8_t> a_bits() {
    std::vector<uint8_t> out;
    out.reserve(N_A);
    for (uint8_t b : A_BYTES) {
        for (int k = 7; k >= 0; --k) out.push_back((b >> k) & 1U);
    }
    out.resize(N_A);
    return out;
}

std::vector<uint8_t> m_bits() {
    std::vector<uint8_t> out;
    for (char ch : std::string(M_BITS_TEXT)) out.push_back(ch - '0');
    out.resize(N_M);
    return out;
}

std::vector<uint8_t> rolled_m_bits(int mode_index) {
    std::vector<uint8_t> base = m_bits();
    std::vector<uint8_t> out(N_M);
    int shift = M_SHIFTS.at(mode_index);
    for (int i = 0; i < N_M; ++i) out[i] = base[(i + shift) % N_M];
    return out;
}

std::vector<uint8_t> scrambler() {
    uint32_t state = 0x4D4B;
    std::vector<uint8_t> out;
    out.reserve(120);
    for (int i = 0; i < 120; ++i) {
        uint8_t b = ((state >> 14) ^ state) & 1U;
        state = ((state << 1) | b) & 0x7FFF;
        out.push_back(b);
    }
    return out;
}

std::vector<std::complex<double>> bpsk(const std::vector<uint8_t>& bits) {
    std::vector<std::complex<double>> out;
    out.reserve(bits.size());
    for (uint8_t b : bits) out.emplace_back(1.0 - 2.0 * b, 0.0);
    return out;
}

std::vector<std::complex<double>> constellation(int bps) {
    int n = 1 << bps;
    std::vector<std::complex<double>> out(n);
    for (int v = 0; v < n; ++v) {
        int rank = v ^ (v >> 1) ^ (v >> 2);
        double phase = 2.0 * M_PI * rank / n;
        out[v] = {std::cos(phase), std::sin(phase)};
    }
    return out;
}

long long positive_mod(long long value, long long mod) {
    long long r = value % mod;
    return r < 0 ? r + mod : r;
}

}  // namespace

const HFDLMode& hfdl_mode(int index) {
    if (index < 0 || index >= static_cast<int>(MODES.size())) throw std::out_of_range("invalid HFDL mode");
    return MODES[index];
}

uint16_t hfdl_crc16(const std::vector<uint8_t>& data) {
    uint16_t crc = 0xFFFF;
    for (uint8_t b : data) {
        crc ^= b;
        for (int i = 0; i < 8; ++i) crc = (crc & 1) ? static_cast<uint16_t>((crc >> 1) ^ 0x8408)
                                                     : static_cast<uint16_t>(crc >> 1);
    }
    return crc ^ 0xFFFF;
}

std::vector<uint8_t> hfdl_conv_encode(const std::vector<uint8_t>& bits) {
    std::vector<uint8_t> u(6, 0);
    u.insert(u.end(), bits.begin(), bits.end());
    std::vector<uint8_t> out;
    out.reserve(bits.size() * 2);
    for (size_t j = 0; j < bits.size(); ++j) {
        for (uint8_t poly : {POLY0, POLY1}) {
            uint8_t v = 0;
            for (int k = 0; k < 7; ++k) {
                if ((poly >> k) & 1U) v ^= u[6 - k + j];
            }
            out.push_back(v);
        }
    }
    return out;
}

std::vector<uint8_t> hfdl_viterbi(const std::vector<double>& llr) {
    if (llr.size() % 2) throw std::invalid_argument("HFDL LLR must contain pairs");
    int n = static_cast<int>(llr.size() / 2);
    if (n == 0) return {};
    static const auto signs = [] {
        std::array<std::array<std::array<double, 64>, 2>, 2> value{};
        for (int s = 0; s < 64; ++s) {
            int bit = s & 1;
            for (int kind = 0; kind < 2; ++kind) {
                int p = kind == 0 ? (s >> 1) : ((s >> 1) | 32);
                int reg = (p << 1) | bit;
                value[kind][0][s] = parity(reg & POLY0) ? 1.0 : -1.0;
                value[kind][1][s] = parity(reg & POLY1) ? 1.0 : -1.0;
            }
        }
        return value;
    }();
    std::array<double, 64> metric;
    metric.fill(-1e18);
    metric[0] = 0.0;
    std::vector<uint8_t> choice(static_cast<size_t>(n) * 64, 0);
    for (int t = 0; t < n; ++t) {
        double r0 = llr[2 * t];
        double r1 = llr[2 * t + 1];
        std::array<double, 64> next;
        for (int s = 0; s < 64; ++s) {
            int p0 = s >> 1;
            int p1 = (s >> 1) | 32;
            double m0 = metric[p0] + r0 * signs[0][0][s] + r1 * signs[0][1][s];
            double m1 = metric[p1] + r0 * signs[1][0][s] + r1 * signs[1][1][s];
            bool take1 = m1 > m0;
            choice[static_cast<size_t>(t) * 64 + s] = take1;
            next[s] = take1 ? m1 : m0;
        }
        metric = next;
    }
    int state = static_cast<int>(std::max_element(metric.begin(), metric.end()) - metric.begin());
    std::vector<uint8_t> bits(n);
    for (int t = n - 1; t >= 0; --t) {
        bits[t] = state & 1;
        state = (state >> 1) | (choice[static_cast<size_t>(t) * 64 + state] << 5);
    }
    return bits;
}

std::vector<int> hfdl_interleaver(int mode_index) {
    const HFDLMode& mode = hfdl_mode(mode_index);
    int cols = mode.frames * DATA * mode.bps / 40;
    int total = 40 * cols;
    std::vector<int> where(total, -1);
    std::vector<int> coded_cell(total);
    for (int n = 0; n < total; ++n) {
        int row = n % 40;
        int col = n / 40;
        int sent = row * cols + static_cast<int>(positive_mod(static_cast<long long>(col) -
                                                                  static_cast<long long>(mode.shift) * n,
                                                              cols));
        coded_cell[n] = ((9 * row) % 40) * cols + col;
        where[sent] = n;
    }
    std::vector<int> perm(total);
    for (int n = 0; n < total; ++n) perm[n] = where[coded_cell[n]];
    return perm;
}

int hfdl_capacity(int mode_index) {
    const HFDLMode& mode = hfdl_mode(mode_index);
    return (mode.frames * DATA * mode.bps / (2 * mode.rep) - 6) / 8;
}

std::vector<std::complex<double>> hfdl_preamble_symbols(int mode_index, double sign_a2, double sign_m,
                                                        double sign_t) {
    hfdl_mode(mode_index);
    std::vector<std::complex<double>> a = bpsk(a_bits());
    std::vector<std::complex<double>> t = bpsk(std::vector<uint8_t>(T_BITS.begin(), T_BITS.end()));
    std::vector<std::complex<double>> m = bpsk(rolled_m_bits(mode_index));
    std::vector<std::complex<double>> out;
    out.reserve(PREAMBLE);
    out.insert(out.end(), a.begin(), a.end());
    for (auto& v : a) out.push_back(sign_a2 * v);
    for (const auto& v : m) out.push_back(sign_m * v);
    for (int i = 0; i < N_M2; ++i) out.push_back(sign_m * m[i]);
    for (int i = 0; i < N_T9; ++i) {
        for (const auto& v : t) out.push_back(sign_t * v);
    }
    return out;
}

std::vector<std::complex<double>> hfdl_burst_symbols(const std::vector<uint8_t>& pdu, int mode_index, bool prekey) {
    const HFDLMode& mode = hfdl_mode(mode_index);
    int capacity = hfdl_capacity(mode_index);
    if (static_cast<int>(pdu.size()) > capacity) throw std::invalid_argument("HFDL PDU too long");
    int nbits = mode.frames * DATA * mode.bps / (2 * mode.rep);
    std::vector<uint8_t> bits(nbits, 0);
    for (size_t i = 0; i < pdu.size(); ++i) {
        for (int j = 0; j < 8; ++j) bits[8 * i + j] = (pdu[i] >> j) & 1U;
    }
    std::vector<uint8_t> coded = hfdl_conv_encode(bits);
    std::vector<uint8_t> repeated;
    repeated.reserve(coded.size() * mode.rep);
    for (uint8_t b : coded) repeated.insert(repeated.end(), mode.rep, b);
    std::vector<int> perm = hfdl_interleaver(mode_index);
    std::vector<uint8_t> sent(repeated.size());
    for (size_t i = 0; i < perm.size(); ++i) sent[perm[i]] = repeated[i];
    std::vector<std::complex<double>> points = constellation(mode.bps);
    std::vector<uint8_t> scramble = scrambler();
    std::vector<std::complex<double>> data_sym;
    data_sym.reserve(sent.size() / mode.bps);
    for (size_t i = 0; i < sent.size(); i += mode.bps) {
        int value = 0;
        for (int b = 0; b < mode.bps; ++b) value = (value << 1) | sent[i + b];
        double sign = scramble[(i / mode.bps) % 120] ? -1.0 : 1.0;
        data_sym.push_back(sign * points[value]);
    }
    std::vector<std::complex<double>> out;
    if (prekey) out.insert(out.end(), PREKEY, {1.0, 0.0});
    auto preamble = hfdl_preamble_symbols(mode_index);
    out.insert(out.end(), preamble.begin(), preamble.end());
    std::vector<std::complex<double>> t = bpsk(std::vector<uint8_t>(T_BITS.begin(), T_BITS.end()));
    for (int f = 0; f < mode.frames; ++f) {
        out.insert(out.end(), data_sym.begin() + DATA * f, data_sym.begin() + DATA * (f + 1));
        out.insert(out.end(), t.begin(), t.end());
    }
    return out;
}

}  // namespace sdr_dsp
