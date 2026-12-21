#include "ft8.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "ldpc_decoder.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

constexpr uint16_t CRC_POLY = 0x2757;
constexpr std::array<int, 7> FT8_COSTAS = {3, 1, 4, 0, 6, 5, 2};
constexpr std::array<std::array<int, 4>, 4> FT4_COSTAS = {{
    {0, 1, 3, 2}, {1, 0, 2, 3}, {2, 3, 1, 0}, {3, 2, 0, 1}
}};
constexpr std::array<int, 8> GRAY_ENC = {0, 1, 3, 2, 5, 6, 4, 7};
constexpr std::array<int, 4> FT4_GRAY_ENC = {0, 1, 3, 2};
constexpr std::array<uint8_t, 10> FT4_RBYTES = {0x4A, 0x5E, 0x89, 0xB4, 0xB0, 0x8A, 0x79, 0x55, 0xBE, 0x28};

const std::vector<std::vector<uint8_t>>& generator() {
    static const std::vector<std::vector<uint8_t>> gen = [] {
        auto H = LDPCDecoder::build_H();
        int m = static_cast<int>(H.size());
        std::vector<std::vector<uint8_t>> a(m, std::vector<uint8_t>(174, 0));
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < 83; ++c) a[r][c] = H[r][91 + c];
            for (int c = 0; c < 91; ++c) a[r][83 + c] = H[r][c];
        }
        for (int c = 0; c < m; ++c) {
            int p = c;
            while (p < m && a[p][c] == 0) ++p;
            if (p == m) throw std::runtime_error("LDPC parity matrix is singular");
            if (p != c) std::swap(a[c], a[p]);
            for (int r = 0; r < m; ++r) {
                if (r != c && a[r][c]) {
                    for (int j = 0; j < 174; ++j) a[r][j] ^= a[c][j];
                }
            }
        }
        std::vector<std::vector<uint8_t>> out(m, std::vector<uint8_t>(91, 0));
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < 91; ++c) out[r][c] = a[r][83 + c];
        }
        return out;
    }();
    return gen;
}

std::vector<uint8_t> ft4_rvec() {
    std::vector<uint8_t> out;
    out.reserve(77);
    for (uint8_t b : FT4_RBYTES) {
        for (int k = 7; k >= 0; --k) out.push_back((b >> k) & 1U);
    }
    out.resize(77);
    return out;
}

}  // namespace

std::vector<uint8_t> ft8_crc14(const std::vector<uint8_t>& bits) {
    uint32_t reg = 0;
    size_t count = std::min<size_t>(77, bits.size());
    for (size_t i = 0; i < count + 19; ++i) {
        uint8_t b = i < count ? bits[i] : 0;
        reg = ((reg << 1) | b) & 0x7FFF;
        if (reg & 0x4000) reg ^= CRC_POLY;
    }
    std::vector<uint8_t> out(14);
    for (int i = 0; i < 14; ++i) out[i] = (reg >> (13 - i)) & 1U;
    return out;
}

bool ft8_check_crc14(const std::vector<uint8_t>& bits) {
    if (bits.size() < 91) return false;
    std::vector<uint8_t> msg(bits.begin(), bits.begin() + 77);
    auto crc = ft8_crc14(msg);
    for (int i = 0; i < 14; ++i) {
        if (bits[77 + i] != crc[i]) return false;
    }
    return true;
}

std::vector<uint8_t> ft8_add_crc14(const std::vector<uint8_t>& bits) {
    std::vector<uint8_t> msg(bits.begin(), bits.begin() + std::min<size_t>(77, bits.size()));
    auto crc = ft8_crc14(msg);
    msg.insert(msg.end(), crc.begin(), crc.end());
    return msg;
}

std::vector<int> ft8_encode_tones(const std::vector<uint8_t>& msg77, const std::string& mode) {
    bool ft4 = mode == "FT4";
    if (msg77.size() < 77) throw std::invalid_argument("FT8 message must contain 77 bits");
    std::vector<uint8_t> msg(msg77.begin(), msg77.begin() + 77);
    if (ft4) {
        auto rvec = ft4_rvec();
        for (int i = 0; i < 77; ++i) msg[i] ^= rvec[i];
    }
    std::vector<uint8_t> m91 = ft8_add_crc14(msg);
    const auto& gen = generator();
    std::vector<uint8_t> cw = m91;
    for (const auto& row : gen) {
        uint8_t parity = 0;
        for (int i = 0; i < 91; ++i) parity ^= row[i] & m91[i];
        cw.push_back(parity);
    }
    int bps = ft4 ? 2 : 3;
    std::vector<int> values;
    for (size_t i = 0; i < cw.size(); i += bps) {
        int value = 0;
        for (int b = 0; b < bps; ++b) value = (value << 1) | cw[i + b];
        values.push_back(value);
    }
    int nsym = ft4 ? 103 : 79;
    std::vector<int> tones(nsym, 0);
    std::vector<bool> is_sync(nsym, false);
    if (ft4) {
        const std::array<int, 4> positions = {0, 33, 66, 99};
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < 4; ++j) {
                tones[positions[s] + j] = FT4_COSTAS[s][j];
                is_sync[positions[s] + j] = true;
            }
        }
    } else {
        const std::array<int, 3> positions = {0, 36, 72};
        for (int pos : positions) {
            for (int j = 0; j < 7; ++j) {
                tones[pos + j] = FT8_COSTAS[j];
                is_sync[pos + j] = true;
            }
        }
    }
    const int* gray = ft4 ? FT4_GRAY_ENC.data() : GRAY_ENC.data();
    size_t value_index = 0;
    for (int pos = 0; pos < nsym; ++pos) {
        if (!is_sync[pos]) tones[pos] = gray[values[value_index++]];
    }
    return tones;
}

std::vector<double> ft8_phase(const std::vector<int>& tones, double fs, double f0, double tsym, double bt) {
    if (tones.empty() || fs <= 0 || tsym <= 0) throw std::invalid_argument("invalid FT8 synthesis parameters");
    double nsps = tsym * fs;
    int n = static_cast<int>(std::nearbyint(tones.size() * nsps));
    std::vector<int> k(n);
    std::vector<double> f(n);
    for (int i = 0; i < n; ++i) {
        k[i] = std::min(static_cast<int>(i / nsps), static_cast<int>(tones.size()) - 1);
        f[i] = tones[k[i]];
    }
    if (bt != 0.0) {
        double sigma = std::sqrt(std::log(2.0)) / (2.0 * M_PI * bt) * nsps;
        int half = static_cast<int>(4 * sigma) + 1;
        std::vector<double> g(2 * half + 1);
        double sum = 0.0;
        for (int i = -half; i <= half; ++i) {
            double v = std::exp(-0.5 * (i / sigma) * (i / sigma));
            g[i + half] = v;
            sum += v;
        }
        std::vector<double> edge(2 * half + 1);
        double acc = 0.0;
        for (int i = 0; i <= 2 * half; ++i) {
            acc += g[i] / sum;
            edge[i] = acc - (i - half >= 0 ? 1.0 : 0.0);
        }
        for (int b = 1; b < n; ++b) {
            if (k[b] == k[b - 1]) continue;
            int jump = tones[k[b]] - tones[k[b - 1]];
            if (jump == 0) continue;
            int lo = std::max(b - half, 0);
            int hi = std::min(b + half + 1, n);
            for (int i = lo; i < hi; ++i) f[i] += jump * edge[i - (b - half)];
        }
    }
    std::vector<double> phase(n);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += f0 + f[i] / tsym;
        phase[i] = 2.0 * M_PI * acc / fs;
    }
    return phase;
}

std::vector<float> ft8_synth(const std::vector<int>& tones, double fs, double f0,
                             const std::string& mode, bool gfsk) {
    bool ft4 = mode == "FT4";
    double tsym = ft4 ? 0.048 : 0.16;
    double bt = gfsk ? (ft4 ? 1.0 : 2.0) : 0.0;
    auto phase = ft8_phase(tones, fs, f0, tsym, bt);
    std::vector<float> out(phase.size());
    for (size_t i = 0; i < phase.size(); ++i) out[i] = static_cast<float>(std::sin(phase[i]));
    return out;
}

}  // namespace sdr_dsp
