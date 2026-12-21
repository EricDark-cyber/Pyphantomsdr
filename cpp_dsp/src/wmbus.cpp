#include "wmbus.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace sdr_dsp {
namespace {

constexpr std::array<uint8_t, 16> CODE_3OF6 = {
    0x16, 0x0D, 0x0E, 0x0B, 0x1C, 0x19, 0x1A, 0x13,
    0x2C, 0x25, 0x26, 0x23, 0x34, 0x31, 0x32, 0x29
};
constexpr std::array<uint8_t, 10> SYNC = {0, 0, 0, 0, 1, 1, 1, 1, 0, 1};
constexpr uint16_t C1_A = 0x54CD;
constexpr uint16_t C1_B = 0x543D;

std::array<uint8_t, 2> crc_bytes(const std::vector<uint8_t>& data) {
    uint16_t crc = wmbus_crc16(data);
    return {static_cast<uint8_t>(crc >> 8), static_cast<uint8_t>(crc & 0xFF)};
}

bool crc_matches(const std::vector<uint8_t>& data, const std::vector<uint8_t>& expected) {
    if (expected.size() != 2) return false;
    auto crc = crc_bytes(data);
    return crc[0] == expected[0] && crc[1] == expected[1];
}

std::vector<uint8_t> bits_value(uint16_t value, int n) {
    std::vector<uint8_t> out;
    out.reserve(n);
    for (int k = 0; k < n; ++k) out.push_back((value >> (n - 1 - k)) & 1U);
    return out;
}

void append(std::vector<uint8_t>& dst, const std::vector<uint8_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

}  // namespace

uint16_t wmbus_crc16(const std::vector<uint8_t>& data) {
    uint16_t crc = 0;
    for (uint8_t b : data) {
        crc ^= static_cast<uint16_t>(b) << 8;
        for (int i = 0; i < 8; ++i) {
            crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x3D65)
                                 : static_cast<uint16_t>(crc << 1);
        }
    }
    return crc ^ 0xFFFF;
}

int wmbus_length_a(int L) {
    int blocks = L > 9 ? (L - 9 + 15) / 16 : 0;
    return L + 1 + 2 * (1 + blocks);
}

std::vector<uint8_t> wmbus_add_crc_a(const std::vector<uint8_t>& frame) {
    size_t head = std::min<size_t>(10, frame.size());
    std::vector<uint8_t> first(frame.begin(), frame.begin() + head);
    std::vector<uint8_t> out = first;
    auto crc = crc_bytes(first);
    out.push_back(crc[0]);
    out.push_back(crc[1]);
    for (size_t i = 10; i < frame.size(); i += 16) {
        size_t end = std::min(i + 16, frame.size());
        std::vector<uint8_t> block(frame.begin() + i, frame.begin() + end);
        out.insert(out.end(), block.begin(), block.end());
        crc = crc_bytes(block);
        out.push_back(crc[0]);
        out.push_back(crc[1]);
    }
    return out;
}

std::vector<uint8_t> wmbus_add_crc_b(const std::vector<uint8_t>& frame) {
    std::vector<uint8_t> body;
    if (frame.size() > 1) body.assign(frame.begin() + 1, frame.end());
    if (body.size() + 3 <= 128) {
        std::vector<uint8_t> raw;
        raw.push_back(static_cast<uint8_t>(body.size() + 2));
        append(raw, body);
        auto crc = crc_bytes(raw);
        raw.push_back(crc[0]);
        raw.push_back(crc[1]);
        return raw;
    }
    if (body.size() + 4 > 255) throw std::invalid_argument("frame too long for format B");
    std::vector<uint8_t> first;
    first.push_back(static_cast<uint8_t>(body.size() + 4));
    first.insert(first.end(), body.begin(), body.begin() + 125);
    auto crc = crc_bytes(first);
    std::vector<uint8_t> out = first;
    out.push_back(crc[0]);
    out.push_back(crc[1]);
    std::vector<uint8_t> rest(body.begin() + 125, body.end());
    out.insert(out.end(), rest.begin(), rest.end());
    crc = crc_bytes(rest);
    out.push_back(crc[0]);
    out.push_back(crc[1]);
    return out;
}

StrippedFrame wmbus_strip_crc_a(const std::vector<uint8_t>& raw) {
    StrippedFrame out;
    bool ok = raw.size() >= 12 && crc_matches(std::vector<uint8_t>(raw.begin(), raw.begin() + 10),
                                              std::vector<uint8_t>(raw.begin() + 10, raw.begin() + 12));
    out.frame.assign(raw.begin(), raw.begin() + std::min<size_t>(10, raw.size()));
    size_t i = 12;
    while (i < raw.size()) {
        size_t end = std::min(i + 18, raw.size());
        std::vector<uint8_t> block(raw.begin() + i, raw.begin() + end);
        if (block.size() < 3) {
            ok = false;
            break;
        }
        std::vector<uint8_t> body(block.begin(), block.end() - 2);
        std::vector<uint8_t> expected(block.end() - 2, block.end());
        ok = ok && crc_matches(body, expected);
        out.frame.insert(out.frame.end(), body.begin(), body.end());
        i += 18;
    }
    out.ok = ok;
    return out;
}

StrippedFrame wmbus_strip_crc_b(const std::vector<uint8_t>& raw) {
    StrippedFrame out;
    if (raw.size() < 12) {
        out.frame = raw;
        out.ok = false;
        return out;
    }
    std::vector<uint8_t> body;
    bool ok = false;
    if (raw.size() <= 128) {
        ok = crc_matches(std::vector<uint8_t>(raw.begin(), raw.end() - 2),
                         std::vector<uint8_t>(raw.end() - 2, raw.end()));
        body.assign(raw.begin() + 1, raw.end() - 2);
    } else {
        ok = crc_matches(std::vector<uint8_t>(raw.begin(), raw.begin() + 126),
                         std::vector<uint8_t>(raw.begin() + 126, raw.begin() + 128)) &&
             raw.size() >= 131 &&
             crc_matches(std::vector<uint8_t>(raw.begin() + 128, raw.end() - 2),
                         std::vector<uint8_t>(raw.end() - 2, raw.end()));
        body.insert(body.end(), raw.begin() + 1, raw.begin() + 126);
        body.insert(body.end(), raw.begin() + 128, raw.end() - 2);
    }
    out.frame.push_back(static_cast<uint8_t>(body.size() & 0xFF));
    out.frame.insert(out.frame.end(), body.begin(), body.end());
    out.ok = ok;
    return out;
}

std::vector<uint8_t> wmbus_manufacturer_code(const std::string& letters) {
    if (letters.size() != 3) throw std::invalid_argument("manufacturer code must contain three letters");
    std::array<int, 3> v{};
    for (int i = 0; i < 3; ++i) {
        char ch = letters[i];
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
        v[i] = ch - 64;
    }
    uint16_t value = (v[0] << 10) | (v[1] << 5) | v[2];
    return {static_cast<uint8_t>(value & 0xFF), static_cast<uint8_t>(value >> 8)};
}

std::vector<uint8_t> wmbus_build_frame(const std::string& manufacturer, const std::vector<uint8_t>& address,
                                       const std::vector<uint8_t>& payload, uint8_t c_field) {
    if (address.size() != 6) throw std::invalid_argument("address must contain six bytes");
    std::vector<uint8_t> body;
    body.push_back(c_field);
    append(body, wmbus_manufacturer_code(manufacturer));
    append(body, address);
    append(body, payload);
    if (body.size() > 255) throw std::invalid_argument("frame too long");
    std::vector<uint8_t> out;
    out.push_back(static_cast<uint8_t>(body.size()));
    append(out, body);
    return out;
}

std::vector<uint8_t> wmbus_encode_3of6(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> out;
    out.reserve(data.size() * 12);
    for (uint8_t b : data) {
        for (int nibble : {static_cast<int>(b >> 4), static_cast<int>(b & 15)}) {
            uint8_t code = CODE_3OF6[nibble];
            for (int k = 0; k < 6; ++k) out.push_back((code >> (5 - k)) & 1U);
        }
    }
    return out;
}

std::vector<uint8_t> wmbus_chips_t1(const std::vector<uint8_t>& frame, int preamble) {
    std::vector<uint8_t> data = wmbus_encode_3of6(wmbus_add_crc_a(frame));
    std::vector<uint8_t> out;
    for (int i = 0; i < preamble; ++i) {
        out.push_back(0);
        out.push_back(1);
    }
    append(out, std::vector<uint8_t>(SYNC.begin(), SYNC.end()));
    append(out, data);
    if (!data.empty()) {
        uint8_t last = data.back();
        out.push_back(1 - last);
        out.push_back(last);
        out.push_back(1 - last);
        out.push_back(last);
    }
    return out;
}

std::vector<uint8_t> wmbus_chips_c1(const std::vector<uint8_t>& frame, const std::string& fmt, int preamble) {
    std::vector<uint8_t> raw = fmt == "A" ? wmbus_add_crc_a(frame) : wmbus_add_crc_b(frame);
    std::vector<uint8_t> out;
    for (int i = 0; i < preamble; ++i) {
        out.push_back(0);
        out.push_back(1);
    }
    append(out, bits_value(C1_B, 16));
    append(out, bits_value(fmt == "A" ? C1_A : C1_B, 16));
    for (uint8_t b : raw) {
        for (int k = 0; k < 8; ++k) out.push_back((b >> (7 - k)) & 1U);
    }
    return out;
}

std::optional<std::vector<uint8_t>> wmbus_read_t1(const std::vector<double>& chips, size_t start, size_t nbytes) {
    if (nbytes == 0 || start + 12 * nbytes > chips.size()) return std::nullopt;
    std::array<std::array<double, 6>, 16> signs{};
    for (int code = 0; code < 16; ++code) {
        for (int k = 0; k < 6; ++k) signs[code][k] = ((CODE_3OF6[code] >> (5 - k)) & 1U) ? 1.0 : -1.0;
    }
    std::vector<uint8_t> nibbles;
    nibbles.reserve(2 * nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        for (int half = 0; half < 2; ++half) {
            size_t base = start + (2 * i + half) * 6;
            int best = 0;
            double best_score = -1e300;
            for (int code = 0; code < 16; ++code) {
                double score = 0.0;
                for (int k = 0; k < 6; ++k) score += chips[base + k] * signs[code][k];
                if (score > best_score) {
                    best_score = score;
                    best = code;
                }
            }
            nibbles.push_back(static_cast<uint8_t>(best));
        }
    }
    std::vector<uint8_t> out;
    out.reserve(nbytes);
    for (size_t i = 0; i < nbytes; ++i) out.push_back((nibbles[2 * i] << 4) | nibbles[2 * i + 1]);
    return out;
}

std::optional<std::vector<uint8_t>> wmbus_read_c1(const std::vector<double>& chips, size_t start, size_t nbytes) {
    if (nbytes == 0 || start + 8 * nbytes > chips.size()) return std::nullopt;
    std::vector<uint8_t> out(nbytes, 0);
    for (size_t i = 0; i < nbytes; ++i) {
        for (int k = 0; k < 8; ++k) {
            if (chips[start + 8 * i + k] > 0) out[i] |= 1U << (7 - k);
        }
    }
    return out;
}

std::vector<std::pair<size_t, double>> wmbus_find_sync(const std::vector<double>& soft) {
    std::vector<std::pair<size_t, double>> out;
    if (soft.size() < 40) return out;
    std::vector<uint8_t> hard(soft.size());
    for (size_t i = 0; i < soft.size(); ++i) hard[i] = soft[i] > 0;
    std::vector<uint8_t> pattern = {0, 1, 0, 1};
    pattern.insert(pattern.end(), SYNC.begin(), SYNC.end());
    for (double sign : {1.0, -1.0}) {
        std::vector<uint8_t> chips = hard;
        if (sign < 0) {
            for (uint8_t& b : chips) b = 1 - b;
        }
        size_t at = 0;
        for (int count = 0; count < 3; ++count) {
            auto it = std::search(chips.begin() + at, chips.end(), pattern.begin(), pattern.end());
            if (it == chips.end()) break;
            size_t pos = static_cast<size_t>(it - chips.begin());
            out.push_back({pos + pattern.size(), sign});
            at = pos + 1;
        }
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });
    return out;
}

}  // namespace sdr_dsp
