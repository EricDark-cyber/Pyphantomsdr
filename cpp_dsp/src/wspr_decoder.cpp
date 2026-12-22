#include "wspr_decoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <limits>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

constexpr uint8_t G1 = 0x6D;
constexpr uint8_t G2 = 0x4F;
constexpr double MIN_PATH_METRIC = 200.0;
constexpr double INF = 1e18;
constexpr char CALL_CHARS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
constexpr char LOC_CHARS[] = "ABCDEFGHIJKLMNOPR";

struct ParityTables {
    std::array<uint8_t, 256> p8{};
    std::array<int8_t, 128> g1{};
    std::array<int8_t, 128> g2{};

    ParityTables() {
        for (int i = 1; i < 256; ++i) p8[i] = p8[i >> 1] ^ (i & 1);
        for (int r = 0; r < 128; ++r) {
            g1[r] = p8[r & G1];
            g2[r] = p8[r & G2];
        }
    }
};

const ParityTables& tables() {
    static const ParityTables value;
    return value;
}

std::string trim(std::string value) {
    size_t first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    size_t last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string upper(std::string value) {
    for (char& ch : value) {
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    }
    return value;
}

int call_index(char ch) {
    for (int i = 0; CALL_CHARS[i]; ++i) {
        if (CALL_CHARS[i] == ch) return i;
    }
    return -1;
}

uint32_t call_value(const std::string& call) {
    uint32_t value = 0;
    for (char ch : call) {
        int index = call_index(ch);
        if (index < 0) throw std::invalid_argument("invalid WSPR call sign");
        value = value * 36 + static_cast<uint32_t>(index);
    }
    return value;
}

std::vector<uint8_t> put_bits(uint32_t value, int n) {
    std::vector<uint8_t> out;
    out.reserve(n);
    for (int k = 0; k < n; ++k) out.push_back((value >> (n - 1 - k)) & 1U);
    return out;
}

void append_bits(std::vector<uint8_t>& dst, const std::vector<uint8_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

std::pair<std::vector<uint8_t>, double> viterbi(const std::vector<double>& soft, int n_out) {
    const auto& tab = tables();
    int n_in = static_cast<int>(soft.size() / 2);
    if (n_in < 1) return {{}, 0.0};
    std::array<double, 128> pm;
    pm.fill(INF);
    pm[0] = 0.0;
    std::vector<int16_t> decisions(static_cast<size_t>(n_in) * 128, 0);
    for (int t = 0; t < n_in; ++t) {
        double r1 = soft[2 * t];
        double r2 = soft[2 * t + 1];
        std::array<double, 128> npm;
        npm.fill(INF);
        std::array<int16_t, 128> dec{};
        for (int state = 0; state < 128; ++state) {
            double base = pm[state];
            if (base >= INF) continue;
            for (int b = 0; b < 2; ++b) {
                int reg = ((state << 1) | b) & 0x7F;
                double e1 = tab.g1[reg] ? 1.0 : -1.0;
                double e2 = tab.g2[reg] ? 1.0 : -1.0;
                double cost = base - (r1 * e1 + r2 * e2);
                if (cost < npm[reg]) {
                    npm[reg] = cost;
                    dec[reg] = static_cast<int16_t>(state);
                }
            }
        }
        pm = npm;
        std::copy(dec.begin(), dec.end(), decisions.begin() + static_cast<size_t>(t) * 128);
    }
    int end = static_cast<int>(std::min_element(pm.begin(), pm.end()) - pm.begin());
    int s = end;
    std::vector<uint8_t> bits;
    bits.reserve(n_in);
    for (int t = n_in - 1; t >= 0; --t) {
        bits.push_back(static_cast<uint8_t>(s & 1));
        s = decisions[static_cast<size_t>(t) * 128 + s];
    }
    std::reverse(bits.begin(), bits.end());
    if (static_cast<int>(bits.size()) > n_out) bits.resize(n_out);
    return {bits, -pm[end]};
}

std::vector<int64_t> symbol_starts(double t0, double fs_d) {
    std::vector<int64_t> starts(WSPRDecoder::SYMBOLS);
    for (int i = 0; i < WSPRDecoder::SYMBOLS; ++i) {
        starts[i] = static_cast<int64_t>(std::nearbyint((t0 + i * WSPRDecoder::SYMBOL_S) * fs_d));
    }
    return starts;
}

}  // namespace

WSPRDecoder::WSPRDecoder(double fs)
    : fs_(fs), fs_d_(fs / FS_DIV), sps_d_(SYMBOL_S * fs / FS_DIV) {
    if (fs <= 0) throw std::invalid_argument("sample rate must be positive");
}

std::vector<uint8_t> WSPRDecoder::sync_seq() {
    const auto& tab = tables();
    uint32_t state = 0x1ACE;
    std::vector<uint8_t> out(SYMBOLS);
    for (int i = 0; i < SYMBOLS; ++i) {
        uint8_t bit = tab.p8[state & 0xFF] ^ tab.p8[(state >> 8) & 0xFF];
        out[i] = bit;
        state = ((state << 1) | bit) & 0xFFFF;
    }
    return out;
}

std::vector<int> WSPRDecoder::interleave() {
    std::vector<int> out(SYMBOLS);
    for (int i = 0; i < SYMBOLS; ++i) out[i] = (61 * i) % SYMBOLS;
    return out;
}

std::vector<uint8_t> WSPRDecoder::pack(const std::string& call, const std::string& loc, int dbm) {
    std::string c = upper(trim(call));
    std::string l = upper(trim(loc));
    if (c.empty() || c.size() > 6) throw std::invalid_argument("invalid WSPR call sign");
    uint32_t v = call_value(c);
    if (v >= (1U << 28)) throw std::invalid_argument("WSPR call sign too long");
    if (l.size() != 4 || !std::strchr(LOC_CHARS, l[0]) || !std::strchr(LOC_CHARS, l[1]) ||
        l[2] < '0' || l[2] > '9' || l[3] < '0' || l[3] > '9') {
        throw std::invalid_argument("invalid WSPR locator");
    }
    uint32_t g = ((l[0] - 'A') * 18 + (l[1] - 'A')) * 100 + (l[2] - '0') * 10 + (l[3] - '0');
    std::vector<uint8_t> bits = put_bits(v, 28);
    append_bits(bits, put_bits(g, 15));
    append_bits(bits, put_bits(static_cast<uint32_t>(dbm), 7));
    return bits;
}

std::optional<WSPRMessage> WSPRDecoder::unpack(const std::vector<uint8_t>& bits) {
    if (bits.size() != 50) return std::nullopt;
    uint32_t v = 0;
    for (int i = 0; i < 28; ++i) v = (v << 1) | bits[i];
    if (v == 0) return std::nullopt;
    std::string call;
    uint32_t vv = v;
    while (vv) {
        uint32_t r = vv % 36;
        vv /= 36;
        call.insert(call.begin(), CALL_CHARS[r]);
    }
    if (call_value(call) != v) return std::nullopt;
    uint32_t g = 0;
    for (int i = 28; i < 43; ++i) g = (g << 1) | bits[i];
    if (g >= 18U * 18U * 100U) return std::nullopt;
    uint32_t d2 = g % 10;
    g /= 10;
    uint32_t d1 = g % 10;
    g /= 10;
    uint32_t l2 = g % 18;
    uint32_t l1 = g / 18;
    WSPRMessage msg;
    msg.call = call;
    msg.locator = std::string(1, static_cast<char>('A' + l1)) +
                  std::string(1, static_cast<char>('A' + l2)) +
                  std::string(1, static_cast<char>('0' + d1)) +
                  std::string(1, static_cast<char>('0' + d2));
    uint32_t p = 0;
    for (int i = 43; i < 50; ++i) p = (p << 1) | bits[i];
    if (p > 99) return std::nullopt;
    msg.dbm = static_cast<int>(p);
    return msg;
}

std::vector<uint8_t> WSPRDecoder::convolve(const std::vector<uint8_t>& bits) {
    const auto& tab = tables();
    uint32_t reg = 0;
    std::vector<uint8_t> out;
    out.reserve(bits.size() * 2);
    for (uint8_t b : bits) {
        reg = ((reg << 1) | b) & 0x7F;
        out.push_back(tab.g1[reg]);
        out.push_back(tab.g2[reg]);
    }
    return out;
}

std::optional<std::vector<uint8_t>> WSPRDecoder::sequential_decode(const std::vector<double>& soft_bits) {
    if (soft_bits.size() < SYMBOLS) return std::nullopt;
    std::vector<double> soft(soft_bits.begin(), soft_bits.begin() + SYMBOLS);
    double peak = 0.0;
    for (double v : soft) peak = std::max(peak, std::abs(v));
    if (peak > 0) {
        for (double& v : soft) v *= 3.0 / peak;
    }
    auto decoded = viterbi(soft, 50);
    if (static_cast<int>(decoded.first.size()) < 50 || decoded.second < MIN_PATH_METRIC) return std::nullopt;
    if (!unpack(decoded.first)) return std::nullopt;
    return decoded.first;
}

std::vector<uint8_t> WSPRDecoder::encode(const std::string& call, const std::string& loc, int dbm) {
    std::vector<uint8_t> bits = pack(call, loc, dbm);
    bits.insert(bits.end(), 31, 0);
    std::vector<uint8_t> coded = convolve(bits);
    std::vector<int> order = interleave();
    std::vector<uint8_t> sync = sync_seq();
    std::vector<uint8_t> symbols(SYMBOLS);
    for (int i = 0; i < SYMBOLS; ++i) symbols[i] = 2 * coded[order[i]] + sync[i];
    return symbols;
}

std::optional<WSPRDecoder::FineResult> WSPRDecoder::try_decode(
    const std::vector<std::complex<double>>& z, double t0, double f0, int n, int W) const {
    struct Best {
        int score = -1;
        double t0 = 0.0;
        double f0 = 0.0;
        std::array<int, SYMBOLS> symbols{};
        std::array<double, SYMBOLS * 4> mags{};
    };
    std::optional<Best> best;
    const double dt_step = SYMBOL_S / 16.0;
    for (int k = 0; k < 9; ++k) {
        double dt = -SYMBOL_S / 4.0 + k * dt_step;
        for (int j = 0; j < 13; ++j) {
            double df = -3.0 + j * 0.5;
            double tt = t0 + dt;
            double ff = f0 + df;
            if (tt < 0 || tt > SLOT_S - SYMBOLS * SYMBOL_S) continue;
            std::vector<int64_t> starts = symbol_starts(tt, fs_d_);
            if (starts.back() + W > n) continue;
            std::vector<std::complex<double>> e(4 * W);
            for (int tone = 0; tone < 4; ++tone) {
                double f = ff + (tone - 1.5) * TONE_HZ;
                for (int w = 0; w < W; ++w) {
                    double phase = -2.0 * M_PI * f * (w / fs_d_);
                    e[tone * W + w] = {std::cos(phase), std::sin(phase)};
                }
            }
            Best current;
            current.t0 = tt;
            current.f0 = ff;
            current.score = 0;
            std::vector<std::complex<double>> row(W);
            for (int i = 0; i < SYMBOLS; ++i) {
                int64_t base = starts[i];
                for (int w = 0; w < W; ++w) row[w] = z[base + w];
                int best_tone = 0;
                double best_mag = -1.0;
                for (int tone = 0; tone < 4; ++tone) {
                    std::complex<double> sum(0.0, 0.0);
                    const std::complex<double>* er = e.data() + tone * W;
                    for (int w = 0; w < W; ++w) sum += row[w] * er[w];
                    double mag = std::abs(sum);
                    current.mags[i * 4 + tone] = mag;
                    if (mag > best_mag) {
                        best_mag = mag;
                        best_tone = tone;
                    }
                }
                current.symbols[i] = best_tone;
            }
            const std::vector<uint8_t> sync = sync_seq();
            for (int i = 0; i < SYMBOLS; ++i) {
                if ((current.symbols[i] & 1) == sync[i]) ++current.score;
            }
            if (!best || current.score > best->score) best = std::move(current);
        }
    }
    if (!best || best->score < SYNC_MIN) return std::nullopt;
    std::vector<int> order = interleave();
    std::vector<double> coded_soft(SYMBOLS);
    for (int i = 0; i < SYMBOLS; ++i) {
        int s = best->symbols[i];
        double top = best->mags[i * 4 + s];
        double second = -std::numeric_limits<double>::infinity();
        for (int tone = 0; tone < 4; ++tone) {
            if (tone != s) second = std::max(second, best->mags[i * 4 + tone]);
        }
        double margin = 3.0 * (top - second) / (top + second + 1e-9);
        coded_soft[i] = margin * (2 * (s >> 1) - 1);
    }
    std::vector<double> coded(SYMBOLS);
    for (int i = 0; i < SYMBOLS; ++i) coded[order[i]] = coded_soft[i];
    auto bits = sequential_decode(coded);
    if (!bits) return std::nullopt;
    auto info = unpack(*bits);
    if (!info) return std::nullopt;
    FineResult result;
    result.frequency = best->f0;
    result.call = info->call;
    result.locator = info->locator;
    result.dbm = info->dbm;
    result.t0 = best->t0;
    return result;
}

std::vector<WSPRBeacon> WSPRDecoder::decode_slot(const std::vector<std::complex<double>>& x) const {
    std::vector<WSPRBeacon> found;
    int n = static_cast<int>(x.size());
    int W = std::max(static_cast<int>(std::nearbyint(sps_d_)), 8);
    double t_max = SLOT_S - SYMBOLS * SYMBOL_S;
    if (t_max < 0 || n < static_cast<int>(SYMBOLS * SYMBOL_S * fs_d_) + W) return found;
    std::vector<double> f_grid;
    for (double f = -100.0; f < 100.0; f += 2.0) f_grid.push_back(f);
    int F = static_cast<int>(f_grid.size());
    std::vector<double> all_f;
    all_f.reserve(F * 4);
    for (double f : f_grid) {
        for (int tone = 0; tone < 4; ++tone) all_f.push_back(f + (tone - 1.5) * TONE_HZ);
    }
    std::vector<std::complex<double>> e(static_cast<size_t>(F) * 4 * W);
    for (int j = 0; j < F * 4; ++j) {
        for (int w = 0; w < W; ++w) {
            double phase = -2.0 * M_PI * all_f[j] * (w / fs_d_);
            e[static_cast<size_t>(j) * W + w] = {std::cos(phase), std::sin(phase)};
        }
    }
    const std::vector<uint8_t> sync = sync_seq();
    std::vector<Candidate> candidates;
    double t_step = SYMBOL_S / 4.0;
    for (int k = 0;; ++k) {
        double t0 = k * t_step;
        if (t0 > t_max + 1e-9) break;
        std::vector<int64_t> starts = symbol_starts(t0, fs_d_);
        if (starts.back() + W > n) break;
        std::vector<int> scores(F, 0);
        std::vector<std::complex<double>> row(W);
        for (int i = 0; i < SYMBOLS; ++i) {
            int64_t base = starts[i];
            for (int w = 0; w < W; ++w) row[w] = x[base + w];
            for (int fi = 0; fi < F; ++fi) {
                int best_tone = 0;
                double best_mag = -1.0;
                for (int tone = 0; tone < 4; ++tone) {
                    int j = fi * 4 + tone;
                    const std::complex<double>* er = e.data() + static_cast<size_t>(j) * W;
                    std::complex<double> sum(0.0, 0.0);
                    for (int w = 0; w < W; ++w) sum += row[w] * er[w];
                    double mag = std::abs(sum);
                    if (mag > best_mag) {
                        best_mag = mag;
                        best_tone = tone;
                    }
                }
                if ((best_tone & 1) == sync[i]) ++scores[fi];
            }
        }
        int best_f = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
        if (scores[best_f] >= SYNC_MIN - 30) {
            candidates.push_back({scores[best_f], t0, f_grid[best_f]});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.t0 != b.t0) return a.t0 > b.t0;
        return a.f0 > b.f0;
    });
    std::vector<std::pair<double, double>> placed;
    size_t limit = std::min<size_t>(8, candidates.size());
    for (size_t i = 0; i < limit; ++i) {
        const Candidate& c = candidates[i];
        bool duplicate = false;
        for (const auto& p : placed) {
            if (std::abs(c.t0 - p.first) < 0.7 && std::abs(c.f0 - p.second) < 4.0) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        auto result = try_decode(x, c.t0, c.f0, n, W);
        if (result) {
            found.push_back({result->frequency, result->call, result->locator, result->dbm, result->t0});
            placed.push_back({result->t0, result->frequency});
            if (found.size() >= 5) break;
        }
    }
    return found;
}

std::vector<std::string> WSPRDecoder::finish_slot() {
    std::vector<std::string> out;
    std::vector<std::complex<double>> audio;
    audio.swap(slot_audio_);
    if (!slot_) return out;
    int64_t slot = *slot_;
    if (audio.size() < static_cast<size_t>(SYMBOLS * SYMBOL_S * fs_d_)) return out;
    for (const WSPRBeacon& beacon : decode_slot(audio)) {
        ++decodes_;
        std::time_t when = static_cast<std::time_t>(slot * SLOT_S);
        std::tm tm{};
#if defined(_MSC_VER)
        gmtime_s(&tm, &when);
#else
        gmtime_r(&when, &tm);
#endif
        char hhmm[6]{};
        std::strftime(hhmm, sizeof(hhmm), "%H:%M", &tm);
        char line[256]{};
        std::snprintf(line, sizeof(line), "%s  %.1f Hz  %-6s %s %d dBm", hhmm,
                      beacon.frequency + F_CENTER, beacon.call.c_str(), beacon.locator.c_str(), beacon.dbm);
        messages_.emplace_back(line);
        out.emplace_back(line);
    }
    return out;
}

std::vector<std::string> WSPRDecoder::process(const std::vector<float>& audio, double now) {
    std::vector<std::string> out;
    if (audio.empty()) return out;
    for (size_t i = 0; i < audio.size(); i += 8) {
        history_.push_back(20.0 * std::log10(std::abs(audio[i]) + 1e-12));
        if (history_.size() > 1500) history_.pop_front();
    }
    double t0 = now - static_cast<double>(audio.size()) / fs_;
    std::vector<std::complex<double>> buf;
    buf.reserve(raw_.size() + audio.size());
    buf.insert(buf.end(), raw_.begin(), raw_.end());
    for (size_t i = 0; i < audio.size(); ++i) {
        double tt = (t_abs_ + static_cast<double>(n_in_) + static_cast<double>(i)) / fs_;
        double phase = -2.0 * M_PI * F_CENTER * tt;
        buf.emplace_back(audio[i] * std::cos(phase), audio[i] * std::sin(phase));
    }
    n_in_ += static_cast<int64_t>(audio.size());
    size_t nd = buf.size() / FS_DIV;
    std::vector<std::complex<double>> dec(nd);
    for (size_t j = 0; j < nd; ++j) {
        std::complex<double> sum(0.0, 0.0);
        for (int k = 0; k < FS_DIV; ++k) sum += buf[j * FS_DIV + k];
        dec[j] = sum / static_cast<double>(FS_DIV);
    }
    raw_.assign(buf.begin() + nd * FS_DIV, buf.end());
    for (size_t j = 0; j < nd; ++j) {
        double t_dec = t0 + (static_cast<double>(j) + 0.5) * FS_DIV / fs_;
        int64_t s = static_cast<int64_t>(std::floor(t_dec / SLOT_S));
        if (!slot_) {
            slot_ = s;
        } else if (s != *slot_) {
            std::vector<std::string> lines = finish_slot();
            out.insert(out.end(), lines.begin(), lines.end());
            slot_ = s;
        }
        slot_audio_.push_back(dec[j]);
    }
    if (slot_ && std::floor(now / SLOT_S) > static_cast<double>(*slot_)) {
        std::vector<std::string> lines = finish_slot();
        out.insert(out.end(), lines.begin(), lines.end());
        slot_ = static_cast<int64_t>(std::floor(now / SLOT_S));
        slot_audio_.clear();
    }
    return out;
}

std::string WSPRDecoder::status() const {
    char buffer[128]{};
    std::snprintf(buffer, sizeof(buffer), "WSPR : %d balises décodées", decodes_);
    return buffer;
}

}  // namespace sdr_dsp
