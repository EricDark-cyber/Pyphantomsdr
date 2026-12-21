#include "adsb_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

constexpr uint32_t CRC24_POLY = 0xFFF409;
constexpr double KNOWN_S = 60.0;
constexpr int HIGH[4] = {0, 2, 7, 9};
constexpr int NEAR[4] = {1, 3, 6, 8};
constexpr int FAR[5] = {4, 5, 11, 12, 13};
const char* CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######";

std::array<uint32_t, 256> make_crc_table() {
    std::array<uint32_t, 256> table{};
    for (int i = 0; i < 256; ++i) {
        uint32_t c = static_cast<uint32_t>(i) << 16;
        for (int j = 0; j < 8; ++j) {
            c = (c & 0x800000) ? ((c << 1) ^ CRC24_POLY) & 0xFFFFFF
                               : (c << 1) & 0xFFFFFF;
        }
        table[i] = c;
    }
    return table;
}

const std::array<uint32_t, 256>& crc_table() {
    static const auto table = make_crc_table();
    return table;
}

std::map<uint32_t, int> make_one_bit() {
    std::map<uint32_t, int> result;
    for (int k = 5; k < 112; ++k) {
        std::vector<uint8_t> data(14, 0);
        data[k / 8] = static_cast<uint8_t>(0x80 >> (k % 8));
        result[ADSBDecoder::crc24_bytes(data)] = k;
    }
    return result;
}

const std::map<uint32_t, int>& one_bit() {
    static const auto table = make_one_bit();
    return table;
}

std::string hex_upper(const std::vector<uint8_t>& data) {
    std::ostringstream out;
    out << std::uppercase << std::hex << std::setfill('0');
    for (uint8_t b : data) out << std::setw(2) << static_cast<int>(b);
    return out.str();
}

int int_from_bytes_be(const uint8_t* p, size_t n) {
    int value = 0;
    for (size_t i = 0; i < n; ++i) value = (value << 8) | p[i];
    return value;
}

double median(std::vector<float> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    size_t n = values.size();
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

uint64_t get_bits(const std::vector<uint8_t>& data, size_t start, size_t count) {
    uint64_t value = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t pos = start + i;
        value = (value << 1) | ((data[pos / 8] >> (7 - pos % 8)) & 1);
    }
    return value;
}

std::string df_name(int df) {
    switch (df) {
        case 0: return "Short Air-Air";
        case 4: return "Surveillance Altitude";
        case 5: return "Surveillance Identity";
        case 11: return "All-Call Reply";
        case 16: return "Long Air-Air";
        case 17: return "ADS-B Extended Squitter";
        case 18: return "ADS-B (non-transponder)";
        case 20: return "Comm-B Altitude";
        case 21: return "Comm-B Identity";
        case 24: return "Comm-D";
        default: return "DF" + std::to_string(df);
    }
}

}  // namespace

ADSBDecoder::ADSBDecoder(double fs) : fs_(fs) {
    U_ = static_cast<int>(std::ceil(8e6 / fs_));
    if (fs_ >= 4e6) U_ = 1;
    D_ = std::max(1, static_cast<int>(std::round(fs_ * U_ / 2e6)));
    spc_ = fs_ * U_ / D_ / 2e6;
    pos_.resize(16 + 224);
    for (size_t k = 0; k < pos_.size(); ++k) {
        pos_[k] = static_cast<int>(std::round(k * spc_));
    }
    span_ = pos_.back() + 2;
}

uint32_t ADSBDecoder::crc24_bytes(const std::vector<uint8_t>& data) {
    uint32_t crc = 0;
    const auto& table = crc_table();
    for (uint8_t b : data) {
        crc = ((crc << 8) & 0xFFFFFF) ^ table[((crc >> 16) ^ b) & 0xFF];
    }
    return crc;
}

std::optional<int> ADSBDecoder::decode_ac13(uint16_t ac) {
    if (ac == 0 || ((ac >> 6) & 1) || !((ac >> 4) & 1)) return std::nullopt;
    int n = ((ac & 0x1F80) >> 2) | ((ac & 0x20) >> 1) | (ac & 0xF);
    return n * 25 - 1000;
}

std::string ADSBDecoder::decode_id13(uint16_t idf) {
    int a = ((idf >> 7) & 1) * 4 + ((idf >> 9) & 1) * 2 + ((idf >> 11) & 1);
    int b = ((idf >> 1) & 1) * 4 + ((idf >> 3) & 1) * 2 + ((idf >> 5) & 1);
    int c = ((idf >> 8) & 1) * 4 + ((idf >> 10) & 1) * 2 + ((idf >> 12) & 1);
    int d = (idf & 1) * 4 + ((idf >> 2) & 1) * 2 + ((idf >> 4) & 1);
    return std::to_string(a) + std::to_string(b) + std::to_string(c) + std::to_string(d);
}

int ADSBDecoder::cpr_nl(double lat) {
    if (lat == 0) return 59;
    constexpr int nz = 15;
    double a = 1.0 - std::cos(M_PI / (2.0 * nz));
    double b = std::pow(std::cos(M_PI / 180.0 * std::abs(lat)), 2);
    if (b < 1e-12) return 1;
    double arg = 1.0 - a / b;
    if (arg <= -1) return 1;
    double nl = 2.0 * M_PI / std::acos(arg);
    return std::max(1, static_cast<int>(std::floor(nl)));
}

std::optional<std::pair<double, double>> ADSBDecoder::cpr_decode(
    uint32_t even_lat, uint32_t even_lon, uint32_t odd_lat, uint32_t odd_lon,
    double even_time, double odd_time, bool airborne) {
    double elat = even_lat / 131072.0;
    double elon = even_lon / 131072.0;
    double olat = odd_lat / 131072.0;
    double olon = odd_lon / 131072.0;
    double dlat_even = airborne ? 360.0 / 60.0 : 360.0 / 4.0;
    double dlat_odd = airborne ? 360.0 / 59.0 : 360.0 / 4.0;
    double j = std::floor(59 * elat - 60 * olat + 0.5);
    double lat_even = dlat_even * (std::fmod(j, 60.0) + elat);
    double lat_odd = dlat_odd * (std::fmod(j, 59.0) + olat);
    if (lat_even >= 270) lat_even -= 360;
    if (lat_odd >= 270) lat_odd -= 360;
    if (cpr_nl(lat_even) != cpr_nl(lat_odd)) return std::nullopt;

    double lat, lon;
    if (even_time >= odd_time) {
        lat = lat_even;
        int nl = cpr_nl(lat);
        int ni = airborne ? std::max(nl, 1) : 1;
        double dlon = 360.0 / ni;
        double m = std::floor(elon * (nl - 1) - olon * nl + 0.5);
        lon = dlon * (std::fmod(m, ni) + elon);
    } else {
        lat = lat_odd;
        int nl = cpr_nl(lat);
        int ni = airborne ? std::max(nl - 1, 1) : 1;
        double dlon = 360.0 / ni;
        double m = std::floor(elon * (nl - 1) - olon * nl + 0.5);
        lon = dlon * (std::fmod(m, ni) + olon);
    }
    if (lon >= 180) lon -= 360;
    if (std::abs(lat) > 90 || std::abs(lon) > 180) return std::nullopt;
    return std::make_pair(lat, lon);
}

std::vector<int> ADSBDecoder::preambles(const std::vector<float>& m) const {
    std::vector<int> result;
    int n = static_cast<int>(m.size()) - span_;
    if (n <= 0) return result;
    std::vector<float> hi(m.begin() + pos_[HIGH[0]], m.begin() + pos_[HIGH[0]] + n);
    for (int k = 1; k < 4; ++k) {
        for (int i = 0; i < n; ++i) hi[i] = std::min(hi[i], m[pos_[HIGH[k]] + i]);
    }
    std::vector<float> near(m.begin() + pos_[NEAR[0]], m.begin() + pos_[NEAR[0]] + n);
    for (int k = 1; k < 4; ++k) {
        for (int i = 0; i < n; ++i) near[i] = std::max(near[i], m[pos_[NEAR[k]] + i]);
    }
    std::vector<float> far(m.begin() + pos_[FAR[0]], m.begin() + pos_[FAR[0]] + n);
    for (int k = 1; k < 5; ++k) {
        for (int i = 0; i < n; ++i) far[i] = std::max(far[i], m[pos_[FAR[k]] + i]);
    }
    std::vector<float> floor_samples;
    for (size_t i = 0; i < m.size(); i += 16) floor_samples.push_back(m[i]);
    float floor = static_cast<float>(median(floor_samples)) + 1e-12f;
    for (int i = 0; i < n; ++i) {
        bool ok = hi[i] > 1.2f * far[i] && hi[i] > 1.7f * floor;
        if (U_ == 1) ok = ok && hi[i] > near[i];
        if (ok) result.push_back(i);
    }
    return result;
}

std::optional<ADSBMessage> ADSBDecoder::message(
    const std::vector<float>& m, size_t i, bool fix) {
    std::vector<uint8_t> bits;
    int nbits = 112;
    for (int j = 0; j < 112; ++j) {
        size_t a = i + pos_[16 + 2 * j];
        size_t b = i + pos_[17 + 2 * j];
        if (b >= m.size()) break;
        bits.push_back(m[a] > m[b] ? 1 : 0);
    }
    if (bits.size() < 56) return std::nullopt;
    int df = (bits[0] << 4) | (bits[1] << 3) | (bits[2] << 2) | (bits[3] << 1) | bits[4];
    nbits = df >= 16 ? 112 : 56;
    if (static_cast<int>(bits.size()) < nbits) return std::nullopt;
    bits.resize(nbits);
    std::vector<uint8_t> data(nbits / 8, 0);
    for (int j = 0; j < nbits; ++j) {
        if (bits[j]) data[j / 8] |= 0x80 >> (j % 8);
    }
    if (fix && df != 17 && df != 18) return std::nullopt;

    uint32_t rem = crc24_bytes(data);
    bool fixed = false;
    int icao = 0;
    if (df == 11 || df == 17 || df == 18) {
        if (rem != 0) {
            auto it = fix ? one_bit().find(rem) : one_bit().end();
            if (it == one_bit().end()) {
                if (!fix) ++rejected_;
                return std::nullopt;
            }
            int k = it->second;
            data[k / 8] ^= 0x80 >> (k % 8);
            icao = int_from_bytes_be(data.data() + 1, 3);
            auto seen = known_.find(icao);
            if (seen == known_.end() || time_ - seen->second > KNOWN_S) return std::nullopt;
            fixed = true;
            ++corrected_;
        }
        icao = int_from_bytes_be(data.data() + 1, 3);
        if (!fixed) known_[icao] = time_;
    } else if (df == 0 || df == 4 || df == 5 || df == 16 || df == 20 || df == 21) {
        std::vector<uint8_t> prefix(data.begin(), data.end() - 3);
        icao = crc24_bytes(prefix) ^ int_from_bytes_be(data.data() + data.size() - 3, 3);
        auto seen = known_.find(icao);
        if (seen == known_.end() || time_ - seen->second > KNOWN_S) {
            ++rejected_;
            return std::nullopt;
        }
    } else {
        ++rejected_;
        return std::nullopt;
    }

    ADSBMessage msg;
    msg.df = df;
    msg.icao = [&] { std::ostringstream s; s << std::uppercase << std::hex << std::setw(6)
                                             << std::setfill('0') << icao; return s.str(); }();
    msg.bits = nbits;
    msg.raw = hex_upper(data);
    msg.time = time_;
    msg.fixed = fixed;
    return msg;
}

void ADSBDecoder::decode_mode_s(ADSBMessage& msg) const {
    msg.df_name = df_name(msg.df);
    if (msg.bits < 32) return;
    std::vector<uint8_t> data(msg.bits / 8);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(std::stoul(msg.raw.substr(2 * i, 2), nullptr, 16));
    }
    uint16_t field = static_cast<uint16_t>(get_bits(data, 19, 13));
    if (msg.df == 0 || msg.df == 4 || msg.df == 16 || msg.df == 20) {
        msg.altitude = decode_ac13(field);
    }
    if (msg.df == 5 || msg.df == 21) msg.squawk = decode_id13(field);
    if (msg.df == 11) msg.ca = static_cast<int>(get_bits(data, 5, 3));
}

void ADSBDecoder::decode_adsb_payload(ADSBMessage& msg) {
    if ((msg.df != 17 && msg.df != 18) || msg.raw.size() < 28) return;
    std::vector<uint8_t> data(msg.raw.size() / 2);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(std::stoul(msg.raw.substr(2 * i, 2), nullptr, 16));
    }
    uint64_t me = get_bits(data, 32, 56);
    int tc = static_cast<int>((me >> 51) & 0x1F);
    msg.tc = tc;
    if (tc >= 1 && tc <= 4) {
        std::string call;
        for (int i = 0; i < 8; ++i) {
            char c = CHARSET[(me >> (42 - 6 * i)) & 0x3F];
            if (c != '#') call += c;
        }
        while (!call.empty() && call.back() == ' ') call.pop_back();
        msg.callsign = call;
    } else if ((tc >= 9 && tc <= 18) || (tc >= 20 && tc <= 22)) {
        if (tc <= 18) {
            uint16_t alt = (me >> 36) & 0xFFF;
            if (alt != 0 && ((alt >> 4) & 1)) {
                int n = ((alt & 0xFE0) >> 1) | (alt & 0xF);
                msg.altitude = n * 25 - 1000;
            }
        }
        uint32_t cpr_lat = (me >> 17) & 0x1FFFF;
        uint32_t cpr_lon = me & 0x1FFFF;
        bool odd = (me >> 34) & 1;
        auto& tr = cpr_[msg.icao];
        if (odd) { tr.odd = std::make_pair(cpr_lat, cpr_lon); tr.odd_time = msg.time; }
        else { tr.even = std::make_pair(cpr_lat, cpr_lon); tr.even_time = msg.time; }
        if (tr.even && tr.odd && std::abs(tr.even_time - tr.odd_time) < 10) {
            auto pos = cpr_decode(tr.even->first, tr.even->second,
                                  tr.odd->first, tr.odd->second,
                                  tr.even_time, tr.odd_time, true);
            if (pos) { msg.lat = pos->first; msg.lon = pos->second; }
        }
    } else if (tc == 19 && (((me >> 48) & 7) == 1 || ((me >> 48) & 7) == 2)) {
        uint32_t v_ew = (me >> 32) & 0x3FF;
        uint32_t v_ns = (me >> 21) & 0x3FF;
        if (v_ew && v_ns) {
            int scale = ((me >> 48) & 7) == 2 ? 4 : 1;
            double vx = (static_cast<int>(v_ew) - 1) * scale * (((me >> 42) & 1) ? -1 : 1);
            double vy = (static_cast<int>(v_ns) - 1) * scale * (((me >> 31) & 1) ? -1 : 1);
            msg.speed = std::round(std::hypot(vx, vy) * 10.0) * 0.1;
            double heading = std::atan2(vx, vy) * 180.0 / M_PI;
            heading = std::fmod(heading + 360.0, 360.0);
            msg.heading = std::round(heading * 10.0) * 0.1;
        }
        uint32_t vr = (me >> 10) & 0x1FF;
        if (vr) msg.vrate = (static_cast<int>(vr) - 1) * 64 * (((me >> 19) & 1) ? -1 : 1);
    }
}

ADSBMessage ADSBDecoder::finish(ADSBMessage msg) {
    decode_mode_s(msg);
    decode_adsb_payload(msg);
    ++count_;
    auto& ac = aircraft_[msg.icao];
    ac.icao = msg.icao;
    if (msg.callsign) ac.callsign = msg.callsign;
    if (msg.altitude) ac.altitude = msg.altitude;
    if (msg.lat) ac.lat = msg.lat;
    if (msg.lon) ac.lon = msg.lon;
    if (msg.speed) ac.speed = msg.speed;
    if (msg.heading) ac.heading = msg.heading;
    if (msg.vrate) ac.vrate = msg.vrate;
    if (msg.squawk) ac.squawk = msg.squawk;
    ac.time = msg.time;
    if (known_.size() > 2000) {
        double limit = time_ - KNOWN_S;
        for (auto it = known_.begin(); it != known_.end();) {
            if (it->second < limit) it = known_.erase(it); else ++it;
        }
    }
    return msg;
}

std::vector<ADSBMessage> ADSBDecoder::process_magnitude(
    const std::vector<float>& magnitude, double time) {
    time_ = time;
    std::vector<float> buf = tail_;
    buf.insert(buf.end(), magnitude.begin(), magnitude.end());
    int need = static_cast<int>(std::ceil((span_ + 2) * D_ / U_));
    if (static_cast<int>(buf.size()) <= need) {
        tail_ = buf;
        return {};
    }

    std::vector<float> x;
    if (U_ > 1) {
        x.resize(buf.size() * U_);
        for (size_t i = 0; i < x.size(); ++i) {
            double t = static_cast<double>(i) / U_;
            size_t j = static_cast<size_t>(t);
            double frac = t - j;
            float a = buf[std::min(j, buf.size() - 1)];
            float b = buf[std::min(j + 1, buf.size() - 1)];
            x[i] = static_cast<float>(a * (1.0 - frac) + b * frac);
        }
    } else {
        x = buf;
    }
    std::vector<float> smooth;
    if (D_ > 1 && U_ == 1) {
        std::vector<double> c(x.size() + 1, 0.0);
        for (size_t i = 0; i < x.size(); ++i) c[i + 1] = c[i] + x[i];
        smooth.resize(x.size() - D_ + 1);
        for (size_t i = 0; i < smooth.size(); ++i) {
            smooth[i] = static_cast<float>((c[i + D_] - c[i]) / D_);
        }
    } else {
        smooth = x;
    }

    struct Candidate { int phase; std::vector<float> values; };
    std::vector<Candidate> candidates;
    int phase_step = U_ > 1 ? 1 : 2;
    for (int ph = 0; ph < D_; ph += phase_step) {
        std::vector<float> values;
        for (size_t i = ph; i < smooth.size(); i += D_) values.push_back(smooth[i]);
        candidates.push_back({ph, std::move(values)});
    }

    struct Found { int64_t at; int64_t end; ADSBMessage msg; };
    std::vector<Found> found;
    for (bool fix : {false, true}) {
        if (!fix_ && fix) continue;
        for (auto& candidate : candidates) {
            for (int i : preambles(candidate.values)) {
                int64_t at = base_ + static_cast<int64_t>(i) * D_ + candidate.phase;
                if (at <= done_) continue;
                bool duplicate = false;
                for (const auto& f : found) if (f.at <= at && at < f.end) duplicate = true;
                if (duplicate) continue;
                auto msg = message(candidate.values, i, fix);
                if (!msg) continue;
                int last_pos = pos_[16 + 2 * (msg->bits - 1)];
                found.push_back({at - 2 * D_, at + (last_pos + 1) * D_, *msg});
            }
        }
    }
    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.at < b.at; });
    std::vector<ADSBMessage> out;
    for (auto& f : found) {
        done_ = std::max(done_, f.end - 4 * D_);
        out.push_back(finish(f.msg));
    }
    base_ += (static_cast<int64_t>(buf.size()) - need) * U_;
    tail_.assign(buf.end() - need, buf.end());
    return out;
}

std::vector<ADSBMessage> ADSBDecoder::process_iq(
    const std::vector<std::complex<float>>& iq, double time) {
    std::vector<float> magnitude;
    magnitude.reserve(iq.size());
    for (const auto& z : iq) magnitude.push_back(std::abs(z));
    return process_magnitude(magnitude, time);
}

}  // namespace sdr_dsp
