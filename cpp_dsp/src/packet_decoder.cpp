#include "packet_decoder.h"

#include <algorithm>
#include <cmath>
#include <sstream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

constexpr uint16_t FCS_RESIDUE = 0xF0B8;
constexpr double ALPHA = 0.3;
constexpr int MAX_BYTES = 400;

std::string trim(std::string value) {
    size_t first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    size_t last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::optional<int> base91(const std::string& text) {
    int value = 0;
    for (unsigned char ch : text) {
        if (ch < 33 || ch > 124) return std::nullopt;
        value = value * 91 + ch - 33;
    }
    return value;
}

double interpolate(const std::vector<double>& values, double position) {
    if (values.empty()) return 0.0;
    if (position <= 0) return values.front();
    if (position >= static_cast<double>(values.size() - 1)) return values.back();
    size_t i = static_cast<size_t>(position);
    double frac = position - i;
    return values[i] * (1.0 - frac) + values[i + 1] * frac;
}

}  // namespace

PacketDecoder::PacketDecoder(double fs, double baud, double f_mark, double f_space)
    : fs_(fs), baud_(baud), f_mark_(f_mark), f_space_(f_space), sps_(fs / baud),
      m_(std::max(2, static_cast<int>(std::round(sps_)))),
      keep_(m_ + 4) {
    if (sps_ < 3) throw std::invalid_argument("audio rate too low for baud");
    tail_[0].assign(m_, {0.0, 0.0});
    tail_[1].assign(m_, {0.0, 0.0});
    for (double gain : {1.0, 1.9, 0.53}) {
        Slicer slicer;
        slicer.gain = gain;
        slicer.sps = sps_;
        slicer.d.assign(keep_, 0.0);
        slicers_.push_back(std::move(slicer));
    }
}

uint16_t PacketDecoder::crc16_raw(const std::vector<uint8_t>& data) {
    uint16_t crc = 0xFFFF;
    for (uint8_t b : data) {
        crc ^= b;
        for (int i = 0; i < 8; ++i) crc = (crc & 1) ? (crc >> 1) ^ 0x8408 : crc >> 1;
    }
    return crc;
}

uint16_t PacketDecoder::crc16_x25(const std::vector<uint8_t>& data) {
    return crc16_raw(data) ^ 0xFFFF;
}

std::optional<std::string> PacketDecoder::parse_ax25(const std::vector<uint8_t>& frame) {
    if (frame.size() < 16) return std::nullopt;
    std::vector<std::string> addresses;
    size_t i = 0;
    bool saw_last = false;
    while (i + 7 <= frame.size()) {
        std::string call;
        for (int j = 0; j < 6; ++j) call += static_cast<char>((frame[i + j] >> 1) & 0x7F);
        call = trim(call);
        int ssid = (frame[i + 6] >> 1) & 0x0F;
        addresses.push_back(call + (ssid ? "-" + std::to_string(ssid) : ""));
        i += 7;
        if (frame[i - 1] & 1) {
            saw_last = true;
            break;
        }
    }
    if (!saw_last || addresses.size() < 2 || i + 2 > frame.size() || frame[i] != 0x03) {
        return std::nullopt;
    }
    std::string path;
    if (addresses.size() > 2) {
        path = ",";
        for (size_t j = 2; j < addresses.size(); ++j) {
            if (j > 2) path += ",";
            path += addresses[j];
        }
    }
    std::string info(frame.begin() + i + 2, frame.end());
    return addresses[1] + ">" + addresses[0] + path + ":" + info;
}

std::optional<APRSPosition> PacketDecoder::aprs_position(const std::string& info) {
    if (info.empty() || std::string("!=/@").find(info[0]) == std::string::npos) return std::nullopt;
    std::string body = (info[0] == '!' || info[0] == '=') ? info.substr(1) : info.substr(8);
    double latitude = 0.0, longitude = 0.0;
    std::string table, code, comment;
    if (body.size() >= 19 && std::isdigit(static_cast<unsigned char>(body[0]))) {
        std::string lat = body.substr(0, 8), lon = body.substr(9, 9);
        char table_char = body[8], code_char = body[18];
        std::string la = lat.substr(0, 7), lo = lon.substr(0, 8);
        std::replace(la.begin(), la.end(), ' ', '0');
        std::replace(lo.begin(), lo.end(), ' ', '0');
        if (la.size() < 7 || lo.size() < 8 || la[4] != '.' || lo[5] != '.' ||
            std::string("NS").find(lat[7]) == std::string::npos ||
            std::string("EW").find(lon[8]) == std::string::npos) return std::nullopt;
        try {
            latitude = std::stoi(la.substr(0, 2)) + std::stod(la.substr(2, 5)) / 60.0;
            longitude = std::stoi(lo.substr(0, 3)) + std::stod(lo.substr(3, 5)) / 60.0;
        } catch (...) {
            return std::nullopt;
        }
        if (lat[7] == 'S') latitude = -latitude;
        if (lon[8] == 'W') longitude = -longitude;
        table = std::string(1, table_char);
        code = std::string(1, code_char);
        comment = body.substr(19);
    } else if (body.size() >= 13 &&
               (body[0] == '/' || body[0] == '\\' ||
                (body[0] >= 'A' && body[0] <= 'Z') || (body[0] >= 'a' && body[0] <= 'j'))) {
        auto y = base91(body.substr(1, 4));
        auto x = base91(body.substr(5, 4));
        if (!y || !x) return std::nullopt;
        latitude = 90.0 - *y / 380926.0;
        longitude = -180.0 + *x / 190463.0;
        table = body.substr(0, 1);
        code = body.substr(9, 1);
        comment = body.substr(13);
    } else {
        return std::nullopt;
    }
    if (latitude < -90.0 || latitude > 90.0 || longitude < -180.0 || longitude > 180.0 ||
        (latitude == 0.0 && longitude == 0.0)) return std::nullopt;
    APRSPosition result;
    result.lat = std::round(latitude * 1e5) / 1e5;
    result.lon = std::round(longitude * 1e5) / 1e5;
    result.symbol = table + code;
    result.comment = trim(comment);
    return result;
}

void PacketDecoder::hdlc(Slicer& s, int bit, double at) {
    s.pattern = (s.pattern >> 1) | (bit << 7);
    if (s.pattern == 0x7E) {
        if (s.frame && s.nacc == 7 && s.frame->size() >= 17) frame(*s.frame, at);
        s.frame = std::vector<uint8_t>();
        s.acc = s.nacc = 0;
    } else if ((s.pattern & 0xFE) == 0xFE) {
        s.frame.reset();
    } else if ((s.pattern & 0xFC) == 0x7C) {
        // stuffed zero
    } else if (s.frame) {
        s.acc = (s.acc >> 1) | (bit << 7);
        ++s.nacc;
        if (s.nacc == 8) {
            s.frame->push_back(static_cast<uint8_t>(s.acc));
            s.acc = s.nacc = 0;
            if (s.frame->size() > MAX_BYTES) s.frame.reset();
        }
    }
}

void PacketDecoder::frame(const std::vector<uint8_t>& data, double when) {
    if (crc16_raw(data) != FCS_RESIDUE) return;
    std::vector<uint8_t> payload(data.begin(), data.end() - 2);
    auto text = parse_ax25(payload);
    if (!text) return;
    double span = 0.9 * data.size() * 8 * sps_;
    for (const auto& recent : recent_) {
        if (recent.data == data && std::abs(recent.when - when) < span) return;
    }
    recent_.push_back({data, when});
    if (recent_.size() > 16) recent_.pop_front();
    last_frame_n_ = static_cast<int64_t>(when);
    ++frames_;
    size_t colon = text->find(':');
    std::string head = colon == std::string::npos ? *text : text->substr(0, colon);
    std::string info = colon == std::string::npos ? "" : text->substr(colon + 1);
    auto where = aprs_position(info);
    if (where) {
        std::string call = head.substr(0, head.find('>'));
        stations_[call] = *where;
        if (stations_.size() > 500) stations_.erase(stations_.begin());
    }
    messages_.push_back(*text);
    if (messages_.size() > 200) messages_.erase(messages_.begin());
    new_messages_.push_back(*text);
}

void PacketDecoder::slice(Slicer& s, const std::vector<double>& fresh) {
    std::vector<double> d = s.d;
    d.insert(d.end(), fresh.begin(), fresh.end());
    double base = static_cast<double>(n_ - static_cast<int64_t>(s.d.size()));
    double end = static_cast<double>(n_ + static_cast<int64_t>(fresh.size()) - 1);
    double tb = s.boundary;
    if (tb < base) tb = base;

    std::vector<double> starts;
    std::vector<int> counts;
    for (size_t i = 1; i < d.size(); ++i) {
        if ((d[i] > 0) == (d[i - 1] > 0)) continue;
        if (static_cast<int>(i) < static_cast<int>(s.d.size()) - 1) continue;
        double cross = base + i + d[i] / (d[i] - d[i + 1]);
        int nb = static_cast<int>((cross - tb) / s.sps + 0.5);
        if (nb <= 0) continue;
        starts.push_back(tb);
        counts.push_back(nb);
        tb += nb * s.sps + ALPHA * (cross - (tb + nb * s.sps));
    }
    int nb = static_cast<int>((end - tb) / s.sps);
    if (nb > 0) {
        starts.push_back(tb);
        counts.push_back(nb);
        tb += nb * s.sps;
    }
    s.boundary = tb;
    s.d.assign(d.end() - std::min<size_t>(keep_, d.size()), d.end());
    if (counts.empty()) return;

    for (size_t segment = 0; segment < counts.size(); ++segment) {
        for (int k = 0; k < counts[segment]; ++k) {
            double at = starts[segment] + (k + 0.5) * s.sps;
            double value = interpolate(d, at - base);
            int level = value > 0 ? 1 : 0;
            int previous = s.level;
            s.level = level;
            hdlc(s, level == previous ? 1 : 0, at);
        }
    }
}

std::vector<std::string> PacketDecoder::process(const std::vector<double>& audio) {
    new_messages_.clear();
    if (audio.empty()) return {};
    std::vector<double> power[2];
    for (int i = 0; i < 2; ++i) {
        double frequency = i == 0 ? f_mark_ : f_space_;
        double w = 2.0 * M_PI * frequency / fs_;
        std::vector<std::complex<double>> product = tail_[i];
        product.reserve(tail_[i].size() + audio.size());
        for (size_t k = 0; k < audio.size(); ++k) {
            double angle = phase_[i] + w * k;
            product.emplace_back(audio[k] * std::cos(angle), -audio[k] * std::sin(angle));
        }
        phase_[i] = std::fmod(phase_[i] + w * audio.size(), 2.0 * M_PI);
        std::vector<std::complex<double>> c(product.size() + 1, {0.0, 0.0});
        for (size_t k = 0; k < product.size(); ++k) c[k + 1] = c[k] + product[k];
        power[i].resize(product.size() - m_);
        for (size_t k = 0; k < power[i].size(); ++k) {
            power[i][k] = std::abs(c[k + m_ + 1] - c[k + 1]);
        }
        tail_[i].assign(product.end() - m_, product.end());
    }
    for (auto& slicer : slicers_) {
        std::vector<double> fresh(power[0].size());
        for (size_t i = 0; i < fresh.size(); ++i) fresh[i] = power[0][i] - slicer.gain * power[1][i];
        slice(slicer, fresh);
    }
    n_ += audio.size();
    return new_messages_;
}

}  // namespace sdr_dsp
