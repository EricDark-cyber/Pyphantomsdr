#include "ais_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>

namespace sdr_dsp {
namespace {

const char* FLAG = "01111110";

struct Bits {
    const std::vector<uint8_t>& data;
    int n;

    explicit Bits(const std::vector<uint8_t>& bytes) : data(bytes), n(8 * bytes.size()) {}

    uint32_t u(int start, int length) const {
        if (start < 0 || length <= 0 || start + length > n) return 0;
        uint32_t value = 0;
        for (int i = 0; i < length; ++i) {
            int pos = start + i;
            value = (value << 1) | ((data[pos / 8] >> (7 - pos % 8)) & 1);
        }
        return value;
    }

    int64_t s(int start, int length) const {
        uint32_t value = u(start, length);
        if (length > 0 && (value >> (length - 1))) {
            return static_cast<int64_t>(value) - (int64_t(1) << length);
        }
        return value;
    }

    std::string text(int start, int length) const {
        std::string out;
        for (int i = 0; i < length / 6; ++i) {
            uint32_t c = u(start + 6 * i, 6);
            out += c < 32 ? static_cast<char>(c + 64) : static_cast<char>(c);
        }
        size_t at = out.find('@');
        if (at != std::string::npos) out.resize(at);
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    }
};

void position(const Bits& b, int lon_at, AISMessage& msg) {
    double lon = b.s(lon_at, 28) / 600000.0;
    double lat = b.s(lon_at + 28, 27) / 600000.0;
    if (std::abs(lon) <= 180.0 && std::abs(lat) <= 90.0) {
        msg.lon = std::round(lon * 1e6) / 1e6;
        msg.lat = std::round(lat * 1e6) / 1e6;
    }
}

const std::map<int, std::vector<int>>& lengths() {
    static const std::map<int, std::vector<int>> value = {
        {1, {168}}, {2, {168}}, {3, {168}}, {4, {168}}, {5, {424}},
        {9, {168}}, {10, {72}}, {11, {168}}, {18, {168}}, {19, {312}},
        {22, {168}}, {23, {160}}, {24, {160, 168}}, {27, {96}},
    };
    return value;
}

}  // namespace

AISDecoder::AISDecoder(double fs)
    : fs_(fs), spb_(fs / BAUD), ok_(spb_ >= 3.0),
      nphase_(std::max(2, std::min(8, static_cast<int>(std::round(spb_))))),
      win_(std::max(4, static_cast<int>(std::round(14 * spb_)))),
      box_(std::max(1, static_cast<int>(std::round(0.6 * spb_)))),
      bits_(nphase_), last_(nphase_, 0), bitpos_(nphase_, 0) {}

uint16_t AISDecoder::crc16_x25(const std::vector<uint8_t>& data) {
    uint16_t crc = 0xFFFF;
    for (uint8_t b : data) {
        crc ^= b;
        for (int i = 0; i < 8; ++i) {
            crc = (crc & 1) ? (crc >> 1) ^ 0x8408 : crc >> 1;
        }
    }
    return crc ^ 0xFFFF;
}

std::optional<AISMessage> AISDecoder::decode_message(const std::vector<uint8_t>& data) {
    if (data.size() < 5) return std::nullopt;
    Bits b(data);
    int kind = b.u(0, 6);
    if (kind < 1 || kind > 27) return std::nullopt;
    auto lengths_it = lengths().find(kind);
    if (lengths_it != lengths().end() &&
        std::find(lengths_it->second.begin(), lengths_it->second.end(), b.n) == lengths_it->second.end()) {
        return std::nullopt;
    }
    uint32_t mmsi = b.u(8, 30);
    if (mmsi == 0 || mmsi > 999999999) return std::nullopt;

    AISMessage msg;
    msg.type = kind;
    msg.mmsi = mmsi;
    if (kind >= 1 && kind <= 3) {
        msg.status = b.u(38, 4);
        uint32_t sog = b.u(50, 10), cog = b.u(116, 12), hdg = b.u(128, 9);
        position(b, 61, msg);
        if (sog < 1023) msg.sog = sog / 10.0;
        if (cog < 3600) msg.cog = cog / 10.0;
        if (hdg < 360) msg.heading = hdg;
        msg.second = b.u(137, 6);
    } else if (kind == 4) {
        char utc[32];
        std::snprintf(utc, sizeof(utc), "%04u-%02u-%02u %02u:%02u:%02u",
                      b.u(38, 14), b.u(52, 4), b.u(56, 5), b.u(61, 5), b.u(66, 6), b.u(72, 6));
        msg.utc = utc;
        position(b, 79, msg);
    } else if (kind == 5) {
        msg.imo = b.u(40, 30);
        msg.callsign = b.text(70, 42);
        msg.name = b.text(112, 120);
        msg.shiptype = b.u(232, 8);
        msg.destination = b.text(302, 120);
    } else if (kind == 18 || kind == 19) {
        uint32_t sog = b.u(46, 10), cog = b.u(112, 12), hdg = b.u(124, 9);
        position(b, 57, msg);
        if (sog < 1023) msg.sog = sog / 10.0;
        if (cog < 3600) msg.cog = cog / 10.0;
        if (hdg < 360) msg.heading = hdg;
        if (kind == 19) msg.name = b.text(143, 120);
    } else if (kind == 21) {
        msg.name = b.text(43, 120);
        position(b, 164, msg);
    } else if (kind == 24) {
        if (b.u(38, 2) == 0) msg.name = b.text(40, 120);
        else {
            msg.shiptype = b.u(40, 8);
            msg.callsign = b.text(90, 42);
        }
    }
    return msg;
}

AISMessage AISDecoder::accept(const AISMessage& msg) {
    ++count_;
    auto& vessel = vessels_[msg.mmsi];
    vessel.type = msg.type;
    vessel.mmsi = msg.mmsi;
    if (msg.status) vessel.status = msg.status;
    if (msg.sog) vessel.sog = msg.sog;
    if (msg.cog) vessel.cog = msg.cog;
    if (msg.heading) vessel.heading = msg.heading;
    if (msg.second) vessel.second = msg.second;
    if (msg.utc) vessel.utc = msg.utc;
    if (msg.imo) vessel.imo = msg.imo;
    if (msg.callsign && !msg.callsign->empty()) vessel.callsign = msg.callsign;
    if (msg.name && !msg.name->empty()) vessel.name = msg.name;
    if (msg.shiptype) vessel.shiptype = msg.shiptype;
    if (msg.destination && !msg.destination->empty()) vessel.destination = msg.destination;
    if (msg.lat) vessel.lat = msg.lat;
    if (msg.lon) vessel.lon = msg.lon;
    AISMessage full = msg;
    if (!full.callsign && vessel.callsign) full.callsign = vessel.callsign;
    if (!full.name && vessel.name) full.name = vessel.name;
    return full;
}

std::vector<AISMessage> AISDecoder::frames(int phase) {
    std::vector<AISMessage> out;
    std::string& s = bits_[phase];
    std::vector<size_t> flags;
    for (size_t i = 0; i + 8 <= s.size(); ++i) {
        if (s.compare(i, 8, FLAG) == 0) flags.push_back(i);
    }
    for (size_t k = 0; k + 1 < flags.size(); ++k) {
        size_t a = flags[k], b = flags[k + 1];
        if (b <= a + 8) continue;
        std::string body = s.substr(a + 8, b - a - 8);
        if (body.size() < 56 || body.size() > 1300) continue;
        std::string unstuffed;
        unstuffed.reserve(body.size());
        for (size_t i = 0; i < body.size(); ++i) {
            if (i + 6 <= body.size() && body.compare(i, 6, "111110") == 0) {
                unstuffed += "11111";
                i += 5;
            } else {
                unstuffed += body[i];
            }
        }
        if (unstuffed.empty() || unstuffed.size() % 8 || unstuffed.size() < 56) continue;
        std::vector<uint8_t> data(unstuffed.size() / 8, 0);
        for (size_t i = 0; i < data.size(); ++i) {
            for (int j = 0; j < 8; ++j) {
                data[i] |= (unstuffed[8 * i + j] == '1') << j;
            }
        }
        if (data.size() < 3) continue;
        uint16_t expected = data[data.size() - 2] | (data.back() << 8);
        std::vector<uint8_t> payload(data.begin(), data.end() - 2);
        if (crc16_x25(payload) != expected) continue;
        auto msg = decode_message(payload);
        if (!msg) continue;
        int64_t at = bitpos_[phase] + a;
        bool duplicate = false;
        for (const auto& recent : recent_) {
            if (recent.data == data && std::abs(recent.at - at) < 16) duplicate = true;
        }
        if (duplicate) continue;
        recent_.push_back({data, at});
        if (recent_.size() > 16) recent_.erase(recent_.begin());
        out.push_back(accept(*msg));
    }
    size_t keep = flags.empty() ? (s.size() > 7 ? s.size() - 7 : 0) : flags.back();
    if (s.size() - keep > 1400) keep = s.size() > 7 ? s.size() - 7 : 0;
    bitpos_[phase] += keep;
    s.erase(0, keep);
    return out;
}

std::vector<AISMessage> AISDecoder::process(const std::vector<float>& signal) {
    std::vector<AISMessage> out;
    if (signal.empty() || !ok_) return out;
    buf_.insert(buf_.end(), signal.begin(), signal.end());
    int n = static_cast<int>(buf_.size()) - win_ - box_;
    if (n < 4 * spb_) return out;

    std::vector<double> c(buf_.size() + 1, 0.0);
    for (size_t i = 0; i < buf_.size(); ++i) c[i + 1] = c[i] + buf_[i];
    std::vector<float> y(c.size() - box_);
    for (size_t i = 0; i < y.size(); ++i) y[i] = static_cast<float>(c[i + box_] - c[i]);
    if (y.size() < static_cast<size_t>(win_)) return out;
    size_t windows = y.size() - win_ + 1;
    std::vector<uint8_t> level(windows);
    for (size_t i = 0; i < windows; ++i) {
        float lo = y[i], hi = y[i];
        for (int j = 1; j < win_; ++j) {
            lo = std::min(lo, y[i + j]);
            hi = std::max(hi, y[i + j]);
        }
        float mid = 0.5f * (lo + hi);
        level[i] = y[i + win_ - 1] > mid;
    }

    int limit = static_cast<int>(level.size());
    int nb = static_cast<int>((limit - 1 - t0_ - (nphase_ - 1) * spb_ / nphase_) / spb_);
    if (nb > 0) {
        for (int ph = 0; ph < nphase_; ++ph) {
            std::string data;
            data.reserve(nb);
            int previous = last_[ph];
            for (int j = 0; j < nb; ++j) {
                double position = t0_ + ph * spb_ / nphase_ + j * spb_;
                size_t idx = static_cast<size_t>(std::floor(position));
                if (idx >= level.size()) break;
                int current = level[idx];
                data += (current == previous) ? '1' : '0';
                previous = current;
            }
            if (data.empty()) continue;
            last_[ph] = previous;
            bits_[ph] += data;
            auto messages = frames(ph);
            out.insert(out.end(), messages.begin(), messages.end());
        }
        t0_ += nb * spb_;
    }
    int drop = static_cast<int>(t0_) - 1;
    if (drop > 0) {
        buf_.erase(buf_.begin(), buf_.begin() + std::min<size_t>(drop, buf_.size()));
        t0_ -= drop;
    }
    return out;
}

}  // namespace sdr_dsp
