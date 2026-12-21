#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sdr_dsp {

struct AISMessage {
    int type = 0;
    uint32_t mmsi = 0;
    std::optional<int> status;
    std::optional<double> sog;
    std::optional<double> cog;
    std::optional<int> heading;
    std::optional<int> second;
    std::optional<std::string> utc;
    std::optional<uint32_t> imo;
    std::optional<std::string> callsign;
    std::optional<std::string> name;
    std::optional<int> shiptype;
    std::optional<std::string> destination;
    std::optional<double> lat;
    std::optional<double> lon;
};

class AISDecoder {
public:
    static constexpr double BAUD = 9600.0;

    explicit AISDecoder(double fs);

    std::vector<AISMessage> process(const std::vector<float>& signal);
    const std::map<uint32_t, AISMessage>& vessels() const { return vessels_; }
    int count() const { return count_; }
    bool ok() const { return ok_; }

    static uint16_t crc16_x25(const std::vector<uint8_t>& data);
    static std::optional<AISMessage> decode_message(const std::vector<uint8_t>& data);

private:
    struct RecentFrame {
        std::vector<uint8_t> data;
        int64_t at;
    };

    double fs_;
    double spb_;
    bool ok_;
    int nphase_;
    int win_;
    int box_;
    std::vector<float> buf_;
    double t0_ = 0.0;
    std::vector<std::string> bits_;
    std::vector<int> last_;
    std::vector<int64_t> bitpos_;
    std::vector<RecentFrame> recent_;
    std::map<uint32_t, AISMessage> vessels_;
    int count_ = 0;

    std::vector<AISMessage> frames(int phase);
    AISMessage accept(const AISMessage& msg);
};

}  // namespace sdr_dsp
