#pragma once

#include <complex>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sdr_dsp {

struct APRSPosition {
    double lat = 0.0;
    double lon = 0.0;
    std::string symbol;
    std::string comment;
};

class PacketDecoder {
public:
    PacketDecoder(double fs, double baud = 1200.0,
                  double f_mark = 1200.0, double f_space = 2200.0);

    std::vector<std::string> process(const std::vector<double>& audio);
    const std::map<std::string, APRSPosition>& stations() const { return stations_; }
    int frames() const { return frames_; }

    static uint16_t crc16_x25(const std::vector<uint8_t>& data);
    static std::optional<std::string> parse_ax25(const std::vector<uint8_t>& frame);
    static std::optional<APRSPosition> aprs_position(const std::string& info);

private:
    struct Slicer {
        double gain;
        double sps;
        std::vector<double> d;
        double boundary = 0.0;
        int level = 1;
        int pattern = 0;
        std::optional<std::vector<uint8_t>> frame;
        int acc = 0;
        int nacc = 0;
    };

    struct RecentFrame {
        std::vector<uint8_t> data;
        double when;
    };

    double fs_;
    double baud_;
    double f_mark_;
    double f_space_;
    double sps_;
    int m_;
    int keep_;
    double phase_[2] = {0.0, 0.0};
    std::vector<std::complex<double>> tail_[2];
    int64_t n_ = 0;
    std::vector<Slicer> slicers_;
    std::deque<RecentFrame> recent_;
    std::map<std::string, APRSPosition> stations_;
    std::vector<std::string> messages_;
    std::vector<std::string> new_messages_;
    int frames_ = 0;
    int64_t last_frame_n_ = -1;

    void slice(Slicer& slicer, const std::vector<double>& fresh);
    void hdlc(Slicer& slicer, int bit, double at);
    void frame(const std::vector<uint8_t>& data, double when);
    static uint16_t crc16_raw(const std::vector<uint8_t>& data);
};

}  // namespace sdr_dsp
