#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace sdr_dsp {

struct ADSBMessage {
    int df = 0;
    std::string icao;
    int bits = 56;
    std::string raw;
    double time = 0.0;
    bool crc_ok = true;
    bool fixed = false;
    std::string df_name;
    std::optional<int> tc;
    std::optional<std::string> callsign;
    std::optional<int> altitude;
    std::optional<double> lat;
    std::optional<double> lon;
    std::optional<double> speed;
    std::optional<double> heading;
    std::optional<int> vrate;
    std::optional<std::string> squawk;
    std::optional<int> ca;
};

class ADSBDecoder {
public:
    explicit ADSBDecoder(double fs);

    std::vector<ADSBMessage> process_iq(
        const std::vector<std::complex<float>>& iq, double time);
    std::vector<ADSBMessage> process_magnitude(
        const std::vector<float>& magnitude, double time);

    const std::map<std::string, ADSBMessage>& aircraft() const { return aircraft_; }
    int count() const { return count_; }
    int rejected() const { return rejected_; }
    int corrected() const { return corrected_; }
    void set_fix(bool enabled) { fix_ = enabled; }

    static uint32_t crc24_bytes(const std::vector<uint8_t>& data);
    static std::optional<int> decode_ac13(uint16_t ac);
    static std::string decode_id13(uint16_t idf);

private:
    struct CPRTrack {
        std::optional<std::pair<uint32_t, uint32_t>> even;
        std::optional<std::pair<uint32_t, uint32_t>> odd;
        double even_time = 0.0;
        double odd_time = 0.0;
    };

    double fs_;
    int U_;
    int D_;
    double spc_;
    std::vector<int> pos_;
    int span_;
    std::vector<float> tail_;
    int64_t base_ = 0;
    int64_t done_ = -1;
    double time_ = 0.0;
    bool fix_ = true;

    std::map<int, double> known_;
    std::map<std::string, CPRTrack> cpr_;
    std::map<std::string, ADSBMessage> aircraft_;
    int count_ = 0;
    int rejected_ = 0;
    int corrected_ = 0;

    std::vector<int> preambles(const std::vector<float>& m) const;
    std::optional<ADSBMessage> message(
        const std::vector<float>& m, size_t i, bool fix);
    ADSBMessage finish(ADSBMessage msg);
    void decode_mode_s(ADSBMessage& msg) const;
    void decode_adsb_payload(ADSBMessage& msg);
    static std::optional<std::pair<double, double>> cpr_decode(
        uint32_t even_lat, uint32_t even_lon,
        uint32_t odd_lat, uint32_t odd_lon,
        double even_time, double odd_time, bool airborne = true);
    static int cpr_nl(double lat);
};

}  // namespace sdr_dsp
