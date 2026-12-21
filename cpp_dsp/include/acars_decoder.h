#pragma once

#include <complex>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace sdr_dsp {

struct ACARSMessage {
    std::string mode;
    std::string registration;
    std::string ack;
    std::string label;
    std::string block;
    std::string text;
    bool crc_ok = false;
};

class ACARSDecoder {
public:
    static constexpr double BAUD = 2400.0;
    static constexpr double F_CENTER = 1800.0;

    explicit ACARSDecoder(double fs);

    std::vector<ACARSMessage> process(const std::vector<float>& audio);
    int count() const { return count_; }
    int rejected() const { return rejected_; }
    int unverified() const { return unverified_; }
    void set_show_unverified(bool enabled) { show_unverified_ = enabled; }

    static uint16_t crc_block(const std::vector<uint8_t>& data);

private:
    struct RecentFrame {
        std::string key;
        double at;
    };

    double fs_;
    double spb_;
    bool ok_;
    std::vector<double> hp_taps_;
    std::vector<double> lp_taps_;
    std::vector<double> hp_hist_;
    std::vector<std::complex<float>> lp_hist_;
    double phi_ = 0.0;
    std::complex<float> prev_{0.0f, 0.0f};
    int nphase_;
    int box_;
    std::vector<float> fbuf_;
    double t0_ = 0.0;
    std::vector<std::string> tones_;
    std::vector<int> state_;
    std::vector<std::string> bits_;
    std::vector<int64_t> bitpos_;
    std::deque<RecentFrame> recent_;
    int count_ = 0;
    int rejected_ = 0;
    int unverified_ = 0;
    bool show_unverified_ = false;

    std::vector<float> fir_process(std::vector<double>& history,
                                   const std::vector<double>& taps,
                                   const std::vector<float>& input) const;
    std::vector<std::complex<float>> fir_process_complex(
        std::vector<std::complex<float>>& history,
        const std::vector<double>& taps,
        const std::vector<std::complex<float>>& input) const;
    std::vector<ACARSMessage> frames(int phase);
    std::optional<std::pair<int, std::optional<ACARSMessage>>> frame(
        const std::string& bits, bool inverted, double at);
    std::optional<ACARSMessage> message(const std::vector<uint8_t>& raw,
                                        uint16_t bcs, double at);
};

}  // namespace sdr_dsp
