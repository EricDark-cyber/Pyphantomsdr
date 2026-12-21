#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <utility>
#include <vector>

namespace sdr_dsp {

class FrequencyTrack {
public:
    FrequencyTrack(double fs, double center, double half_width);
    std::pair<std::vector<double>, std::vector<double>> process(const std::vector<float>& audio);

private:
    double fs_;
    double center_;
    std::vector<float> taps_;
    std::vector<std::complex<double>> hist_;
    double phi_ = 0.0;
    std::complex<double> prev_ = 0.0;
};

double tone_strength(const std::vector<double>& values, double fs, double hz);
std::vector<std::array<uint8_t, 3>> ycc_to_rgb(const std::vector<double>& y,
                                               const std::vector<double>& cr,
                                               const std::vector<double>& cb);

}  // namespace sdr_dsp
