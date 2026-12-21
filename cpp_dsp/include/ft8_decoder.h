#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sdr_dsp {

struct FT8DecodeResult {
    std::array<uint8_t, 174> bits{};
    std::vector<int> tones;
    double frequency = 0.0;
    double start = 0.0;
    int snr = 0;
    bool guessed = false;
};

class FT8Demodulator {
public:
    FT8Demodulator(double fs, std::string mode, std::vector<int> cq_pos, std::vector<uint8_t> cq_val);
    ~FT8Demodulator();

    std::vector<FT8DecodeResult> one_pass(const std::vector<float>& audio);
    int candidates() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sdr_dsp
