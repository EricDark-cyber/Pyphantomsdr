#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sdr_dsp {

std::vector<uint8_t> ft8_crc14(const std::vector<uint8_t>& bits);
bool ft8_check_crc14(const std::vector<uint8_t>& bits);
std::vector<uint8_t> ft8_add_crc14(const std::vector<uint8_t>& bits);
std::vector<int> ft8_encode_tones(const std::vector<uint8_t>& msg77, const std::string& mode = "FT8");
std::vector<double> ft8_phase(const std::vector<int>& tones, double fs, double f0, double tsym, double bt = 0.0);
std::vector<float> ft8_synth(const std::vector<int>& tones, double fs, double f0,
                             const std::string& mode = "FT8", bool gfsk = true);

}  // namespace sdr_dsp
