#pragma once

#include <cstdint>
#include <vector>

namespace sdr_dsp {

struct TetraSpeechFrame {
    std::vector<uint8_t> bits;
    bool crc_ok = false;
    int index = 0;
};

std::vector<TetraSpeechFrame> decode_tch_slot(const std::vector<double>& type4, bool soft);
TetraSpeechFrame decode_tch_half(const std::vector<double>& type4, bool soft);

}
