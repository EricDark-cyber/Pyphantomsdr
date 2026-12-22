#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace sdr_dsp {

std::optional<std::vector<int8_t>> decode_tetra_control_block(
    const std::vector<int8_t>& raw, int mcc, int mnc, int colour, bool paired);

}
