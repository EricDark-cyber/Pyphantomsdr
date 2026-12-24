#pragma once

#include <complex>
#include <optional>
#include <utility>
#include <vector>

namespace sdr_dsp {

std::optional<std::pair<int, double>> find_preamble(
    const std::vector<std::complex<float>>& buffer,
    double fs,
    int sf,
    double bandwidth);

std::optional<std::pair<int, double>> screen_preamble(
    const std::vector<std::complex<float>>& buffer,
    double fs,
    int sf,
    double bandwidth);

}
