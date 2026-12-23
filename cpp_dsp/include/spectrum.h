#pragma once

#include <complex>
#include <vector>

namespace sdr_dsp {

std::vector<double> fft_power(
    const std::vector<std::complex<float>>& samples,
    const std::vector<float>& window,
    int fft_size);

std::vector<float> power_spectrum_db(
    const std::vector<std::complex<float>>& iq,
    const std::vector<float>& window,
    int nfft,
    int max_avg);

}
