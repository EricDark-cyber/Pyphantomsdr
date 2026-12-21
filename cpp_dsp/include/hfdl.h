#pragma once

#include <complex>
#include <cstdint>
#include <vector>

namespace sdr_dsp {

struct HFDLMode {
    int index = 0;
    int bps = 1;
    int rep = 1;
    int frames = 72;
    int shift = 17;
    int rate = 300;
    bool simple = true;
};

const HFDLMode& hfdl_mode(int index);
uint16_t hfdl_crc16(const std::vector<uint8_t>& data);
std::vector<uint8_t> hfdl_conv_encode(const std::vector<uint8_t>& bits);
std::vector<uint8_t> hfdl_viterbi(const std::vector<double>& llr);
std::vector<int> hfdl_interleaver(int mode_index);
int hfdl_capacity(int mode_index);
std::vector<std::complex<double>> hfdl_preamble_symbols(int mode_index, double sign_a2 = 1.0,
                                                        double sign_m = 1.0, double sign_t = 1.0);
std::vector<std::complex<double>> hfdl_burst_symbols(const std::vector<uint8_t>& pdu, int mode_index = 1,
                                                     bool prekey = true);

}  // namespace sdr_dsp
