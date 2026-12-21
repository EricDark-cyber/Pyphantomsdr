#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <functional>
#include <vector>

#include "hfdl.h"

namespace sdr_dsp {

struct HFDLPDU {
    std::vector<uint8_t> data;
    int mode = 0;
    int rate = 0;
    double snr = 0.0;
    double offset = 0.0;
    double start = 0.0;
    int taps_lo = 0;
    int taps_hi = 0;
    std::array<double, 3> signs = {1.0, 1.0, 1.0};
    bool simple = true;
};

class HFDLDemodulator {
public:
    using Callback = std::function<bool(const HFDLPDU&)>;

    HFDLDemodulator(double fs, Callback callback);
    void process(const std::vector<float>& audio);
    void flush();

    int bursts() const { return bursts_; }
    int good() const { return good_; }
    bool ok() const { return ok_; }

private:
    struct Pending {
        bool active = false;
        int64_t n0 = 0;
        double frequency = 0.0;
        int mode = -1;
        std::vector<std::complex<double>> known;
        std::vector<std::complex<double>> channel;
        std::array<double, 3> signs = {1.0, 1.0, 1.0};
        double noise = 0.0;
        double signal = 0.0;
    };

    double fs_;
    bool ok_;
    Callback callback_;
    double phi_ = 0.0;
    std::vector<float> taps_;
    std::vector<std::complex<double>> fir_history_;
    std::vector<std::complex<double>> filtered_buffer_;
    double resample_position_ = 1.0;
    std::vector<std::complex<double>> baseband_;
    int64_t baseband_origin_ = 0;
    int64_t scan_position_ = 0;
    int64_t last_job_ = 0;
    Pending pending_;
    int bursts_ = 0;
    int good_ = 0;

    void scan();
    bool detect(int64_t a, int64_t b, int64_t& n0, double& frequency) const;
    bool acquire();
    void demodulate();
};

}  // namespace sdr_dsp
