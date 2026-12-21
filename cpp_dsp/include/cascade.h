#pragma once

#include <complex>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sdr_dsp {

int memory_bins(double fs);

class FineMemory {
public:
    explicit FineMemory(int rows);

    int64_t push(const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                 const std::string& window = "Blackman-Harris");
    std::string state(int64_t seq) const;
    std::optional<double> bin_hz(int64_t seq) const;
    double megabytes() const;
    std::optional<std::vector<float>> render(int64_t seq, double f_lo, double f_hi, int ncols,
                                             double rbw_hz) const;
    void wait() const {}
    void clear();
    void close();

    int n() const { return n_; }
    int dropped() const { return dropped_; }
    double last_ms() const { return last_ms_; }
    std::string error() const { return error_; }

private:
    int rows_;
    int n_ = 0;
    std::vector<uint8_t> data_;
    std::vector<uint8_t> mip_;
    std::vector<int64_t> seq_of_;
    std::vector<double> center_;
    std::vector<double> fs_;
    int64_t next_seq_ = 0;
    int dropped_ = 0;
    double last_ms_ = 0.0;
    std::string error_;
    bool closed_ = false;

    void compute(int64_t seq, const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                 const std::string& window);
};

}  // namespace sdr_dsp
