#pragma once

#include <complex>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace sdr_dsp {

struct WSPRMessage {
    std::string call;
    std::string locator;
    int dbm = 0;
};

struct WSPRBeacon {
    double frequency = 0.0;
    std::string call;
    std::string locator;
    int dbm = 0;
    double t0 = 0.0;
};

class WSPRDecoder {
public:
    static constexpr int SYMBOLS = 162;
    static constexpr double SYMBOL_S = 8192.0 / 12000.0;
    static constexpr double TONE_HZ = 12000.0 / 8192.0;
    static constexpr double SLOT_S = 120.0;
    static constexpr int FS_DIV = 33;
    static constexpr double F_CENTER = 1500.0;
    static constexpr int SYNC_MIN = 120;

    explicit WSPRDecoder(double fs);

    std::vector<std::string> process(const std::vector<float>& audio, double now);
    std::vector<WSPRBeacon> decode_slot(const std::vector<std::complex<double>>& x) const;

    const std::vector<std::string>& messages() const { return messages_; }
    int decodes() const { return decodes_; }
    double fs_d() const { return fs_d_; }
    std::string status() const;

    static std::vector<uint8_t> sync_seq();
    static std::vector<int> interleave();
    static std::vector<uint8_t> pack(const std::string& call, const std::string& loc, int dbm);
    static std::optional<WSPRMessage> unpack(const std::vector<uint8_t>& bits);
    static std::vector<uint8_t> convolve(const std::vector<uint8_t>& bits);
    static std::vector<uint8_t> encode(const std::string& call, const std::string& loc, int dbm);
    static std::optional<std::vector<uint8_t>> sequential_decode(const std::vector<double>& soft_bits);

private:
    struct Candidate {
        int score = 0;
        double t0 = 0.0;
        double f0 = 0.0;
    };

    struct FineResult {
        double frequency = 0.0;
        std::string call;
        std::string locator;
        int dbm = 0;
        double t0 = 0.0;
    };

    double fs_;
    double fs_d_;
    double sps_d_;
    std::vector<std::complex<double>> raw_;
    double t_abs_ = 0.0;
    int64_t n_in_ = 0;
    std::optional<int64_t> slot_;
    std::vector<std::complex<double>> slot_audio_;
    int decodes_ = 0;
    std::vector<std::string> messages_;
    std::deque<double> history_;

    std::vector<std::string> finish_slot();
    std::optional<FineResult> try_decode(const std::vector<std::complex<double>>& z,
                                         double t0, double f0, int n, int W) const;
};

}  // namespace sdr_dsp
