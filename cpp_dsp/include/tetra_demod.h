#pragma once

#include <vector>
#include <complex>
#include <cstdint>
#include <functional>

namespace sdr_dsp {

// TETRA π/4-DQPSK demodulator.
// Demodulates π/4-DQPSK at 18000 baud, finds bursts via training sequences,
// and decodes the BSCH synchronization block.
//
// Input: complex baseband samples at fs (after RRC filtering)
// Output: demodulated bits via callback, plus status updates
class TetraDemod {
public:
    static constexpr double BAUD = 18000.0;
    static constexpr int BURST_BITS = 510;
    static constexpr int NORMAL_TRAIN_START = 244;
    static constexpr int SYNC_TRAIN_START = 244;
    static constexpr int BSCH_START = 94;
    static constexpr int BSCH_LEN = 120;

    // Training sequences (EN 300 392)
    static const std::vector<int8_t> TRAIN_NORMAL_1;
    static const std::vector<int8_t> TRAIN_NORMAL_2;
    static const std::vector<int8_t> TRAIN_SYNC;

    using BitsCallback = std::function<void(const std::vector<int8_t>&)>;
    using StatusCallback = std::function<void(const std::string&)>;

    TetraDemod(double fs, BitsCallback bits_cb = nullptr,
               StatusCallback status_cb = nullptr);
    ~TetraDemod() = default;

    // Process a block of complex samples (after RRC filter).
    // z: interleaved complex64 (real, imag, real, imag, ...)
    void process(const std::vector<std::complex<float>>& z);

    // Reset the demodulator state
    void reset();

    // Status
    bool locked() const { return locked_; }
    double quality() const { return quality_; }
    double freq_error_hz() const { return freq_error_hz_; }
    std::string status() const;

    // Get last burst bits (for display)
    std::vector<int8_t> get_last_burst() const;

private:
    double fs_;
    double sps_;  // samples per symbol

    BitsCallback bits_cb_;
    StatusCallback status_cb_;

    // Demodulation state
    std::vector<std::complex<float>> y_;  // filtered samples buffer
    size_t sym_pos_;       // next symbol position (fractional)
    bool have_prev_;
    std::complex<float> prev_sample_;

    // CFO tracking (4th power loop)
    std::vector<std::complex<double>> p4_buffer_;
    double cfo_phase_;
    double freq_error_hz_;

    // Quality tracking
    std::vector<double> residuals_;
    double quality_;

    // Burst detection
    std::vector<int8_t> all_bits_;
    int next_train_;       // position of next expected training sequence
    int slot_phase_;
    bool locked_;
    int burst_count_;

    // π/4-DQPSK phase steps
    static const std::array<double, 4> STEPS_;
    static const std::array<std::array<int8_t, 2>, 4> BITS_;

    void demod();
    double search_timing();
    void scan_bursts();
    int find_train(size_t start, size_t end) const;
    void emit_status(const std::string& msg);

    static double wrap(double a);
    static std::vector<int8_t> phase_to_bits(const std::vector<double>& phase_diffs);
};

}  // namespace sdr_dsp
