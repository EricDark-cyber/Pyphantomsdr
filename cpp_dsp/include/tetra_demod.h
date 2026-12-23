#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace sdr_dsp {

struct TetraCellInfo {
    int system_code = 0;
    int colour = 0;
    int timeslot = 0;
    int frame = 0;
    int multiframe = 0;
    int sharing_mode = 0;
    int ts_reserved_frames = 0;
    int uplane_dtx = 0;
    int frame18_extension = 0;
    int mcc = 0;
    int mnc = 0;
    int neighbour_cell_broadcast = 0;
    int cell_service_level = 0;
    int late_entry_info = 0;
    int corrected = 0;
};

struct TetraPduInfo {
    std::string kind;
    int slot = 0;
    int bits = 0;
};

struct TetraBurst {
    std::string kind;
    int slot = 0;
    std::int64_t start = 0;
    bool bsch_valid = false;
    std::vector<int8_t> bits;
    std::vector<float> soft;
    std::optional<TetraCellInfo> cell;
    std::optional<int> frame;
    std::optional<int> multiframe;
};

class TetraDemod {
public:
    static constexpr double BAUD = 18000.0;
    static constexpr int BURST_BITS = 510;
    static constexpr int NORMAL_TRAIN_START = 244;
    static constexpr int SYNC_TRAIN_START = 214;
    static constexpr int BSCH_START = 94;
    static constexpr int BSCH_LEN = 120;

    static const std::vector<int8_t> TRAIN_NORMAL_1;
    static const std::vector<int8_t> TRAIN_NORMAL_2;
    static const std::vector<int8_t> TRAIN_SYNC;

    using BitsCallback = std::function<void(const std::vector<int8_t>&)>;
    using StatusCallback = std::function<void(const std::string&)>;

    TetraDemod(double fs, BitsCallback bits_cb = nullptr,
               StatusCallback status_cb = nullptr);

    void process(const std::vector<std::complex<float>>& z);
    void reset();

    bool locked() const { return locked_; }
    double quality() const { return quality_; }
    double freq_error_hz() const { return freq_error_hz_; }
    double fs() const { return fs_; }
    double sps() const { return sps_; }
    std::string status() const;
    std::vector<int8_t> get_last_burst() const;
    std::vector<TetraBurst> take_bursts();

    void set_timeslot(int ts) { timeslot_filter_ = ts; }
    int timeslot_filter() const { return timeslot_filter_; }
    std::map<std::string, double> burst_rates() const;

    std::optional<int> slot_phase() const { return slot_phase_; }
    std::map<std::string, int> counts() const { return counts_; }
    std::map<int, int> slot_counts() const { return slot_counts_; }
    std::optional<int> current_slot() const { return current_slot_; }
    std::optional<TetraPduInfo> last_pdu() const { return last_pdu_; }
    int burst_index() const { return burst_index_; }
    int bsch_ok() const { return bsch_ok_; }
    int bsch_bad() const { return bsch_bad_; }
    std::optional<TetraCellInfo> cell() const { return cell_; }
    std::optional<int> timeslot() const { return timeslot_; }
    std::optional<int> frame() const { return frame_; }
    std::optional<int> multiframe() const { return multiframe_; }
    int missed() const { return missed_; }
    std::vector<std::string> messages() const { return messages_; }
    std::vector<double> history() const {
        return std::vector<double>(history_.begin(), history_.end());
    }
    std::vector<std::complex<float>> points() const {
        std::vector<std::complex<float>> out;
        out.reserve(points_.size());
        for (const auto& point : points_) out.emplace_back(static_cast<float>(point.real()), static_cast<float>(point.imag()));
        return out;
    }

private:
    using Complex = std::complex<double>;

    double fs_;
    double sps_;
    std::vector<double> taps_;
    std::vector<Complex> hist_;
    std::vector<Complex> y_;
    bool have_sym_pos_;
    double sym_pos_;
    bool have_prev_;
    Complex prev_sample_;
    std::vector<double> residuals_;
    std::vector<Complex> p4_buffer_;
    double cfo_phase_;
    double rotation_;
    double freq_error_hz_;
    double quality_;
    std::vector<int8_t> all_bits_;
    std::vector<float> soft_all_;
    int next_burst_;
    std::int64_t total_bits_dropped_ = 0;
    std::optional<int> slot_phase_;
    bool locked_;
    int burst_index_;
    std::map<std::string, int> counts_;
    std::map<int, int> slot_counts_;
    std::optional<int> current_slot_;
    std::optional<TetraPduInfo> last_pdu_;
    int bsch_ok_;
    int bsch_bad_;
    std::optional<TetraCellInfo> cell_;
    std::optional<int> timeslot_;
    std::optional<int> frame_;
    std::optional<int> multiframe_;
    int timeslot_filter_;
    int missed_;
    std::vector<std::string> messages_;
    std::optional<std::tuple<int, int, int>> cell_sent_;
    std::deque<double> history_;
    std::deque<std::complex<double>> points_;
    std::deque<TetraBurst> bursts_;
    BitsCallback bits_cb_;
    StatusCallback status_cb_;

    static double wrap(double a);
    static std::vector<double> make_rrc_taps(double sps);
    void demod();
    void reset_acquisition();
    double search_timing();
    int train_score(const std::vector<int8_t>& bits) const;
    std::optional<std::tuple<int, int, std::string>> find_training(size_t start, size_t end) const;
    void scan_bursts();
    void emit_status(const std::string& text);
};

}  // namespace sdr_dsp
