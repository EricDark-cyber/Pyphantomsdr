#pragma once

#include <complex>
#include <cstdint>
#include <deque>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include "poly_ddc.h"
#include "wmbus.h"

namespace sdr_dsp {

struct WMBusMessage {
    std::string mode;
    std::string format;
    std::vector<uint8_t> frame;
    bool crc_ok = false;
    double level_db = 0.0;
    double snr_db = 0.0;
    int offset_hz = 0;
    int deviation_hz = 0;
    int chip_rate = 0;
    bool inverted = false;
    double time_s = 0.0;
};

class WMBusDecoder {
public:
    static constexpr double F_TC = 868.95e6;
    static constexpr double CHIP_RATE = 100e3;
    static constexpr double DEVIATION = 50e3;

    WMBusDecoder(double fs, double center_hz,
                 std::function<bool(const std::vector<uint8_t>&)> accept,
                 std::function<void(const WMBusMessage&)> emit = {},
                 std::function<bool(const std::vector<uint8_t>&)> confirm = {},
                 double channel_hz = F_TC);
    ~WMBusDecoder();

    void process(const std::vector<std::complex<float>>& iq);
    void flush();
    void start();
    void feed(const std::vector<std::complex<float>>& iq);
    void wait(double timeout_s = 5.0);
    void stop();
    std::vector<WMBusMessage> take();
    std::string status() const;

    int count() const { return count_; }
    int damaged() const { return damaged_; }
    int others() const { return others_; }
    int bursts() const { return bursts_; }
    int unreadable() const { return unreadable_; }
    int dropped() const { return dropped_; }
    void set_count(int value) { count_ = value; }
    void set_damaged(int value) { damaged_ = value; }
    void set_others(int value) { others_ = value; }
    void set_bursts(int value) { bursts_ = value; }
    void set_unreadable(int value) { unreadable_ = value; }
    void set_dropped(int value) { dropped_ = value; }
    double fs2() const { return fs2_; }
    double offset_hz() const { return offset_hz_; }
    int64_t base() const { return base_; }
    const std::vector<std::complex<float>>& buf() const { return buf_; }
    std::optional<double> burst_level_db() const { return burst_level_db_; }
    std::optional<double> burst_snr_db() const { return burst_snr_db_; }
    double burst_time_s() const { return burst_time_s_; }

private:
    struct DemodResult {
        bool other = false;
        std::string mode;
        std::string format;
        std::vector<uint8_t> raw;
        bool inverted = false;
        double T = 0.0;
        double level = 0.0;
        double middle = 0.0;
    };

    double fs_;
    int D_;
    double fs2_;
    double offset_hz_;
    PolyDDC ddc_;
    double spc_;
    int win_;
    int pad_;
    std::vector<std::complex<float>> buf_;
    int64_t base_ = 0;
    std::deque<double> floors_;
    std::optional<double> floor_;
    bool skip_ = false;
    int fresh_ = 0;
    int chunk_;
    int count_ = 0;
    int damaged_ = 0;
    int others_ = 0;
    int bursts_ = 0;
    int unreadable_ = 0;
    int dropped_ = 0;
    std::optional<double> burst_level_db_;
    std::optional<double> burst_snr_db_;
    double burst_time_s_ = 0.0;
    std::deque<WMBusMessage> messages_;
    std::function<bool(const std::vector<uint8_t>&)> accept_;
    std::function<void(const WMBusMessage&)> emit_;
    std::function<bool(const std::vector<uint8_t>&)> confirm_;

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::queue<std::vector<std::complex<float>>> feed_queue_;
    std::thread worker_;
    bool stop_ = false;
    bool active_ = false;

    void worker_loop();
    void scan(bool final);
    void burst(const std::vector<std::complex<float>>& z, int64_t start, double power);
    std::optional<DemodResult> demodulate(const std::vector<double>& x, int i0, int i1);
    std::vector<double> clock_centres(const std::vector<double>& tc, double t0, double T0, double t_end,
                                      double beta, double& T) const;
};

}  // namespace sdr_dsp
