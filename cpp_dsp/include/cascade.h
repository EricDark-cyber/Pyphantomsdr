#pragma once

#include <complex>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace sdr_dsp {

int memory_bins(double fs);

class FineMemory {
public:
    explicit FineMemory(int rows, bool threaded = false);
    ~FineMemory();

    int64_t push(const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                 const std::string& window = "Blackman-Harris");
    void compute_now(int64_t seq, const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                     const std::string& window);
    std::string state(int64_t seq) const;
    std::optional<double> bin_hz(int64_t seq) const;
    double megabytes() const;
    std::optional<std::vector<float>> render(int64_t seq, double f_lo, double f_hi, int ncols,
                                             double rbw_hz) const;
    void wait(double timeout_s = 5.0) const;
    void clear();
    void close();

    int n() const;
    int dropped() const;
    double last_ms() const;
    std::string error() const;
    std::vector<int64_t> waiting() const;
    void set_compute_callback(std::function<void(int64_t, const std::vector<std::complex<float>>&, double, double,
                                                  const std::string&)> callback);

private:
    struct Job {
        int64_t seq = 0;
        std::vector<std::complex<float>> iq;
        double fs = 0.0;
        double center_hz = 0.0;
        std::string window;
    };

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
    bool threaded_ = false;

    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    std::queue<Job> jobs_;
    std::set<int64_t> waiting_;
    std::thread worker_;
    bool stop_ = false;
    std::function<void(int64_t, const std::vector<std::complex<float>>&, double, double,
                       const std::string&)> compute_callback_;

    void compute(int64_t seq, const std::vector<std::complex<float>>& iq, double fs, double center_hz,
                 const std::string& window);
    void worker_loop();
};

}  // namespace sdr_dsp
