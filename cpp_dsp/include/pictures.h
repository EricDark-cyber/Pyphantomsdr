#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace sdr_dsp {

class FrequencyTrack {
public:
    FrequencyTrack(double fs, double center, double half_width);
    std::pair<std::vector<double>, std::vector<double>> process(const std::vector<float>& audio);

private:
    double fs_;
    double center_;
    std::vector<float> taps_;
    std::vector<std::complex<double>> hist_;
    double phi_ = 0.0;
    std::complex<double> prev_ = 0.0;
};

double tone_strength(const std::vector<double>& values, double fs, double hz);
std::vector<std::array<uint8_t, 3>> ycc_to_rgb(const std::vector<double>& y,
                                               const std::vector<double>& cr,
                                               const std::vector<double>& cb);

struct SSTVScan {
    std::string name;
    double at = 0.0;
    double duration = 0.0;
};

struct SSTVMode {
    std::string name;
    int vis = 0;
    int width = 0;
    int lines = 0;
    double period = 0.0;
    double sync = 0.0;
    double sync_at = 0.0;
    double first = 0.0;
    std::string kind = "rgb";
    std::vector<SSTVScan> scans;
};

const std::vector<SSTVMode>& sstv_modes();

class FaxDecoder {
public:
    FaxDecoder(double fs, std::function<void(const std::string&)> emit, double lpm = 120.0);
    void process(const std::vector<float>& audio);
    std::vector<std::vector<uint8_t>> take_rows();
    std::string status() const;

    int image_id() const { return image_id_; }
    int finished() const { return finished_; }
    int lines() const { return lines_; }
    bool phased() const { return phased_; }
    std::vector<double> history() const { return std::vector<double>(history_.begin(), history_.end()); }

private:
    double fs_;
    std::function<void(const std::string&)> emit_;
    FrequencyTrack track_;
    double period_;
    std::vector<double> buf_;
    double pos_ = 0.0;
    std::deque<std::vector<uint8_t>> rows_;
    int image_id_ = 0;
    int finished_ = 0;
    int lines_ = 0;
    bool phased_ = false;
    std::vector<double> phasing_;
    int tone_start_ = 0;
    int tone_stop_ = 0;
    std::string state_ = "attente";
    std::deque<double> history_;

    void line(const std::vector<double>& values);
    bool phase_on(const std::vector<double>& row);
};

class SSTVDecoder {
public:
    SSTVDecoder(double fs, std::function<void(const std::string&)> emit);
    void set_mode_lines(int vis, int lines);
    void process(const std::vector<float>& audio);
    std::vector<std::vector<std::array<uint8_t, 3>>> take_rows();
    std::string status() const;

    int image_id() const { return image_id_; }
    int finished() const { return finished_; }
    int lines() const { return lines_; }
    int line() const { return line_; }
    std::string mode_name() const;
    double freq_offset_hz() const { return freq_offset_hz_; }
    std::vector<double> history() const { return std::vector<double>(history_.begin(), history_.end()); }

private:
    double fs_;
    std::function<void(const std::string&)> emit_;
    FrequencyTrack track_;
    std::vector<SSTVMode> modes_;
    double freq_offset_hz_ = 0.0;
    int sync_hits_ = 0;
    int missed_sync_ = 0;
    std::vector<double> f_;
    int64_t base_ = 0;
    const SSTVMode* mode_ = nullptr;
    double t0_ = 0.0;
    int line_ = 0;
    std::deque<std::vector<std::array<uint8_t, 3>>> rows_;
    int image_id_ = 0;
    int finished_ = 0;
    int lines_ = 0;
    int64_t scan_from_ = 0;
    bool have_chroma_ = false;
    std::vector<uint8_t> chroma_y_;
    std::vector<uint8_t> chroma_c_;
    double drift_ = 0.0;
    std::deque<double> history_;

    double ms(double value) const { return value * 1e-3 * fs_; }
    void find_header();
    std::vector<uint8_t> pixels(double start, double duration, int count) const;
    bool has_resync(double start, double& gap) const;
    void decode_lines();
    void push(const std::vector<std::array<uint8_t, 3>>& row);
};

class HellDecoder {
public:
    HellDecoder(double fs, double center, std::function<void(const std::string&)> emit);
    void process(const std::vector<float>& audio);
    std::vector<std::vector<uint8_t>> tape() const;
    std::vector<std::vector<uint8_t>> take_rows() const { return {}; }
    std::string status() const;

    int count() const { return count_; }
    int image_id() const { return image_id_; }
    int finished() const { return finished_; }
    std::vector<double> history() const { return std::vector<double>(history_.begin(), history_.end()); }

private:
    std::function<void(const std::string&)> emit_;
    double fs_;
    int decim_;
    double fs_out_;
    double center_;
    double phi_ = 0.0;
    std::vector<float> taps_;
    std::vector<std::complex<double>> hist_;
    int phase_ = 0;
    double step_;
    double pos_ = 0.0;
    std::vector<double> tail_ = {0.0};
    std::vector<double> pending_;
    std::deque<std::vector<double>> columns_;
    double level_ = 1e-9;
    int count_ = 0;
    int image_id_ = 0;
    int finished_ = 0;
    std::deque<double> history_;

    std::vector<std::complex<double>> baseband(const std::vector<float>& audio);
};

}  // namespace sdr_dsp
