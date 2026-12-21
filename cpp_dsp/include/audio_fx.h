#pragma once

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace sdr_dsp {

std::vector<double> lowpass_taps(double cutoff_hz, double fs, int ntaps, double beta = 8.0);
int taps_for_transition(double fs, double transition_hz, int lo = 31, int hi = 1501);

class StreamFIR {
public:
    explicit StreamFIR(const std::vector<double>& taps);
    std::vector<float> process(const std::vector<float>& x);

private:
    std::vector<float> taps_;
    std::vector<float> hist_;
};

class Biquad {
public:
    Biquad();
    void set_peaking(double fs, double f0, double gain_db, double q);
    void set_notch(double fs, double f0, double q);
    std::vector<float> process(const std::vector<float>& x);
    bool enabled() const { return enabled_; }
    void set_enabled(bool value) { enabled_ = value; }

private:
    double b0_ = 1.0, b1_ = 0.0, b2_ = 0.0;
    double a1_ = 0.0, a2_ = 0.0;
    double x1_ = 0.0, x2_ = 0.0, y1_ = 0.0, y2_ = 0.0;
    bool enabled_ = false;
};

class Contour {
public:
    explicit Contour(double fs);
    void configure(bool enabled, double freq = 1500.0, double gain_db = 0.0, double width_hz = 800.0);
    std::vector<float> process(const std::vector<float>& x);
    bool enabled() const { return enabled_; }

private:
    double fs_;
    Biquad bq_;
    bool enabled_ = false;
    double freq_ = 1500.0;
    double gain_db_ = 0.0;
    double q_ = 1.0;
};

class APF {
public:
    explicit APF(double fs);
    void configure(bool enabled, double center = 700.0, double width_hz = 100.0, double gain_db = 12.0);
    std::vector<float> process(const std::vector<float>& x);
    bool enabled() const { return enabled_; }

private:
    double fs_;
    Biquad bq_;
    bool enabled_ = false;
    double center_ = 700.0;
    double width_ = 100.0;
};

class DeepNotch {
public:
    explicit DeepNotch(double fs);
    void configure(bool enabled, double freq = 1000.0, double q = 30.0);
    std::vector<float> process(const std::vector<float>& x);
    bool enabled() const { return enabled_; }

private:
    double fs_;
    Biquad bq_, bq2_;
    bool enabled_ = false;
    double freq_ = 1000.0;
    double q_ = 30.0;
};

class AudioFX {
public:
    explicit AudioFX(double fs, bool sharp = true);
    void configure(const std::vector<std::pair<double, double>>& notches = {}, double bass_db = 0.0,
                   double treble_db = 0.0);
    std::vector<float> process(const std::vector<float>& x);
    bool active() const { return fir_ != nullptr; }

private:
    double fs_;
    bool sharp_;
    int ntaps_;
    std::vector<std::pair<double, double>> notches_;
    double bass_db_ = 0.0;
    double treble_db_ = 0.0;
    bool configured_ = false;
    std::unique_ptr<StreamFIR> fir_;

    void clear();
};

class NeuralNR {
public:
    explicit NeuralNR(int fs = 48000);
    void set_enabled(bool on);
    std::vector<float> process(const std::vector<float>& audio) const;
    bool enabled() const { return enabled_; }
    bool available() const { return true; }

private:
    int fs_;
    bool enabled_ = false;
    double alpha_ = 0.95;
    mutable double state_ = 0.0;
    mutable double noise_est_ = 0.01;
};

}  // namespace sdr_dsp
