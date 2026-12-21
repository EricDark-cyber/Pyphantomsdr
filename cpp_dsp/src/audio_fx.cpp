#include "audio_fx.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

double bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    double y = x * x / 4.0;
    for (int k = 1; k < 60; ++k) {
        term *= y / (static_cast<double>(k) * k);
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

double sinc(double x) {
    if (std::abs(x) < 1e-12) return 1.0;
    return std::sin(M_PI * x) / (M_PI * x);
}

}  // namespace

std::vector<double> lowpass_taps(double cutoff_hz, double fs, int ntaps, double beta) {
    if (fs <= 0 || cutoff_hz <= 0) throw std::invalid_argument("invalid lowpass parameters");
    ntaps |= 1;
    double alpha = (ntaps - 1) / 2.0;
    double denom = bessel_i0(beta);
    std::vector<double> h(ntaps);
    double sum = 0.0;
    for (int i = 0; i < ntaps; ++i) {
        double n = i - alpha;
        double r = alpha == 0.0 ? 0.0 : n / alpha;
        double w = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / denom;
        h[i] = 2.0 * cutoff_hz / fs * sinc(2.0 * cutoff_hz / fs * n) * w;
        sum += h[i];
    }
    if (sum == 0.0) throw std::runtime_error("lowpass filter has zero sum");
    for (double& v : h) v /= sum;
    return h;
}

int taps_for_transition(double fs, double transition_hz, int lo, int hi) {
    double value = 5.0 * fs / std::max(transition_hz, 1.0);
    int n = static_cast<int>(std::clamp(value, static_cast<double>(lo), static_cast<double>(hi)));
    return n | 1;
}

StreamFIR::StreamFIR(const std::vector<double>& taps) : taps_(taps.begin(), taps.end()) {
    if (taps.empty()) throw std::invalid_argument("FIR taps must not be empty");
    hist_.assign(taps.size() - 1, 0.0f);
}

std::vector<float> StreamFIR::process(const std::vector<float>& x) {
    if (x.empty()) return {};
    std::vector<float> buf;
    buf.reserve(hist_.size() + x.size());
    buf.insert(buf.end(), hist_.begin(), hist_.end());
    buf.insert(buf.end(), x.begin(), x.end());
    size_t L = taps_.size();
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        double acc = 0.0;
        for (size_t k = 0; k < L; ++k) acc += static_cast<double>(buf[i + k]) * taps_[L - 1 - k];
        y[i] = static_cast<float>(acc);
    }
    hist_.assign(buf.end() - static_cast<std::ptrdiff_t>(L - 1), buf.end());
    return y;
}

Biquad::Biquad() = default;

void Biquad::set_peaking(double fs, double f0, double gain_db, double q) {
    if (std::abs(gain_db) < 0.1 || f0 <= 0 || f0 >= 0.49 * fs || q <= 0) {
        enabled_ = false;
        return;
    }
    double A = std::pow(10.0, gain_db / 40.0);
    double w0 = 2.0 * M_PI * f0 / fs;
    double alpha = std::sin(w0) / (2.0 * q);
    double cosw = std::cos(w0);
    double b0 = 1 + alpha * A;
    double b1 = -2 * cosw;
    double b2 = 1 - alpha * A;
    double a0 = 1 + alpha / A;
    double a1 = -2 * cosw;
    double a2 = 1 - alpha / A;
    b0_ = b0 / a0;
    b1_ = b1 / a0;
    b2_ = b2 / a0;
    a1_ = a1 / a0;
    a2_ = a2 / a0;
    enabled_ = true;
}

void Biquad::set_notch(double fs, double f0, double q) {
    if (f0 <= 0 || f0 >= 0.49 * fs || q <= 0) {
        enabled_ = false;
        return;
    }
    double w0 = 2.0 * M_PI * f0 / fs;
    double alpha = std::sin(w0) / (2.0 * q);
    double a0 = 1 + alpha;
    b0_ = 1 / a0;
    b1_ = -2 * std::cos(w0) / a0;
    b2_ = 1 / a0;
    a1_ = -2 * std::cos(w0) / a0;
    a2_ = (1 - alpha) / a0;
    enabled_ = true;
}

std::vector<float> Biquad::process(const std::vector<float>& x) {
    if (!enabled_ || x.empty()) return x;
    std::vector<float> y(x.size());
    double x1 = x1_, x2 = x2_, y1 = y1_, y2 = y2_;
    for (size_t i = 0; i < x.size(); ++i) {
        double xi = x[i];
        double yi = b0_ * xi + b1_ * x1 + b2_ * x2 - a1_ * y1 - a2_ * y2;
        y[i] = static_cast<float>(yi);
        x2 = x1;
        x1 = xi;
        y2 = y1;
        y1 = yi;
    }
    x1_ = x1;
    x2_ = x2;
    y1_ = y1;
    y2_ = y2;
    return y;
}

Contour::Contour(double fs) : fs_(fs) {}

void Contour::configure(bool enabled, double freq, double gain_db, double width_hz) {
    enabled_ = enabled;
    freq_ = freq;
    gain_db_ = gain_db;
    q_ = std::max(freq_ / std::max(width_hz, 50.0), 0.3);
    if (enabled_) {
        bq_.set_peaking(fs_, freq_, gain_db_, q_);
    } else {
        bq_.set_enabled(false);
    }
}

std::vector<float> Contour::process(const std::vector<float>& x) {
    return enabled_ ? bq_.process(x) : x;
}

APF::APF(double fs) : fs_(fs) {}

void APF::configure(bool enabled, double center, double width_hz, double gain_db) {
    enabled_ = enabled;
    center_ = center;
    width_ = width_hz;
    double q = std::max(center_ / std::max(width_, 20.0), 2.0);
    if (enabled_) {
        bq_.set_peaking(fs_, center_, gain_db, q);
    } else {
        bq_.set_enabled(false);
    }
}

std::vector<float> APF::process(const std::vector<float>& x) {
    return enabled_ ? bq_.process(x) : x;
}

DeepNotch::DeepNotch(double fs) : fs_(fs) {}

void DeepNotch::configure(bool enabled, double freq, double q) {
    enabled_ = enabled;
    freq_ = freq;
    q_ = q;
    if (enabled_ && 50 < freq_ && freq_ < 0.45 * fs_) {
        bq_.set_notch(fs_, freq_, q_);
        bq2_.set_notch(fs_, freq_, q_);
    } else {
        bq_.set_enabled(false);
        bq2_.set_enabled(false);
    }
}

std::vector<float> DeepNotch::process(const std::vector<float>& x) {
    return enabled_ ? bq2_.process(bq_.process(x)) : x;
}

AudioFX::AudioFX(double fs, bool sharp)
    : fs_(fs), sharp_(sharp), ntaps_(taps_for_transition(fs, sharp ? 150.0 : 400.0)) {}

void AudioFX::clear() {
    fir_.reset();
}

void AudioFX::configure(const std::vector<std::pair<double, double>>& notches, double bass_db, double treble_db) {
    std::vector<std::pair<double, double>> clean;
    for (const auto& notch : notches) {
        if (notch.first > 0 && notch.first < 0.45 * fs_) clean.push_back(notch);
    }
    if (configured_ && clean == notches_ && bass_db == bass_db_ && treble_db == treble_db_) return;
    configured_ = true;
    notches_ = clean;
    bass_db_ = bass_db;
    treble_db_ = treble_db;
    if (notches_.empty() && bass_db_ == 0.0 && treble_db_ == 0.0) {
        clear();
        return;
    }
    std::vector<double> n(ntaps_);
    for (int i = 0; i < ntaps_; ++i) n[i] = i - (ntaps_ - 1) / 2.0;
    double gb = std::pow(10.0, bass_db_ / 20.0);
    double gt = std::pow(10.0, treble_db_ / 20.0);
    std::vector<double> h(ntaps_, 0.0);
    h[(ntaps_ - 1) / 2] = gt;
    std::vector<double> lp = lowpass_taps(250.0, fs_, ntaps_);
    for (int i = 0; i < ntaps_; ++i) h[i] += (gb - 1.0) * lp[i];
    lp = lowpass_taps(std::min(3000.0, 0.4 * fs_), fs_, ntaps_);
    for (int i = 0; i < ntaps_; ++i) h[i] -= (gt - 1.0) * lp[i];
    for (const auto& notch : notches_) {
        lp = lowpass_taps(std::max(notch.second, 40.0) / 2.0, fs_, ntaps_);
        for (int i = 0; i < ntaps_; ++i) {
            h[i] -= 2.0 * lp[i] * std::cos(2.0 * M_PI * notch.first / fs_ * n[i]);
        }
    }
    fir_ = std::make_unique<StreamFIR>(h);
}

std::vector<float> AudioFX::process(const std::vector<float>& x) {
    return fir_ ? fir_->process(x) : x;
}

NeuralNR::NeuralNR(int fs) : fs_(fs) {}

void NeuralNR::set_enabled(bool on) {
    enabled_ = on;
    if (on) {
        state_ = 0.0;
        noise_est_ = 0.01;
    }
}

std::vector<float> NeuralNR::process(const std::vector<float>& audio) const {
    if (!enabled_ || audio.empty()) return audio;
    std::vector<float> out(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        double x = audio[i];
        noise_est_ = 0.999 * noise_est_ + 0.001 * std::abs(x);
        double a = std::abs(x) < noise_est_ * 3 ? alpha_ : 0.5;
        state_ = a * state_ + (1 - a) * x;
        out[i] = static_cast<float>(state_);
    }
    return out;
}

}  // namespace sdr_dsp
