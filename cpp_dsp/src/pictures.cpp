#include "pictures.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "audio_fx.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {

FrequencyTrack::FrequencyTrack(double fs, double center, double half_width) : fs_(fs), center_(center) {
    if (fs <= 0 || half_width <= 0) throw std::invalid_argument("invalid frequency track parameters");
    auto taps = lowpass_taps(half_width, fs, taps_for_transition(fs, 0.5 * half_width));
    taps_.assign(taps.begin(), taps.end());
    hist_.assign(taps.size() - 1, {0.0, 0.0});
}

std::pair<std::vector<double>, std::vector<double>> FrequencyTrack::process(const std::vector<float>& audio) {
    std::vector<double> frequencies(audio.size());
    std::vector<double> amplitudes(audio.size());
    if (audio.empty()) return {frequencies, amplitudes};
    size_t L = taps_.size();
    double w = 2.0 * M_PI * center_ / fs_;
    std::vector<std::complex<double>> buf;
    buf.reserve(hist_.size() + audio.size());
    buf.insert(buf.end(), hist_.begin(), hist_.end());
    for (size_t i = 0; i < audio.size(); ++i) {
        double phase = -(phi_ + w * i);
        buf.emplace_back(audio[i] * std::cos(phase), audio[i] * std::sin(phase));
    }
    phi_ = std::fmod(phi_ + w * audio.size(), 2.0 * M_PI);
    if (phi_ < 0) phi_ += 2.0 * M_PI;
    std::vector<std::complex<double>> z(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        std::complex<double> acc(0.0, 0.0);
        for (size_t k = 0; k < L; ++k) acc += buf[i + k] * static_cast<double>(taps_[L - 1 - k]);
        z[i] = acc;
    }
    hist_.assign(buf.end() - static_cast<std::ptrdiff_t>(L - 1), buf.end());
    for (size_t i = 0; i < audio.size(); ++i) {
        std::complex<double> previous = i == 0 ? prev_ : z[i - 1];
        std::complex<double> d = z[i] * std::conj(previous);
        frequencies[i] = center_ + std::arg(d) * fs_ / (2.0 * M_PI);
        amplitudes[i] = std::abs(z[i]);
    }
    prev_ = z.back();
    return {frequencies, amplitudes};
}

double tone_strength(const std::vector<double>& values, double fs, double hz) {
    if (values.empty()) return 0.0;
    double mean = 0.0;
    for (double v : values) mean += v;
    mean /= values.size();
    std::vector<double> x(values.size());
    double power = 1e-12;
    for (size_t i = 0; i < values.size(); ++i) {
        x[i] = values[i] - mean;
        power += x[i] * x[i];
    }
    std::complex<double> c(0.0, 0.0);
    for (size_t i = 0; i < values.size(); ++i) {
        double phase = -2.0 * M_PI * hz * i / fs;
        c += x[i] * std::complex<double>(std::cos(phase), std::sin(phase));
    }
    return 2.0 * std::norm(c) / (values.size() * power);
}

std::vector<std::array<uint8_t, 3>> ycc_to_rgb(const std::vector<double>& y,
                                               const std::vector<double>& cr,
                                               const std::vector<double>& cb) {
    if (y.size() != cr.size() || y.size() != cb.size()) throw std::invalid_argument("YCC arrays must have equal length");
    std::vector<std::array<uint8_t, 3>> out(y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        double yy = y[i];
        double ccr = cr[i] - 128.0;
        double ccb = cb[i] - 128.0;
        std::array<double, 3> rgb = {
            yy + 1.402 * ccr,
            yy - 0.344136 * ccb - 0.714136 * ccr,
            yy + 1.772 * ccb
        };
        for (int k = 0; k < 3; ++k) {
            double v = std::nearbyint(rgb[k]);
            v = std::clamp(v, 0.0, 255.0);
            out[i][k] = static_cast<uint8_t>(v);
        }
    }
    return out;
}

}  // namespace sdr_dsp
