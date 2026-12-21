#include "pictures.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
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

namespace {

double clamp01(double value) {
    return std::max(0.0, std::min(1.0, value));
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    return values.size() % 2 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
}

double interpolate(const std::vector<double>& values, double position) {
    if (values.empty()) return 0.0;
    if (position <= 0.0) return values.front();
    if (position >= static_cast<double>(values.size() - 1)) return values.back();
    const size_t i = static_cast<size_t>(std::floor(position));
    const double fraction = position - i;
    return values[i] + fraction * (values[i + 1] - values[i]);
}

void append_history(std::deque<double>& history, double value) {
    history.push_back(value);
    while (history.size() > 1500) history.pop_front();
}

std::vector<double> smooth_same(const std::vector<double>& values, int width) {
    if (values.empty() || width <= 1) return values;
    std::vector<double> out(values.size(), 0.0);
    const int left = (width - 1) / 2;
    for (size_t i = 0; i < values.size(); ++i) {
        double sum = 0.0;
        int count = 0;
        for (int k = 0; k < width; ++k) {
            const int index = static_cast<int>(i) + k - left;
            if (index >= 0 && index < static_cast<int>(values.size())) {
                sum += values[index];
                ++count;
            }
        }
        out[i] = count ? sum / count : 0.0;
    }
    return out;
}

SSTVMode make_mode(std::string name, int vis, int width, int lines, double period, double sync,
                   double sync_at, std::vector<SSTVScan> scans, std::string kind = "rgb", double first = 0.0) {
    SSTVMode mode;
    mode.name = std::move(name);
    mode.vis = vis;
    mode.width = width;
    mode.lines = lines;
    mode.period = period;
    mode.sync = sync;
    mode.sync_at = sync_at;
    mode.first = first;
    mode.kind = std::move(kind);
    mode.scans = std::move(scans);
    return mode;
}

SSTVMode martin_mode(std::string name, int vis, double scan) {
    const double g = 4.862 + 0.572;
    return make_mode(std::move(name), vis, 320, 256, g + 3 * (scan + 0.572), 4.862, 0.0,
                     {{"g", g, scan}, {"b", g + scan + 0.572, scan}, {"r", g + 2 * (scan + 0.572), scan}});
}

SSTVMode scottie_mode(std::string name, int vis, double scan) {
    const double b = 1.5 + scan + 1.5;
    return make_mode(std::move(name), vis, 320, 256, 3 * scan + 3 * 1.5 + 9.0, 9.0, b + scan,
                     {{"g", 1.5, scan}, {"b", b, scan}, {"r", b + scan + 9.0 + 1.5, scan}}, "rgb", 9.0);
}

SSTVMode pd_mode(std::string name, int vis, int width, int pairs, double scan) {
    const double y = 20.0 + 2.08;
    return make_mode(std::move(name), vis, width, pairs, y + 4 * scan, 20.0, 0.0,
                     {{"y1", y, scan}, {"cr", y + scan, scan}, {"cb", y + 2 * scan, scan}, {"y2", y + 3 * scan, scan}},
                     "pd");
}

}  // namespace

const std::vector<SSTVMode>& sstv_modes() {
    static const std::vector<SSTVMode> modes = {
        martin_mode("Martin M1", 44, 146.432), martin_mode("Martin M2", 40, 73.216),
        scottie_mode("Scottie S1", 60, 138.240), scottie_mode("Scottie S2", 56, 88.064),
        scottie_mode("Scottie DX", 76, 345.600),
        pd_mode("PD50", 93, 320, 128, 91.520), pd_mode("PD90", 99, 320, 128, 170.240),
        pd_mode("PD120", 95, 640, 248, 121.600), pd_mode("PD160", 98, 512, 200, 195.584),
        pd_mode("PD180", 96, 640, 248, 183.040), pd_mode("PD240", 97, 640, 248, 244.480),
        pd_mode("PD290", 94, 800, 308, 228.800),
        make_mode("Robot 36", 8, 320, 240, 150.0, 9.0, 0.0,
                  {{"y", 12.0, 88.0}, {"c", 106.0, 44.0}}, "robot36"),
        make_mode("Robot 72", 12, 320, 240, 300.0, 9.0, 0.0,
                  {{"y", 12.0, 138.0}, {"cr", 156.0, 69.0}, {"cb", 231.0, 69.0}}, "robot72"),
        make_mode("Wraase SC2-180", 55, 320, 256, 711.0225, 5.5225, 0.0,
                  {{"r", 6.0225, 235.0}, {"g", 241.0225, 235.0}, {"b", 476.0225, 235.0}}),
    };
    return modes;
}

FaxDecoder::FaxDecoder(double fs, std::function<void(const std::string&)> emit, double lpm)
    : fs_(fs), emit_(std::move(emit)), track_(fs, 1900.0, 700.0), period_(fs * 60.0 / lpm) {}

void FaxDecoder::process(const std::vector<float>& audio) {
    auto tracked = track_.process(audio);
    const auto& frequencies = tracked.first;
    const auto& amplitudes = tracked.second;
    if (frequencies.empty()) return;
    for (size_t i = 0; i < amplitudes.size(); i += 25) {
        append_history(history_, 20.0 * std::log10(amplitudes[i] + 1e-12));
    }
    for (double frequency : frequencies) {
        buf_.push_back(clamp01((frequency - 1500.0) / 800.0));
    }
    while (pos_ + period_ + 1.0 <= static_cast<double>(buf_.size())) {
        const int start = static_cast<int>(pos_);
        const int length = static_cast<int>(period_) + 1;
        std::vector<double> values(buf_.begin() + start, buf_.begin() + start + length);
        line(values);
        pos_ += period_;
    }
    const int drop = std::min(static_cast<int>(pos_), static_cast<int>(buf_.size()));
    if (drop > 0) {
        buf_.erase(buf_.begin(), buf_.begin() + drop);
        pos_ -= drop;
    }
}

void FaxDecoder::line(const std::vector<double>& values) {
    const double start = tone_strength(values, fs_, 300.0);
    const double stop = tone_strength(values, fs_, 450.0);
    tone_start_ = start > 0.5 ? tone_start_ + 1 : 0;
    tone_stop_ = stop > 0.5 ? tone_stop_ + 1 : 0;
    if (tone_start_ == 3) {
        ++image_id_;
        lines_ = 0;
        phased_ = false;
        phasing_.clear();
        rows_.clear();
        state_ = "départ";
        if (emit_) emit_("\n[Fax : début d'une image]\n");
    }
    if (tone_stop_ == 3 && state_ != "attente") {
        ++finished_;
        state_ = "attente";
        char text[128];
        std::snprintf(text, sizeof(text), "[Fax : fin de l'image, %d lignes]\n", lines_);
        if (emit_) emit_(text);
    }
    if (start > 0.5 || stop > 0.5) return;
    std::vector<double> row(1810);
    for (int i = 0; i < 1810; ++i) {
        const double x = (i + 0.5) * (static_cast<double>(values.size()) - 1.0) / 1810.0;
        row[i] = interpolate(values, x);
    }
    if ((!phased_ || state_ == "mise en phase") && phase_on(row)) return;
    if (state_ == "départ" || state_ == "mise en phase") {
        state_ = "image";
    } else if (state_ == "attente" && lines_ == 0) {
        state_ = "image (prise en cours)";
    }
    ++lines_;
    std::vector<uint8_t> output(1810);
    for (int i = 0; i < 1810; ++i) output[i] = static_cast<uint8_t>(std::nearbyint(clamp01(row[i]) * 255.0));
    rows_.push_back(std::move(output));
}

bool FaxDecoder::phase_on(const std::vector<double>& row) {
    std::vector<bool> white(row.size());
    int white_count = 0;
    for (size_t i = 0; i < row.size(); ++i) {
        white[i] = row[i] > 0.5;
        white_count += white[i];
    }
    const double share = static_cast<double>(white_count) / row.size();
    const bool invert = share >= 0.5;
    int minority_count = 0;
    for (bool value : white) minority_count += (value == invert) ? 0 : 1;
    const double width = static_cast<double>(minority_count) / row.size();
    if (width < 0.02 || width > 0.12) {
        phasing_.clear();
        return false;
    }
    std::complex<double> mean(0.0, 0.0);
    int used = 0;
    for (size_t i = 0; i < row.size(); ++i) {
        const bool minority = (white[i] == invert) ? false : true;
        if (!minority) continue;
        const double angle = 2.0 * M_PI * static_cast<double>(i) / 1810.0;
        mean += std::complex<double>(std::cos(angle), std::sin(angle));
        ++used;
    }
    if (!used) return false;
    mean /= static_cast<double>(used);
    if (std::abs(mean) < 0.9) {
        phasing_.clear();
        return false;
    }
    const double center = std::fmod(std::arg(mean) / (2.0 * M_PI) + 1.0, 1.0);
    phasing_.push_back(center);
    state_ = "mise en phase";
    if (!phased_ && phasing_.size() >= 4) {
        std::complex<double> last(0.0, 0.0);
        const size_t begin = phasing_.size() - 4;
        for (size_t i = begin; i < phasing_.size(); ++i) {
            const double angle = 2.0 * M_PI * phasing_[i];
            last += std::complex<double>(std::cos(angle), std::sin(angle));
        }
        last /= 4.0;
        if (std::abs(last) > 0.995) {
            const double shift = std::fmod(std::arg(last) / (2.0 * M_PI) + 1.0, 1.0);
            pos_ += shift * period_;
            phased_ = true;
            phasing_.clear();
        }
    }
    return true;
}

std::vector<std::vector<uint8_t>> FaxDecoder::take_rows() {
    std::vector<std::vector<uint8_t>> out;
    while (!rows_.empty()) {
        out.push_back(std::move(rows_.front()));
        rows_.pop_front();
    }
    return out;
}

std::string FaxDecoder::status() const {
    char text[160];
    std::snprintf(text, sizeof(text), "Fax : %s, %d lignes%s", state_.c_str(), lines_, phased_ ? "" : " (cadrage non calé)");
    return text;
}

SSTVDecoder::SSTVDecoder(double fs, std::function<void(const std::string&)> emit)
    : fs_(fs), emit_(std::move(emit)), track_(fs, 1700.0, 800.0), modes_(sstv_modes()) {}

void SSTVDecoder::set_mode_lines(int vis, int lines) {
    for (auto& mode : modes_) {
        if (mode.vis == vis) mode.lines = lines;
    }
}

std::string SSTVDecoder::mode_name() const {
    return mode_ ? mode_->name : std::string();
}

std::string SSTVDecoder::status() const {
    if (!mode_) return "SSTV : attente d'un en-tête (VIS)";
    char text[180];
    std::snprintf(text, sizeof(text), "SSTV : %s, ligne %d / %d", mode_->name.c_str(), line_, mode_->lines);
    return text;
}

void SSTVDecoder::process(const std::vector<float>& audio) {
    auto tracked = track_.process(audio);
    const auto& frequencies = tracked.first;
    const auto& amplitudes = tracked.second;
    if (frequencies.empty()) return;
    for (size_t i = 0; i < amplitudes.size(); i += 25) {
        append_history(history_, 20.0 * std::log10(amplitudes[i] + 1e-12));
    }
    f_.insert(f_.end(), frequencies.begin(), frequencies.end());
    if (!mode_) find_header();
    if (mode_) decode_lines();
    int64_t keep_from;
    if (mode_) {
        keep_from = static_cast<int64_t>(t0_ + line_ * ms(mode_->period) - ms(10.0));
    } else {
        keep_from = static_cast<int64_t>(f_.size()) + base_ - static_cast<int64_t>(ms(1200.0));
    }
    const int64_t drop = std::max<int64_t>(0, std::min(keep_from - base_, static_cast<int64_t>(f_.size())));
    if (drop > 0) {
        f_.erase(f_.begin(), f_.begin() + drop);
        base_ += drop;
    }
}

void SSTVDecoder::find_header() {
    const int size = std::max(static_cast<int>(std::nearbyint(ms(5.0))), 1);
    const int64_t relative = std::max<int64_t>(scan_from_ - base_, 0);
    const int64_t first = relative / size * size;
    if (first >= static_cast<int64_t>(f_.size())) return;
    const int nb = static_cast<int>((f_.size() - first) / size);
    if (nb < 136) return;
    std::vector<double> med(nb);
    for (int bin = 0; bin < nb; ++bin) {
        const auto begin = f_.begin() + first + static_cast<int64_t>(bin) * size;
        med[bin] = median(std::vector<double>(begin, begin + size));
    }
    std::vector<int> cumulative(nb + 1, 0);
    for (int i = 0; i < nb; ++i) cumulative[i + 1] = cumulative[i] + (std::abs(med[i] - 1900.0) < 140.0);
    const int per_bit = static_cast<int>(std::nearbyint(30.0 / 5.0));
    for (int i = 60; i < nb - 10 * per_bit - 1; ++i) {
        if (med[i] < 1050.0 || med[i] > 1400.0 || cumulative[i] - cumulative[i - 60] < 40) continue;
        std::vector<double> tone(10);
        for (int bit = 0; bit < 10; ++bit) {
            std::vector<double> cells;
            for (int j = 1; j < per_bit - 1; ++j) cells.push_back(med[i + bit * per_bit + j]);
            tone[bit] = median(std::move(cells));
        }
        const auto lead_begin = med.begin() + i - 55;
        const double lead_hz = median(std::vector<double>(lead_begin, med.begin() + i - 2));
        if (std::abs(tone[0] - tone[9]) > 80.0 || std::abs((lead_hz - tone[0]) - 700.0) > 90.0) continue;
        const double offset = 0.5 * ((lead_hz - 1900.0) + (0.5 * (tone[0] + tone[9]) - 1200.0));
        if (std::abs(offset) > 100.0) continue;
        std::vector<int> bits;
        bool valid = true;
        for (int bit = 1; bit <= 8; ++bit) {
            const double value = tone[bit] - offset;
            if (std::abs(value - 1200.0) > 180.0 || std::abs(value - 1200.0) < 25.0) {
                valid = false;
                break;
            }
            bits.push_back(value < 1200.0);
        }
        if (!valid) continue;
        int code = 0;
        int parity = 0;
        for (int bit = 0; bit < 7; ++bit) {
            code |= bits[bit] << bit;
            parity += bits[bit];
        }
        parity += bits[7];
        if (parity % 2 != 0) continue;
        const SSTVMode* selected = nullptr;
        for (const auto& candidate : modes_) {
            if (candidate.vis == code) {
                selected = &candidate;
                break;
            }
        }
        if (!selected) continue;
        const int a = std::max(static_cast<int>(first + static_cast<int64_t>(i - 2) * size), 0);
        const int end = std::min(a + 4 * size, static_cast<int>(f_.size()));
        std::vector<double> segment(f_.begin() + a, f_.begin() + end);
        const int smooth_width = std::max(static_cast<int>(std::nearbyint(ms(2.0))), 1);
        segment = smooth_same(segment, smooth_width);
        const double threshold = 0.5 * (lead_hz + tone[0]);
        int edge = a + 2 * size;
        for (size_t j = 0; j + 1 < segment.size(); ++j) {
            if (segment[j] >= threshold && segment[j + 1] < threshold) {
                edge = a + static_cast<int>(j) + 1;
                break;
            }
        }
        mode_ = selected;
        freq_offset_hz_ = offset;
        t0_ = static_cast<double>(base_ + edge) + ms(300.0 + mode_->first);
        line_ = 0;
        lines_ = 0;
        have_chroma_ = false;
        drift_ = 0.0;
        sync_hits_ = missed_sync_ = 0;
        ++image_id_;
        if (emit_) emit_("\n[SSTV : image en mode " + mode_->name + "]\n");
        return;
    }
    scan_from_ = base_ + first + std::max(nb - 70 - 66, 0) * size;
}

std::vector<uint8_t> SSTVDecoder::pixels(double start, double duration, int count) const {
    const int a = std::max(static_cast<int>(std::floor(start)) - static_cast<int>(base_) - 2, 0);
    const int b = std::min(static_cast<int>(std::ceil(start + duration)) - static_cast<int>(base_) + 2,
                           static_cast<int>(f_.size()));
    if (b - a < 2 || count <= 0) return std::vector<uint8_t>(std::max(count, 0), 0);
    std::vector<double> segment;
    segment.reserve(b - a);
    for (int i = a; i < b; ++i) {
        segment.push_back(std::max(1350.0, std::min(2450.0, f_[i] - freq_offset_hz_)));
    }
    std::vector<double> cumulative(segment.size() + 1, 0.0);
    for (size_t i = 0; i < segment.size(); ++i) cumulative[i + 1] = cumulative[i] + segment[i];
    std::vector<double> values(count + 1);
    for (int i = 0; i <= count; ++i) {
        const double edge = std::max(0.0, std::min(static_cast<double>(segment.size()),
            (start - base_ - a) + (duration * i) / count));
        const int index = std::min(static_cast<int>(edge), static_cast<int>(segment.size()) - 1);
        const double fraction = edge - index;
        values[i] = cumulative[index] + fraction * (cumulative[index + 1] - cumulative[index]);
    }
    std::vector<uint8_t> out(count);
    const double divisor = std::max(duration / count, 1e-9);
    for (int i = 0; i < count; ++i) {
        const double value = (values[i + 1] - values[i]) / divisor;
        out[i] = static_cast<uint8_t>(std::max(0.0, std::min(255.0,
            std::nearbyint((value - 1500.0) / 800.0 * 255.0))));
    }
    return out;
}

bool SSTVDecoder::has_resync(double start, double& gap) const {
    if (!mode_) return false;
    const int n = std::max(static_cast<int>(std::nearbyint(ms(mode_->sync))), 2);
    const int w = std::max(static_cast<int>(std::nearbyint(ms(3.5))), 2);
    const double exact = start + ms(mode_->sync_at) - base_;
    const int a = static_cast<int>(std::floor(exact)) - w;
    if (a < 0 || a + n + 2 * w + 1 > static_cast<int>(f_.size())) return false;
    std::vector<int> low(n + 2 * w + 1, 0);
    for (int i = 0; i < n + 2 * w; ++i) {
        const double value = f_[a + i] - freq_offset_hz_;
        low[i + 1] = low[i] + (value > 1050.0 && value < 1350.0);
    }
    std::vector<int> score(2 * w + 1);
    int peak = 0;
    for (int i = 0; i <= 2 * w; ++i) {
        score[i] = low[i + n] - low[i];
        peak = std::max(peak, score[i]);
    }
    if (peak < 0.6 * n) return false;
    double best = 0.0;
    int count = 0;
    for (int i = 0; i <= 2 * w; ++i) {
        if (score[i] >= peak - 1) {
            best += i;
            ++count;
        }
    }
    gap = a + best / count - exact;
    return true;
}

void SSTVDecoder::push(const std::vector<std::array<uint8_t, 3>>& row) {
    ++lines_;
    rows_.push_back(row);
}

void SSTVDecoder::decode_lines() {
    if (!mode_) return;
    const double period = ms(mode_->period);
    const double max_drift = ms(0.8);
    while (line_ < mode_->lines) {
        double start = t0_ + line_ * period;
        if (start + period + ms(5.0) > base_ + static_cast<double>(f_.size())) return;
        double gap = 0.0;
        if (has_resync(start, gap)) {
            ++sync_hits_;
            missed_sync_ = 0;
            if (line_ == 0) {
                t0_ += gap;
            } else {
                drift_ = std::max(-max_drift, std::min(max_drift, drift_ + 0.05 * gap));
                t0_ += 0.3 * gap + drift_;
            }
        } else {
            ++missed_sync_;
            if (line_ > 0) t0_ += drift_;
            if (sync_hits_ >= 3 && missed_sync_ >= 30) {
                if (emit_) {
                    char text[140];
                    std::snprintf(text, sizeof(text), "[SSTV : signal perdu a la ligne %d / %d]\n", line_, mode_->lines);
                    emit_(text);
                }
                ++finished_;
                scan_from_ = static_cast<int64_t>(start);
                mode_ = nullptr;
                return;
            }
        }
        start = t0_ + line_ * period;
        std::vector<std::vector<uint8_t>> scans;
        std::vector<std::string> names;
        for (const auto& scan : mode_->scans) {
            const int count = mode_->kind.rfind("robot", 0) == 0 && scan.name.rfind("c", 0) == 0
                                  ? mode_->width / 2 : mode_->width;
            scans.push_back(pixels(start + ms(scan.at), ms(scan.duration), count));
            names.push_back(scan.name);
        }
        auto scan = [&](const std::string& name) -> const std::vector<uint8_t>& {
            for (size_t i = 0; i < names.size(); ++i) if (names[i] == name) return scans[i];
            static const std::vector<uint8_t> empty;
            return empty;
        };
        auto convert = [&](const std::vector<uint8_t>& y, const std::vector<uint8_t>& cr,
                           const std::vector<uint8_t>& cb) {
            std::vector<double> yd(y.begin(), y.end()), crd(cr.begin(), cr.end()), cbd(cb.begin(), cb.end());
            return ycc_to_rgb(yd, crd, cbd);
        };
        if (mode_->kind == "rgb") {
            const auto& r = scan("r");
            const auto& g = scan("g");
            const auto& b = scan("b");
            std::vector<std::array<uint8_t, 3>> row(r.size());
            for (size_t i = 0; i < row.size(); ++i) row[i] = {r[i], g[i], b[i]};
            push(row);
        } else if (mode_->kind == "pd") {
            push(convert(scan("y1"), scan("cr"), scan("cb")));
            push(convert(scan("y2"), scan("cr"), scan("cb")));
        } else if (mode_->kind == "robot72") {
            std::vector<uint8_t> cr, cb;
            for (uint8_t value : scan("cr")) {
                cr.push_back(value);
                cr.push_back(value);
            }
            for (uint8_t value : scan("cb")) {
                cb.push_back(value);
                cb.push_back(value);
            }
            push(convert(scan("y"), cr, cb));
        } else {
            const int sep_a = std::max(static_cast<int>(start + ms(100.5)) - static_cast<int>(base_), 0);
            const int sep_b = std::min(static_cast<int>(start + ms(104.0)) - static_cast<int>(base_),
                                       static_cast<int>(f_.size()));
            bool is_cb = line_ % 2 == 1;
            if (sep_b > sep_a) {
                const double sep_hz = median(std::vector<double>(f_.begin() + sep_a, f_.begin() + sep_b)) - freq_offset_hz_;
                if (std::abs(sep_hz - 1900.0) > 150.0) is_cb = sep_hz > 1900.0;
            }
            std::vector<uint8_t> chroma;
            for (uint8_t value : scan("c")) {
                chroma.push_back(value);
                chroma.push_back(value);
            }
            if (!is_cb) {
                chroma_y_ = scan("y");
                chroma_c_ = chroma;
                have_chroma_ = true;
            } else if (have_chroma_) {
                push(convert(chroma_y_, chroma_c_, chroma));
                push(convert(scan("y"), chroma_c_, chroma));
                have_chroma_ = false;
            }
        }
        ++line_;
    }
    if (emit_) emit_("[SSTV : image terminée]\n");
    ++finished_;
    scan_from_ = static_cast<int64_t>(t0_ + mode_->lines * period);
    mode_ = nullptr;
}

std::vector<std::vector<std::array<uint8_t, 3>>> SSTVDecoder::take_rows() {
    std::vector<std::vector<std::array<uint8_t, 3>>> out;
    while (!rows_.empty()) {
        out.push_back(std::move(rows_.front()));
        rows_.pop_front();
    }
    return out;
}

HellDecoder::HellDecoder(double fs, double center, std::function<void(const std::string&)> emit)
    : emit_(std::move(emit)), fs_(fs), decim_(std::max(static_cast<int>(std::nearbyint(fs / 500.0)), 1)),
      fs_out_(fs / decim_), center_(center) {
    const auto taps = lowpass_taps(260.0, fs, taps_for_transition(fs, 200.0));
    taps_.assign(taps.begin(), taps.end());
    hist_.assign(taps_.size() - 1, {0.0, 0.0});
    step_ = fs_out_ / (17.5 * 14.0);
}

std::vector<std::complex<double>> HellDecoder::baseband(const std::vector<float>& audio) {
    std::vector<std::complex<double>> input;
    input.reserve(hist_.size() + audio.size());
    input.insert(input.end(), hist_.begin(), hist_.end());
    const double w = 2.0 * M_PI * center_ / fs_;
    for (size_t i = 0; i < audio.size(); ++i) {
        const double phase = -(phi_ + w * i);
        input.emplace_back(audio[i] * std::cos(phase), audio[i] * std::sin(phase));
    }
    phi_ = std::fmod(phi_ + w * audio.size(), 2.0 * M_PI);
    if (phi_ < 0) phi_ += 2.0 * M_PI;
    const size_t length = taps_.size();
    std::vector<std::complex<double>> filtered(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
        std::complex<double> sum(0.0, 0.0);
        for (size_t k = 0; k < length; ++k) sum += input[i + k] * static_cast<double>(taps_[length - 1 - k]);
        filtered[i] = sum;
    }
    hist_.assign(input.end() - static_cast<std::ptrdiff_t>(length - 1), input.end());
    std::vector<std::complex<double>> out;
    for (int i = phase_; i < static_cast<int>(filtered.size()); i += decim_) out.push_back(filtered[i]);
    phase_ = (phase_ - static_cast<int>(filtered.size())) % decim_;
    if (phase_ < 0) phase_ += decim_;
    return out;
}

void HellDecoder::process(const std::vector<float>& audio) {
    const auto z = baseband(audio);
    if (z.empty()) return;
    std::vector<double> envelope(z.size());
    for (size_t i = 0; i < z.size(); ++i) {
        envelope[i] = std::abs(z[i]);
        if (i % 5 == 0) append_history(history_, 20.0 * std::log10(envelope[i] + 1e-12));
    }
    std::vector<double> buf = tail_;
    buf.insert(buf.end(), envelope.begin(), envelope.end());
    const int last = static_cast<int>(buf.size()) - 1;
    const int n = last >= pos_ ? static_cast<int>(std::floor((last - pos_) / step_)) + 1 : 0;
    if (n > 0) {
        double x = pos_;
        for (int i = 0; i < n; ++i, x += step_) pending_.push_back(interpolate(buf, x));
        pos_ = x - step_ + step_;
    }
    pos_ -= static_cast<double>(buf.size()) - 1.0;
    tail_.assign(1, buf.back());
    while (pending_.size() >= 14) {
        std::vector<double> column(pending_.begin(), pending_.begin() + 14);
        pending_.erase(pending_.begin(), pending_.begin() + 14);
        level_ = std::max(0.995 * level_, *std::max_element(column.begin(), column.end()));
        for (double& value : column) value = clamp01(value / level_);
        columns_.push_back(std::move(column));
        if (columns_.size() > 420) columns_.pop_front();
        ++count_;
    }
}

std::vector<std::vector<uint8_t>> HellDecoder::tape() const {
    std::vector<std::vector<uint8_t>> strip(84, std::vector<uint8_t>(420, 255));
    const int columns = static_cast<int>(columns_.size());
    for (int row = 0; row < 28; ++row) {
        for (int col = 0; col < columns; ++col) {
            const auto& values = columns_[col];
            const double value = 1.0 - values[13 - (row % 14)];
            const uint8_t pixel = static_cast<uint8_t>(std::nearbyint(clamp01(value) * 255.0));
            for (int zoom = 0; zoom < 3; ++zoom) strip[row * 3 + zoom][col] = pixel;
        }
    }
    return strip;
}

std::string HellDecoder::status() const {
    char text[180];
    std::snprintf(text, sizeof(text),
                  "Hellschreiber : %d colonnes reçues — le texte se lit sur la bande, sous la cascade", count_);
    return text;
}

}  // namespace sdr_dsp
