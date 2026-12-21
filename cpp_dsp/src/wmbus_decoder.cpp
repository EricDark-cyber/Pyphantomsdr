#include "wmbus_decoder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

constexpr double FS2_TARGET = 500e3;
constexpr double PASS_HZ = 150e3;
constexpr double SQUELCH_DB = 6.0;
constexpr double MIN_S = 1.2e-3;
constexpr double MAX_S = 45e-3;
constexpr double GAP_S = 0.15e-3;
constexpr double ALPHA = 0.25;
constexpr double BETA_EXACT = 0.001;
constexpr double BETA_LOOSE = 0.012;
constexpr int HEAD_CHIPS = 420;
constexpr std::array<uint8_t, 10> SYNC = {0, 0, 0, 0, 1, 1, 1, 1, 0, 1};
constexpr uint16_t C1_A = 0x54CD;
constexpr uint16_t C1_B = 0x543D;

int decimation(double fs) {
    return std::max(static_cast<int>(fs / (0.96 * FS2_TARGET)), 1);
}

double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    double pos = (values.size() - 1) * q / 100.0;
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = std::min(lo + 1, values.size() - 1);
    double frac = pos - lo;
    return values[lo] + frac * (values[hi] - values[lo]);
}

double median(std::vector<double> values) {
    return percentile(std::move(values), 50.0);
}

template <typename T>
std::vector<T> moving_average(const std::vector<T>& x, int n) {
    if (n <= 1) return x;
    std::vector<T> c(x.size() + 1, T(0));
    for (size_t i = 0; i < x.size(); ++i) c[i + 1] = c[i] + x[i];
    std::vector<T> y;
    for (size_t i = 0; i + n <= x.size(); ++i) y.push_back((c[i + n] - c[i]) / static_cast<T>(n));
    if (y.empty()) return {};
    int left = (n - 1) / 2;
    std::vector<T> out;
    out.reserve(x.size());
    out.insert(out.end(), left, y.front());
    out.insert(out.end(), y.begin(), y.end());
    out.insert(out.end(), n - 1 - left, y.back());
    return out;
}

double interp(double x, const std::vector<double>& xs, const std::vector<double>& ys) {
    if (xs.empty()) return 0.0;
    if (x <= xs.front()) return ys.front();
    if (x >= xs.back()) return ys.back();
    auto it = std::lower_bound(xs.begin(), xs.end(), x);
    size_t hi = static_cast<size_t>(it - xs.begin());
    size_t lo = hi - 1;
    double frac = (x - xs[lo]) / (xs[hi] - xs[lo]);
    return ys[lo] + frac * (ys[hi] - ys[lo]);
}

std::array<uint8_t, 2> crc_bytes(const std::vector<uint8_t>& data) {
    uint16_t crc = wmbus_crc16(data);
    return {static_cast<uint8_t>(crc >> 8), static_cast<uint8_t>(crc & 0xFF)};
}

}  // namespace

WMBusDecoder::WMBusDecoder(double fs, double center_hz,
                           std::function<bool(const std::vector<uint8_t>&)> accept,
                           std::function<void(const WMBusMessage&)> emit,
                           std::function<bool(const std::vector<uint8_t>&)> confirm,
                           double channel_hz)
    : fs_(fs), D_(decimation(fs)), fs2_(fs / D_), offset_hz_(channel_hz - center_hz),
      ddc_(fs, D_, PASS_HZ), spc_(fs2_ / CHIP_RATE),
      win_(std::max(static_cast<int>(std::nearbyint(fs2_ * 80e-6)), 4)),
      pad_(static_cast<int>(std::nearbyint(12 * spc_))), chunk_(static_cast<int>(fs2_ * 8e-3)),
      accept_(std::move(accept)), emit_(std::move(emit)), confirm_(std::move(confirm)) {
    if (fs2_ < 380e3) throw std::invalid_argument("débit I/Q trop faible pour le wireless M-Bus : il faut au moins 400 kHz");
    if (std::abs(offset_hz_) + PASS_HZ > fs / 2) {
        char text[256];
        std::snprintf(text, sizeof(text), "%.3f MHz n'est pas dans la bande reçue : accorder le récepteur dessus", channel_hz / 1e6);
        throw std::invalid_argument(text);
    }
    ddc_.set_offset(offset_hz_);
}

void WMBusDecoder::process(const std::vector<std::complex<float>>& iq) {
    auto z = ddc_.process(iq);
    if (z.empty()) return;
    buf_.insert(buf_.end(), z.begin(), z.end());
    fresh_ += static_cast<int>(z.size());
    if (fresh_ >= chunk_) scan(false);
}

void WMBusDecoder::flush() {
    scan(true);
}

WMBusDecoder::~WMBusDecoder() {
    stop();
}

void WMBusDecoder::start() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (worker_.joinable()) return;
    stop_ = false;
    worker_ = std::thread(&WMBusDecoder::worker_loop, this);
}

void WMBusDecoder::feed(const std::vector<std::complex<float>>& iq) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (!worker_.joinable()) return;
    if (feed_queue_.size() >= 48) {
        ++dropped_;
        return;
    }
    feed_queue_.push(iq);
    queue_cv_.notify_one();
}

void WMBusDecoder::wait(double timeout_s) {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    queue_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s),
                       [&] { return feed_queue_.empty() && !active_; });
}

void WMBusDecoder::stop() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        stop_ = true;
    }
    queue_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void WMBusDecoder::worker_loop() {
    while (true) {
        std::vector<std::complex<float>> iq;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [&] { return stop_ || !feed_queue_.empty(); });
            if (stop_ && feed_queue_.empty()) return;
            iq = std::move(feed_queue_.front());
            feed_queue_.pop();
            active_ = true;
        }
        try {
            process(iq);
        } catch (...) {
            ++unreadable_;
            base_ += static_cast<int64_t>(buf_.size());
            buf_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            active_ = false;
        }
        queue_cv_.notify_all();
    }
}

std::vector<WMBusMessage> WMBusDecoder::take() {
    std::vector<WMBusMessage> out(messages_.begin(), messages_.end());
    messages_.clear();
    return out;
}

std::string WMBusDecoder::status() const {
    char buffer[160]{};
    std::snprintf(buffer, sizeof(buffer), "%d trame(s) lue(s), %d abîmée(s), %d d'autres émetteurs ignorée(s)",
                  count_, damaged_, others_);
    return buffer;
}

void WMBusDecoder::scan(bool final) {
    int W = win_;
    int pad = pad_;
    int fresh = fresh_;
    fresh_ = 0;
    if (static_cast<int>(buf_.size()) < W + 2 * pad) return;
    std::vector<double> p(buf_.size());
    for (size_t i = 0; i < buf_.size(); ++i) p[i] = std::norm(buf_[i]);
    std::vector<double> c(p.size() + 1, 0.0);
    for (size_t i = 0; i < p.size(); ++i) c[i + 1] = c[i] + p[i];
    std::vector<double> ps;
    for (size_t i = 0; i + W <= p.size(); ++i) ps.push_back((c[i + W] - c[i]) / W);
    if (fresh > W && !ps.empty()) {
        size_t start = ps.size() > static_cast<size_t>(fresh) ? ps.size() - fresh : 0;
        std::vector<double> tail(ps.begin() + start, ps.end());
        double quiet = percentile(tail, 10.0);
        if (quiet > 1e-14) {
            floors_.push_back(quiet);
            if (floors_.size() > 96) floors_.pop_front();
        }
    }
    floor_ = floors_.empty() ? 1e-20 : *std::min_element(floors_.begin(), floors_.end());
    std::vector<uint8_t> on(ps.size());
    double threshold = *floor_ * std::pow(10.0, SQUELCH_DB / 10.0);
    for (size_t i = 0; i < ps.size(); ++i) on[i] = ps[i] > threshold;
    std::vector<int> edges;
    for (size_t i = 1; i < on.size(); ++i) {
        if (on[i] != on[i - 1]) edges.push_back(static_cast<int>(i));
    }
    if (!on.empty() && on.front()) edges.insert(edges.begin(), 0);
    if (!on.empty() && on.back()) edges.push_back(static_cast<int>(on.size()));
    std::vector<std::pair<int, int>> runs;
    for (size_t i = 0; i + 1 < edges.size(); i += 2) runs.push_back({edges[i], edges[i + 1]});
    int gap = static_cast<int>(GAP_S * fs2_);
    std::vector<std::pair<int, int>> merged;
    for (auto run : runs) {
        if (!merged.empty() && run.first - merged.back().second < gap) {
            merged.back().second = run.second;
        } else {
            merged.push_back(run);
        }
    }
    long long keep = static_cast<long long>(buf_.size()) - W - pad;
    int n_min = static_cast<int>(MIN_S * fs2_);
    int n_max = static_cast<int>(MAX_S * fs2_);
    for (auto [a, b] : merged) {
        bool ended = b < static_cast<int>(on.size()) - gap || final;
        if (!ended) {
            if (b - a > 2 * n_max) {
                skip_ = true;
                keep = std::min(keep, static_cast<long long>(on.size()) - gap - pad);
            } else {
                keep = std::min(keep, static_cast<long long>(a) - pad);
            }
            break;
        }
        if (skip_) {
            skip_ = false;
            continue;
        }
        if (a == 0 && base_ > 0) continue;
        if (n_min <= b - a && b - a <= n_max) {
            int lo = std::max(a - pad, 0);
            int hi = std::min(b + W + pad, static_cast<int>(buf_.size()));
            std::vector<std::complex<float>> segment(buf_.begin() + lo, buf_.begin() + hi);
            double power = 0.0;
            if (b > a + W) {
                double sum = 0.0;
                for (int i = a + W; i < b; ++i) sum += p[i];
                power = sum / (b - a - W);
            }
            try {
                burst(segment, base_ + lo, power);
            } catch (...) {
                ++unreadable_;
            }
        }
    }
    keep = std::max(std::min(keep, static_cast<long long>(buf_.size())), 0LL);
    buf_.erase(buf_.begin(), buf_.begin() + keep);
    base_ += keep;
}

void WMBusDecoder::burst(const std::vector<std::complex<float>>& z, int64_t start, double power) {
    ++bursts_;
    if (z.size() < 2) {
        ++unreadable_;
        return;
    }
    std::vector<std::complex<double>> turn(z.size() - 1);
    for (size_t i = 0; i + 1 < z.size(); ++i) turn[i] = z[i + 1] * std::conj(z[i]);
    auto averaged = moving_average(turn, std::max(static_cast<int>(spc_), 1));
    std::vector<double> x(averaged.size());
    for (size_t i = 0; i < averaged.size(); ++i) x[i] = std::arg(averaged[i]) * fs2_ / (2.0 * M_PI);
    std::vector<double> magnitudes;
    magnitudes.reserve(z.size());
    for (const auto& v : z) magnitudes.push_back(std::abs(v));
    auto amp = moving_average(magnitudes, std::max(static_cast<int>(3 * spc_), 2));
    if (amp.empty() || x.empty()) {
        ++unreadable_;
        return;
    }
    size_t q0 = amp.size() / 4;
    size_t q1 = std::min(amp.size(), 3 * amp.size() / 4);
    double med = median(std::vector<double>(amp.begin() + q0, amp.begin() + q1));
    std::vector<uint8_t> strong(amp.size());
    for (size_t i = 0; i < amp.size(); ++i) strong[i] = amp[i] > 0.5 * med;
    std::vector<int> edges;
    for (size_t i = 1; i < strong.size(); ++i) {
        if (strong[i] != strong[i - 1]) edges.push_back(static_cast<int>(i));
    }
    if (strong.front()) edges.insert(edges.begin(), 0);
    if (strong.back()) edges.push_back(static_cast<int>(strong.size()));
    std::vector<std::pair<int, int>> runs;
    for (size_t i = 0; i + 1 < edges.size(); i += 2) runs.push_back({edges[i], edges[i + 1]});
    if (runs.empty()) {
        ++unreadable_;
        return;
    }
    auto best_run = *std::max_element(runs.begin(), runs.end(), [](const auto& a, const auto& b) {
        return a.second - a.first < b.second - b.first;
    });
    int i0 = best_run.first;
    int i1 = std::min(best_run.second, static_cast<int>(x.size()) - 1);
    if (i1 - i0 < 60 * spc_) {
        ++unreadable_;
        return;
    }
    double level_db = 10.0 * std::log10(std::max(power, 1e-20));
    double snr_db = 10.0 * std::log10(std::max(power / floor_.value_or(1e-20) - 1.0, 1e-3));
    burst_level_db_ = level_db;
    burst_snr_db_ = snr_db;
    burst_time_s_ = start / fs2_;
    int pre_start = std::min(i0 + static_cast<int>(3 * spc_), static_cast<int>(x.size()));
    int pre_end = std::min(i0 + static_cast<int>(33 * spc_), static_cast<int>(x.size()));
    std::vector<double> pre;
    if (pre_end > pre_start) pre.assign(x.begin() + pre_start, x.begin() + pre_end);
    std::vector<double> segment;
    if (i1 > i0) segment.assign(x.begin() + i0, x.begin() + i1);
    std::vector<double> tries = {median(pre), 0.5 * (percentile(segment, 5.0) + percentile(segment, 95.0))};
    std::optional<DemodResult> result;
    double dc_used = 0.0;
    for (double dc : tries) {
        std::vector<double> centred = x;
        for (double& v : centred) v -= dc;
        result = demodulate(centred, i0, i1);
        if (result) {
            dc_used = dc;
            break;
        }
    }
    if (!result) {
        ++unreadable_;
        return;
    }
    if (result->other) {
        ++others_;
        return;
    }
    dc_used += result->middle;
    StrippedFrame stripped = result->format == "A" ? wmbus_strip_crc_a(result->raw)
                                                    : wmbus_strip_crc_b(result->raw);
    if (stripped.ok && confirm_ && !confirm_(stripped.frame)) {
        ++others_;
        return;
    }
    WMBusMessage msg;
    msg.mode = result->mode;
    msg.format = result->format;
    msg.frame = stripped.frame;
    msg.crc_ok = stripped.ok;
    msg.level_db = std::round(level_db * 10.0) / 10.0;
    msg.snr_db = std::round(snr_db * 10.0) / 10.0;
    msg.offset_hz = static_cast<int>(std::nearbyint(dc_used));
    msg.deviation_hz = static_cast<int>(std::nearbyint(result->level));
    msg.chip_rate = static_cast<int>(std::nearbyint(fs2_ / result->T));
    msg.inverted = result->inverted;
    msg.time_s = start * D_ / fs_;
    if (stripped.ok) {
        ++count_;
    } else {
        ++damaged_;
    }
    if (emit_) {
        emit_(msg);
    } else {
        messages_.push_back(msg);
        if (messages_.size() > 100) messages_.pop_front();
    }
}

std::optional<WMBusDecoder::DemodResult> WMBusDecoder::demodulate(const std::vector<double>& x, int i0, int i1) {
    std::vector<uint8_t> signs(x.size());
    for (size_t i = 0; i < x.size(); ++i) signs[i] = x[i] > 0;
    std::vector<int> idx;
    for (int i = std::max(i0, 0); i < std::min(i1, static_cast<int>(x.size()) - 1); ++i) {
        if (signs[i + 1] != signs[i]) idx.push_back(i);
    }
    if (idx.size() < 40) return std::nullopt;
    std::vector<double> tc;
    tc.reserve(idx.size());
    for (int i : idx) tc.push_back(i + x[i] / (x[i] - x[i + 1]));
    int width = static_cast<int>(30 * spc_);
    if (width <= 0) return std::nullopt;
    std::vector<double> cand(57);
    for (int j = 0; j < 57; ++j) cand[j] = spc_ * (0.86 + 0.28 * j / 56.0);
    struct Best {
        double purity = -1.0;
        int n0 = 0;
        int k = 0;
        std::vector<double> score;
    };
    std::optional<Best> best;
    int step = std::max(static_cast<int>(8 * spc_), 1);
    int stop = std::min(i0 + static_cast<int>(90 * spc_), i1 - width);
    for (int n0 = i0; n0 < stop; n0 += step) {
        if (n0 + width > static_cast<int>(x.size())) break;
        std::vector<double> pre(x.begin() + n0, x.begin() + n0 + width);
        double dot = 0.0;
        for (double v : pre) dot += v * v;
        Best current;
        current.n0 = n0;
        current.score.resize(57);
        for (int j = 0; j < 57; ++j) {
            std::complex<double> sum(0.0, 0.0);
            for (int n = 0; n < width; ++n) {
                double phase = -M_PI * n / cand[j];
                sum += pre[n] * std::complex<double>(std::cos(phase), std::sin(phase));
            }
            current.score[j] = std::abs(sum);
        }
        int k = static_cast<int>(std::max_element(current.score.begin(), current.score.end()) - current.score.begin());
        current.k = k;
        current.purity = current.score[k] * current.score[k] * 2.0 / (width * dot + 1e-30);
        if (!best || current.purity > best->purity) best = std::move(current);
    }
    if (!best || best->purity < 0.3) return std::nullopt;
    double T0 = cand[best->k];
    if (best->k > 0 && best->k < 56) {
        double y0 = best->score[best->k - 1];
        double y1 = best->score[best->k];
        double y2 = best->score[best->k + 1];
        T0 += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (cand[1] - cand[0]);
    }
    double beta = BETA_LOOSE;
    if (std::abs(T0 - spc_) < 0.015 * spc_) {
        T0 = spc_;
        beta = BETA_EXACT;
    }
    std::complex<double> tone(0.0, 0.0);
    for (int n = 0; n < width; ++n) {
        double phase = -M_PI * n / T0;
        tone += x[best->n0 + n] * std::complex<double>(std::cos(phase), std::sin(phase));
    }
    double phase0 = -(std::arg(tone) + M_PI / 2.0) * T0 / M_PI;
    phase0 = std::fmod(phase0, T0);
    if (phase0 < 0) phase0 += T0;
    double t0 = best->n0 + phase0;
    double end = i1 + 2.5 * spc_;
    auto chips_until = [&](double t_end) {
        double T = T0;
        auto centres = clock_centres(tc, t0, T0, std::min(t_end, end), beta, T);
        std::vector<double> grid(x.size());
        for (size_t i = 0; i < x.size(); ++i) grid[i] = i;
        std::vector<double> soft;
        for (double centre : centres) {
            if (centre < static_cast<double>(x.size()) - 1) soft.push_back(interp(centre, grid, x));
        }
        return std::make_pair(soft, T);
    };
    auto [soft, T] = chips_until(t0 + HEAD_CHIPS * T0);
    auto found = wmbus_find_sync(soft);
    if (found.empty()) {
        auto retry = chips_until(t0 + 3 * HEAD_CHIPS * T0);
        soft = retry.first;
        T = retry.second;
        found = wmbus_find_sync(soft);
    }
    for (const auto& [pos, sign] : found) {
        std::vector<double> chips = soft;
        for (double& v : chips) v *= sign;
        int word = -1;
        if (chips.size() >= pos + 16) {
            word = 0;
            for (size_t i = pos; i < pos + 16; ++i) word = (word << 1) | (chips[i] > 0);
        }
        std::string mode, format;
        size_t start = 0;
        int per_byte = 0;
        if (word == C1_A) {
            mode = "C1";
            format = "A";
            start = pos + 16;
            per_byte = 8;
        } else if (word == C1_B) {
            mode = "C1";
            format = "B";
            start = pos + 16;
            per_byte = 8;
        } else {
            mode = "T1";
            format = "A";
            start = pos;
            per_byte = 12;
        }
        auto read = [&](const std::vector<double>& values, size_t at, size_t nbytes) {
            if (mode == "C1") return wmbus_read_c1(values, at, nbytes);
            return wmbus_read_t1(values, at, nbytes);
        };
        size_t n_head = format == "A" ? 12 : 10;
        if (chips.size() < start + n_head * per_byte) {
            auto retry = chips_until(t0 + (start + n_head * per_byte + 8) * T0 * 1.1);
            soft = retry.first;
            T = retry.second;
            chips = soft;
            for (double& v : chips) v *= sign;
        }
        auto first = read(chips, start, n_head);
        if (!first) continue;
        if (format == "A") {
            std::vector<uint8_t> head(first->begin(), first->begin() + 10);
            auto crc = crc_bytes(head);
            if ((*first)[10] != crc[0] || (*first)[11] != crc[1]) continue;
        }
        std::vector<uint8_t> header(first->begin(), first->begin() + 10);
        if (!accept_(header)) {
            DemodResult other;
            other.other = true;
            return other;
        }
        int total = format == "A" ? wmbus_length_a((*first)[0]) : (*first)[0] + 1;
        if (total < static_cast<int>(n_head)) continue;
        auto full = chips_until(end);
        soft = full.first;
        T = full.second;
        chips = soft;
        for (double& v : chips) v *= sign;
        auto raw = read(chips, start, total);
        if (!raw) {
            size_t available = chips.size() > start ? (chips.size() - start) / per_byte : 0;
            raw = read(chips, start, available);
            if (!raw || raw->size() < n_head) continue;
        }
        size_t data_end = std::min(soft.size(), start + static_cast<size_t>(total) * per_byte);
        std::vector<double> data;
        if (data_end > start) data.assign(soft.begin() + start, soft.begin() + data_end);
        std::vector<double> high, low;
        for (double v : data) {
            if (v > 0) high.push_back(v);
            else if (v < 0) low.push_back(v);
        }
        if (high.empty() || low.empty()) continue;
        double high_mean = std::accumulate(high.begin(), high.end(), 0.0) / high.size();
        double low_mean = std::accumulate(low.begin(), low.end(), 0.0) / low.size();
        DemodResult result;
        result.mode = mode;
        result.format = format;
        result.raw = *raw;
        result.inverted = sign < 0;
        result.T = T;
        result.level = 0.5 * (high_mean - low_mean);
        result.middle = 0.5 * (high_mean + low_mean);
        return result;
    }
    return std::nullopt;
}

std::vector<double> WMBusDecoder::clock_centres(const std::vector<double>& tc, double t0, double T0,
                                                double t_end, double beta, double& T) const {
    double t = t0;
    T = T0;
    double lo = 0.86 * spc_;
    double hi = 1.14 * spc_;
    std::vector<double> bounds = {t0};
    std::vector<int> counts;
    for (double c : tc) {
        if (c <= t) continue;
        if (c > t_end) break;
        int n = static_cast<int>((c - t) / T + 0.5);
        if (n <= 0) continue;
        double e = c - (t + n * T);
        if (std::abs(e) > 0.35 * T) continue;
        t = t + n * T + ALPHA * e;
        T = std::clamp(T + beta * e / n, lo, hi);
        bounds.push_back(t);
        counts.push_back(n);
    }
    int n = static_cast<int>((t_end - t) / T);
    if (n > 0) {
        bounds.push_back(t + n * T);
        counts.push_back(n);
    }
    if (counts.empty()) return {};
    std::vector<double> step(bounds.size() - 1);
    for (size_t i = 0; i + 1 < bounds.size(); ++i) step[i] = (bounds[i + 1] - bounds[i]) / counts[i];
    std::vector<double> centres;
    for (size_t i = 0; i < counts.size(); ++i) {
        for (int k = 0; k < counts[i]; ++k) centres.push_back(bounds[i] + (k + 0.5) * step[i]);
    }
    return centres;
}

}  // namespace sdr_dsp
