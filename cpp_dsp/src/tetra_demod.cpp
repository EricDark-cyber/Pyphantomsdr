#include "tetra_demod.h"

#include <cmath>
#include <algorithm>
#include <cstring>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {

// Training sequences from EN 300 392
const std::vector<int8_t> TetraDemod::TRAIN_NORMAL_1 = {
    1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0
};
const std::vector<int8_t> TetraDemod::TRAIN_NORMAL_2 = {
    0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1
};
const std::vector<int8_t> TetraDemod::TRAIN_SYNC = {
    1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0,
    0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1
};

// π/4-DQPSK phase steps
const std::array<double, 4> TetraDemod::STEPS_ = {
    M_PI / 4, 3 * M_PI / 4, -3 * M_PI / 4, -M_PI / 4
};

// Bit mapping: 00->+45, 01->+135, 11->-135, 10->-45
const std::array<std::array<int8_t, 2>, 4> TetraDemod::BITS_ = {{
    {{0, 0}}, {{0, 1}}, {{1, 1}}, {{1, 0}}
}};

double TetraDemod::wrap(double a) {
    while (a > M_PI) a -= 2 * M_PI;
    while (a < -M_PI) a += 2 * M_PI;
    return a;
}

TetraDemod::TetraDemod(double fs, BitsCallback bits_cb, StatusCallback status_cb)
    : fs_(fs), sps_(fs / BAUD), bits_cb_(bits_cb), status_cb_(status_cb),
      sym_pos_(0), have_prev_(false), cfo_phase_(0.0), freq_error_hz_(0.0),
      quality_(0.0), next_train_(-1), slot_phase_(0), locked_(false), burst_count_(0) {
    y_.reserve(static_cast<size_t>(fs_ * 30));  // 30 seconds buffer
    p4_buffer_.reserve(20000);
    residuals_.reserve(20000);
    all_bits_.reserve(600000);
}

void TetraDemod::reset() {
    y_.clear();
    sym_pos_ = 0;
    have_prev_ = false;
    p4_buffer_.clear();
    residuals_.clear();
    all_bits_.clear();
    next_train_ = -1;
    locked_ = false;
    burst_count_ = 0;
    cfo_phase_ = 0.0;
    freq_error_hz_ = 0.0;
    quality_ = 0.0;
}

void TetraDemod::process(const std::vector<std::complex<float>>& z) {
    if (z.empty()) return;

    // Append to buffer (with wraparound if too large)
    size_t max_len = static_cast<size_t>(fs_ * 30);
    if (y_.size() + z.size() > max_len) {
        size_t drop = y_.size() + z.size() - max_len;
        y_.erase(y_.begin(), y_.begin() + drop);
        if (sym_pos_ > drop) sym_pos_ -= drop;
        else sym_pos_ = 0;
    }
    y_.insert(y_.end(), z.begin(), z.end());

    demod();
    scan_bursts();
}

void TetraDemod::demod() {
    size_t n = y_.size();
    if (n < sps_ * 700) return;  // need enough samples

    // Search timing if not locked
    if (sym_pos_ == 0 && !have_prev_) {
        double phi = search_timing();
        if (phi < 0) return;  // timing not found
        sym_pos_ = static_cast<size_t>(phi);
    }

    std::vector<int8_t> new_bits;
    new_bits.reserve(1000);

    while (sym_pos_ + sps_ <= n) {
        size_t i = static_cast<size_t>(std::round(sym_pos_));
        if (i >= n) i = n - 1;
        std::complex<float> smp = y_[i];

        if (have_prev_) {
            std::complex<float> dc = smp * std::conj(prev_sample_);
            double d_raw = std::arg(dc);
            double d = wrap(d_raw - cfo_phase_);

            // Find closest phase step
            int k = 0;
            double best_err = 1e9;
            for (int j = 0; j < 4; ++j) {
                double err = std::abs(wrap(d - STEPS_[j]));
                if (err < best_err) {
                    best_err = err;
                    k = j;
                }
            }

            double res = wrap(d - STEPS_[k]);
            residuals_.push_back(res);
            if (residuals_.size() > 20000) residuals_.erase(residuals_.begin());

            new_bits.push_back(BITS_[k][0]);
            new_bits.push_back(BITS_[k][1]);

            // 4th power for CFO tracking
            std::complex<double> dc_d(dc.real(), dc.imag());
            std::complex<double> p4 = dc_d * dc_d * dc_d * dc_d;
            p4_buffer_.push_back(p4);
            if (p4_buffer_.size() > 20000) p4_buffer_.erase(p4_buffer_.begin());
        }

        prev_sample_ = smp;
        have_prev_ = true;
        sym_pos_ += static_cast<size_t>(sps_);
    }

    // Update CFO estimate
    if (p4_buffer_.size() > 200) {
        std::complex<double> p4_mean(0, 0);
        size_t start = p4_buffer_.size() > 20000 ? p4_buffer_.size() - 20000 : 0;
        for (size_t i = start; i < p4_buffer_.size(); ++i) {
            p4_mean += p4_buffer_[i];
        }
        p4_mean /= static_cast<double>(p4_buffer_.size() - start);

        double target = wrap(std::arg(p4_mean) - M_PI) / 4.0;
        cfo_phase_ = wrap(cfo_phase_ + 0.5 * wrap(target - cfo_phase_));
        freq_error_hz_ = cfo_phase_ / (2 * M_PI) * BAUD;
    }

    // Update quality
    if (residuals_.size() > 200) {
        double sum_abs = 0.0;
        size_t start = residuals_.size() > 20000 ? residuals_.size() - 20000 : 0;
        for (size_t i = start; i < residuals_.size(); ++i) {
            sum_abs += std::abs(residuals_[i]);
        }
        double mean_abs = sum_abs / (residuals_.size() - start);
        quality_ = std::max(0.0, std::min(1.0, 1.0 - mean_abs / (M_PI / 4)));
    }

    // Send bits
    if (!new_bits.empty() && bits_cb_) {
        all_bits_.insert(all_bits_.end(), new_bits.begin(), new_bits.end());
        if (all_bits_.size() > 600000) {
            size_t drop = all_bits_.size() - 600000;
            all_bits_.erase(all_bits_.begin(), all_bits_.begin() + drop);
            if (next_train_ > static_cast<int>(drop)) next_train_ -= drop;
            else next_train_ = 0;
        }
        bits_cb_(new_bits);
    }
}

double TetraDemod::search_timing() {
    size_t n = y_.size();
    int nsym = static_cast<int>((n - sps_) / sps_);
    if (nsym < 700) return -1.0;
    nsym = std::min(nsym, 4000);

    auto metric = [&](double phi) -> double {
        std::vector<std::complex<float>> samples(nsym);
        for (int i = 0; i < nsym; ++i) {
            size_t idx = static_cast<size_t>(std::round(phi + sps_ * i));
            if (idx >= n) idx = n - 1;
            samples[i] = y_[idx];
        }

        double sum_err = 0.0;
        int count = 0;
        for (int i = 1; i < nsym; ++i) {
            std::complex<float> dc = samples[i] * std::conj(samples[i - 1]);
            double d = std::arg(dc);
            double best_err = 1e9;
            for (int j = 0; j < 4; ++j) {
                double err = std::abs(wrap(d - STEPS_[j]));
                if (err < best_err) best_err = err;
            }
            sum_err += best_err;
            ++count;
        }
        return sum_err / count;
    };

    // Coarse search: 48 phases
    double best_phi = 0.0;
    double best_val = 1e9;
    for (int k = 0; k < 48; ++k) {
        double phi = k * sps_ / 48.0;
        double v = metric(phi);
        if (v < best_val) {
            best_val = v;
            best_phi = phi;
        }
    }

    // Fine search: ±6 steps of sps/96
    for (int k = -6; k <= 6; ++k) {
        double phi = std::fmod(best_phi + k * sps_ / 96.0, sps_);
        if (phi < 0) phi += sps_;
        double v = metric(phi);
        if (v < best_val) {
            best_val = v;
            best_phi = phi;
        }
    }

    // Verify with training sequence correlation
    // (simplified: check if phase error is low enough)
    if (best_val > 0.5) return -1.0;  // too much error, not a TETRA signal

    return best_phi;
}

int TetraDemod::find_train(size_t start, size_t end) const {
    start = std::max<size_t>(0, start);
    end = std::min(end, all_bits_.size());
    if (end - start < 38) return -1;

    const std::vector<int8_t>* trains[3] = {
        &TRAIN_SYNC, &TRAIN_NORMAL_1, &TRAIN_NORMAL_2
    };

    for (const auto* tr : trains) {
        size_t L = tr->size();
        if (end - start < L) continue;

        for (size_t i = start; i + L <= end; ++i) {
            int matches = 0;
            for (size_t j = 0; j < L; ++j) {
                if (all_bits_[i + j] == (*tr)[j]) ++matches;
            }
            if (matches >= static_cast<int>(L) - 1) {
                return static_cast<int>(i);
            }
        }
    }
    return -1;
}

void TetraDemod::scan_bursts() {
    size_t n = all_bits_.size();
    if (n < 300) return;

    if (next_train_ < 0) {
        // Find first training sequence
        const std::vector<int8_t>* trains[3] = {
            &TRAIN_SYNC, &TRAIN_NORMAL_1, &TRAIN_NORMAL_2
        };
        for (const auto* tr : trains) {
            size_t L = tr->size();
            if (n < L) continue;
            for (size_t i = 0; i + L <= n; ++i) {
                int matches = 0;
                for (size_t j = 0; j < L; ++j) {
                    if (all_bits_[i + j] == (*tr)[j]) ++matches;
                }
                if (matches >= static_cast<int>(L) - 1) {
                    next_train_ = static_cast<int>(i);
                    slot_phase_ = next_train_ % BURST_BITS;
                    break;
                }
            }
            if (next_train_ >= 0) break;
        }
        if (next_train_ < 0) return;
    }

    while (next_train_ >= 0 && static_cast<size_t>(next_train_) + 38 <= n) {
        size_t p = next_train_;

        // Check sync training (38 bits)
        int msync = 0;
        for (int j = 0; j < 38 && p + j < n; ++j) {
            if (all_bits_[p + j] == TRAIN_SYNC[j]) ++msync;
        }

        std::string kind;
        if (msync >= 36) {
            kind = "synchro";
        } else {
            // Check normal training (22 bits)
            int m1 = 0, m2 = 0;
            for (int j = 0; j < 22 && p + j < n; ++j) {
                if (all_bits_[p + j] == TRAIN_NORMAL_1[j]) ++m1;
                if (all_bits_[p + j] == TRAIN_NORMAL_2[j]) ++m2;
            }
            if (m1 >= 21 && m1 >= m2) kind = "normale 1";
            else if (m2 >= 21) kind = "normale 2";
        }

        if (!kind.empty()) {
            ++burst_count_;
            if (!locked_ && burst_count_ >= 3) {
                locked_ = true;
                emit_status("Porteuse TETRA verrouillée (" +
                           std::to_string(burst_count_) + " salves)");
            }
        } else {
            // Try to resync
            int nxt = find_train(p + 1, std::min(n, p + 2 * BURST_BITS));
            if (nxt >= 0) {
                next_train_ = nxt;
                continue;
            }
        }

        next_train_ = static_cast<int>(p) + BURST_BITS;
    }
}

void TetraDemod::emit_status(const std::string& msg) {
    if (status_cb_) status_cb_(msg);
}

std::string TetraDemod::status() const {
    if (!locked_) return "Pas de porteuse TETRA";
    return "Porteuse TETRA verrouillée : " +
           std::to_string(burst_count_) + " salves, qualité " +
           std::to_string(static_cast<int>(100 * quality_)) + "%, erreur de fréquence " +
           std::to_string(static_cast<int>(freq_error_hz_)) + " Hz";
}

std::vector<int8_t> TetraDemod::get_last_burst() const {
    if (all_bits_.size() < BURST_BITS) return {};
    return std::vector<int8_t>(all_bits_.end() - BURST_BITS, all_bits_.end());
}

}  // namespace sdr_dsp
