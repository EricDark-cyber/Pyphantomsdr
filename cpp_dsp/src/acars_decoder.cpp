#include "acars_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace sdr_dsp {
namespace {

constexpr uint8_t SYN = 0x16, SOH = 0x01, STX = 0x02, ETX = 0x03, ETB = 0x17;

double bessel_i0(double x) {
    double y, ans;
    if (std::abs(x) < 3.75) {
        y = x / 3.75; y *= y;
        ans = 1.0 + y * (3.5156229 + y * (3.0899424 + y * (1.2067492
             + y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))));
    } else {
        y = 3.75 / std::abs(x);
        ans = (std::exp(std::abs(x)) / std::sqrt(std::abs(x))) *
              (0.39894228 + y * (0.01328592 + y * (0.00225319
              + y * (-0.00157565 + y * (0.00916281 + y * (-0.02057706
              + y * (0.02635519 + y * (-0.01647633 + y * 0.00392377))))))));
    }
    return ans;
}

double kaiser_window(int n, int N, double beta) {
    if (N <= 1) return 1.0;
    double alpha = (N - 1) / 2.0;
    double x = (n - alpha) / alpha;
    return bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - x * x))) / bessel_i0(beta);
}

double sinc(double x) {
    if (std::abs(x) < 1e-10) return 1.0;
    return std::sin(M_PI * x) / (M_PI * x);
}

std::vector<double> lowpass_taps(double cutoff, double fs, int ntaps) {
    ntaps |= 1;
    std::vector<double> h(ntaps);
    double sum = 0.0;
    for (int i = 0; i < ntaps; ++i) {
        double n = i - (ntaps - 1) / 2.0;
        h[i] = 2.0 * cutoff / fs * sinc(2.0 * cutoff / fs * n) * kaiser_window(i, ntaps, 8.0);
        sum += h[i];
    }
    for (auto& v : h) v /= sum;
    return h;
}

std::vector<uint8_t> char_bits(uint8_t c) {
    std::vector<uint8_t> bits;
    int sum = 0;
    for (int k = 0; k < 7; ++k) {
        int bit = (c >> k) & 1;
        bits.push_back(bit);
        sum += bit;
    }
    bits.push_back(1 - sum % 2);
    return bits;
}

std::string sync_sequence(bool inverted) {
    std::string out;
    for (uint8_t c : {SYN, SYN, SOH}) {
        for (uint8_t bit : char_bits(c)) out += static_cast<char>((bit ? 49 : 48) ^ (inverted ? 1 : 0));
    }
    return out;
}

std::string trim(std::string value, const std::string& chars = " \t\r\n") {
    size_t first = value.find_first_not_of(chars);
    if (first == std::string::npos) return {};
    size_t last = value.find_last_not_of(chars);
    return value.substr(first, last - first + 1);
}

}  // namespace

ACARSDecoder::ACARSDecoder(double fs)
    : fs_(fs), spb_(fs / BAUD), ok_(spb_ >= 3.0),
      nphase_(std::max(2, std::min(8, static_cast<int>(std::round(spb_))))),
      box_(std::max(1, static_cast<int>(std::round(spb_)))),
      state_(nphase_, 1), bits_(nphase_), bitpos_(nphase_, 0) {
    int hp_n = static_cast<int>(fs_ / 300.0) | 1;
    hp_taps_.assign(hp_n, -1.0 / hp_n);
    hp_taps_[hp_n / 2] += 1.0;
    hp_hist_.assign(hp_taps_.size() - 1, 0.0);
    int lp_n = static_cast<int>(8 * spb_) | 1;
    lp_taps_ = lowpass_taps(1500.0, fs_, lp_n);
    lp_hist_.assign(lp_taps_.size() - 1, {0.0f, 0.0f});
}

uint16_t ACARSDecoder::crc_block(const std::vector<uint8_t>& data) {
    uint16_t crc = 0;
    for (uint8_t b : data) {
        crc ^= b;
        for (int i = 0; i < 8; ++i) crc = (crc & 1) ? (crc >> 1) ^ 0x8408 : crc >> 1;
    }
    return crc;
}

std::vector<float> ACARSDecoder::fir_process(
    std::vector<double>& history, const std::vector<double>& taps,
    const std::vector<float>& input) const {
    if (input.empty()) return {};
    std::vector<double> buf = history;
    buf.insert(buf.end(), input.begin(), input.end());
    std::vector<float> out(input.size(), 0.0f);
    for (size_t i = 0; i < input.size(); ++i) {
        double acc = 0.0;
        for (size_t j = 0; j < taps.size(); ++j) acc += buf[i + j] * taps[taps.size() - 1 - j];
        out[i] = static_cast<float>(acc);
    }
    history.assign(buf.end() - (taps.size() - 1), buf.end());
    return out;
}

std::vector<std::complex<float>> ACARSDecoder::fir_process_complex(
    std::vector<std::complex<float>>& history, const std::vector<double>& taps,
    const std::vector<std::complex<float>>& input) const {
    if (input.empty()) return {};
    std::vector<std::complex<float>> buf = history;
    buf.insert(buf.end(), input.begin(), input.end());
    std::vector<std::complex<float>> out(input.size(), {0.0f, 0.0f});
    for (size_t i = 0; i < input.size(); ++i) {
        std::complex<double> acc(0.0, 0.0);
        for (size_t j = 0; j < taps.size(); ++j) {
            acc += static_cast<std::complex<double>>(buf[i + j]) * taps[taps.size() - 1 - j];
        }
        out[i] = static_cast<std::complex<float>>(acc);
    }
    history.assign(buf.end() - (taps.size() - 1), buf.end());
    return out;
}

std::optional<ACARSMessage> ACARSDecoder::message(
    const std::vector<uint8_t>& raw, uint16_t bcs, double at) {
    if (raw.size() < 13) return std::nullopt;
    std::string chars;
    for (uint8_t v : raw) chars += static_cast<char>(v & 0x7F);
    std::string body = chars.substr(12, chars.size() - 13);
    if (!body.empty() && body[0] == static_cast<char>(STX)) body.erase(body.begin());
    std::string text;
    for (char ch : body) text += (static_cast<unsigned char>(ch) >= 32 && static_cast<unsigned char>(ch) < 127) ? ch : ' ';
    text = trim(text);

    ACARSMessage msg;
    msg.mode = chars.substr(0, 1);
    msg.registration = trim(chars.substr(1, 7), ". ");
    msg.ack = (raw[8] & 0x7F) == 0x15 ? "NAK" : chars.substr(8, 1);
    msg.label = chars.substr(9, 2);
    msg.block = chars.substr(11, 1);
    msg.text = text;
    msg.crc_ok = crc_block(raw) == bcs;

    std::string key = msg.registration + "\x1f" + msg.label + "\x1f" + msg.block + "\x1f" + text;
    for (const auto& recent : recent_) {
        if (recent.key == key && std::abs(recent.at - at) < 16) return std::nullopt;
    }
    recent_.push_back({key, at});
    if (recent_.size() > 8) recent_.pop_front();
    if (!msg.crc_ok) {
        ++unverified_;
        if (!show_unverified_) return std::nullopt;
    }
    ++count_;
    return msg;
}

std::optional<std::pair<int, std::optional<ACARSMessage>>> ACARSDecoder::frame(
    const std::string& bits, bool inverted, double at) {
    std::vector<uint8_t> raw;
    size_t limit = std::min<size_t>(bits.size(), 8 * 250);
    for (size_t i = 0; i + 7 < limit; i += 8) {
        uint8_t v = 0;
        for (int k = 0; k < 8; ++k) {
            int bit = ((bits[i + k] - 48) ^ inverted) & 1;
            v |= bit << k;
        }
        int ones = 0;
        for (int k = 0; k < 8; ++k) ones += (v >> k) & 1;
        if (ones % 2 == 0) {
            ++rejected_;
            return std::make_pair(8, std::nullopt);
        }
        raw.push_back(v);
        uint8_t code = v & 0x7F;
        if ((code == ETX || code == ETB) && raw.size() >= 13) {
            if (bits.size() < i + 8 + 16) return std::nullopt;
            uint16_t bcs = 0;
            for (int k = 0; k < 16; ++k) {
                int bit = ((bits[i + 8 + k] - 48) ^ inverted) & 1;
                bcs |= bit << k;
            }
            return std::make_pair(static_cast<int>(i + 24), message(raw, bcs, at));
        }
    }
    if (bits.size() >= 8 * 250) {
        ++rejected_;
        return std::make_pair(8, std::nullopt);
    }
    return std::nullopt;
}

std::vector<ACARSMessage> ACARSDecoder::frames(int phase) {
    std::vector<ACARSMessage> out;
    std::string& s = bits_[phase];
    const std::string sync = sync_sequence(false);
    const std::string sync_inv = sync_sequence(true);
    size_t n0 = s.size();
    while (true) {
        size_t a = s.find(sync), b = s.find(sync_inv);
        if (a == std::string::npos && b == std::string::npos) {
            if (s.size() >= sync.size() - 1) s = s.substr(s.size() - (sync.size() - 1));
            break;
        }
        bool inverted = a == std::string::npos || (b != std::string::npos && b < a);
        size_t marker = inverted ? b : a;
        size_t start = marker + sync.size();
        double at = bitpos_[phase] + n0 - s.size() + start;
        auto got = frame(s.substr(start), inverted, at);
        if (!got) {
            if (s.size() - start > 8 * 260) {
                s = s.substr(start);
                continue;
            }
            s = s.substr(marker);
            break;
        }
        int used = got->first;
        auto msg = got->second;
        s = s.substr(start + used);
        if (msg) out.push_back(*msg);
    }
    bitpos_[phase] += n0 - s.size();
    return out;
}

std::vector<ACARSMessage> ACARSDecoder::process(const std::vector<float>& audio) {
    std::vector<ACARSMessage> out;
    if (audio.empty() || !ok_) return out;
    std::vector<float> hp = fir_process(hp_hist_, hp_taps_, audio);
    std::vector<std::complex<float>> mixed(hp.size());
    double w = 2.0 * M_PI * F_CENTER / fs_;
    for (size_t k = 0; k < hp.size(); ++k) {
        double angle = phi_ + w * k;
        mixed[k] = hp[k] * std::complex<float>(std::cos(angle), -std::sin(angle));
    }
    phi_ = std::fmod(phi_ + w * hp.size(), 2.0 * M_PI);
    auto z = fir_process_complex(lp_hist_, lp_taps_, mixed);
    if (z.empty()) return out;
    std::vector<float> f(z.size());
    std::complex<float> previous = prev_;
    for (size_t i = 0; i < z.size(); ++i) {
        f[i] = std::arg(z[i] * std::conj(previous));
        previous = z[i];
    }
    prev_ = z.back();
    fbuf_.insert(fbuf_.end(), f.begin(), f.end());
    if (fbuf_.size() < static_cast<size_t>(box_ + 4 * spb_)) return out;

    std::vector<double> c(fbuf_.size() + 1, 0.0);
    for (size_t i = 0; i < fbuf_.size(); ++i) c[i + 1] = c[i] + fbuf_[i];
    std::vector<float> y(c.size() - box_);
    for (size_t i = 0; i < y.size(); ++i) y[i] = static_cast<float>(c[i + box_] - c[i]);
    int nb = static_cast<int>((static_cast<int>(y.size()) - 1 - t0_ - (nphase_ - 1) * spb_ / nphase_) / spb_);
    if (nb > 0) {
        for (int ph = 0; ph < nphase_; ++ph) {
            std::string data;
            data.reserve(nb);
            int flip = 0;
            for (int j = 0; j < nb; ++j) {
                size_t idx = static_cast<size_t>(std::floor(t0_ + ph * spb_ / nphase_ + j * spb_));
                if (idx >= y.size()) break;
                bool same = y[idx] > 0;
                if (!same) flip ^= 1;
                data += static_cast<char>('0' + (state_[ph] ^ flip));
            }
            if (data.empty()) continue;
            state_[ph] = data.back() - '0';
            bits_[ph] += data;
            auto messages = frames(ph);
            out.insert(out.end(), messages.begin(), messages.end());
        }
        t0_ += nb * spb_;
    }
    int drop = static_cast<int>(t0_) - 1;
    if (drop > 0) {
        fbuf_.erase(fbuf_.begin(), fbuf_.begin() + std::min<size_t>(drop, fbuf_.size()));
        t0_ -= drop;
    }
    return out;
}

}  // namespace sdr_dsp
