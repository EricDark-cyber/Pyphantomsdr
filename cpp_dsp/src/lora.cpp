#include "lora.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace sdr_dsp {
namespace {

double preamble_score(
    const std::vector<std::complex<float>>& buffer,
    int start,
    int count) {
    float energy1 = 0.0F;
    float energy2 = 0.0F;
    float energy3 = 0.0F;
    std::complex<float> correlation1(0.0F, 0.0F);
    std::complex<float> correlation2(0.0F, 0.0F);
    for (int i = 0; i < count; ++i) {
        const auto first = buffer[start + i];
        const auto second = buffer[start + count + i];
        const auto third = buffer[start + 2 * count + i];
        energy1 += std::norm(first);
        energy2 += std::norm(second);
        energy3 += std::norm(third);
        correlation1 += std::conj(first) * second;
        correlation2 += std::conj(second) * third;
    }
    if (std::min({energy1, energy2, energy3}) <= 1e-20) return -1.0;
    const float score1 = std::abs(correlation1) / std::sqrt(energy1 * energy2);
    const float score2 = std::abs(correlation2) / std::sqrt(energy2 * energy3);
    return std::min(score1, score2);
}

}

std::optional<std::pair<int, double>> find_preamble(
    const std::vector<std::complex<float>>& buffer,
    double fs,
    int sf,
    double bandwidth) {
    if (sf < 7 || sf > 12 || fs <= 0.0 || bandwidth <= 0.0) return std::nullopt;
    const int count = static_cast<int>(std::llround(fs * static_cast<double>(1 << sf) / bandwidth));
    if (count < 16 || buffer.size() < static_cast<std::size_t>(3 * count)) return std::nullopt;
    const int last = static_cast<int>(buffer.size()) - 3 * count;
    const int step = std::max(1, count / 4);
    double best_score = -1.0;
    int best_start = 0;
    for (int start = 0; start <= last; start += step) {
        const double score = preamble_score(buffer, start, count);
        if (score > best_score + 1e-7) {
            best_score = score;
            best_start = start;
        }
    }
    if (best_score < 0.72) return std::nullopt;
    const int fine_step = std::max(1, count / 32);
    const int fine_begin = std::max(0, best_start - step);
    const int fine_end = std::min(last, best_start + step);
    for (int start = fine_begin; start <= fine_end; start += fine_step) {
        const double score = preamble_score(buffer, start, count);
        if (score > best_score + 1e-7) {
            best_score = score;
            best_start = start;
        }
    }
    return std::make_pair(best_start, best_score);
}

std::optional<std::pair<int, double>> screen_preamble(
    const std::vector<std::complex<float>>& buffer,
    double fs,
    int sf,
    double bandwidth) {
    if (sf < 7 || sf > 12 || fs <= 0.0 || bandwidth <= 0.0) return std::nullopt;
    const int count = static_cast<int>(std::llround(fs * static_cast<double>(1 << sf) / bandwidth));
    if (count < 16 || buffer.size() < static_cast<std::size_t>(3 * count)) return std::nullopt;
    const int last = static_cast<int>(buffer.size()) - 3 * count;
    double best_score = -1.0;
    int best_start = 0;
    for (int start = 0; start <= last; start += count) {
        const double score = preamble_score(buffer, start, count);
        if (score > best_score + 1e-7) {
            best_score = score;
            best_start = start;
        }
    }
    if (best_score < 0.20) return std::nullopt;
    return std::make_pair(best_start, best_score);
}

}
