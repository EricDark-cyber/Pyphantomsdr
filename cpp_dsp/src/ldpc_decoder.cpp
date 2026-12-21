#include "ldpc_decoder.h"

#include <cmath>
#include <algorithm>
#include <cstring>

namespace sdr_dsp {

// Parity check matrix rows (1-origin indices, 0 = padding)
// Source: WSJT-X ldpc_174_91_c_reordered_parity.f90
static const int NM[LDPCDecoder::M][LDPCDecoder::W] = {
    {4, 31, 59, 91, 92, 96, 153},
    {5, 32, 60, 93, 115, 146, 0},
    {6, 24, 61, 94, 122, 151, 0},
    {7, 33, 62, 95, 96, 143, 0},
    {8, 25, 63, 83, 93, 96, 148},
    {6, 32, 64, 97, 126, 138, 0},
    {5, 34, 65, 78, 98, 107, 154},
    {9, 35, 66, 99, 139, 146, 0},
    {10, 36, 67, 100, 107, 126, 0},
    {11, 37, 67, 87, 101, 139, 158},
    {12, 38, 68, 102, 105, 155, 0},
    {13, 39, 69, 103, 149, 162, 0},
    {8, 40, 70, 82, 104, 114, 145},
    {14, 41, 71, 88, 102, 123, 156},
    {15, 42, 59, 106, 123, 159, 0},
    {1, 33, 72, 106, 107, 157, 0},
    {16, 43, 73, 108, 141, 160, 0},
    {17, 37, 74, 81, 109, 131, 154},
    {11, 44, 75, 110, 121, 166, 0},
    {45, 55, 64, 111, 130, 161, 173},
    {8, 46, 71, 112, 119, 166, 0},
    {18, 36, 76, 89, 113, 114, 143},
    {19, 38, 77, 104, 116, 163, 0},
    {20, 47, 70, 92, 138, 165, 0},
    {2, 48, 74, 113, 128, 160, 0},
    {21, 45, 78, 83, 117, 121, 151},
    {22, 47, 58, 118, 127, 164, 0},
    {16, 39, 62, 112, 134, 158, 0},
    {23, 43, 79, 120, 131, 145, 0},
    {19, 35, 59, 73, 110, 125, 161},
    {20, 36, 63, 94, 136, 161, 0},
    {14, 31, 79, 98, 132, 164, 0},
    {3, 44, 80, 124, 127, 169, 0},
    {19, 46, 81, 117, 135, 167, 0},
    {7, 49, 58, 90, 100, 105, 168},
    {12, 50, 61, 118, 119, 144, 0},
    {13, 51, 64, 114, 118, 157, 0},
    {24, 52, 76, 129, 148, 149, 0},
    {25, 53, 69, 90, 101, 130, 156},
    {20, 46, 65, 80, 120, 140, 170},
    {21, 54, 77, 100, 140, 171, 0},
    {35, 82, 133, 142, 171, 174, 0},
    {14, 30, 83, 113, 125, 170, 0},
    {4, 29, 68, 120, 134, 173, 0},
    {1, 4, 52, 57, 86, 136, 152},
    {26, 51, 56, 91, 122, 137, 168},
    {52, 84, 110, 115, 145, 168, 0},
    {7, 50, 81, 99, 132, 173, 0},
    {23, 55, 67, 95, 172, 174, 0},
    {26, 41, 77, 109, 141, 148, 0},
    {2, 27, 41, 61, 62, 115, 133},
    {27, 40, 56, 124, 125, 126, 0},
    {18, 49, 55, 124, 141, 167, 0},
    {6, 33, 85, 108, 116, 156, 0},
    {28, 48, 70, 85, 105, 129, 158},
    {9, 54, 63, 131, 147, 155, 0},
    {22, 53, 68, 109, 121, 174, 0},
    {3, 13, 48, 78, 95, 123, 0},
    {31, 69, 133, 150, 155, 169, 0},
    {12, 43, 66, 89, 97, 135, 159},
    {5, 39, 75, 102, 136, 167, 0},
    {2, 54, 86, 101, 135, 164, 0},
    {15, 56, 87, 108, 119, 171, 0},
    {10, 44, 82, 91, 111, 144, 149},
    {23, 34, 71, 94, 127, 153, 0},
    {11, 49, 88, 92, 142, 157, 0},
    {29, 34, 87, 97, 147, 162, 0},
    {30, 50, 60, 86, 137, 142, 162},
    {10, 53, 66, 84, 112, 128, 165},
    {22, 57, 85, 93, 140, 159, 0},
    {28, 32, 72, 103, 132, 166, 0},
    {28, 29, 84, 88, 117, 143, 150},
    {1, 26, 45, 80, 128, 147, 0},
    {17, 27, 89, 103, 116, 153, 0},
    {51, 57, 98, 163, 165, 172, 0},
    {21, 37, 73, 138, 152, 169, 0},
    {16, 47, 76, 130, 137, 154, 0},
    {3, 24, 30, 72, 104, 139, 0},
    {9, 40, 90, 106, 134, 151, 0},
    {15, 58, 60, 74, 111, 150, 163},
    {18, 42, 79, 144, 146, 152, 0},
    {25, 38, 65, 99, 122, 160, 0},
    {17, 42, 75, 129, 170, 172, 0},
};

LDPCDecoder::LDPCDecoder() {
    precompute();
}

void LDPCDecoder::precompute() {
    // Build idx_ and mask_ from NM (convert 1-origin to 0-origin)
    for (int i = 0; i < M; ++i) {
        int count = 0;
        for (int j = 0; j < W; ++j) {
            int val = NM[i][j];
            if (val > 0 && val <= N) {
                idx_[i][j] = val - 1;  // 0-origin
                mask_[i][j] = true;
                ++count;
            } else {
                idx_[i][j] = N;  // dummy bit index
                mask_[i][j] = false;
            }
        }
    }

    // Build edges_: for each bit, which equations it appears in (3 each)
    for (int n = 0; n < N; ++n) {
        int edge_count = 0;
        for (int i = 0; i < M && edge_count < 3; ++i) {
            for (int j = 0; j < W; ++j) {
                if (mask_[i][j] && idx_[i][j] == n) {
                    edges_[n][edge_count++] = i * W + j;
                    break;
                }
            }
        }
        // Pad with dummy if fewer than 3 (shouldn't happen for this code)
        while (edge_count < 3) {
            edges_[n][edge_count++] = M * W;  // dummy
        }
    }
}

std::vector<std::vector<uint8_t>> LDPCDecoder::build_H() {
    std::vector<std::vector<uint8_t>> H(M, std::vector<uint8_t>(N, 0));
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < W; ++j) {
            int val = NM[i][j];
            if (val > 0 && val <= N) {
                H[i][val - 1] = 1;
            }
        }
    }
    return H;
}

std::pair<std::vector<bool>, std::vector<std::array<uint8_t, LDPCDecoder::N>>>
LDPCDecoder::decode(const std::vector<std::array<double, N>>& llr_input, int iters) {
    size_t B = llr_input.size();

    std::vector<bool> done(B, false);
    std::vector<std::array<uint8_t, N>> out(B);

    // Internal representation: log(P0/P1) = -llr
    // Pre-allocate working arrays (avoid allocations in loop)
    std::vector<std::array<double, M * W>> c2v(B);  // check-to-variable messages
    std::array<double, N + 1> tot;                  // total LLR per bit
    std::array<int, N + 1> hard;                    // hard decisions
    std::array<double, M * W> v2c;                  // variable-to-check messages
    std::array<double, W> t_vals;                   // tanh values

    for (size_t b = 0; b < B; ++b) {
        if (done[b]) continue;

        // Initialize: c2v = 0, internal llr = -input
        std::fill(c2v[b].begin(), c2v[b].end(), 0.0);
        for (int n = 0; n < N; ++n) {
            tot[n] = -llr_input[b][n];
        }
        tot[N] = 1e3;  // padding

        for (int iter = 0; iter < iters; ++iter) {
            // Compute hard decisions and syndrome
            bool all_ok = true;
            for (int n = 0; n < N; ++n) {
                hard[n] = (tot[n] < 0) ? 1 : 0;
            }
            hard[N] = 0;  // padding

            // Check syndrome for each equation
            for (int i = 0; i < M; ++i) {
                int syndrome = 0;
                for (int j = 0; j < W && mask_[i][j]; ++j) {
                    syndrome ^= hard[idx_[i][j]];
                }
                if (syndrome != 0) {
                    all_ok = false;
                    break;
                }
            }

            if (all_ok) {
                // Success: store result
                for (int n = 0; n < N; ++n) {
                    out[b][n] = hard[n];
                }
                done[b] = true;
                break;
            }

            // Compute variable-to-check messages
            // v2c = tot - c2v (extrinsic information)
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < W; ++j) {
                    int flat_idx = i * W + j;
                    if (mask_[i][j]) {
                        int bit = idx_[i][j];
                        v2c[flat_idx] = tot[bit] - c2v[b][flat_idx];
                    } else {
                        v2c[flat_idx] = 1e3;  // padding
                    }
                }
            }

            // Compute tanh(v2c/2) for each equation
            for (int i = 0; i < M; ++i) {
                double prod = 1.0;
                for (int j = 0; j < W; ++j) {
                    int flat_idx = i * W + j;
                    if (mask_[i][j]) {
                        double v = std::max(-40.0, std::min(40.0, v2c[flat_idx]));
                        double tv = std::tanh(v / 2.0);
                        if (std::abs(tv) < 1e-12) tv = 1e-12;
                        t_vals[j] = tv;
                        prod *= tv;
                    } else {
                        t_vals[j] = 1.0;
                    }
                }

                // Compute extrinsic product and c2v update
                for (int j = 0; j < W; ++j) {
                    int flat_idx = i * W + j;
                    if (mask_[i][j]) {
                        double ex = (t_vals[j] != 0.0) ? prod / t_vals[j] : 0.0;
                        ex = std::max(-0.999999999999, std::min(0.999999999999, ex));
                        c2v[b][flat_idx] = 2.0 * std::atanh(ex);
                    } else {
                        c2v[b][flat_idx] = 0.0;
                    }
                }
            }

            // Update total LLR: tot = llr + sum(c2v over edges)
            for (int n = 0; n < N; ++n) {
                double sum_c2v = 0.0;
                for (int e = 0; e < 3; ++e) {
                    int flat = edges_[n][e];
                    if (flat < M * W) {
                        sum_c2v += c2v[b][flat];
                    }
                }
                tot[n] = -llr_input[b][n] + sum_c2v;
            }
        }
    }

    return {done, out};
}

std::vector<uint8_t> LDPCDecoder::decode_single(
    const std::array<double, N>& llr, int iters) {
    std::vector<std::array<double, N>> batch = {llr};
    auto result = decode(batch, iters);
    if (result.first[0]) {
        return std::vector<uint8_t>(result.second[0].begin(), result.second[0].end());
    }
    return {};
}

bool LDPCDecoder::check(const std::array<uint8_t, N>& bits) const {
    for (int i = 0; i < M; ++i) {
        int syndrome = 0;
        for (int j = 0; j < W && mask_[i][j]; ++j) {
            syndrome ^= bits[idx_[i][j]];
        }
        if (syndrome != 0) return false;
    }
    return true;
}

}  // namespace sdr_dsp
