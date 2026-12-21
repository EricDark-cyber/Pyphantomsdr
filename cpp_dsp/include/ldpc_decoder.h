#pragma once

#include <vector>
#include <cstdint>
#include <array>

namespace sdr_dsp {

// LDPC(174,91) decoder for FT8 using belief propagation (sum-product).
// Parity check matrix from WSJT-X ldpc_174_91_c_reordered_parity.f90
// Systematic form: first 91 bits are message + CRC-14, last 83 are parity.
//
// Each parity equation connects 6 or 7 bits; each bit appears in 3 equations.
// At each iteration, each equation tells each of its bits what it should be
// based on the others; stops when all equations are satisfied.
//
// Input convention: LLR > 0 => bit 1. decode() returns (success, bits).
class LDPCDecoder {
public:
    static constexpr int M = 83;   // number of parity equations
    static constexpr int N = 174;  // codeword length
    static constexpr int K = 91;   // message length
    static constexpr int W = 7;    // max bits per equation

    LDPCDecoder();
    ~LDPCDecoder() = default;

    // Decode a batch of LLRs.
    // llr: (B, 174) array, positive => bit 1
    // iters: max iterations (default 30)
    // Returns: (success[B], bits[B][174])
    std::pair<std::vector<bool>, std::vector<std::array<uint8_t, N>>>
    decode(const std::vector<std::array<double, N>>& llr, int iters = 30);

    // Decode a single codeword.
    // soft_bits: 174 LLR values, positive => bit 1
    // Returns: 174 hard bits, or empty if failed
    std::vector<uint8_t> decode_single(
        const std::array<double, N>& llr, int iters = 100);

    // Check if a codeword has zero syndrome (valid codeword).
    bool check(const std::array<uint8_t, N>& bits) const;

    // Build the parity check matrix H (83 x 174).
    static std::vector<std::vector<uint8_t>> build_H();

private:
    // Precomputed structures for fast BP
    std::array<std::array<int, W>, M> idx_;      // bit indices per equation
    std::array<std::array<bool, W>, M> mask_;    // valid entries mask
    std::array<std::array<int, 3>, N> edges_;    // equations per bit (3 each)

    void precompute();
};

}  // namespace sdr_dsp
