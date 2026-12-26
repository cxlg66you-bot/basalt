#pragma once

// IP-609 FITQ 2.0 Basalt pack contract.  The implementation kernels live in
// the IP-609 overlay; this header is deliberately dependency-free so pack
// readers can validate a FITQ blob before allocating model memory.
#include <cstdint>

namespace basalt::kernels::cpu {

inline constexpr int kFitq2TypeBase = 224;
inline constexpr int kFitq2TypeLast = kFitq2TypeBase + 15;

inline constexpr bool fitq2_supported(int type) noexcept {
    return type >= kFitq2TypeBase && type <= kFitq2TypeLast;
}

inline constexpr int fitq2_bits_x4(int type) noexcept {
    // fq0p5..fq6, plain8; the marker order is normative.
    constexpr int kBits[16] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 32};
    return fitq2_supported(type) ? kBits[type - kFitq2TypeBase] : 0;
}

inline constexpr uint64_t fitq2_trellis_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    const int bits_x4 = fitq2_bits_x4(type);
    if (!bits_x4 || n_in <= 0 || n_out <= 0 || n_in % 16 || n_out % 16) return 0;
    return uint64_t(n_in) * uint64_t(n_out) * uint64_t(bits_x4) / 32u;
}

inline constexpr uint64_t fitq2_matrix_pack_bytes(int type, int64_t n_in, int64_t n_out) noexcept {
    const uint64_t tb = fitq2_trellis_bytes(type, n_in, n_out);
    return tb ? (tb + 2u * uint64_t(n_in + n_out) + 4u * uint64_t(n_out)) : 0u;
}

inline constexpr uint64_t fitq2_gateless_blob_bytes(int up_type, int down_type, int64_t n_in,
                                                     int64_t n_out) noexcept {
    const uint64_t up = fitq2_trellis_bytes(up_type, n_in, n_out);
    const uint64_t down = fitq2_trellis_bytes(down_type, n_out, n_in);
    return up && down ? up + down + 8u * uint64_t(n_in + n_out) : 0;
}

}  // namespace basalt::kernels::cpu
