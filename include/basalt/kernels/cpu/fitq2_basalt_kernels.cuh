#pragma once
// IP-609: Basalt FITQ 2.0 CUDA kernels (`sm_80+` `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` + SWAR decode +
// block-128 RHT + pre-Hadamard `unit * fitq_srow` scaling) + host warp/IMMA emulation helpers.
//
// Basalt expert blob contract (output-major `[N/16, K/16, words_u32]`, plain8 tiled `[N/16, K/16, 16_n, 16_k]`):
//   [trellis_w1 (I x L) | trellis_w2 (L x I) | suh1 fp16[L] | svh1 fp16[I] | srow1 fp32[I] |
//    suh2 fp16[I] | svh2 fp16[L] | srow2 fp32[L]]
// Basalt type IDs for FITQ 2.0: `kFitq2TypeBase + code_idx` (`224..239`, disjoint from EXL3 162..176 and STQ 192..212).

#include "fitq2_swar.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace basalt_fitq2 {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define BASALT_FITQ2_HD __host__ __device__
#else
#define BASALT_FITQ2_HD
#endif

inline constexpr int kNumCodes = 16;
inline constexpr int kFitq2TypeBase = 224;  // 224..239 -> fitq2::kCodeTable[0..15]
inline constexpr float kHadScale = 0.08838834764831844156f;  // 1 / sqrt(128)

BASALT_FITQ2_HD static inline constexpr bool fitq2_supported(int type_id) noexcept {
    return type_id >= kFitq2TypeBase && type_id < kFitq2TypeBase + kNumCodes;
}

BASALT_FITQ2_HD static inline constexpr int code_idx_from_type(int type_id) noexcept {
    return fitq2_supported(type_id) ? (type_id - kFitq2TypeBase) : -1;
}

BASALT_FITQ2_HD static inline constexpr int code_id_from_type(int type_id) noexcept {
    const int idx = code_idx_from_type(type_id);
    return idx >= 0 ? fitq2::kCodeTable[idx].code_id : -1;
}

BASALT_FITQ2_HD static inline int type_from_code_id(int32_t code_id) noexcept {
    const int idx = fitq2::code_index_from_id(code_id);
    return idx >= 0 ? (kFitq2TypeBase + idx) : 0;
}

BASALT_FITQ2_HD static inline uint64_t fitq2_trellis_bytes(int type_id, int64_t n_in, int64_t n_out) noexcept {
    const int idx = code_idx_from_type(type_id);
    if (idx < 0 || n_in <= 0 || n_out <= 0) return 0;
    return (uint64_t(n_out) * uint64_t(n_in) * uint64_t(fitq2::kCodeTable[idx].k_x4)) / 32ull;
}

BASALT_FITQ2_HD static inline uint64_t fitq2_matrix_pack_bytes(int type_id, int64_t n_in, int64_t n_out) noexcept {
    const uint64_t tb = fitq2_trellis_bytes(type_id, n_in, n_out);
    return tb ? (tb + 2ull * uint64_t(n_in + n_out) + 4ull * uint64_t(n_out)) : 0ull;
}

BASALT_FITQ2_HD static inline uint64_t fitq2_gateless_vec_bytes(int64_t n_in, int64_t n_out) noexcept {
    // [suh1 fp16[n_in] | svh1 fp16[n_out] | srow1 fp32[n_out] | suh2 fp16[n_out] | svh2 fp16[n_in] | srow2 fp32[n_in]]
    return 8ull * uint64_t(n_in + n_out);
}

BASALT_FITQ2_HD static inline uint64_t fitq2_gateless_blob_bytes(int up_type, int down_type,
                                                                  int64_t n_in, int64_t n_out) noexcept {
    const uint64_t b1 = fitq2_trellis_bytes(up_type, n_in, n_out);
    const uint64_t b2 = fitq2_trellis_bytes(down_type, n_out, n_in);
    if (!b1 || !b2) return 0;
    return b1 + b2 + fitq2_gateless_vec_bytes(n_in, n_out);
}

struct Fitq2GatelessDesc {
    uint32_t tail_off = 0;   ///< byte offset of [suh1, svh1, srow1, suh2, svh2, srow2]
    uint32_t down_off = 0;   ///< byte offset of trellis_w2
    uint16_t up_type = 0;    ///< Basalt type ID (224..239)
    uint16_t down_type = 0;  ///< Basalt type ID (224..239)
};

BASALT_FITQ2_HD static inline Fitq2GatelessDesc make_gateless_desc(int up_type, int down_type,
                                                                   int64_t n_in, int64_t n_out) noexcept {
    Fitq2GatelessDesc d{};
    const uint64_t b1 = fitq2_trellis_bytes(up_type, n_in, n_out);
    const uint64_t b2 = fitq2_trellis_bytes(down_type, n_out, n_in);
    d.down_off = uint32_t(b1);
    d.tail_off = uint32_t(b1 + b2);
    d.up_type = uint16_t(up_type);
    d.down_type = uint16_t(down_type);
    return d;
}

static inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = 127 - 14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            out = sign | (uint32_t(e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

BASALT_FITQ2_HD static inline float clamped_relu2(float x, float cap = 16.0f) noexcept {
    if (!(x > 0.0f)) return 0.0f;
    const float y = cap > 0.0f ? cap * std::tanh(x / cap) : x;
    return y * y;
}

// ---------------------------------------------------------------------------
// Portable Host IMMA m16n8k32 Step + Reference Evaluators (x86-64 / ARM64)
// ---------------------------------------------------------------------------

static inline void host_warp_imma_m16n8k32_step(
    int code_id,
    const uint32_t* tile_k0,
    const uint32_t* tile_k1,
    const int8_t xq32[32],
    int32_t out_row16[16]) {
    const int code_idx = fitq2::code_index_from_id(code_id);
    if (code_idx < 0) return;

    uint32_t a[32][4];
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        const uint32_t* tile = (t & 2) ? tile_k1 : tile_k0;
        const int col = (t & 1) ? (g + 8) : g;
        uint32_t row_words[4];
        fitq2::decode_row_by_id(code_id, tile, col, row_words);
        a[lane][0] = row_words[0];
        a[lane][1] = row_words[1];
        a[lane][2] = row_words[2];
        a[lane][3] = row_words[3];
    }

    auto bswap_group = [&](int offset) {
        for (int g = 0; g < 8; ++g) {
            const int base = g << 2;
            uint32_t r[4] = {a[base + 0][offset], a[base + 1][offset], a[base + 2][offset], a[base + 3][offset]};
            for (int t = 0; t < 4; ++t) {
                uint32_t v0 = r[t ^ 1];
                uint32_t s = (t & 1) ? v0 : r[t];
                (void) s;
            }
        }
    };
    (void) bswap_group;

    // Simulate exact warp lane 4x4 subwarp register permutation matching m16n8k32.u8.s8:
    uint32_t frag_a[32][4];
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        const uint32_t r0 = a[(g << 2) | (t & 3)][0];
        const uint32_t r1 = a[(g << 2) | (t & 3)][1];
        const uint32_t r2 = a[(g << 2) | (t & 3)][2];
        const uint32_t r3 = a[(g << 2) | (t & 3)][3];
        const uint32_t x0 = a[(g << 2) | (t ^ 1)][(t & 1) ? 0 : 1];
        const uint32_t x1 = a[(g << 2) | (t ^ 1)][(t & 1) ? 2 : 3];
        const uint32_t s0 = (t & 1) ? x0 : r0;
        const uint32_t s1 = (t & 1) ? r1 : x0;
        const uint32_t s2 = (t & 1) ? x1 : r2;
        const uint32_t s3 = (t & 1) ? r3 : x1;
        // Now exchange +/- 2 lanes
        const uint32_t o0 = a[(g << 2) | (t ^ 2)][0];
        const uint32_t o1 = a[(g << 2) | (t ^ 2)][1];
        const uint32_t o2 = a[(g << 2) | (t ^ 2)][2];
        const uint32_t o3 = a[(g << 2) | (t ^ 2)][3];
        const uint32_t ox0 = a[(g << 2) | ((t ^ 2) ^ 1)][((t ^ 2) & 1) ? 0 : 1];
        const uint32_t ox1 = a[(g << 2) | ((t ^ 2) ^ 1)][((t ^ 2) & 1) ? 2 : 3];
        const uint32_t os0 = ((t ^ 2) & 1) ? ox0 : o0;
        const uint32_t os1 = ((t ^ 2) & 1) ? o1 : ox0;
        const uint32_t os2 = ((t ^ 2) & 1) ? ox1 : o2;
        const uint32_t os3 = ((t ^ 2) & 1) ? o3 : ox1;
        frag_a[lane][0] = (t & 2) ? os0 : s0;
        frag_a[lane][1] = (t & 2) ? os1 : s1;
        frag_a[lane][2] = (t & 2) ? s2 : os2;
        frag_a[lane][3] = (t & 2) ? s3 : os3;
    }

    for (int f = 0; f < 16; ++f) out_row16[f] = 0;
    for (int g = 0; g < 8; ++g) {
        int32_t lo = 0, hi = 0;
        for (int t = 0; t < 4; ++t) {
            const int lane = (g << 2) | t;
            const int k_base = t * 4;
            for (int b = 0; b < 4; ++b) {
                const uint8_t u_lo0 = uint8_t((frag_a[lane][0] >> (8 * b)) & 0xFFu);
                const uint8_t u_lo1 = uint8_t((frag_a[lane][2] >> (8 * b)) & 0xFFu);
                const uint8_t u_hi0 = uint8_t((frag_a[lane][1] >> (8 * b)) & 0xFFu);
                const uint8_t u_hi1 = uint8_t((frag_a[lane][3] >> (8 * b)) & 0xFFu);
                lo += int32_t(u_lo0) * int32_t(xq32[k_base + b]) +
                      int32_t(u_lo1) * int32_t(xq32[16 + k_base + b]);
                hi += int32_t(u_hi0) * int32_t(xq32[k_base + b]) +
                      int32_t(u_hi1) * int32_t(xq32[16 + k_base + b]);
            }
        }
        out_row16[g] = lo;
        out_row16[g + 8] = hi;
    }
}

static inline void host_eval_matrix_output_major_f64(
    int type_id,
    const uint32_t* trellis,
    const uint16_t* suh_f16,
    const uint16_t* svh_f16,
    const float* srow_f32,
    const float* x_f32,
    int M, int N, int K,
    double* y_out) {
    const int cidx = code_idx_from_type(type_id);
    if (cidx < 0 || (N & 127) != 0 || (K & 127) != 0) return;
    const auto info = fitq2::kCodeTable[cidx];
    const double centre = 0.5 * double(info.centre_x2);
    const double unit = double(fitq2::bits_to_f32(info.unit_bits));
    const int nt = N >> 4, kt = K >> 4;

    std::vector<double> q_nk(size_t(N) * K);
    for (int tn = 0; tn < nt; ++tn) {
        for (int tk = 0; tk < kt; ++tk) {
            const uint32_t* tp = trellis + (size_t(tn) * kt + tk) * info.words_u32;
            for (int r = 0; r < 16; ++r) {
                uint32_t r4[4];
                fitq2::decode_row_by_id(info.code_id, tp, r, r4);
                double* dst = q_nk.data() + size_t((tn << 4) + r) * K + (tk << 4);
                for (int i = 0; i < 4; ++i) {
                    dst[4 * i + 0] = double((r4[i] >>  0) & 0xFFu) - centre;
                    dst[4 * i + 1] = double((r4[i] >>  8) & 0xFFu) - centre;
                    dst[4 * i + 2] = double((r4[i] >> 16) & 0xFFu) - centre;
                    dst[4 * i + 3] = double((r4[i] >> 24) & 0xFFu) - centre;
                }
            }
        }
    }

    auto fwht128_f64 = [](double* v) {
        for (int st = 0; st < 7; ++st) {
            const int s = 1 << st;
            for (int base = 0; base < 128; base += (s << 1)) {
                for (int j = 0; j < s; ++j) {
                    const double a = v[base + j];
                    const double b = v[base + j + s];
                    v[base + j] = a + b;
                    v[base + j + s] = a - b;
                }
            }
        }
        const double inv = 1.0 / std::sqrt(128.0);
        for (int i = 0; i < 128; ++i) v[i] *= inv;
    };

    std::vector<double> xr(static_cast<size_t>(K));
    std::vector<double> zr(static_cast<size_t>(N));
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) xr[k] = double(x_f32[size_t(m) * K + k]) * double(f16_bits_to_f32(suh_f16[k]));
        for (int kb = 0; kb < K; kb += 128) fwht128_f64(xr.data() + kb);
        for (int n = 0; n < N; ++n) {
            double dot = 0.0;
            const double* qr = q_nk.data() + size_t(n) * K;
            for (int k = 0; k < K; ++k) dot += qr[k] * xr[k];
            zr[n] = dot * (unit * double(srow_f32[n]));
        }
        for (int nb = 0; nb < N; nb += 128) fwht128_f64(zr.data() + nb);
        for (int n = 0; n < N; ++n) y_out[size_t(m) * N + n] = zr[n] * double(f16_bits_to_f32(svh_f16[n]));
    }
}

// ---------------------------------------------------------------------------
// CUDA Device Kernels (sm_80+, output-major tiles [N/16, K/16, words_u32])
// ---------------------------------------------------------------------------

#if defined(__CUDACC__)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ void fwht128_warp(float* sm, int lane) {
    for (int stage = 0; stage < 7; ++stage) {
        const int half_span = 1 << stage;
        const int step = half_span << 1;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int id = lane + 32 * p;
            const int blk = id / half_span;
            const int off = id - blk * half_span;
            const int i0 = blk * step + off;
            const int i1 = i0 + half_span;
            const float a = sm[i0];
            const float b = sm[i1];
            sm[i0] = a + b;
            sm[i1] = a - b;
        }
        __syncwarp();
    }
}

template <int32_t CID>
__device__ __forceinline__ void warp_decode_a_k32_ct(
    int rt_code_id,
    const uint32_t* tile_k0,
    const uint32_t* tile_k1,
    int lane,
    uint32_t (&a)[4]) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t* tile = (t & 2) ? tile_k1 : tile_k0;
    const int col = (t & 1) ? (g + 8) : g;
    uint32_t r4[4];
    if constexpr (CID != 0) fitq2::decode_row_by_id(CID, tile, col, r4);
    else fitq2::decode_row_by_id(rt_code_id, tile, col, r4);
    uint32_t x0 = (t & 1) ? r4[0] : r4[1];
    uint32_t x1 = (t & 1) ? r4[2] : r4[3];
    x0 = __shfl_xor_sync(0xffffffffu, x0, 1);
    x1 = __shfl_xor_sync(0xffffffffu, x1, 1);
    const uint32_t s0 = (t & 1) ? x0 : r4[0];
    const uint32_t s1 = (t & 1) ? r4[1] : x0;
    const uint32_t s2 = (t & 1) ? x1 : r4[2];
    const uint32_t s3 = (t & 1) ? r4[3] : x1;
    uint32_t y0 = (t & 2) ? s0 : s2;
    uint32_t y1 = (t & 2) ? s1 : s3;
    y0 = __shfl_xor_sync(0xffffffffu, y0, 2);
    y1 = __shfl_xor_sync(0xffffffffu, y1, 2);
    a[0] = (t & 2) ? y0 : s0;
    a[1] = (t & 2) ? y1 : s1;
    a[2] = (t & 2) ? s2 : y0;
    a[3] = (t & 2) ? s3 : y1;
}

template <typename Fn>
__device__ __forceinline__ void dispatch_expert_cid(int code_id, Fn&& fn) {
    switch (code_id) {
        case fitq2::CODE_FQ1P5:  fn.template operator()<fitq2::CODE_FQ1P5>(); break;
        case fitq2::CODE_FQ1P75: fn.template operator()<fitq2::CODE_FQ1P75>(); break;
        case fitq2::CODE_FQ2:    fn.template operator()<fitq2::CODE_FQ2>(); break;
        case fitq2::CODE_FQ2P5:  fn.template operator()<fitq2::CODE_FQ2P5>(); break;
        case fitq2::CODE_FQ3:    fn.template operator()<fitq2::CODE_FQ3>(); break;
        case fitq2::CODE_FQ3P5:  fn.template operator()<fitq2::CODE_FQ3P5>(); break;
        case fitq2::CODE_FQ4:    fn.template operator()<fitq2::CODE_FQ4>(); break;
        case fitq2::CODE_FQ4P5:  fn.template operator()<fitq2::CODE_FQ4P5>(); break;
        case fitq2::CODE_FQ5:    fn.template operator()<fitq2::CODE_FQ5>(); break;
        case fitq2::CODE_FQ5P5:  fn.template operator()<fitq2::CODE_FQ5P5>(); break;
        case fitq2::CODE_FQ6:    fn.template operator()<fitq2::CODE_FQ6>(); break;
        case fitq2::CODE_PLAIN8: fn.template operator()<fitq2::CODE_PLAIN8>(); break;
        default:                 fn.template operator()<0>(); break;
    }
}

__device__ __forceinline__ void warp_decode_a_k32(
    int code_id,
    const uint32_t* tile_k0,
    const uint32_t* tile_k1,
    int lane,
    uint32_t (&a)[4]) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t* tile = (t & 2) ? tile_k1 : tile_k0;
    const int col = (t & 1) ? (g + 8) : g;
    uint32_t r4[4];
    fitq2::decode_row_by_id(code_id, tile, col, r4);

    uint32_t x0 = (t & 1) ? r4[0] : r4[1];
    uint32_t x1 = (t & 1) ? r4[2] : r4[3];
    x0 = __shfl_xor_sync(0xffffffffu, x0, 1);
    x1 = __shfl_xor_sync(0xffffffffu, x1, 1);
    const uint32_t s0 = (t & 1) ? x0 : r4[0];
    const uint32_t s1 = (t & 1) ? r4[1] : x0;
    const uint32_t s2 = (t & 1) ? x1 : r4[2];
    const uint32_t s3 = (t & 1) ? r4[3] : x1;

    uint32_t y0 = (t & 2) ? s0 : s2;
    uint32_t y1 = (t & 2) ? s1 : s3;
    y0 = __shfl_xor_sync(0xffffffffu, y0, 2);
    y1 = __shfl_xor_sync(0xffffffffu, y1, 2);
    a[0] = (t & 2) ? y0 : s0;
    a[1] = (t & 2) ? y1 : s1;
    a[2] = (t & 2) ? s2 : y0;
    a[3] = (t & 2) ? s3 : y1;
}

__device__ __forceinline__ void mma_u8_s8_m16n8k32(int32_t (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c;
    (void) a;
    (void) b;
#endif
}

__device__ __forceinline__ uint32_t pack_s8x4_quant(float v0, float v1, float v2, float v3, float inv, int32_t& sum_out) {
    auto q1 = [&](float v) -> int32_t {
        int32_t q = __float2int_rn(v * inv);
        return q < -127 ? -127 : (q > 127 ? 127 : q);
    };
    const int32_t q0 = q1(v0), q1v = q1(v1), q2 = q1(v2), q3 = q1(v3);
    sum_out = q0 + q1v + q2 + q3;
    return uint32_t(uint8_t(q0)) |
           (uint32_t(uint8_t(q1v)) << 8) |
           (uint32_t(uint8_t(q2)) << 16) |
           (uint32_t(uint8_t(q3)) << 24);
}

// Prompt path helper: dequantizes output-major matrix [n_out/16, n_in/16, words_u32] to row-major FP16 [n_out, n_in].
static __global__ void k_fitq2_dequant_rot_f32(
    const uint8_t* const* __restrict__ blobs,
    size_t mat_off, size_t srow_off,
    float* const* __restrict__ scratch_nk,
    int n_blobs, int N, int K,
    int code_id, uint32_t W_words, float centre, float unit) {
    const int b = blockIdx.z;
    if (b >= n_blobs) return;
    const int tk = blockIdx.x;
    const int tn = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (lane >= 16) return;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(blobs[b] + mat_off);
    const float* srow = reinterpret_cast<const float*>(blobs[b] + srow_off);
    const int kt = K >> 4;
    const uint32_t* tp = trellis + (size_t(tn) * kt + tk) * W_words;
    uint32_t r4[4];
    fitq2::decode_row_by_id(code_id, tp, lane, r4);
    const int n_idx = (tn << 4) + lane;
    const float row_scale = unit * srow[n_idx];
    float* dst = scratch_nk[b] + size_t(n_idx) * K + (tk << 4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = r4[i];
        dst[4 * i + 0] = (float((w >>  0) & 0xFFu) - centre) * row_scale;
        dst[4 * i + 1] = (float((w >>  8) & 0xFFu) - centre) * row_scale;
        dst[4 * i + 2] = (float((w >> 16) & 0xFFu) - centre) * row_scale;
        dst[4 * i + 3] = (float((w >> 24) & 0xFFu) - centre) * row_scale;
    }
}

static __global__ void k_fitq2_unrot_k_multi(
    const uint8_t* const* __restrict__ blobs,
    size_t suh_off,
    float* const* __restrict__ scratch_nk,
    int n_blobs, int N, int K) {
    __shared__ float sm[128];
    const int kb = blockIdx.x;
    const int n = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= n_blobs) return;
    const int lane = threadIdx.x;
    float* row = scratch_nk[b] + size_t(n) * K + (kb << 7);
    const __half* sh = reinterpret_cast<const __half*>(blobs[b] + suh_off) + (kb << 7);
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm[4 * lane + i] = row[4 * lane + i];
    __syncwarp();
    fwht128_warp(sm, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = 4 * lane + i;
        row[c] = sm[c] * (kHadScale * __half2float(sh[c]));
    }
}

static __global__ void k_fitq2_unrot_n_f16_multi(
    const uint8_t* const* __restrict__ blobs,
    size_t svh_off,
    float* const* __restrict__ scratch_nk,
    uint16_t* const* __restrict__ dst_nk,
    int n_blobs, int N, int K) {
    __shared__ float sm[128];
    const int k = blockIdx.x;
    const int nb = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= n_blobs) return;
    const int lane = threadIdx.x;
    const int n0 = nb << 7;
    const __half* sv = reinterpret_cast<const __half*>(blobs[b] + svh_off) + n0;
    const float* src = scratch_nk[b];
    __half* dst = reinterpret_cast<__half*>(dst_nk[b]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * lane + i;
        sm[r] = src[size_t(n0 + r) * K + k];
    }
    __syncwarp();
    fwht128_warp(sm, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * lane + i;
        const float v = sm[r] * (kHadScale * __half2float(sv[r]));
        dst[size_t(n0 + r) * K + k] = __float2half_rn(v);
    }
}

// Grouped decode-window kernels for Basalt `moe_plan` (v8 per-expert rates, zero host sync, CUDA Graph safe)
static __global__ void k_basalt_fitq2_prep_w1(
    const float* __restrict__ x_f32,          // [rows, K1]
    const int32_t* __restrict__ ent_expert_ids,
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const int32_t* __restrict__ ent_tok,
    const Fitq2GatelessDesc* __restrict__ descs,
    int8_t* __restrict__ xq1,
    int8_t* __restrict__ xr1,
    float* __restrict__ dx1,
    int32_t* __restrict__ xs1,
    int32_t* __restrict__ rs1,
    int K1) {
    // grid = (K1 / 128, cap_groups) ; block = 128 (or iterate members inside group with 1 warp each!)
    __shared__ float sm[128];
    const int kb = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;
    const int g0 = grp_start[g], g1 = grp_start[g + 1];
    if (g0 >= g1) return;
    const int e = ent_expert_ids[ent_dst[g0]];
    const auto desc = descs[e];
    const __half* suh1 = reinterpret_cast<const __half*>(blob + desc.tail_off) + (kb << 7);
    const int lane = threadIdx.x;
    const int k0 = kb << 7;
    const int nb_k = K1 >> 7;
    for (int s = g0; s < g1; ++s) {
        const float* xr = x_f32 + size_t(ent_tok[s]) * K1 + k0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = 4 * lane + i;
            sm[c] = xr[c] * __half2float(suh1[c]);
        }
        __syncwarp();
        fwht128_warp(sm, lane);
        const float v0 = sm[4 * lane + 0] * kHadScale;
        const float v1 = sm[4 * lane + 1] * kHadScale;
        const float v2 = sm[4 * lane + 2] * kHadScale;
        const float v3 = sm[4 * lane + 3] * kHadScale;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float dx = amax > 1e-30f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = amax > 1e-30f ? (127.0f / amax) : 0.0f;
        int32_t lsum = 0, rsum = 0;
        const float vv[4] = {v0, v1, v2, v3};
        uint32_t packed = 0, rpacked = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = max(-127, min(127, __float2int_rn(vv[i] * inv)));
            const int r = max(-128, min(127, __float2int_rn((vv[i] * inv - float(q)) * 128.0f)));
            packed |= uint32_t(uint8_t(q)) << (8 * i);
            rpacked |= uint32_t(uint8_t(r)) << (8 * i);
            lsum += q; rsum += r;
        }
        reinterpret_cast<uint32_t*>(xq1 + size_t(s) * K1 + k0)[lane] = packed;
        reinterpret_cast<uint32_t*>(xr1 + size_t(s) * K1 + k0)[lane] = rpacked;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
        if (lane == 0) {
            dx1[size_t(s) * nb_k + kb] = dx;
            xs1[size_t(s) * nb_k + kb] = lsum;
            rs1[size_t(s) * nb_k + kb] = rsum;
        }
    }
}

template <bool IsW2>
static __global__ void __launch_bounds__(128) k_basalt_fitq2_grouped_imma(
    const int32_t* __restrict__ ent_expert_ids,
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const Fitq2GatelessDesc* __restrict__ descs,
    const int8_t* __restrict__ xq,
    const int8_t* __restrict__ xr,
    const float* __restrict__ dx_arr,
    const int32_t* __restrict__ xs_arr,
    const int32_t* __restrict__ rs_arr,
    float* __restrict__ part_out,  // [cap_entries, N] (sk == 1 per group; processes up to 8 group members per tile!)
    int N, int K) {
    // grid = (N / 128, cap_groups) ; block = 128 (4 warps = 32 cols/warp)
    const int n_blk = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;
    const int g0 = grp_start[g], g1 = grp_start[g + 1];
    if (g0 >= g1) return;

    const int e = ent_expert_ids[ent_dst[g0]];
    const auto desc = descs[e];
    const int btype = IsW2 ? int(desc.down_type) : int(desc.up_type);
    const int cidx = code_idx_from_type(btype);
    if (cidx < 0) return;
    const auto info = fitq2::kCodeTable[cidx];
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(IsW2 ? (blob + desc.down_off) : blob);
    const float centre = 0.5f * float(info.centre_x2);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp_lane = lane >> 2;  // 0..7 -> up to 8 tokens batched per weight stream
    const int t = lane & 3;

    const int nb_k = K >> 7;
    const int kt_total = K >> 4;
    const int nt0 = (n_blk << 3) + (warp << 1);
    const int nt1 = nt0 + 1;
    const uint32_t* row_trel0 = trellis + size_t(nt0) * kt_total * info.words_u32;
    const uint32_t* row_trel1 = trellis + size_t(nt1) * kt_total * info.words_u32;

    dispatch_expert_cid(info.code_id, [&]<int32_t CID>() {
    for (int base = g0; base < g1; base += 8) {
        const int cnt = min(8, g1 - base);
        float facc0[4] = {0.f, 0.f, 0.f, 0.f};
        float facc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int s_lane = base + grp_lane;
        const bool valid_b = grp_lane < cnt;

        for (int kb = 0; kb < nb_k; ++kb) {
            int32_t iacc0[4] = {0, 0, 0, 0};
            int32_t iacc1[4] = {0, 0, 0, 0};
            int32_t racc0[4] = {0, 0, 0, 0};
            int32_t racc1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int kt0 = (kb << 3) + (pair << 1);
                const int kt1 = kt0 + 1;
                uint32_t b[2] = {0u, 0u};
                uint32_t rb[2] = {0u, 0u};
                if (valid_b) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(xq + size_t(s_lane) * K + (kt0 << 4));
                    const uint32_t* rp = reinterpret_cast<const uint32_t*>(xr + size_t(s_lane) * K + (kt0 << 4));
                    b[0] = xp[t];
                    b[1] = xp[4 + t];
                    rb[0] = rp[t]; rb[1] = rp[4 + t];
                }
                uint32_t a0[4];
                warp_decode_a_k32_ct<CID>(info.code_id, row_trel0 + size_t(kt0) * info.words_u32,
                                  row_trel0 + size_t(kt1) * info.words_u32, lane, a0);
                mma_u8_s8_m16n8k32(iacc0, a0, b);
                mma_u8_s8_m16n8k32(racc0, a0, rb);
                uint32_t a1[4];
                warp_decode_a_k32_ct<CID>(info.code_id, row_trel1 + size_t(kt0) * info.words_u32,
                                  row_trel1 + size_t(kt1) * info.words_u32, lane, a1);
                mma_u8_s8_m16n8k32(iacc1, a1, b);
                mma_u8_s8_m16n8k32(racc1, a1, rb);
            }
            const int s0 = base + 2 * t;
            const int s1 = s0 + 1;
            const float dx0 = (2 * t < cnt) ? dx_arr[size_t(s0) * nb_k + kb] : 0.f;
            const float dx1 = (2 * t + 1 < cnt) ? dx_arr[size_t(s1) * nb_k + kb] : 0.f;
            const float cs0 = (2 * t < cnt) ? (centre * (float(xs_arr[size_t(s0) * nb_k + kb]) + float(rs_arr[size_t(s0) * nb_k + kb]) / 128.f)) : 0.f;
            const float cs1 = (2 * t + 1 < cnt) ? (centre * (float(xs_arr[size_t(s1) * nb_k + kb]) + float(rs_arr[size_t(s1) * nb_k + kb]) / 128.f)) : 0.f;

            facc0[0] += (float(iacc0[0]) + float(racc0[0]) / 128.f - cs0) * dx0;
            facc0[1] += (float(iacc0[1]) + float(racc0[1]) / 128.f - cs1) * dx1;
            facc0[2] += (float(iacc0[2]) + float(racc0[2]) / 128.f - cs0) * dx0;
            facc0[3] += (float(iacc0[3]) + float(racc0[3]) / 128.f - cs1) * dx1;
            facc1[0] += (float(iacc1[0]) + float(racc1[0]) / 128.f - cs0) * dx0;
            facc1[1] += (float(iacc1[1]) + float(racc1[1]) / 128.f - cs1) * dx1;
            facc1[2] += (float(iacc1[2]) + float(racc1[2]) / 128.f - cs0) * dx0;
            facc1[3] += (float(iacc1[3]) + float(racc1[3]) / 128.f - cs1) * dx1;
        }

        const int c0 = (nt0 << 4) + grp_lane;
        const int c1 = (nt1 << 4) + grp_lane;
        if (2 * t < cnt) {
            float* d0 = part_out + size_t(base + 2 * t) * N;
            d0[c0] = facc0[0]; d0[c0 + 8] = facc0[2];
            d0[c1] = facc1[0]; d0[c1 + 8] = facc1[2];
        }
        if (2 * t + 1 < cnt) {
            float* d1 = part_out + size_t(base + 2 * t + 1) * N;
            d1[c0] = facc0[1]; d1[c0 + 8] = facc0[3];
            d1[c1] = facc1[1]; d1[c1 + 8] = facc1[3];
        }
    }
    });
}

static __global__ void k_basalt_fitq2_mid_act(
    const int32_t* __restrict__ ent_expert_ids,
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const Fitq2GatelessDesc* __restrict__ descs,
    const float* __restrict__ part1,
    int8_t* __restrict__ xq2,
    int8_t* __restrict__ xr2,
    float* __restrict__ dx2,
    int32_t* __restrict__ xs2,
    int32_t* __restrict__ rs2,
    int K1, int N1, float relu2_cap) {
    __shared__ float sm[128];
    const int nb = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;
    const int g0 = grp_start[g], g1 = grp_start[g + 1];
    if (g0 >= g1) return;
    const int e = ent_expert_ids[ent_dst[g0]];
    const auto desc = descs[e];
    const int cidx1 = code_idx_from_type(int(desc.up_type));
    if (cidx1 < 0) return;
    const float unit1 = fitq2::bits_to_f32(fitq2::kCodeTable[cidx1].unit_bits);
    const uint8_t* tail = blob + desc.tail_off;
    const int c0 = nb << 7;
    const __half* sv1 = reinterpret_cast<const __half*>(tail + 2 * size_t(K1)) + c0;
    const float* sr1 = reinterpret_cast<const float*>(tail + 2 * size_t(K1 + N1)) + c0;
    const __half* su2 = reinterpret_cast<const __half*>(tail + 2 * size_t(K1) + 6 * size_t(N1)) + c0;
    const int lane = threadIdx.x;
    const int nb_n1 = N1 >> 7;
    for (int s = g0; s < g1; ++s) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lc = 4 * lane + i;
            sm[lc] = part1[size_t(s) * N1 + c0 + lc] * (unit1 * sr1[lc]);
        }
        __syncwarp();
        fwht128_warp(sm, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lc = 4 * lane + i;
            const float u = sm[lc] * (kHadScale * __half2float(sv1[lc]));
            sm[lc] = clamped_relu2(u, relu2_cap) * __half2float(su2[lc]);
        }
        __syncwarp();
        fwht128_warp(sm, lane);
        const float v0 = sm[4 * lane + 0] * kHadScale;
        const float v1 = sm[4 * lane + 1] * kHadScale;
        const float v2 = sm[4 * lane + 2] * kHadScale;
        const float v3 = sm[4 * lane + 3] * kHadScale;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float dx = amax > 1e-30f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = amax > 1e-30f ? (127.0f / amax) : 0.0f;
        int32_t lsum = 0, rsum = 0;
        const float vv[4] = {v0, v1, v2, v3};
        uint32_t packed = 0, rpacked = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = max(-127, min(127, __float2int_rn(vv[i] * inv)));
            const int r = max(-128, min(127, __float2int_rn((vv[i] * inv - float(q)) * 128.0f)));
            packed |= uint32_t(uint8_t(q)) << (8 * i);
            rpacked |= uint32_t(uint8_t(r)) << (8 * i);
            lsum += q; rsum += r;
        }
        reinterpret_cast<uint32_t*>(xq2 + size_t(s) * N1 + c0)[lane] = packed;
        reinterpret_cast<uint32_t*>(xr2 + size_t(s) * N1 + c0)[lane] = rpacked;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
        if (lane == 0) {
            dx2[size_t(s) * nb_n1 + nb] = dx;
            xs2[size_t(s) * nb_n1 + nb] = lsum;
            rs2[size_t(s) * nb_n1 + nb] = rsum;
        }
    }
}

static __global__ void k_basalt_fitq2_w2_epilogue(
    const int32_t* __restrict__ ent_expert_ids,
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const Fitq2GatelessDesc* __restrict__ descs,
    const float* __restrict__ part2,
    float* __restrict__ out,  // [cap_entries, K1] indexed by ent_dst[s]
    int K1, int N1) {
    __shared__ float sm[128];
    const int nb = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;
    const int g0 = grp_start[g], g1 = grp_start[g + 1];
    if (g0 >= g1) return;
    const int e = ent_expert_ids[ent_dst[g0]];
    const auto desc = descs[e];
    const int cidx2 = code_idx_from_type(int(desc.down_type));
    if (cidx2 < 0) return;
    const float unit2 = fitq2::bits_to_f32(fitq2::kCodeTable[cidx2].unit_bits);
    const uint8_t* tail = blob + desc.tail_off;
    const int c0 = nb << 7;
    const __half* sv2 = reinterpret_cast<const __half*>(tail + 2 * size_t(K1) + 8 * size_t(N1)) + c0;
    const float* sr2 = reinterpret_cast<const float*>(tail + 4 * size_t(K1) + 8 * size_t(N1)) + c0;
    const int lane = threadIdx.x;
    for (int s = g0; s < g1; ++s) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lc = 4 * lane + i;
            sm[lc] = part2[size_t(s) * K1 + c0 + lc] * (unit2 * sr2[lc]);
        }
        __syncwarp();
        fwht128_warp(sm, lane);
        float* dst = out + size_t(ent_dst[s]) * K1 + c0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lc = 4 * lane + i;
            dst[lc] = sm[lc] * (kHadScale * __half2float(sv2[lc]));
        }
    }
}

static inline size_t fitq2_grouped_scratch_bytes(int64_t cap_entries, int64_t n_in, int64_t n_out) noexcept {
    auto al = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    return 2 * al(size_t(cap_entries) * size_t(n_in)) +
           al(size_t(cap_entries) * size_t(n_in >> 7) * sizeof(float)) +
           2 * al(size_t(cap_entries) * size_t(n_in >> 7) * sizeof(int32_t)) +
           al(size_t(cap_entries) * size_t(n_out) * sizeof(float)) +
           2 * al(size_t(cap_entries) * size_t(n_out)) +
           al(size_t(cap_entries) * size_t(n_out >> 7) * sizeof(float)) +
           2 * al(size_t(cap_entries) * size_t(n_out >> 7) * sizeof(int32_t)) +
           al(size_t(cap_entries) * size_t(n_in) * sizeof(float));
}

static inline cudaError_t launch_fitq2_expert_grouped_gateless_v8_dev(
    int64_t n_in, int64_t n_out,
    const Fitq2GatelessDesc* expert_descs,
    const int32_t* ent_expert_ids,
    const unsigned long long* grp_ptr,
    const int32_t* grp_start,
    const int32_t* n_groups,
    const int32_t* ent_dst,
    const int32_t* ent_tok,
    int64_t cap_groups,
    int64_t cap_entries,
    const float* x,
    void* scratch,
    float* out,
    cudaStream_t stream,
    int64_t grid_groups = 0,
    float relu2_cap = 16.0f) {
    const int64_t gg = grid_groups > 0 ? grid_groups : cap_groups;
    if (gg <= 0 || cap_entries <= 0) return cudaSuccess;
    auto al = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    uint8_t* cur = static_cast<uint8_t*>(scratch);
    int8_t* xq1 = reinterpret_cast<int8_t*>(cur);    cur += al(size_t(cap_entries) * size_t(n_in));
    int8_t* xr1 = reinterpret_cast<int8_t*>(cur);    cur += al(size_t(cap_entries) * size_t(n_in));
    float* dx1 = reinterpret_cast<float*>(cur);      cur += al(size_t(cap_entries) * size_t(n_in >> 7) * sizeof(float));
    int32_t* xs1 = reinterpret_cast<int32_t*>(cur);  cur += al(size_t(cap_entries) * size_t(n_in >> 7) * sizeof(int32_t));
    int32_t* rs1 = reinterpret_cast<int32_t*>(cur);  cur += al(size_t(cap_entries) * size_t(n_in >> 7) * sizeof(int32_t));
    float* part1 = reinterpret_cast<float*>(cur);    cur += al(size_t(cap_entries) * size_t(n_out) * sizeof(float));
    int8_t* xq2 = reinterpret_cast<int8_t*>(cur);    cur += al(size_t(cap_entries) * size_t(n_out));
    int8_t* xr2 = reinterpret_cast<int8_t*>(cur);    cur += al(size_t(cap_entries) * size_t(n_out));
    float* dx2 = reinterpret_cast<float*>(cur);      cur += al(size_t(cap_entries) * size_t(n_out >> 7) * sizeof(float));
    int32_t* xs2 = reinterpret_cast<int32_t*>(cur);  cur += al(size_t(cap_entries) * size_t(n_out >> 7) * sizeof(int32_t));
    int32_t* rs2 = reinterpret_cast<int32_t*>(cur);  cur += al(size_t(cap_entries) * size_t(n_out >> 7) * sizeof(int32_t));
    float* part2 = reinterpret_cast<float*>(cur);

    const int K1 = int(n_in), N1 = int(n_out);
    k_basalt_fitq2_prep_w1<<<dim3(K1 >> 7, int(gg)), 32, 0, stream>>>(
        x, ent_expert_ids, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, expert_descs,
        xq1, xr1, dx1, xs1, rs1, K1);
    k_basalt_fitq2_grouped_imma<false><<<dim3(N1 >> 7, int(gg)), 128, 0, stream>>>(
        ent_expert_ids, grp_ptr, grp_start, n_groups, ent_dst, expert_descs,
        xq1, xr1, dx1, xs1, rs1, part1, N1, K1);
    k_basalt_fitq2_mid_act<<<dim3(N1 >> 7, int(gg)), 32, 0, stream>>>(
        ent_expert_ids, grp_ptr, grp_start, n_groups, ent_dst, expert_descs,
        part1, xq2, xr2, dx2, xs2, rs2, K1, N1, relu2_cap);
    k_basalt_fitq2_grouped_imma<true><<<dim3(K1 >> 7, int(gg)), 128, 0, stream>>>(
        ent_expert_ids, grp_ptr, grp_start, n_groups, ent_dst, expert_descs,
        xq2, xr2, dx2, xs2, rs2, part2, K1, N1);
    k_basalt_fitq2_w2_epilogue<<<dim3(K1 >> 7, int(gg)), 32, 0, stream>>>(
        ent_expert_ids, grp_ptr, grp_start, n_groups, ent_dst, expert_descs,
        part2, out, K1, N1);
    return cudaGetLastError();
}

static inline cudaError_t launch_fitq2_dequant_mat_f16_multi(
    int type_id, int64_t n_in, int64_t n_out,
    size_t mat_off, size_t suh_off, size_t svh_off, size_t srow_off,
    const void* const* blobs_host, uint16_t* const* dst_host, int n, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    const int cidx = code_idx_from_type(type_id);
    if (cidx < 0 || (n_in & 127) || (n_out & 127)) return cudaErrorInvalidValue;
    const auto info = fitq2::kCodeTable[cidx];
    const float centre = 0.5f * float(info.centre_x2);
    const float unit = fitq2::bits_to_f32(info.unit_bits);
    const int K = int(n_in), N = int(n_out);

    float* d_scr_pool = nullptr;
    const size_t per_mat = size_t(N) * K * sizeof(float);
    cudaError_t err = cudaMalloc(&d_scr_pool, size_t(n) * per_mat);
    if (err != cudaSuccess) return err;

    std::vector<float*> h_scr(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) h_scr[i] = d_scr_pool + size_t(i) * N * K;

    uint8_t* d_ptr_block = nullptr;
    const size_t ptrs_bytes = size_t(n) * (sizeof(uint8_t*) + sizeof(float*) + sizeof(uint16_t*));
    err = cudaMalloc(&d_ptr_block, ptrs_bytes);
    if (err != cudaSuccess) { cudaFree(d_scr_pool); return err; }
    const uint8_t** d_blobs = reinterpret_cast<const uint8_t**>(d_ptr_block);
    float** d_scr = reinterpret_cast<float**>(d_ptr_block + size_t(n) * sizeof(uint8_t*));
    uint16_t** d_dst = reinterpret_cast<uint16_t**>(d_ptr_block + size_t(n) * (sizeof(uint8_t*) + sizeof(float*)));

    cudaMemcpyAsync(d_blobs, blobs_host, size_t(n) * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_scr, h_scr.data(), size_t(n) * sizeof(float*), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_dst, dst_host, size_t(n) * sizeof(uint16_t*), cudaMemcpyHostToDevice, stream);

    k_fitq2_dequant_rot_f32<<<dim3(K >> 4, N >> 4, n), 32, 0, stream>>>(
        d_blobs, mat_off, srow_off, d_scr, n, N, K, info.code_id, info.words_u32, centre, unit);
    k_fitq2_unrot_k_multi<<<dim3(K >> 7, N, n), 32, 0, stream>>>(
        d_blobs, suh_off, d_scr, n, N, K);
    k_fitq2_unrot_n_f16_multi<<<dim3(K, N >> 7, n), 32, 0, stream>>>(
        d_blobs, svh_off, d_scr, d_dst, n, N, K);
    err = cudaStreamSynchronize(stream);
    cudaFree(d_ptr_block);
    cudaFree(d_scr_pool);
    return err;
}

#endif  // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#endif  // defined(__CUDACC__)

}  // namespace basalt_fitq2
