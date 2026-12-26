// SPDX-FileCopyrightText: Copyright (c) 2026 abliter8.ai / RUINmesh contributors
// SPDX-License-Identifier: Apache-2.0
//
// Portable SM80+ (B200 sm_100, RTX 50 sm_120, DGX Spark sm_121) FITQ 2.0 CUDA C++/PTX kernels
// and exact host C++20 warp IMMA emulator for HyperFlare / b12x:
//   - Register-only SWAR decode via scripts/ip609/include/fitq2_swar.h (0 bytes shared LUT)
//   - Fused 128-wide Sylvester Hadamard input rotation (suh +-1) + per-128-block A8 INT8 quant
//   - Exact int32 de-centering via tracked integer block sum: 2 * acc - centre_x2 * sum_a
//   - mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32
//   - Pre-output-Hadamard (unit * fitq_srow) scaling in FP32 -> 128-wide FWHT -> svh sign flip
//   - Standalone fitq2_linear, fitq2_dequant, and fused 2-matrix ungated clamped_relu2 mixed-width MoE

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#  include <cuda_bf16.h>
#  include <cuda_fp16.h>
#  include <cuda_runtime.h>
#endif

#if __has_include("../../include/fitq2_swar.h")
#  include "../../include/fitq2_swar.h"
#elif __has_include("fitq2_swar.h")
#  include "fitq2_swar.h"
#else
#  error "fitq2_b12x_kernel.cuh requires fitq2_swar.h in include path"
#endif

namespace b12x_fitq2 {

static constexpr int kNumFitq2Codes =
    int(sizeof(fitq2::kCodeTable) / sizeof(fitq2::kCodeTable[0]));

// 1 / sqrt(128) = 2^(-3.5)
static constexpr float kInvSqrt128 = 0.08838834764831844294f;
static constexpr double kInvSqrt128_F64 = 0.0883883476483184429409;

// ---------------------------------------------------------------------------
// Portable BF16/FP16 conversion & code metadata lookup (host + device)
// ---------------------------------------------------------------------------

FITQ2_HD float round_f32_to_bf16_f32(float v) {
    uint32_t bits = 0u;
#if defined(__CUDACC__)
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return __bfloat162float(b);
#else
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return v;  // NaN
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &rounded, sizeof(out));
    return out;
#endif
}

FITQ2_HD float clamped_relu2_f32(float x, float clamp_scale = 16.0f) {
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    // Matches b12x ActivationSpec("clamped_relu2", relu2_clamp_scale=16.0):
    // relu(bf16(scale * tanh(x / scale)))^2
    const float scaled = clamp_scale * ::tanhf(x / clamp_scale);
    const float c = round_f32_to_bf16_f32(scaled > 0.0f ? scaled : 0.0f);
    return c * c;
}

FITQ2_HD bool find_code_meta(int32_t code_id, fitq2::CodeMeta& out) {
    const int idx = fitq2::code_index_from_id(code_id);
    if (idx < 0 || idx >= kNumFitq2Codes) {
        return false;
    }
    out = fitq2::kCodeTable[idx];
    return true;
}

FITQ2_HD float unit_f32_from_id(int32_t code_id) {
    fitq2::CodeMeta meta{};
    if (!find_code_meta(code_id, meta)) {
        return 0.0f;
    }
    return fitq2::bits_to_f32(meta.unit_bits);
}

FITQ2_HD int32_t centre_x2_from_id(int32_t code_id) {
    fitq2::CodeMeta meta{};
    if (!find_code_meta(code_id, meta)) {
        return 0;
    }
    return meta.centre_x2;
}

FITQ2_HD int32_t words_u32_from_id(int32_t code_id) {
    fitq2::CodeMeta meta{};
    if (!find_code_meta(code_id, meta)) {
        return 0;
    }
    return meta.words_u32;
}

// ---------------------------------------------------------------------------
// Host C++20 exact FWHT-128 & warp IMMA m16n8k32 emulator
// ---------------------------------------------------------------------------

inline void fwht128_f32(float* x) {
    fitq2::hadamard128_f32(x);
}

inline void fwht128_f64(double* x) {
    for (int stage = 0; stage < 7; ++stage) {
        const int stride = 1 << stage;
        const int step = stride << 1;
        for (int base = 0; base < 128; base += step) {
            for (int off = 0; off < stride; ++off) {
                const double u = x[base + off];
                const double v = x[base + off + stride];
                x[base + off] = u + v;
                x[base + off + stride] = u - v;
            }
        }
    }
    for (int i = 0; i < 128; ++i) {
        x[i] *= kInvSqrt128_F64;
    }
}

inline int8_t quant_s8_rn(float v, float inv_scale) {
    const float scaled = v * inv_scale;
    int32_t q = static_cast<int32_t>(std::nearbyint(scaled));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

// Exact bit-for-bit warp mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 step on CPU.
// Supports both tiled trellis words (tile0, tile1) and raw row-major plain8 uint8 [N, K].
inline void host_warp_imma_m16n8k32_step(
    int32_t code_id,
    const uint32_t* tile0,
    const uint32_t* tile1,
    const uint8_t* plain8_row_base,  // points to row n_base, k=k_offset when non-null
    int plain8_stride_k,
    const int8_t* xq_rows,           // [8, stride_k], active rows 0..n_valid_rows-1
    int n_valid_rows,
    int stride_k,
    int k_offset,
    int32_t acc_lanes[32][4]) {
    uint32_t r4[32][4];
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        const int row = g + ((t & 1) << 3);
        if (code_id == fitq2::CODE_PLAIN8 && plain8_row_base != nullptr) {
            const uint8_t* rp = plain8_row_base + size_t(row) * size_t(plain8_stride_k) + ((t & 2) ? 16 : 0);
            std::memcpy(r4[lane], rp, 16);
        } else {
            const uint32_t* tp = (t & 2) ? tile1 : tile0;
            fitq2::decode_row_by_id(code_id, tp, row, r4[lane]);
        }
    }
    uint32_t a_reg[32][4];
    for (int g = 0; g < 8; ++g) {
        uint32_t s0[4], s1[4], s2[4], s3[4];
        for (int t = 0; t < 4; ++t) {
            const int l = (g << 2) | t;
            const int lx1 = l ^ 1;
            const uint32_t x0 = (lx1 & 1) ? r4[lx1][0] : r4[lx1][1];
            const uint32_t x1 = (lx1 & 1) ? r4[lx1][2] : r4[lx1][3];
            s0[t] = (t & 1) ? x0 : r4[l][0];
            s1[t] = (t & 1) ? r4[l][1] : x0;
            s2[t] = (t & 1) ? x1 : r4[l][2];
            s3[t] = (t & 1) ? r4[l][3] : x1;
        }
        for (int t = 0; t < 4; ++t) {
            const int tx2 = t ^ 2;
            const uint32_t y0 = (tx2 & 2) ? s0[tx2] : s2[tx2];
            const uint32_t y1 = (tx2 & 2) ? s1[tx2] : s3[tx2];
            const int l = (g << 2) | t;
            a_reg[l][0] = (t & 2) ? y0 : s0[t];
            a_reg[l][1] = (t & 2) ? y1 : s1[t];
            a_reg[l][2] = (t & 2) ? s2[t] : y0;
            a_reg[l][3] = (t & 2) ? s3[t] : y1;
        }
    }
    uint32_t b_reg[32][2];
    for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2;
        const int t = lane & 3;
        uint32_t b0 = 0, b1 = 0;
        if (g < n_valid_rows) {
            std::memcpy(&b0, xq_rows + size_t(g) * stride_k + k_offset + 4 * t, 4);
            std::memcpy(&b1, xq_rows + size_t(g) * stride_k + k_offset + 16 + 4 * t, 4);
        }
        b_reg[lane][0] = b0;
        b_reg[lane][1] = b1;
    }

    uint8_t A[16][32];
    int8_t B[32][8];
    for (int g = 0; g < 8; ++g) {
        for (int t = 0; t < 4; ++t) {
            const int l = (g << 2) | t;
            for (int e = 0; e < 4; ++e) {
                A[g][4 * t + e]          = uint8_t((a_reg[l][0] >> (8 * e)) & 0xFFu);
                A[g + 8][4 * t + e]      = uint8_t((a_reg[l][1] >> (8 * e)) & 0xFFu);
                A[g][16 + 4 * t + e]     = uint8_t((a_reg[l][2] >> (8 * e)) & 0xFFu);
                A[g + 8][16 + 4 * t + e] = uint8_t((a_reg[l][3] >> (8 * e)) & 0xFFu);
                B[4 * t + e][g]          = int8_t(uint8_t((b_reg[l][0] >> (8 * e)) & 0xFFu));
                B[16 + 4 * t + e][g]     = int8_t(uint8_t((b_reg[l][1] >> (8 * e)) & 0xFFu));
            }
        }
    }
    for (int g = 0; g < 8; ++g) {
        for (int t = 0; t < 4; ++t) {
            const int l = (g << 2) | t;
            const int m0 = 2 * t;
            const int m1 = 2 * t + 1;
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (int kk = 0; kk < 32; ++kk) {
                d0 += int32_t(A[g][kk]) * int32_t(B[kk][m0]);
                d1 += int32_t(A[g][kk]) * int32_t(B[kk][m1]);
                d2 += int32_t(A[g + 8][kk]) * int32_t(B[kk][m0]);
                d3 += int32_t(A[g + 8][kk]) * int32_t(B[kk][m1]);
            }
            acc_lanes[l][0] += d0;
            acc_lanes[l][1] += d1;
            acc_lanes[l][2] += d2;
            acc_lanes[l][3] += d3;
        }
    }
}

// Host end-to-end exact FITQ 2.0 linear forward (block-128 RHT + A8 + warp IMMA + 2*acc - centre_x2*sum_a
// + pre-output-FWHT unit*srow + output FWHT + svh).
inline void host_fitq2_linear_f32(
    int M,
    int N,
    int K,
    int32_t code_id,
    const uint32_t* trellis_u32,   // [K/16, N/16, words_u32] or nullptr if raw plain8
    const uint8_t* plain8_u8,      // [N, K] row-major raw uint8 when non-null and CODE_PLAIN8
    const float* suh,              // [K] or nullptr (+1)
    const float* svh,              // [N] or nullptr (+1)
    const float* srow,             // [N]
    float unit_override,           // <=0 uses code table unit
    const float* x,                // [M, K]
    float* y                       // [M, N]
) {
    fitq2::CodeMeta meta{};
    if (!find_code_meta(code_id, meta)) {
        return;
    }
    const int words_u32 = meta.words_u32;
    const int32_t centre_x2 = meta.centre_x2;
    const float unit = (unit_override > 0.0f) ? unit_override : fitq2::bits_to_f32(meta.unit_bits);
    const int kt_all = K / 16;
    const int nt_all = N / 16;
    const int nkb = K / 128;

    // 1. Input suh + 128-wide FWHT + per-128-block A8 INT8 quant
    int8_t* xq = new int8_t[size_t(M) * size_t(K)];
    float* dx = new float[size_t(M) * size_t(nkb)];
    int32_t* sum_a = new int32_t[size_t(M) * size_t(nkb)];

    for (int m = 0; m < M; ++m) {
        for (int kb = 0; kb < nkb; ++kb) {
            float blk[128];
            const int base_k = kb * 128;
            for (int i = 0; i < 128; ++i) {
                const float s = (suh != nullptr) ? suh[base_k + i] : 1.0f;
                blk[i] = x[size_t(m) * K + base_k + i] * s;
            }
            fwht128_f32(blk);
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) {
                const float av = std::fabs(blk[i]);
                if (av > amax) amax = av;
            }
            const float scale = (amax / 127.0f > 1e-12f) ? (amax / 127.0f) : 1e-12f;
            const float inv = 1.0f / scale;
            dx[size_t(m) * nkb + kb] = scale;
            int32_t sa = 0;
            for (int i = 0; i < 128; ++i) {
                const int8_t qv = quant_s8_rn(blk[i], inv);
                xq[size_t(m) * K + base_k + i] = qv;
                sa += int32_t(qv);
            }
            sum_a[size_t(m) * nkb + kb] = sa;
        }
    }

    // 2. Warp IMMA across 128-wide output blocks (up to 8 tokens per warp pass)
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int n_valid = (M - m0 < 8) ? (M - m0) : 8;
        for (int n0 = 0; n0 < N; n0 += 128) {
            float out_blk[8][128];
            std::memset(out_blk, 0, sizeof(out_blk));
            for (int sub = 0; sub < 8; ++sub) {
                const int nt = (n0 >> 4) + sub;
                float sub_acc[16][8];
                std::memset(sub_acc, 0, sizeof(sub_acc));

                for (int kb = 0; kb < nkb; ++kb) {
                    int32_t acc_lanes[32][4];
                    std::memset(acc_lanes, 0, sizeof(acc_lanes));
                    for (int step = 0; step < 4; ++step) {
                        const int kt0 = kb * 8 + step * 2;
                        const int kt1 = kt0 + 1;
                        const uint32_t* t0 =
                            (trellis_u32 != nullptr)
                                ? (trellis_u32 + (size_t(kt0) * nt_all + nt) * words_u32)
                                : nullptr;
                        const uint32_t* t1 =
                            (trellis_u32 != nullptr)
                                ? (trellis_u32 + (size_t(kt1) * nt_all + nt) * words_u32)
                                : nullptr;
                        const uint8_t* p8 =
                            (code_id == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr)
                                ? (plain8_u8 + size_t(nt * 16) * K + kb * 128 + step * 32)
                                : nullptr;
                        host_warp_imma_m16n8k32_step(
                            code_id,
                            t0,
                            t1,
                            p8,
                            K,
                            xq + size_t(m0) * K,
                            n_valid,
                            K,
                            kb * 128 + step * 32,
                            acc_lanes);
                    }
                    for (int g = 0; g < 8; ++g) {
                        for (int t = 0; t < 4; ++t) {
                            const int l = (g << 2) | t;
                            const int r_even = g;
                            const int r_odd = g + 8;
                            const int tok0 = 2 * t;
                            const int tok1 = 2 * t + 1;
                            if (tok0 < n_valid) {
                                const int32_t sa0 = sum_a[size_t(m0 + tok0) * nkb + kb];
                                const float sc0 = 0.5f * dx[size_t(m0 + tok0) * nkb + kb];
                                const int32_t d2_e = 2 * acc_lanes[l][0] - centre_x2 * sa0;
                                const int32_t d2_o = 2 * acc_lanes[l][2] - centre_x2 * sa0;
                                sub_acc[r_even][tok0] += float(d2_e) * sc0;
                                sub_acc[r_odd][tok0] += float(d2_o) * sc0;
                            }
                            if (tok1 < n_valid) {
                                const int32_t sa1 = sum_a[size_t(m0 + tok1) * nkb + kb];
                                const float sc1 = 0.5f * dx[size_t(m0 + tok1) * nkb + kb];
                                const int32_t d2_e = 2 * acc_lanes[l][1] - centre_x2 * sa1;
                                const int32_t d2_o = 2 * acc_lanes[l][3] - centre_x2 * sa1;
                                sub_acc[r_even][tok1] += float(d2_e) * sc1;
                                sub_acc[r_odd][tok1] += float(d2_o) * sc1;
                            }
                        }
                    }
                }
                // Pre-output-Hadamard (unit * srow) scaling in FP32
                for (int r = 0; r < 16; ++r) {
                    const float rs = unit * srow[n0 + sub * 16 + r];
                    for (int tok = 0; tok < n_valid; ++tok) {
                        out_blk[tok][sub * 16 + r] = sub_acc[r][tok] * rs;
                    }
                }
            }
            for (int tok = 0; tok < n_valid; ++tok) {
                fwht128_f32(out_blk[tok]);
                for (int i = 0; i < 128; ++i) {
                    const float sv = (svh != nullptr) ? svh[n0 + i] : 1.0f;
                    y[size_t(m0 + tok) * N + n0 + i] = out_blk[tok][i] * sv;
                }
            }
        }
    }

    (void)kt_all;
    delete[] xq;
    delete[] dx;
    delete[] sum_a;
}

// ===========================================================================
// Device CUDA Kernels (SM80+ portable PTX: B200 sm_100, RTX 50 sm_120, Spark sm_121)
// ===========================================================================
#if defined(__CUDACC__)

struct MoeGroupTask {
    int32_t expert_id;
    int32_t count;          // 1..8
    int32_t pair_idx[8];
    int32_t token_idx[8];
    float   weight[8];
};

template <typename T>
__device__ __forceinline__ float load_as_f32(const T* p) {
    return float(*p);
}

template <>
__device__ __forceinline__ float load_as_f32<__half>(const __half* p) {
    return __half2float(*p);
}

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}

template <typename T>
__device__ __forceinline__ void store_from_f32(T* p, float v) {
    *p = T(v);
}

template <>
__device__ __forceinline__ void store_from_f32<__half>(__half* p, float v) {
    *p = __float2half_rn(v);
}

template <>
__device__ __forceinline__ void store_from_f32<__nv_bfloat16>(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16_rn(v);
}

__device__ __forceinline__ void fwht128_warp(float* smem128, int lane) {
    #pragma unroll
    for (int stage = 0; stage < 7; ++stage) {
        const int stride = 1 << stage;
        const int mask = stride - 1;
        #pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int pair_id = lane + item * 32;
            const int i0 = ((pair_id >> stage) << (stage + 1)) + (pair_id & mask);
            const int i1 = i0 + stride;
            const float u = smem128[i0];
            const float v = smem128[i1];
            smem128[i0] = u + v;
            smem128[i1] = u - v;
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void mma_u8_s8_m16n8k32(
    int32_t (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    for (int sub_t = 0; sub_t < 4; ++sub_t) {
        const int src_a = (g << 2) | sub_t;
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, a[0], src_a);
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, a[1], src_a);
        const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, a[2], src_a);
        const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, a[3], src_a);
        const int n0 = 2 * t, n1 = 2 * t + 1;
        const uint32_t b0_n0 = __shfl_sync(0xFFFFFFFFu, b[0], (n0 << 2) | sub_t);
        const uint32_t b1_n0 = __shfl_sync(0xFFFFFFFFu, b[1], (n0 << 2) | sub_t);
        const uint32_t b0_n1 = __shfl_sync(0xFFFFFFFFu, b[0], (n1 << 2) | sub_t);
        const uint32_t b1_n1 = __shfl_sync(0xFFFFFFFFu, b[1], (n1 << 2) | sub_t);
        for (int e = 0; e < 4; ++e) {
            const int sh = 8 * e;
            const int32_t u00 = int32_t((a0 >> sh) & 0xFFu);
            const int32_t u10 = int32_t((a1 >> sh) & 0xFFu);
            const int32_t u01 = int32_t((a2 >> sh) & 0xFFu);
            const int32_t u11 = int32_t((a3 >> sh) & 0xFFu);
            const int32_t s0_n0 = int32_t(int8_t((b0_n0 >> sh) & 0xFFu));
            const int32_t s1_n0 = int32_t(int8_t((b1_n0 >> sh) & 0xFFu));
            const int32_t s0_n1 = int32_t(int8_t((b0_n1 >> sh) & 0xFFu));
            const int32_t s1_n1 = int32_t(int8_t((b1_n1 >> sh) & 0xFFu));
            d[0] += u00 * s0_n0 + u01 * s1_n0;
            d[1] += u00 * s0_n1 + u01 * s1_n1;
            d[2] += u10 * s0_n0 + u11 * s1_n0;
            d[3] += u10 * s0_n1 + u11 * s1_n1;
        }
    }
#endif
}

__device__ __forceinline__ void warp_decode_a_k32(
    int32_t code_id,
    const uint32_t* __restrict__ tile0,
    const uint32_t* __restrict__ tile1,
    const uint8_t* __restrict__ plain8_row_base,
    int plain8_stride_k,
    int lane,
    uint32_t (&a)[4]) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row = g + ((t & 1) << 3);
    uint32_t r4[4];
    if (code_id == fitq2::CODE_PLAIN8 && plain8_row_base != nullptr) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(
            plain8_row_base + size_t(row) * size_t(plain8_stride_k) + ((t & 2) ? 16 : 0));
        r4[0] = p[0];
        r4[1] = p[1];
        r4[2] = p[2];
        r4[3] = p[3];
    } else {
        const uint32_t* tp = (t & 2) ? tile1 : tile0;
        fitq2::decode_row_by_id(code_id, tp, row, r4);
    }

    uint32_t x0 = (t & 1) ? r4[0] : r4[1];
    uint32_t x1 = (t & 1) ? r4[2] : r4[3];
    x0 = __shfl_xor_sync(0xFFFFFFFFu, x0, 1);
    x1 = __shfl_xor_sync(0xFFFFFFFFu, x1, 1);
    const uint32_t s0 = (t & 1) ? x0 : r4[0];
    const uint32_t s1 = (t & 1) ? r4[1] : x0;
    const uint32_t s2 = (t & 1) ? x1 : r4[2];
    const uint32_t s3 = (t & 1) ? r4[3] : x1;

    uint32_t y0 = (t & 2) ? s0 : s2;
    uint32_t y1 = (t & 2) ? s1 : s3;
    y0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 2);
    y1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 2);
    a[0] = (t & 2) ? y0 : s0;
    a[1] = (t & 2) ? y1 : s1;
    a[2] = (t & 2) ? s2 : y0;
    a[3] = (t & 2) ? s3 : y1;
}

// Two signed bytes share the same scale. The second keeps the rounding
// residual, which matters when a second projection follows the nonlinearity.
__device__ __forceinline__ int32_t pack_activation(int8_t* dst, int lane,
        float v0, float v1, float v2, float v3, float inv) {
    const float values[4] = {v0, v1, v2, v3};
    uint32_t high = 0, low = 0;
    int32_t sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = values[i] * inv;
        int q = __float2int_rn(v);
        int r = __float2int_rn((v - float(q)) * 128.f);
        high |= uint32_t(uint8_t(q)) << (8 * i);
        low |= uint32_t(uint8_t(r)) << (8 * i);
        sum += 128 * q + r;
    }
    auto* out = reinterpret_cast<uint32_t*>(dst);
    out[lane] = high;
    out[32 + lane] = low;
    return sum;
}

__device__ __forceinline__ void warp_quant_block128_a8(
    float* __restrict__ smem128,
    int lane,
    int8_t* __restrict__ xq_dst128,
    float* __restrict__ dx_dst,
    int32_t* __restrict__ sa_dst) {
    fwht128_warp(smem128, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem128[lane * 4 + i] *= kInvSqrt128;
    }
    __syncwarp();

    const float v0 = smem128[lane * 4 + 0];
    const float v1 = smem128[lane * 4 + 1];
    const float v2 = smem128[lane * 4 + 2];
    const float v3 = smem128[lane * 4 + 3];
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float dx = fmaxf(amax / 127.0f, 1e-12f);
    const float inv = 1.0f / dx;
    int32_t sa = pack_activation(xq_dst128, lane, v0, v1, v2, v3, inv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sa += __shfl_xor_sync(0xFFFFFFFFu, sa, off);
    }
    if (lane == 0) {
        *dx_dst = dx * (1.f / 128.f);
        *sa_dst = sa;
    }
}

// ---------------------------------------------------------------------------
// 1. Standalone dense dequantizer (Trellis or raw Plain8 -> [N, K])
// ---------------------------------------------------------------------------

template <typename ScaleT>
__global__ void k_fitq2_dequant_decode_rot(
    int32_t code_id,
    int words_u32,
    int32_t centre_x2,
    float unit,
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const float* __restrict__ srow,
    float* __restrict__ rot_nk,  // [N, K]
    int N,
    int K) {
    const int ti = blockIdx.x;  // K/16
    const int tj = blockIdx.y;  // N/16
    const int lane = threadIdx.x & 31;
    const int nt_all = N >> 4;
    const float centre = 0.5f * float(centre_x2);

    if (lane < 16) {
        const int n_row = tj * 16 + lane;
        const float rs = unit * srow[n_row];
        if (code_id == fitq2::CODE_PLAIN8 && plain8_u8 != nullptr) {
            const uint8_t* src = plain8_u8 + size_t(n_row) * K + ti * 16;
            float* dst = rot_nk + size_t(n_row) * K + ti * 16;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                dst[c] = (float(src[c]) - centre) * rs;
            }
        } else {
            const uint32_t* tile = trellis_u32 + (size_t(ti) * nt_all + tj) * words_u32;
            uint32_t r4[4];
            fitq2::decode_row_by_id(code_id, tile, lane, r4);
            float* dst = rot_nk + size_t(n_row) * K + ti * 16;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t u = r4[w];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t qv = uint8_t((u >> (8 * b)) & 0xFFu);
                    dst[w * 4 + b] = (float(qv) - centre) * rs;
                }
            }
        }
    }
}

template <typename OutT, typename ScaleT>
__global__ void k_fitq2_dequant_fwht_rows_and_cols(
    const float* __restrict__ rot_nk,  // [N, K]
    const ScaleT* __restrict__ suh,
    const ScaleT* __restrict__ svh,
    OutT* __restrict__ out_nk,         // [N, K]
    float* __restrict__ tmp_nk,        // [N, K] intermediate
    int N,
    int K,
    bool pass_cols_first) {
    __shared__ float smem[128];
    const int lane = threadIdx.x & 31;
    if (pass_cols_first) {
        // Phase 1: for each row n (blockIdx.y) and 128-wide K block (blockIdx.x): FWHT along K, apply suh
        const int n = blockIdx.y;
        const int kb = blockIdx.x;
        const int k0 = kb * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            smem[lane * 4 + i] = rot_nk[size_t(n) * K + k0 + lane * 4 + i];
        }
        __syncwarp();
        fwht128_warp(smem, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = k0 + lane * 4 + i;
            const float s = (suh != nullptr) ? load_as_f32(&suh[c]) : 1.0f;
            tmp_nk[size_t(n) * K + c] = smem[lane * 4 + i] * kInvSqrt128 * s;
        }
    } else {
        // Phase 2: for each col k (blockIdx.x) and 128-wide N block (blockIdx.y): FWHT along N, apply svh
        const int k = blockIdx.x;
        const int nb = blockIdx.y;
        const int n0 = nb * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            smem[lane * 4 + i] = tmp_nk[size_t(n0 + lane * 4 + i) * K + k];
        }
        __syncwarp();
        fwht128_warp(smem, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = n0 + lane * 4 + i;
            const float s = (svh != nullptr) ? load_as_f32(&svh[r]) : 1.0f;
            store_from_f32(&out_nk[size_t(r) * K + k], smem[lane * 4 + i] * kInvSqrt128 * s);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Standalone fitq2_linear kernels (prep A8 + IMMA + SK epilogue)
// ---------------------------------------------------------------------------

template <typename InT, typename ScaleT>
__global__ void k_fitq2_prep_x_a8(
    const InT* __restrict__ x,      // [M, K]
    const ScaleT* __restrict__ suh, // [K] or nullptr
    int8_t* __restrict__ xq_out,    // [M, K]
    float* __restrict__ dx_out,     // [M, K/128]
    int32_t* __restrict__ sa_out,   // [M, K/128]
    int M,
    int K) {
    const int kb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int nkb = K >> 7;
    const int base_k = kb * 128;

    __shared__ float smem[128];
    const InT* xp = x + size_t(m) * K + base_k;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = lane * 4 + i;
        const float s = (suh != nullptr) ? load_as_f32(&suh[base_k + idx]) : 1.0f;
        smem[idx] = load_as_f32(&xp[idx]) * s;
    }
    __syncwarp();
    warp_quant_block128_a8(
        smem,
        lane,
        xq_out + 2 * (size_t(m) * K + base_k),
        dx_out + size_t(m) * nkb + kb,
        sa_out + size_t(m) * nkb + kb);
}

template <typename OutT, typename ScaleT, bool SplitK>
__global__ void __launch_bounds__(128) k_fitq2_linear_imma(
    int32_t code_id,
    int words_u32,
    int32_t centre_x2,
    float unit,
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx,
    const int32_t* __restrict__ sum_a,
    const float* __restrict__ srow,
    const ScaleT* __restrict__ svh,
    float* __restrict__ sk_partials,  // [sk, M, N] when SplitK
    OutT* __restrict__ y,             // [M, N] when !SplitK
    int M,
    int N,
    int K,
    int sk) {
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 8;
    const int sk_id = blockIdx.z;
    const int n_valid = (M - m0 < 8) ? (M - m0) : 8;
    if (n_valid <= 0) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nt_all = N >> 4;
    const int nkb = K >> 7;

    const int kb_per_sk = (nkb + sk - 1) / sk;
    const int kb0 = sk_id * kb_per_sk;
    const int kb1 = (kb0 + kb_per_sk < nkb) ? (kb0 + kb_per_sk) : nkb;

    __shared__ uint32_t smem_xq_u32[8][64];
    __shared__ float smem_dx[8];
    __shared__ int32_t smem_sa[8];

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int nt0 = (n0 >> 4) + wid * 2;
    const int nt1 = nt0 + 1;

    for (int kb = kb0; kb < kb1; ++kb) {
        if (threadIdx.x < n_valid) {
            smem_dx[threadIdx.x] = dx[size_t(m0 + threadIdx.x) * nkb + kb];
            smem_sa[threadIdx.x] = sum_a[size_t(m0 + threadIdx.x) * nkb + kb];
        } else if (threadIdx.x < 8) {
            smem_dx[threadIdx.x] = 0.0f;
            smem_sa[threadIdx.x] = 0;
        }
        // Cooperative load of up to 8 pairs of 128-byte activation blocks (4 words per thread)
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = threadIdx.x + pass * 128;
            const int rm = idx >> 6;
            const int col32 = idx & 63;
            smem_xq_u32[rm][col32] = (rm < n_valid)
                ? reinterpret_cast<const uint32_t*>(xq + 2 * (size_t(m0 + rm) * K + kb * 128))[col32]
                : 0u;
        }
        __syncthreads();

        int32_t res0[4] = {}, res1[4] = {};
        int32_t iacc0[4] = {0, 0, 0, 0};
        int32_t iacc1[4] = {0, 0, 0, 0};

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kt0 = kb * 8 + step * 2;
            const int kt1 = kt0 + 1;
            const uint32_t b[2] = {
                (g < n_valid) ? smem_xq_u32[g][step * 8 + t] : 0u,
                (g < n_valid) ? smem_xq_u32[g][step * 8 + 4 + t] : 0u,
            };
            const uint32_t residual[2] = {
                smem_xq_u32[g][32 + step * 8 + t],
                smem_xq_u32[g][36 + step * 8 + t],
            };
            const uint32_t* t00 = trellis_u32 ? (trellis_u32 + (size_t(kt0) * nt_all + nt0) * words_u32) : nullptr;
            const uint32_t* t10 = trellis_u32 ? (trellis_u32 + (size_t(kt1) * nt_all + nt0) * words_u32) : nullptr;
            const uint8_t* p0 = (code_id == fitq2::CODE_PLAIN8 && plain8_u8)
                ? (plain8_u8 + size_t(nt0 * 16) * K + kb * 128 + step * 32)
                : nullptr;
            uint32_t a0[4];
            warp_decode_a_k32(code_id, t00, t10, p0, K, lane, a0);
            mma_u8_s8_m16n8k32(iacc0, a0, b);
            mma_u8_s8_m16n8k32(res0, a0, residual);

            const uint32_t* t01 = trellis_u32 ? (trellis_u32 + (size_t(kt0) * nt_all + nt1) * words_u32) : nullptr;
            const uint32_t* t11 = trellis_u32 ? (trellis_u32 + (size_t(kt1) * nt_all + nt1) * words_u32) : nullptr;
            const uint8_t* p1 = (code_id == fitq2::CODE_PLAIN8 && plain8_u8)
                ? (plain8_u8 + size_t(nt1 * 16) * K + kb * 128 + step * 32)
                : nullptr;
            uint32_t a1[4];
            warp_decode_a_k32(code_id, t01, t11, p1, K, lane, a1);
            mma_u8_s8_m16n8k32(iacc1, a1, b);
            mma_u8_s8_m16n8k32(res1, a1, residual);
        }

        const int tok0 = 2 * t;
        const int tok1 = 2 * t + 1;
        const float sc0 = 0.5f * smem_dx[tok0];
        const float sc1 = 0.5f * smem_dx[tok1];
        const int32_t sa0 = smem_sa[tok0];
        const int32_t sa1 = smem_sa[tok1];

        facc0[0] += float(2 * (128 * iacc0[0] + res0[0]) - centre_x2 * sa0) * sc0;
        facc0[1] += float(2 * (128 * iacc0[1] + res0[1]) - centre_x2 * sa1) * sc1;
        facc0[2] += float(2 * (128 * iacc0[2] + res0[2]) - centre_x2 * sa0) * sc0;
        facc0[3] += float(2 * (128 * iacc0[3] + res0[3]) - centre_x2 * sa1) * sc1;

        facc1[0] += float(2 * (128 * iacc1[0] + res1[0]) - centre_x2 * sa0) * sc0;
        facc1[1] += float(2 * (128 * iacc1[1] + res1[1]) - centre_x2 * sa1) * sc1;
        facc1[2] += float(2 * (128 * iacc1[2] + res1[2]) - centre_x2 * sa0) * sc0;
        facc1[3] += float(2 * (128 * iacc1[3] + res1[3]) - centre_x2 * sa1) * sc1;

        __syncthreads();
    }

    const int tok0 = 2 * t;
    const int tok1 = 2 * t + 1;
    if constexpr (SplitK) {
        const int r0_e = nt0 * 16 + g;
        const int r0_o = nt0 * 16 + g + 8;
        const int r1_e = nt1 * 16 + g;
        const int r1_o = nt1 * 16 + g + 8;
        const size_t sk_base = size_t(sk_id) * M * N;
        if (tok0 < n_valid) {
            sk_partials[sk_base + size_t(m0 + tok0) * N + r0_e] = facc0[0];
            sk_partials[sk_base + size_t(m0 + tok0) * N + r0_o] = facc0[2];
            sk_partials[sk_base + size_t(m0 + tok0) * N + r1_e] = facc1[0];
            sk_partials[sk_base + size_t(m0 + tok0) * N + r1_o] = facc1[2];
        }
        if (tok1 < n_valid) {
            sk_partials[sk_base + size_t(m0 + tok1) * N + r0_e] = facc0[1];
            sk_partials[sk_base + size_t(m0 + tok1) * N + r0_o] = facc0[3];
            sk_partials[sk_base + size_t(m0 + tok1) * N + r1_e] = facc1[1];
            sk_partials[sk_base + size_t(m0 + tok1) * N + r1_o] = facc1[3];
        }
    } else {
        // Fused epilogue directly in CTA using shared [8][128] float buffer (4 KiB)
        __shared__ float smem_out[8][128];
        const int n_loc0_e = wid * 32 + g;
        const int n_loc0_o = wid * 32 + g + 8;
        const int n_loc1_e = wid * 32 + 16 + g;
        const int n_loc1_o = wid * 32 + 16 + g + 8;
        const float rs0_e = unit * srow[n0 + n_loc0_e];
        const float rs0_o = unit * srow[n0 + n_loc0_o];
        const float rs1_e = unit * srow[n0 + n_loc1_e];
        const float rs1_o = unit * srow[n0 + n_loc1_o];
        if (tok0 < n_valid) {
            smem_out[tok0][n_loc0_e] = facc0[0] * rs0_e;
            smem_out[tok0][n_loc0_o] = facc0[2] * rs0_o;
            smem_out[tok0][n_loc1_e] = facc1[0] * rs1_e;
            smem_out[tok0][n_loc1_o] = facc1[2] * rs1_o;
        }
        if (tok1 < n_valid) {
            smem_out[tok1][n_loc0_e] = facc0[1] * rs0_e;
            smem_out[tok1][n_loc0_o] = facc0[3] * rs0_o;
            smem_out[tok1][n_loc1_e] = facc1[1] * rs1_e;
            smem_out[tok1][n_loc1_o] = facc1[3] * rs1_o;
        }
        __syncthreads();
        // 4 warps cover up to 8 tokens: warp wid handles tok = wid and tok = wid + 4
        for (int m_off = wid; m_off < n_valid; m_off += 4) {
            fwht128_warp(smem_out[m_off], lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = lane * 4 + i;
                const float sv = (svh != nullptr) ? load_as_f32(&svh[n0 + c]) : 1.0f;
                store_from_f32(
                    &y[size_t(m0 + m_off) * N + n0 + c],
                    smem_out[m_off][c] * kInvSqrt128 * sv);
            }
        }
    }
}

template <typename OutT, typename ScaleT>
__global__ void k_fitq2_linear_sk_epilogue(
    const float* __restrict__ sk_partials,  // [sk, M, N]
    float unit,
    const float* __restrict__ srow,
    const ScaleT* __restrict__ svh,
    OutT* __restrict__ y,
    int M,
    int N,
    int sk) {
    const int n0 = blockIdx.x * 128;
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    __shared__ float smem[128];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = lane * 4 + i;
        float acc = 0.0f;
        for (int s = 0; s < sk; ++s) {
            acc += sk_partials[(size_t(s) * M + m) * N + n0 + c];
        }
        smem[c] = acc * (unit * srow[n0 + c]);
    }
    __syncwarp();
    fwht128_warp(smem, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = lane * 4 + i;
        const float sv = (svh != nullptr) ? load_as_f32(&svh[n0 + c]) : 1.0f;
        store_from_f32(&y[size_t(m) * N + n0 + c], smem[c] * kInvSqrt128 * sv);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Mixed-Width Ungated Clamped-ReLU^2 MoE Kernels (Grouped <=8 tokens/warp)
// ---------------------------------------------------------------------------

__global__ void k_build_moe_tasks_t1(
    const int32_t* __restrict__ topk_ids,    // [T, topk]
    const float* __restrict__ topk_weights,  // [T, topk]
    const int32_t* __restrict__ valid_tokens_ptr,
    MoeGroupTask* __restrict__ tasks,
    int32_t* __restrict__ num_tasks_out,
    int E,
    int topk) {
    if (threadIdx.x != 0) return;
    const int valid_t = (valid_tokens_ptr != nullptr) ? *valid_tokens_ptr : 1;
    if (valid_t <= 0) {
        *num_tasks_out = 0;
        return;
    }
    int n_tasks = 0;
    for (int k = 0; k < topk; ++k) {
        const int32_t eid = topk_ids[k];
        if (eid >= 0 && eid < E) {
            MoeGroupTask t{};
            t.expert_id = eid;
            t.count = 1;
            t.pair_idx[0] = k;
            t.token_idx[0] = 0;
            t.weight[0] = topk_weights[k];
            tasks[n_tasks++] = t;
        }
    }
    *num_tasks_out = n_tasks;
}

// Single-block deterministic grouped scheduler packing up to 8 tokens sharing the same expert_id
__global__ void k_build_moe_tasks_grouped(
    const int32_t* __restrict__ topk_ids,    // [T, topk]
    const float* __restrict__ topk_weights,  // [T, topk]
    const int32_t* __restrict__ valid_tokens_ptr,
    MoeGroupTask* __restrict__ tasks,
    int32_t* __restrict__ num_tasks_out,
    int T,
    int E,
    int topk,
    int32_t* __restrict__ scratch_expert_counts,  // [E]
    int32_t* __restrict__ scratch_expert_bases,   // [E]
    int32_t* __restrict__ scratch_pair_sorted     // [T * topk]
) {
    if (threadIdx.x != 0) return;
    const int valid_t = (valid_tokens_ptr != nullptr) ? min(*valid_tokens_ptr, T) : T;
    for (int e = 0; e < E; ++e) {
        scratch_expert_counts[e] = 0;
    }
    const int active_pairs = valid_t * topk;
    for (int p = 0; p < active_pairs; ++p) {
        const int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < E) {
            scratch_expert_counts[eid] += 1;
        }
    }
    int offset = 0;
    int task_cursor = 0;
    for (int e = 0; e < E; ++e) {
        const int c = scratch_expert_counts[e];
        scratch_expert_bases[e] = offset;
        scratch_expert_counts[e] = 0;  // reset to act as write cursor
        offset += c;
    }
    for (int p = 0; p < active_pairs; ++p) {
        const int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < E) {
            const int pos = scratch_expert_bases[eid] + scratch_expert_counts[eid]++;
            scratch_pair_sorted[pos] = p;
        }
    }
    for (int e = 0; e < E; ++e) {
        const int c = scratch_expert_counts[e];
        const int base = scratch_expert_bases[e];
        for (int s = 0; s < c; s += 8) {
            const int cnt = (c - s < 8) ? (c - s) : 8;
            MoeGroupTask t{};
            t.expert_id = e;
            t.count = cnt;
            for (int i = 0; i < cnt; ++i) {
                const int p = scratch_pair_sorted[base + s + i];
                t.pair_idx[i] = p;
                t.token_idx[i] = p / topk;
                t.weight[i] = topk_weights[p];
            }
            tasks[task_cursor++] = t;
        }
    }
    *num_tasks_out = task_cursor;
}

template <typename InT, typename ScaleT>
__global__ void k_fitq2_moe_prep_w1(
    const InT* __restrict__ x,               // [T, K1]
    const int32_t* __restrict__ topk_ids,    // [T, topk]
    const int32_t* __restrict__ valid_tokens_ptr,
    const ScaleT* __restrict__ suh1,         // [E, K1] or [K1]
    int64_t suh1_stride_e,
    int8_t* __restrict__ xq1,                // [T * topk, K1]
    float* __restrict__ dx1,                 // [T * topk, K1/128]
    int32_t* __restrict__ sa1,               // [T * topk, K1/128]
    int T,
    int E,
    int topk,
    int K1) {
    const int kb = blockIdx.x;
    const int pair_id = blockIdx.y;
    const int t = pair_id / topk;
    const int valid_t = (valid_tokens_ptr != nullptr) ? min(*valid_tokens_ptr, T) : T;
    if (t >= valid_t) return;
    const int32_t eid = topk_ids[pair_id];
    if (eid < 0 || eid >= E) return;

    const int lane = threadIdx.x & 31;
    const int nkb = K1 >> 7;
    const int base_k = kb * 128;

    __shared__ float smem[128];
    const InT* xp = x + size_t(t) * K1 + base_k;
    const ScaleT* sp = suh1 + size_t(eid) * size_t(suh1_stride_e) + base_k;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = lane * 4 + i;
        smem[idx] = load_as_f32(&xp[idx]) * load_as_f32(&sp[idx]);
    }
    __syncwarp();
    warp_quant_block128_a8(
        smem,
        lane,
        xq1 + 2 * (size_t(pair_id) * K1 + base_k),
        dx1 + size_t(pair_id) * nkb + kb,
        sa1 + size_t(pair_id) * nkb + kb);
}

template <int PROJ_IDX>
__global__ void __launch_bounds__(128) k_fitq2_moe_imma_grouped(
    const MoeGroupTask* __restrict__ tasks,
    const int32_t* __restrict__ num_tasks_ptr,
    const uint32_t* __restrict__ trellis_pool,
    const uint8_t* __restrict__ plain8_pool,  // nullable
    const int64_t* __restrict__ w_offsets,    // [E, 2]
    const int32_t* __restrict__ w_codes,      // [E, 2]
    const int8_t* __restrict__ xq,            // [max_pairs, K]
    const float* __restrict__ dx,             // [max_pairs, K/128]
    const int32_t* __restrict__ sa,           // [max_pairs, K/128]
    float* __restrict__ partials,             // [sk, max_pairs, N]
    int max_pairs,
    int N,
    int K,
    int sk) {
    const int task_id = blockIdx.y;
    if (task_id >= *num_tasks_ptr) return;
    const MoeGroupTask task = tasks[task_id];
    const int eid = task.expert_id;
    const int n_valid = task.count;
    if (eid < 0 || n_valid <= 0) return;

    const int32_t code_id = w_codes[eid * 2 + PROJ_IDX];
    const fitq2::CodeMeta meta = fitq2::kCodeTable[fitq2::code_index_from_id(code_id)];
    const int words_u32 = meta.words_u32;
    const int32_t centre_x2 = meta.centre_x2;
    const int64_t off = w_offsets[eid * 2 + PROJ_IDX];
    const bool is_raw_p8 = (code_id == fitq2::CODE_PLAIN8 && plain8_pool != nullptr);
    const uint32_t* e_trellis = is_raw_p8 ? nullptr : (trellis_pool + off);
    const uint8_t* e_plain8 = is_raw_p8 ? (plain8_pool + off) : nullptr;

    const int n0 = blockIdx.x * 128;
    const int sk_id = blockIdx.z;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nt_all = N >> 4;
    const int nkb = K >> 7;

    const int kb_per_sk = (nkb + sk - 1) / sk;
    const int kb0 = sk_id * kb_per_sk;
    const int kb1 = (kb0 + kb_per_sk < nkb) ? (kb0 + kb_per_sk) : nkb;

    __shared__ uint32_t smem_xq_u32[8][64];
    __shared__ float smem_dx[8];
    __shared__ int32_t smem_sa[8];

    float facc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float facc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int nt0 = (n0 >> 4) + wid * 2;
    const int nt1 = nt0 + 1;

    for (int kb = kb0; kb < kb1; ++kb) {
        if (threadIdx.x < n_valid) {
            const int pid = task.pair_idx[threadIdx.x];
            smem_dx[threadIdx.x] = dx[size_t(pid) * nkb + kb];
            smem_sa[threadIdx.x] = sa[size_t(pid) * nkb + kb];
        } else if (threadIdx.x < 8) {
            smem_dx[threadIdx.x] = 0.0f;
            smem_sa[threadIdx.x] = 0;
        }
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = threadIdx.x + pass * 128;
            const int rm = idx >> 6;
            const int col32 = idx & 63;
            if (rm < n_valid) {
                const int pid = task.pair_idx[rm];
                smem_xq_u32[rm][col32] =
                    reinterpret_cast<const uint32_t*>(xq + 2 * (size_t(pid) * K + kb * 128))[col32];
            } else {
                smem_xq_u32[rm][col32] = 0u;
            }
        }
        __syncthreads();

        int32_t res0[4] = {}, res1[4] = {};
        int32_t iacc0[4] = {0, 0, 0, 0};
        int32_t iacc1[4] = {0, 0, 0, 0};

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kt0 = kb * 8 + step * 2;
            const int kt1 = kt0 + 1;
            const uint32_t b[2] = {
                (g < n_valid) ? smem_xq_u32[g][step * 8 + t] : 0u,
                (g < n_valid) ? smem_xq_u32[g][step * 8 + 4 + t] : 0u,
            };
            const uint32_t residual[2] = {
                smem_xq_u32[g][32 + step * 8 + t],
                smem_xq_u32[g][36 + step * 8 + t],
            };
            const uint32_t* t00 = is_raw_p8 ? nullptr : (e_trellis + (size_t(kt0) * nt_all + nt0) * words_u32);
            const uint32_t* t10 = is_raw_p8 ? nullptr : (e_trellis + (size_t(kt1) * nt_all + nt0) * words_u32);
            const uint8_t* p0 = is_raw_p8 ? (e_plain8 + size_t(nt0 * 16) * K + kb * 128 + step * 32) : nullptr;
            uint32_t a0[4];
            warp_decode_a_k32(code_id, t00, t10, p0, K, lane, a0);
            mma_u8_s8_m16n8k32(iacc0, a0, b);
            mma_u8_s8_m16n8k32(res0, a0, residual);

            const uint32_t* t01 = is_raw_p8 ? nullptr : (e_trellis + (size_t(kt0) * nt_all + nt1) * words_u32);
            const uint32_t* t11 = is_raw_p8 ? nullptr : (e_trellis + (size_t(kt1) * nt_all + nt1) * words_u32);
            const uint8_t* p1 = is_raw_p8 ? (e_plain8 + size_t(nt1 * 16) * K + kb * 128 + step * 32) : nullptr;
            uint32_t a1[4];
            warp_decode_a_k32(code_id, t01, t11, p1, K, lane, a1);
            mma_u8_s8_m16n8k32(iacc1, a1, b);
            mma_u8_s8_m16n8k32(res1, a1, residual);
        }

        const int tok0 = 2 * t;
        const int tok1 = 2 * t + 1;
        const float sc0 = 0.5f * smem_dx[tok0];
        const float sc1 = 0.5f * smem_dx[tok1];
        const int32_t sa0 = smem_sa[tok0];
        const int32_t sa1 = smem_sa[tok1];

        facc0[0] += float(2 * (128 * iacc0[0] + res0[0]) - centre_x2 * sa0) * sc0;
        facc0[1] += float(2 * (128 * iacc0[1] + res0[1]) - centre_x2 * sa1) * sc1;
        facc0[2] += float(2 * (128 * iacc0[2] + res0[2]) - centre_x2 * sa0) * sc0;
        facc0[3] += float(2 * (128 * iacc0[3] + res0[3]) - centre_x2 * sa1) * sc1;

        facc1[0] += float(2 * (128 * iacc1[0] + res1[0]) - centre_x2 * sa0) * sc0;
        facc1[1] += float(2 * (128 * iacc1[1] + res1[1]) - centre_x2 * sa1) * sc1;
        facc1[2] += float(2 * (128 * iacc1[2] + res1[2]) - centre_x2 * sa0) * sc0;
        facc1[3] += float(2 * (128 * iacc1[3] + res1[3]) - centre_x2 * sa1) * sc1;

        __syncthreads();
    }

    const int tok0 = 2 * t;
    const int tok1 = 2 * t + 1;
    const int r0_e = nt0 * 16 + g;
    const int r0_o = nt0 * 16 + g + 8;
    const int r1_e = nt1 * 16 + g;
    const int r1_o = nt1 * 16 + g + 8;
    const size_t sk_base = size_t(sk_id) * max_pairs * N;
    if (tok0 < n_valid) {
        const int p0 = task.pair_idx[tok0];
        partials[sk_base + size_t(p0) * N + r0_e] = facc0[0];
        partials[sk_base + size_t(p0) * N + r0_o] = facc0[2];
        partials[sk_base + size_t(p0) * N + r1_e] = facc1[0];
        partials[sk_base + size_t(p0) * N + r1_o] = facc1[2];
    }
    if (tok1 < n_valid) {
        const int p1 = task.pair_idx[tok1];
        partials[sk_base + size_t(p1) * N + r0_e] = facc0[1];
        partials[sk_base + size_t(p1) * N + r0_o] = facc0[3];
        partials[sk_base + size_t(p1) * N + r1_e] = facc1[1];
        partials[sk_base + size_t(p1) * N + r1_o] = facc1[3];
    }
}

template <typename ScaleT>
__global__ void k_fitq2_moe_mid_act(
    const float* __restrict__ w1_partials,   // [sk1, max_pairs, N1]
    const int32_t* __restrict__ topk_ids,    // [T, topk]
    const int32_t* __restrict__ valid_tokens_ptr,
    const float* __restrict__ w_units,       // [E, 2]
    const float* __restrict__ srow1,         // [E, N1]
    const ScaleT* __restrict__ svh1,         // [E, N1] or [N1]
    int64_t svh1_stride_e,
    const ScaleT* __restrict__ suh2,         // [E, N1] or [N1]
    int64_t suh2_stride_e,
    int8_t* __restrict__ xq2,                // [max_pairs, N1]
    float* __restrict__ dx2,                 // [max_pairs, N1/128]
    int32_t* __restrict__ sa2,               // [max_pairs, N1/128]
    float clamp_scale,
    int T,
    int E,
    int topk,
    int max_pairs,
    int N1,
    int sk1) {
    const int nb = blockIdx.x;
    const int pair_id = blockIdx.y;
    const int t = pair_id / topk;
    const int valid_t = (valid_tokens_ptr != nullptr) ? min(*valid_tokens_ptr, T) : T;
    if (t >= valid_t) return;
    const int32_t eid = topk_ids[pair_id];
    if (eid < 0 || eid >= E) return;

    const int lane = threadIdx.x & 31;
    const int n0 = nb * 128;
    const int n_nb = N1 >> 7;
    const float unit1 = w_units[eid * 2 + 0];

    __shared__ float smem[128];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = n0 + lane * 4 + i;
        float acc = 0.0f;
        for (int s = 0; s < sk1; ++s) {
            acc += w1_partials[(size_t(s) * max_pairs + pair_id) * N1 + c];
        }
        smem[lane * 4 + i] = acc * (unit1 * srow1[size_t(eid) * N1 + c]);
    }
    __syncwarp();
    fwht128_warp(smem, lane);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = n0 + lane * 4 + i;
        const float y1 = smem[lane * 4 + i] * kInvSqrt128 *
            load_as_f32(&svh1[size_t(eid) * size_t(svh1_stride_e) + c]);
        const float act = clamped_relu2_f32(y1, clamp_scale);
        smem[lane * 4 + i] = act * load_as_f32(&suh2[size_t(eid) * size_t(suh2_stride_e) + c]);
    }
    __syncwarp();

    warp_quant_block128_a8(
        smem,
        lane,
        xq2 + 2 * (size_t(pair_id) * N1 + n0),
        dx2 + size_t(pair_id) * n_nb + nb,
        sa2 + size_t(pair_id) * n_nb + nb);
}

template <typename ScaleT>
__global__ void k_fitq2_moe_w2_epilogue(
    const float* __restrict__ w2_partials,   // [sk2, max_pairs, K1]
    const int32_t* __restrict__ topk_ids,    // [T, topk]
    const int32_t* __restrict__ valid_tokens_ptr,
    const float* __restrict__ w_units,       // [E, 2]
    const float* __restrict__ srow2,         // [E, K1]
    const ScaleT* __restrict__ svh2,         // [E, K1] or [K1]
    int64_t svh2_stride_e,
    float* __restrict__ pair_y,              // [max_pairs, K1]
    int T,
    int E,
    int topk,
    int max_pairs,
    int K1,
    int sk2) {
    const int kb = blockIdx.x;
    const int pair_id = blockIdx.y;
    const int t = pair_id / topk;
    const int valid_t = (valid_tokens_ptr != nullptr) ? min(*valid_tokens_ptr, T) : T;
    if (t >= valid_t) return;
    const int32_t eid = topk_ids[pair_id];
    if (eid < 0 || eid >= E) return;

    const int lane = threadIdx.x & 31;
    const int k0 = kb * 128;
    const float unit2 = w_units[eid * 2 + 1];

    __shared__ float smem[128];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = k0 + lane * 4 + i;
        float acc = 0.0f;
        for (int s = 0; s < sk2; ++s) {
            acc += w2_partials[(size_t(s) * max_pairs + pair_id) * K1 + c];
        }
        smem[lane * 4 + i] = acc * (unit2 * srow2[size_t(eid) * K1 + c]);
    }
    __syncwarp();
    fwht128_warp(smem, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = k0 + lane * 4 + i;
        const float sv = load_as_f32(&svh2[size_t(eid) * size_t(svh2_stride_e) + c]);
        pair_y[size_t(pair_id) * K1 + c] = smem[lane * 4 + i] * kInvSqrt128 * sv;
    }
}

template <typename OutT>
__global__ void k_fitq2_moe_reduce(
    const float* __restrict__ pair_y,         // [T * topk, K1]
    const int32_t* __restrict__ topk_ids,     // [T, topk]
    const float* __restrict__ topk_weights,   // [T, topk]
    const int32_t* __restrict__ valid_tokens_ptr,
    OutT* __restrict__ out,                   // [T, K1]
    int T,
    int E,
    int topk,
    int K1) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (col >= K1 || t >= T) return;
    const int valid_t = (valid_tokens_ptr != nullptr) ? min(*valid_tokens_ptr, T) : T;
    if (t >= valid_t) {
        store_from_f32(&out[size_t(t) * K1 + col], 0.0f);
        return;
    }
    float sum = 0.0f;
    for (int slot = 0; slot < topk; ++slot) {
        const int pair_id = t * topk + slot;
        const int32_t eid = topk_ids[pair_id];
        if (eid >= 0 && eid < E) {
            sum += topk_weights[pair_id] * pair_y[size_t(pair_id) * K1 + col];
        }
    }
    store_from_f32(&out[size_t(t) * K1 + col], sum);
}

#endif  // __CUDACC__

}  // namespace b12x_fitq2
