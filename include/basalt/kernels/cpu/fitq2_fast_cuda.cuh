// SPDX-License-Identifier: Apache-2.0
// IP-622: Optimized pure-FITQ 2.0 CUDA dense linear kernels (SM80+ / SM120 / SM121).
// Improvements over IP-609 baseline:
//   1. Branchless win_c() + __funnelshift_l + decode_half() from IP-621 fitq2_swar.h.
//   2. Compile-time CodeTrait<CODE_ID> dispatch (zero runtime switch inside inner loop).
//   3. Dedicated M=1..4 warp-cooperative __dp4a GEMV reading each 16x16 trellis tile once
//      with zero warp-transpose shuffles, zero partials buffer when sk==1, and fused FWHT-128 epilogue.
//   4. Dedicated M>=5 IMMA kernel with compile-time CodeTrait and BM=16/32 weight reuse.
#pragma once

#include "fitq2_swar.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace fitq2_fast {

static constexpr float kInvSqrt128 = 0.08838834764831844655f;

template <typename T>
__device__ __forceinline__ float ld_f32(const T* p) { return static_cast<float>(*p); }
template <>
__device__ __forceinline__ float ld_f32<__half>(const __half* p) { return __half2float(*p); }
template <>
__device__ __forceinline__ float ld_f32<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <typename T>
__device__ __forceinline__ void st_f32(T* p, float v) { *p = static_cast<T>(v); }
template <>
__device__ __forceinline__ void st_f32<__half>(__half* p, float v) { *p = __float2half_rn(v); }
template <>
__device__ __forceinline__ void st_f32<__nv_bfloat16>(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

__device__ __forceinline__ int32_t dp4a_u8_s8(uint32_t w_u8, uint32_t x_s8, int32_t acc) {
    int32_t r;
    asm volatile("dp4a.u32.s32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(w_u8), "r"(x_s8), "r"(acc));
    return r;
}

__device__ __forceinline__ void mma_u8_s8_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int32_t CID> struct CodeDec;
template <> struct CodeDec<fitq2::CODE_FQ0P5>  { using D = fitq2::DecFq0p5;  static constexpr int W = 4;  static constexpr int C2 = 3;   static constexpr uint32_t U = 0x3F40BFF2u; };
template <> struct CodeDec<fitq2::CODE_FQ0P75> { using D = fitq2::DecFq0p75; static constexpr int W = 6;  static constexpr int C2 = 2;   static constexpr uint32_t U = 0x3FA43882u; };
template <> struct CodeDec<fitq2::CODE_FQ1>    { using D = fitq2::DecFq1;    static constexpr int W = 8;  static constexpr int C2 = 15;  static constexpr uint32_t U = 0x3E56958Au; };
template <> struct CodeDec<fitq2::CODE_FQ1P25> { using D = fitq2::DecFq1p25; static constexpr int W = 10; static constexpr int C2 = 30;  static constexpr uint32_t U = 0x3E18AD25u; };
template <> struct CodeDec<fitq2::CODE_FQ1P5>  { using D = fitq2::DecFq1p5;  static constexpr int W = 12; static constexpr int C2 = 30;  static constexpr uint32_t U = 0x3E19EED5u; };
template <> struct CodeDec<fitq2::CODE_FQ1P75> { using D = fitq2::DecFq1p75; static constexpr int W = 14; static constexpr int C2 = 30;  static constexpr uint32_t U = 0x3E24ED9Bu; };
template <> struct CodeDec<fitq2::CODE_FQ2>    { using D = fitq2::DecFq2;    static constexpr int W = 16; static constexpr int C2 = 45;  static constexpr uint32_t U = 0x3E004030u; };
template <> struct CodeDec<fitq2::CODE_FQ2P5>  { using D = fitq2::DecFq2p5;  static constexpr int W = 20; static constexpr int C2 = 45;  static constexpr uint32_t U = 0x3E05617Au; };
template <> struct CodeDec<fitq2::CODE_FQ3>    { using D = fitq2::DecFq3;    static constexpr int W = 24; static constexpr int C2 = 38;  static constexpr uint32_t U = 0x3E18A01Cu; };
template <> struct CodeDec<fitq2::CODE_FQ3P5>  { using D = fitq2::DecFq3p5;  static constexpr int W = 28; static constexpr int C2 = 42;  static constexpr uint32_t U = 0x3E14F4B8u; };
template <> struct CodeDec<fitq2::CODE_FQ4>    { using D = fitq2::DecFq4;    static constexpr int W = 32; static constexpr int C2 = 57;  static constexpr uint32_t U = 0x3DF62ACFu; };
template <> struct CodeDec<fitq2::CODE_FQ4P5>  { using D = fitq2::DecFq4p5;  static constexpr int W = 36; static constexpr int C2 = 57;  static constexpr uint32_t U = 0x3DFCE181u; };
template <> struct CodeDec<fitq2::CODE_FQ5>    { using D = fitq2::DecFq5;    static constexpr int W = 40; static constexpr int C2 = 229; static constexpr uint32_t U = 0x3D073D59u; };
template <> struct CodeDec<fitq2::CODE_FQ5P5>  { using D = fitq2::DecFq5p5;  static constexpr int W = 44; static constexpr int C2 = 195; static constexpr uint32_t U = 0x3D1DDC2Bu; };
template <> struct CodeDec<fitq2::CODE_FQ6>    { using D = fitq2::DecFq6;    static constexpr int W = 48; static constexpr int C2 = 240; static constexpr uint32_t U = 0x3D116618u; };
template <> struct CodeDec<fitq2::CODE_PLAIN8> { static constexpr int W = 64; static constexpr int C2 = 256; static constexpr uint32_t U = 0x3F800000u; };

template <int32_t CID>
__device__ __forceinline__ void dec_half(const uint32_t* w, int f, int half, uint32_t& a0, uint32_t& a1) {
    if constexpr (CID == fitq2::CODE_PLAIN8) {
        const int o = 4 * f + (half ? 2 : 0);
        a0 = w[o];
        a1 = w[o + 1];
    } else {
        CodeDec<CID>::D::decode_half(w, f, half, a0, a1);
    }
}

template <int32_t CID>
__device__ __forceinline__ void dec_row(const uint32_t* w, int f, uint32_t (&a)[4]) {
    if constexpr (CID == fitq2::CODE_PLAIN8) {
        a[0] = w[4 * f + 0]; a[1] = w[4 * f + 1]; a[2] = w[4 * f + 2]; a[3] = w[4 * f + 3];
    } else {
        CodeDec<CID>::D::decode_row(w, f, a);
    }
}

__device__ __forceinline__ void fwht128_warp_reg(float (&v)[4], int lane) {
    // Stage 0,1 entirely in registers (within each lane's 4 consecutive elements)
    float t0 = v[0] + v[1], t1 = v[0] - v[1];
    float t2 = v[2] + v[3], t3 = v[2] - v[3];
    v[0] = t0 + t2; v[2] = t0 - t2;
    v[1] = t1 + t3; v[3] = t1 - t3;
    // Stages 2..6 via warp shuffles (stride = 1..16 lanes, zero smem!)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
}

// Fast register-only activation prep (FWHT-128 + A8 + residual, zero shared memory!)
template <typename InT, typename ScaleT>
__global__ void k_prep_x_a8_reg(
    const InT* __restrict__ x,
    const ScaleT* __restrict__ suh,
    int8_t* __restrict__ xq_out,   // [M, 2*K] (128 high bytes then 128 residual bytes per kb)
    float* __restrict__ dx_out,    // [M, K/128]
    int32_t* __restrict__ sa_out,  // [M, K/128]
    int M, int K) {
    const int kb = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int nkb = K >> 7;
    const int base_k = kb * 128 + lane * 4;
    const InT* xp = x + size_t(m) * K + base_k;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float s = (suh != nullptr) ? ld_f32(&suh[base_k + i]) : 1.0f;
        v[i] = ld_f32(&xp[i]) * s;
    }
    fwht128_warp_reg(v, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float dx = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
    const float inv = 1.0f / dx;
    uint32_t hi = 0u, lo = 0u;
    int32_t sa = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float scaled = v[i] * inv;
        const int q = __float2int_rn(scaled);
        const int r = __float2int_rn((scaled - float(q)) * 128.0f);
        hi |= uint32_t(uint8_t(q)) << (8 * i);
        lo |= uint32_t(uint8_t(r)) << (8 * i);
        sa += 128 * q + r;
    }
    uint32_t* dst = reinterpret_cast<uint32_t*>(xq_out + 2 * (size_t(m) * K + kb * 128));
    dst[lane] = hi;
    dst[32 + lane] = lo;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sa += __shfl_xor_sync(0xFFFFFFFFu, sa, off);
    }
    if (lane == 0) {
        dx_out[size_t(m) * nkb + kb] = dx * (1.0f / 128.0f);
        sa_out[size_t(m) * nkb + kb] = sa;
    }
}

// Fast fused GEMV / small-M (M=1..4) kernel:
// - Grid: (N / 128, 1, 1) when sk==1 (NO partials, fused FWHT-128 epilogue in-register!)
// - Or (N / 128, 1, sk) when sk>1 (each block handles 128 output rows, split across K-blocks).
// - Block: 128 threads (4 warps). Each warp owns 32 output rows (2 tiles of 16 rows).
// - Inside a warp: 32 lanes = 16 rows × 2 halves (lane & 1 chooses k-half 0..7 or 8..15!).
//   WAIT: 2 halves share a 16-row tile -> EVERY lane calls decode_half() (2x LESS decode ALU!),
//   reads contiguous 8 bytes of activations, fires dp4a directly with ZERO warp-transpose shuffles!
template <int32_t CID, int M_RUN, typename OutT, typename ScaleT, bool SplitK, int KS_PAR = 1>
__global__ void __launch_bounds__(128) k_linear_gemv_dp4a(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx,
    const int32_t* __restrict__ sum_a,
    const float* __restrict__ srow,
    const ScaleT* __restrict__ svh,
    float* __restrict__ partials,  // [sk, M, N] when SplitK
    OutT* __restrict__ y,          // [M, N] when !SplitK
    int N, int K, int sk, float unit_val) {
    constexpr int W = CodeDec<CID>::W;
    constexpr int C2 = CodeDec<CID>::C2;
    const int n0 = blockIdx.x * 128;
    const int sk_id = blockIdx.z;
    const int wid = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int row_in_tile = lane >> 1;  // 0..15
    const int half = lane & 1;          // 0 (cols 0..7) or 1 (cols 8..15)
    const int nt_all = N >> 4;
    const int nkb = K >> 7;

    const int kb_per_sk = (nkb + sk - 1) / sk;
    const int kb0 = sk_id * kb_per_sk;
    const int kb1 = (kb0 + kb_per_sk < nkb) ? (kb0 + kb_per_sk) : nkb;

    // Warp owns 2 output tiles (32 rows): nt0 and nt1 = nt0 + 1
    // When KS_PAR==2 (M=1/2 small N): warps pair up on K instead of N (not used in default sk path)
    const int nt0 = (n0 >> 4) + wid * 2;
    const int nt1 = nt0 + 1;

    float facc0[M_RUN];
    float facc1[M_RUN];
    #pragma unroll
    for (int m = 0; m < M_RUN; ++m) { facc0[m] = 0.0f; facc1[m] = 0.0f; }

    // Each kb loads 128 bytes of hi + 128 bytes of lo per token into shared mem (M_RUN * 256 B <= 1 KiB!)
    __shared__ uint32_t sxq[M_RUN][64];
    __shared__ float sdx[M_RUN];
    __shared__ int32_t ssa[M_RUN];

    for (int kb = kb0; kb < kb1; ++kb) {
        #pragma unroll
        for (int m = 0; m < M_RUN; ++m) {
            if (threadIdx.x < 64) {
                sxq[m][threadIdx.x] = reinterpret_cast<const uint32_t*>(xq + 2 * (size_t(m) * K + kb * 128))[threadIdx.x];
            }
            if (threadIdx.x == 0) {
                sdx[m] = dx[size_t(m) * nkb + kb];
                ssa[m] = sum_a[size_t(m) * nkb + kb];
            }
        }
        __syncthreads();

        int32_t ia0[M_RUN], ra0[M_RUN], ia1[M_RUN], ra1[M_RUN];
        #pragma unroll
        for (int m = 0; m < M_RUN; ++m) { ia0[m] = ra0[m] = ia1[m] = ra1[m] = 0; }

        #pragma unroll
        for (int kt_off = 0; kt_off < 8; ++kt_off) {
            const int kt = kb * 8 + kt_off;
            uint32_t xhi[M_RUN], xlo[M_RUN], xhi1[M_RUN], xlo1[M_RUN];
            const int xoff = kt_off * 4 + half * 2;
            #pragma unroll
            for (int m = 0; m < M_RUN; ++m) {
                xhi[m]  = sxq[m][xoff];
                xhi1[m] = sxq[m][xoff + 1];
                xlo[m]  = sxq[m][32 + xoff];
                xlo1[m] = sxq[m][32 + xoff + 1];
            }

            uint32_t w00, w01, w10, w11;
            if constexpr (CID == fitq2::CODE_PLAIN8) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(
                    plain8_u8 + size_t(nt0 * 16 + row_in_tile) * K + kt * 16 + half * 8);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(
                    plain8_u8 + size_t(nt1 * 16 + row_in_tile) * K + kt * 16 + half * 8);
                w00 = p0[0]; w01 = p0[1];
                w10 = p1[0]; w11 = p1[1];
            } else {
                const uint32_t* t0 = trellis_u32 + (size_t(kt) * nt_all + nt0) * W;
                const uint32_t* t1 = trellis_u32 + (size_t(kt) * nt_all + nt1) * W;
                // Coalesced load of full tile into registers via warp? Decode half directly from L1!
                dec_half<CID>(t0, row_in_tile, half, w00, w01);
                dec_half<CID>(t1, row_in_tile, half, w10, w11);
            }

            #pragma unroll
            for (int m = 0; m < M_RUN; ++m) {
                ia0[m] = dp4a_u8_s8(w00, xhi[m], ia0[m]);
                ia0[m] = dp4a_u8_s8(w01, xhi1[m], ia0[m]);
                ra0[m] = dp4a_u8_s8(w00, xlo[m], ra0[m]);
                ra0[m] = dp4a_u8_s8(w01, xlo1[m], ra0[m]);

                ia1[m] = dp4a_u8_s8(w10, xhi[m], ia1[m]);
                ia1[m] = dp4a_u8_s8(w11, xhi1[m], ia1[m]);
                ra1[m] = dp4a_u8_s8(w10, xlo[m], ra1[m]);
                ra1[m] = dp4a_u8_s8(w11, xlo1[m], ra1[m]);
            }
        }

        // Reduce across the 2 halves (lane ^ 1) and fold kb scale + centre correction
        #pragma unroll
        for (int m = 0; m < M_RUN; ++m) {
            const int32_t i0 = ia0[m] + __shfl_xor_sync(0xFFFFFFFFu, ia0[m], 1);
            const int32_t r0 = ra0[m] + __shfl_xor_sync(0xFFFFFFFFu, ra0[m], 1);
            const int32_t i1 = ia1[m] + __shfl_xor_sync(0xFFFFFFFFu, ia1[m], 1);
            const int32_t r1 = ra1[m] + __shfl_xor_sync(0xFFFFFFFFu, ra1[m], 1);
            if (half == 0) {
                const float sc = 0.5f * sdx[m];
                const int32_t c_sa = C2 * ssa[m];
                facc0[m] += float(2 * (128 * i0 + r0) - c_sa) * sc;
                facc1[m] += float(2 * (128 * i1 + r1) - c_sa) * sc;
            }
        }
        __syncthreads();
    }

    if constexpr (SplitK) {
        if (half == 0) {
            const int r0 = nt0 * 16 + row_in_tile;
            const int r1 = nt1 * 16 + row_in_tile;
            const size_t sk_base = size_t(sk_id) * M_RUN * N;
            #pragma unroll
            for (int m = 0; m < M_RUN; ++m) {
                partials[sk_base + size_t(m) * N + r0] = facc0[m];
                partials[sk_base + size_t(m) * N + r1] = facc1[m];
            }
        }
    } else {
        __shared__ float sout[M_RUN][128];
        if (half == 0) {
            const int loc0 = wid * 32 + row_in_tile;
            const int loc1 = loc0 + 16;
            const float rs0 = unit_val * srow[n0 + loc0];
            const float rs1 = unit_val * srow[n0 + loc1];
            #pragma unroll
            for (int m = 0; m < M_RUN; ++m) {
                sout[m][loc0] = facc0[m] * rs0;
                sout[m][loc1] = facc1[m] * rs1;
            }
        }
        __syncthreads();
        for (int m = wid; m < M_RUN; m += 4) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sout[m][lane * 4 + i];
            fwht128_warp_reg(v, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = lane * 4 + i;
                const float sv = (svh != nullptr) ? ld_f32(&svh[n0 + c]) : 1.0f;
                st_f32(&y[size_t(m) * N + n0 + c], v[i] * kInvSqrt128 * sv);
            }
        }
    }
}

// Warp-cooperative tile-in-smem GEMV variant for M=1..4:
// All 32 lanes coalesce-read the 16x16 trellis tile words into smem first,
// then decode_half reads from smem with ZERO uncoalesced global memory transactions!
template <int32_t CID, int M_RUN, typename OutT, typename ScaleT, bool SplitK>
__global__ void __launch_bounds__(128) k_linear_gemv_coal(
    const uint32_t* __restrict__ trellis_u32,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx,
    const int32_t* __restrict__ sum_a,
    const float* __restrict__ srow,
    const ScaleT* __restrict__ svh,
    float* __restrict__ partials,
    OutT* __restrict__ y,
    int N, int K, int sk, float unit_val) {
    constexpr int W = CodeDec<CID>::W;
    constexpr int C2 = CodeDec<CID>::C2;
    const int n0 = blockIdx.x * 128;
    const int sk_id = blockIdx.z;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_tile = lane >> 1;
    const int half = lane & 1;
    const int nt_all = N >> 4;
    const int nkb = K >> 7;

    const int kb_per_sk = (nkb + sk - 1) / sk;
    const int kb0 = sk_id * kb_per_sk;
    const int kb1 = (kb0 + kb_per_sk < nkb) ? (kb0 + kb_per_sk) : nkb;

    const int nt0 = (n0 >> 4) + wid * 2;
    const int nt1 = nt0 + 1;

    float facc0[M_RUN];
    float facc1[M_RUN];
    #pragma unroll
    for (int m = 0; m < M_RUN; ++m) { facc0[m] = 0.0f; facc1[m] = 0.0f; }

    __shared__ uint32_t sxq[M_RUN][64];
    __shared__ float sdx[M_RUN];
    __shared__ int32_t ssa[M_RUN];
    // 4 warps × 2 adjacent tiles × W words (<= 48 u32) — max 4*2*48*4 = 1.5 KiB!
    __shared__ uint32_t st[4][2][W];

    for (int kb = kb0; kb < kb1; ++kb) {
        #pragma unroll
        for (int m = 0; m < M_RUN; ++m) {
            if (threadIdx.x < 64) {
                sxq[m][threadIdx.x] = reinterpret_cast<const uint32_t*>(xq + 2 * (size_t(m) * K + kb * 128))[threadIdx.x];
            }
            if (threadIdx.x == 0) {
                sdx[m] = dx[size_t(m) * nkb + kb];
                ssa[m] = sum_a[size_t(m) * nkb + kb];
            }
        }
        __syncthreads();

        int32_t ia0[M_RUN], ra0[M_RUN], ia1[M_RUN], ra1[M_RUN];
        #pragma unroll
        for (int m = 0; m < M_RUN; ++m) { ia0[m] = ra0[m] = ia1[m] = ra1[m] = 0; }

        #pragma unroll
        for (int kt_off = 0; kt_off < 8; ++kt_off) {
            const int kt = kb * 8 + kt_off;
            // Coalesced load of the 2 adjacent tiles [nt0, nt0+1] (contiguous 2*W u32 words!)
            const uint32_t* tbase = trellis_u32 + (size_t(kt) * nt_all + nt0) * W;
            #pragma unroll
            for (int i = lane; i < 2 * W; i += 32) {
                const int ti = (i >= W) ? 1 : 0;
                const int wi = (i >= W) ? (i - W) : i;
                st[wid][ti][wi] = tbase[i];
            }
            __syncwarp();

            uint32_t w00, w01, w10, w11;
            dec_half<CID>(st[wid][0], row_in_tile, half, w00, w01);
            dec_half<CID>(st[wid][1], row_in_tile, half, w10, w11);

            const int xoff = kt_off * 4 + half * 2;
            #pragma unroll
            for (int m = 0; m < M_RUN; ++m) {
                const uint32_t xhi  = sxq[m][xoff];
                const uint32_t xhi1 = sxq[m][xoff + 1];
                const uint32_t xlo  = sxq[m][32 + xoff];
                const uint32_t xlo1 = sxq[m][32 + xoff + 1];
                ia0[m] = dp4a_u8_s8(w00, xhi, ia0[m]);
                ia0[m] = dp4a_u8_s8(w01, xhi1, ia0[m]);
                ra0[m] = dp4a_u8_s8(w00, xlo, ra0[m]);
                ra0[m] = dp4a_u8_s8(w01, xlo1, ra0[m]);

                ia1[m] = dp4a_u8_s8(w10, xhi, ia1[m]);
                ia1[m] = dp4a_u8_s8(w11, xhi1, ia1[m]);
                ra1[m] = dp4a_u8_s8(w10, xlo, ra1[m]);
                ra1[m] = dp4a_u8_s8(w11, xlo1, ra1[m]);
            }
            __syncwarp();
        }

        #pragma unroll
        for (int m = 0; m < M_RUN; ++m) {
            const int32_t i0 = ia0[m] + __shfl_xor_sync(0xFFFFFFFFu, ia0[m], 1);
            const int32_t r0 = ra0[m] + __shfl_xor_sync(0xFFFFFFFFu, ra0[m], 1);
            const int32_t i1 = ia1[m] + __shfl_xor_sync(0xFFFFFFFFu, ia1[m], 1);
            const int32_t r1 = ra1[m] + __shfl_xor_sync(0xFFFFFFFFu, ra1[m], 1);
            if (half == 0) {
                const float sc = 0.5f * sdx[m];
                const int32_t c_sa = C2 * ssa[m];
                facc0[m] += float(2 * (128 * i0 + r0) - c_sa) * sc;
                facc1[m] += float(2 * (128 * i1 + r1) - c_sa) * sc;
            }
        }
        __syncthreads();
    }

    if constexpr (SplitK) {
        if (half == 0) {
            const int r0 = nt0 * 16 + row_in_tile;
            const int r1 = nt1 * 16 + row_in_tile;
            const size_t sk_base = size_t(sk_id) * M_RUN * N;
            #pragma unroll
            for (int m = 0; m < M_RUN; ++m) {
                partials[sk_base + size_t(m) * N + r0] = facc0[m];
                partials[sk_base + size_t(m) * N + r1] = facc1[m];
            }
        }
    } else {
        __shared__ float sout[M_RUN][128];
        if (half == 0) {
            const int loc0 = wid * 32 + row_in_tile;
            const int loc1 = loc0 + 16;
            const float rs0 = unit_val * srow[n0 + loc0];
            const float rs1 = unit_val * srow[n0 + loc1];
            #pragma unroll
            for (int m = 0; m < M_RUN; ++m) {
                sout[m][loc0] = facc0[m] * rs0;
                sout[m][loc1] = facc1[m] * rs1;
            }
        }
        __syncthreads();
        for (int m = wid; m < M_RUN; m += 4) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sout[m][lane * 4 + i];
            fwht128_warp_reg(v, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = lane * 4 + i;
                const float sv = (svh != nullptr) ? ld_f32(&svh[n0 + c]) : 1.0f;
                st_f32(&y[size_t(m) * N + n0 + c], v[i] * kInvSqrt128 * sv);
            }
        }
    }
}

// Fast IMMA tiled kernel for larger M (BM=16 or 32 reuses every decoded weight tile across MT x 8 tokens!)
template <int32_t CID, int MT, typename OutT, typename ScaleT, bool SplitK>
__global__ void __launch_bounds__(128) k_linear_imma_opt(
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const int8_t* __restrict__ xq,
    const float* __restrict__ dx,
    const int32_t* __restrict__ sum_a,
    const float* __restrict__ srow,
    const ScaleT* __restrict__ svh,
    float* __restrict__ partials,
    OutT* __restrict__ y,
    int M, int N, int K, int sk, float unit_val) {
    constexpr int W = CodeDec<CID>::W;
    constexpr int C2 = CodeDec<CID>::C2;
    constexpr int BM = MT * 8;
    const int n0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * BM;
    const int sk_id = blockIdx.z;
    const int n_valid = (M - m0 < BM) ? (M - m0) : BM;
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

    const int nt0 = (n0 >> 4) + wid * 2;
    const int nt1 = nt0 + 1;

    __shared__ uint32_t sxq[BM][64];
    __shared__ float sdx[BM];
    __shared__ int32_t ssa[BM];

    float facc0[MT][4];
    float facc1[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) { facc0[mt][i] = 0.0f; facc1[mt][i] = 0.0f; }
    }

    const int row = g + ((t & 1) << 3);

    for (int kb = kb0; kb < kb1; ++kb) {
        if (threadIdx.x < BM) {
            const int rm = threadIdx.x;
            sdx[rm] = (rm < n_valid) ? dx[size_t(m0 + rm) * nkb + kb] : 0.0f;
            ssa[rm] = (rm < n_valid) ? sum_a[size_t(m0 + rm) * nkb + kb] : 0;
        }
        for (int idx = threadIdx.x; idx < BM * 64; idx += 128) {
            const int rm = idx >> 6;
            const int c32 = idx & 63;
            sxq[rm][c32] = (rm < n_valid)
                ? reinterpret_cast<const uint32_t*>(xq + 2 * (size_t(m0 + rm) * K + kb * 128))[c32]
                : 0u;
        }
        __syncthreads();

        int32_t ia0[MT][4], ra0[MT][4], ia1[MT][4], ra1[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { ia0[mt][i] = ra0[mt][i] = ia1[mt][i] = ra1[mt][i] = 0; }
        }

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kt0 = kb * 8 + step * 2;
            const int kt1 = kt0 + 1;

            // Decode tile nt0 ONCE, reuse across all MT token blocks!
            uint32_t r4[4], a0[4];
            if constexpr (CID == fitq2::CODE_PLAIN8) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(
                    plain8_u8 + size_t(nt0 * 16 + row) * K + kb * 128 + step * 32 + ((t & 2) ? 16 : 0));
                r4[0] = p[0]; r4[1] = p[1]; r4[2] = p[2]; r4[3] = p[3];
            } else {
                const uint32_t* tp = trellis_u32 + (size_t((t & 2) ? kt1 : kt0) * nt_all + nt0) * W;
                dec_row<CID>(tp, row, r4);
            }
            uint32_t x0 = (t & 1) ? r4[0] : r4[1];
            uint32_t x1 = (t & 1) ? r4[2] : r4[3];
            x0 = __shfl_xor_sync(0xFFFFFFFFu, x0, 1);
            x1 = __shfl_xor_sync(0xFFFFFFFFu, x1, 1);
            uint32_t s0 = (t & 1) ? x0 : r4[0];
            uint32_t s1 = (t & 1) ? r4[1] : x0;
            uint32_t s2 = (t & 1) ? x1 : r4[2];
            uint32_t s3 = (t & 1) ? r4[3] : x1;
            uint32_t y0 = (t & 2) ? s0 : s2;
            uint32_t y1 = (t & 2) ? s1 : s3;
            y0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 2);
            y1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 2);
            a0[0] = (t & 2) ? y0 : s0; a0[1] = (t & 2) ? y1 : s1;
            a0[2] = (t & 2) ? s2 : y0; a0[3] = (t & 2) ? s3 : y1;

            // Decode tile nt1 ONCE, reuse across all MT token blocks!
            uint32_t a1[4];
            if constexpr (CID == fitq2::CODE_PLAIN8) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(
                    plain8_u8 + size_t(nt1 * 16 + row) * K + kb * 128 + step * 32 + ((t & 2) ? 16 : 0));
                r4[0] = p[0]; r4[1] = p[1]; r4[2] = p[2]; r4[3] = p[3];
            } else {
                const uint32_t* tp = trellis_u32 + (size_t((t & 2) ? kt1 : kt0) * nt_all + nt1) * W;
                dec_row<CID>(tp, row, r4);
            }
            x0 = (t & 1) ? r4[0] : r4[1];
            x1 = (t & 1) ? r4[2] : r4[3];
            x0 = __shfl_xor_sync(0xFFFFFFFFu, x0, 1);
            x1 = __shfl_xor_sync(0xFFFFFFFFu, x1, 1);
            s0 = (t & 1) ? x0 : r4[0]; s1 = (t & 1) ? r4[1] : x0;
            s2 = (t & 1) ? x1 : r4[2]; s3 = (t & 1) ? r4[3] : x1;
            y0 = (t & 2) ? s0 : s2; y1 = (t & 2) ? s1 : s3;
            y0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 2);
            y1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 2);
            a1[0] = (t & 2) ? y0 : s0; a1[1] = (t & 2) ? y1 : s1;
            a1[2] = (t & 2) ? s2 : y0; a1[3] = (t & 2) ? s3 : y1;

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rm = mt * 8 + g;
                const uint32_t b[2] = { sxq[rm][step * 8 + t], sxq[rm][step * 8 + 4 + t] };
                const uint32_t rb[2] = { sxq[rm][32 + step * 8 + t], sxq[rm][36 + step * 8 + t] };
                mma_u8_s8_m16n8k32(ia0[mt], a0, b);
                mma_u8_s8_m16n8k32(ra0[mt], a0, rb);
                mma_u8_s8_m16n8k32(ia1[mt], a1, b);
                mma_u8_s8_m16n8k32(ra1[mt], a1, rb);
            }
        }

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = mt * 8 + 2 * t;
            const int t1 = t0 + 1;
            const float sc0 = 0.5f * sdx[t0];
            const float sc1 = 0.5f * sdx[t1];
            const int32_t cs0 = C2 * ssa[t0];
            const int32_t cs1 = C2 * ssa[t1];
            facc0[mt][0] += float(2 * (128 * ia0[mt][0] + ra0[mt][0]) - cs0) * sc0;
            facc0[mt][1] += float(2 * (128 * ia0[mt][1] + ra0[mt][1]) - cs1) * sc1;
            facc0[mt][2] += float(2 * (128 * ia0[mt][2] + ra0[mt][2]) - cs0) * sc0;
            facc0[mt][3] += float(2 * (128 * ia0[mt][3] + ra0[mt][3]) - cs1) * sc1;
            facc1[mt][0] += float(2 * (128 * ia1[mt][0] + ra1[mt][0]) - cs0) * sc0;
            facc1[mt][1] += float(2 * (128 * ia1[mt][1] + ra1[mt][1]) - cs1) * sc1;
            facc1[mt][2] += float(2 * (128 * ia1[mt][2] + ra1[mt][2]) - cs0) * sc0;
            facc1[mt][3] += float(2 * (128 * ia1[mt][3] + ra1[mt][3]) - cs1) * sc1;
        }
        __syncthreads();
    }

    if constexpr (SplitK) {
        const int r0_e = nt0 * 16 + g, r0_o = r0_e + 8;
        const int r1_e = nt1 * 16 + g, r1_o = r1_e + 8;
        const size_t sk_base = size_t(sk_id) * M * N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = mt * 8 + 2 * t, t1 = t0 + 1;
            if (t0 < n_valid) {
                partials[sk_base + size_t(m0 + t0) * N + r0_e] = facc0[mt][0];
                partials[sk_base + size_t(m0 + t0) * N + r0_o] = facc0[mt][2];
                partials[sk_base + size_t(m0 + t0) * N + r1_e] = facc1[mt][0];
                partials[sk_base + size_t(m0 + t0) * N + r1_o] = facc1[mt][2];
            }
            if (t1 < n_valid) {
                partials[sk_base + size_t(m0 + t1) * N + r0_e] = facc0[mt][1];
                partials[sk_base + size_t(m0 + t1) * N + r0_o] = facc0[mt][3];
                partials[sk_base + size_t(m0 + t1) * N + r1_e] = facc1[mt][1];
                partials[sk_base + size_t(m0 + t1) * N + r1_o] = facc1[mt][3];
            }
        }
    } else {
        __shared__ float sout[8][128];
        const int l0e = wid * 32 + g, l0o = l0e + 8;
        const int l1e = l0e + 16, l1o = l1e + 8;
        const float rs0e = unit_val * srow[n0 + l0e];
        const float rs0o = unit_val * srow[n0 + l0o];
        const float rs1e = unit_val * srow[n0 + l1e];
        const float rs1o = unit_val * srow[n0 + l1o];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int t0 = mt * 8 + 2 * t, t1 = t0 + 1;
            if (2 * t < n_valid - mt * 8) {
                sout[2 * t][l0e] = facc0[mt][0] * rs0e;
                sout[2 * t][l0o] = facc0[mt][2] * rs0o;
                sout[2 * t][l1e] = facc1[mt][0] * rs1e;
                sout[2 * t][l1o] = facc1[mt][2] * rs1o;
            }
            if (2 * t + 1 < n_valid - mt * 8) {
                sout[2 * t + 1][l0e] = facc0[mt][1] * rs0e;
                sout[2 * t + 1][l0o] = facc0[mt][3] * rs0o;
                sout[2 * t + 1][l1e] = facc1[mt][1] * rs1e;
                sout[2 * t + 1][l1o] = facc1[mt][3] * rs1o;
            }
            __syncthreads();
            const int rem = min(8, n_valid - mt * 8);
            for (int r = wid; r < rem; r += 4) {
                float v[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = sout[r][lane * 4 + i];
                fwht128_warp_reg(v, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = lane * 4 + i;
                    const float sv = (svh != nullptr) ? ld_f32(&svh[n0 + c]) : 1.0f;
                    st_f32(&y[size_t(m0 + mt * 8 + r) * N + n0 + c], v[i] * kInvSqrt128 * sv);
                }
            }
            __syncthreads();
        }
    }
}

template <typename OutT, typename ScaleT>
__global__ void k_linear_sk_epilogue_reg(
    const float* __restrict__ partials,
    float unit_val,
    const float* __restrict__ srow,
    const ScaleT* __restrict__ svh,
    OutT* __restrict__ y,
    int M, int N, int sk) {
    const int n0 = blockIdx.x * 128;
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = lane * 4 + i;
        float acc = 0.0f;
        for (int s = 0; s < sk; ++s) {
            acc += partials[(size_t(s) * M + m) * N + n0 + c];
        }
        v[i] = acc * (unit_val * srow[n0 + c]);
    }
    fwht128_warp_reg(v, lane);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = lane * 4 + i;
        const float sv = (svh != nullptr) ? ld_f32(&svh[n0 + c]) : 1.0f;
        st_f32(&y[size_t(m) * N + n0 + c], v[i] * kInvSqrt128 * sv);
    }
}

}  // namespace fitq2_fast
