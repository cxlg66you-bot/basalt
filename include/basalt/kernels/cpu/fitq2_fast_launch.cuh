// SPDX-License-Identifier: Apache-2.0
// IP-622: Shared host launcher + per-device cached scratch + dequant kernels for pure FITQ 2.0 CUDA.
// Reused identically by b12x_fitq2.so, exllamav3_ext, and Basalt fitq2_dense.cu.
#pragma once

#include "fitq2_fast_cuda.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace fitq2_fast {

struct DevScratch {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
};

static inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

static inline size_t linear_scratch_bytes(int64_t M, int64_t K, int64_t N, int sk) {
    const int64_t nkb = K / 128;
    size_t b = 0;
    b += align256(size_t(M) * size_t(2 * K));
    b += align256(size_t(M) * size_t(nkb) * sizeof(float));
    b += align256(size_t(M) * size_t(nkb) * sizeof(int32_t));
    if (sk > 1) {
        b += align256(size_t(sk) * size_t(M) * size_t(N) * sizeof(float));
    }
    return b;
}

static inline uint8_t* get_scratch(int dev, size_t need) {
    static constexpr int kMaxDevs = 16;
    static DevScratch g_scr[kMaxDevs];
    static std::mutex g_mu;
    if (dev < 0 || dev >= kMaxDevs) throw std::runtime_error("fitq2_fast: invalid CUDA device");
    if (g_scr[dev].bytes >= need && g_scr[dev].ptr != nullptr) return g_scr[dev].ptr;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_scr[dev].bytes >= need && g_scr[dev].ptr != nullptr) return g_scr[dev].ptr;
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    size_t alloc = std::max(need, size_t(32u * 1024u * 1024u));
    if (g_scr[dev].ptr) {
        cudaFree(g_scr[dev].ptr);
        g_scr[dev].ptr = nullptr;
        g_scr[dev].bytes = 0;
    }
    void* p = nullptr;
    cudaError_t ce = cudaMalloc(&p, alloc);
    if (prev != dev) cudaSetDevice(prev);
    if (ce != cudaSuccess) {
        throw std::runtime_error(std::string("fitq2_fast: cudaMalloc scratch failed: ") + cudaGetErrorString(ce));
    }
    g_scr[dev].ptr = static_cast<uint8_t*>(p);
    g_scr[dev].bytes = alloc;
    return g_scr[dev].ptr;
}

static inline void ensure_scratch(int dev, int max_rows, int max_k, int max_n, int max_sk) {
    const size_t b_dec = linear_scratch_bytes(std::min(max_rows, 12), max_k, max_n, std::max(max_sk, 16));
    const size_t b_pre = linear_scratch_bytes(max_rows, max_k, max_n, 1);
    (void) get_scratch(dev, std::max(b_dec, b_pre));
}

static inline int auto_split_k(int64_t M, int nkb, int split_k_hint) {
    if (split_k_hint > 0) return std::max(1, std::min(split_k_hint, nkb));
    if (M <= 2) return std::min(16, nkb);
    if (M <= 12) return std::min(4, nkb);
    return 1;
}

template <int32_t CID, typename OutT, typename ScaleT>
static inline void dispatch_cid(
    int M, int N, int K, int sk, float unit,
    const uint32_t* trellis, const uint8_t* plain8,
    const int8_t* xq, const float* dx, const int32_t* sa,
    const float* srow, const ScaleT* svh,
    float* part, OutT* y, cudaStream_t st) {
    if (M == 1) {
        if (sk == 1) {
            k_linear_gemv_dp4a<CID, 1, OutT, ScaleT, false><<<dim3(N / 128, 1, 1), 128, 0, st>>>(
                trellis, plain8, xq, dx, sa, srow, svh, nullptr, y, N, K, 1, unit);
        } else {
            k_linear_gemv_dp4a<CID, 1, OutT, ScaleT, true><<<dim3(N / 128, 1, sk), 128, 0, st>>>(
                trellis, plain8, xq, dx, sa, srow, svh, part, y, N, K, sk, unit);
            k_linear_sk_epilogue_reg<OutT, ScaleT><<<dim3(N / 128, M), 32, 0, st>>>(
                part, unit, srow, svh, y, M, N, sk);
        }
    } else if (M == 2) {
        if (sk == 1) {
            k_linear_gemv_dp4a<CID, 2, OutT, ScaleT, false><<<dim3(N / 128, 1, 1), 128, 0, st>>>(
                trellis, plain8, xq, dx, sa, srow, svh, nullptr, y, N, K, 1, unit);
        } else {
            k_linear_gemv_dp4a<CID, 2, OutT, ScaleT, true><<<dim3(N / 128, 1, sk), 128, 0, st>>>(
                trellis, plain8, xq, dx, sa, srow, svh, part, y, N, K, sk, unit);
            k_linear_sk_epilogue_reg<OutT, ScaleT><<<dim3(N / 128, M), 32, 0, st>>>(
                part, unit, srow, svh, y, M, N, sk);
        }
    } else if (M <= 12) {
        const int mb = (M + 7) / 8;
        if (sk == 1) {
            k_linear_imma_opt<CID, 1, OutT, ScaleT, false><<<dim3(N / 128, mb, 1), 128, 0, st>>>(
                trellis, plain8, xq, dx, sa, srow, svh, nullptr, y, M, N, K, 1, unit);
        } else {
            k_linear_imma_opt<CID, 1, OutT, ScaleT, true><<<dim3(N / 128, mb, sk), 128, 0, st>>>(
                trellis, plain8, xq, dx, sa, srow, svh, part, y, M, N, K, sk, unit);
            k_linear_sk_epilogue_reg<OutT, ScaleT><<<dim3(N / 128, M), 32, 0, st>>>(
                part, unit, srow, svh, y, M, N, sk);
        }
    } else if (M <= 24) {
        const int mb = (M + 15) / 16;
        k_linear_imma_opt<CID, 2, OutT, ScaleT, false><<<dim3(N / 128, mb, 1), 128, 0, st>>>(
            trellis, plain8, xq, dx, sa, srow, svh, nullptr, y, M, N, K, 1, unit);
    } else {
        const int mb = (M + 31) / 32;
        k_linear_imma_opt<CID, 4, OutT, ScaleT, false><<<dim3(N / 128, mb, 1), 128, 0, st>>>(
            trellis, plain8, xq, dx, sa, srow, svh, nullptr, y, M, N, K, 1, unit);
    }
}

template <typename InT, typename OutT, typename ScaleT>
static inline void launch_linear_fast(
    int dev,
    int32_t cid,
    float unit,
    const uint32_t* trellis,
    const uint8_t* plain8,
    const InT* x,
    const ScaleT* suh,
    const ScaleT* svh,
    const float* srow,
    OutT* y,
    int64_t M,
    int64_t N,
    int64_t K,
    int split_k_hint,
    cudaStream_t st) {
    if (M <= 0) return;
    const int nkb = static_cast<int>(K / 128);
    // Chunk very large M (> 256) so scratch memory stays bounded and L2 stays warm.
    static constexpr int64_t kMaxChunk = 256;
    if (M > kMaxChunk) {
        for (int64_t m0 = 0; m0 < M; m0 += kMaxChunk) {
            const int64_t mc = std::min(kMaxChunk, M - m0);
            launch_linear_fast<InT, OutT, ScaleT>(
                dev, cid, unit, trellis, plain8,
                x + m0 * K, suh, svh, srow, y + m0 * N,
                mc, N, K, 1, st);
        }
        return;
    }
    const int sk = (M > 12) ? 1 : auto_split_k(M, nkb, split_k_hint);
    const size_t bxq = align256(size_t(M) * size_t(2 * K));
    const size_t bdx = align256(size_t(M) * size_t(nkb) * sizeof(float));
    const size_t bsa = align256(size_t(M) * size_t(nkb) * sizeof(int32_t));
    const size_t bp  = (sk > 1) ? align256(size_t(sk) * size_t(M) * size_t(N) * sizeof(float)) : 0;
    uint8_t* scr = get_scratch(dev, bxq + bdx + bsa + bp);
    int8_t* xq = reinterpret_cast<int8_t*>(scr);
    float* dx = reinterpret_cast<float*>(scr + bxq);
    int32_t* sa = reinterpret_cast<int32_t*>(scr + bxq + bdx);
    float* part = (sk > 1) ? reinterpret_cast<float*>(scr + bxq + bdx + bsa) : nullptr;

    k_prep_x_a8_reg<InT, ScaleT><<<dim3(nkb, static_cast<unsigned>(M)), 32, 0, st>>>(
        x, suh, xq, dx, sa, static_cast<int>(M), static_cast<int>(K));

    #define FITQ2_CASE(C) case C: dispatch_cid<C, OutT, ScaleT>(static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), sk, unit, trellis, plain8, xq, dx, sa, srow, svh, part, y, st); return;
    switch (cid) {
        FITQ2_CASE(fitq2::CODE_FQ0P5)
        FITQ2_CASE(fitq2::CODE_FQ0P75)
        FITQ2_CASE(fitq2::CODE_FQ1)
        FITQ2_CASE(fitq2::CODE_FQ1P25)
        FITQ2_CASE(fitq2::CODE_FQ1P5)
        FITQ2_CASE(fitq2::CODE_FQ1P75)
        FITQ2_CASE(fitq2::CODE_FQ2)
        FITQ2_CASE(fitq2::CODE_FQ2P5)
        FITQ2_CASE(fitq2::CODE_FQ3)
        FITQ2_CASE(fitq2::CODE_FQ3P5)
        FITQ2_CASE(fitq2::CODE_FQ4)
        FITQ2_CASE(fitq2::CODE_FQ4P5)
        FITQ2_CASE(fitq2::CODE_FQ5)
        FITQ2_CASE(fitq2::CODE_FQ5P5)
        FITQ2_CASE(fitq2::CODE_FQ6)
        FITQ2_CASE(fitq2::CODE_PLAIN8)
        default: throw std::runtime_error("fitq2_fast: unsupported code_id " + std::to_string(cid));
    }
    #undef FITQ2_CASE
}

// Fast standalone dequant kernels (zero shared memory FWHT-128 via register warp shuffles).
template <typename ScaleT>
__global__ void k_dequant_decode_rot(
    int32_t code_id, int words_u32, int32_t centre_x2, float unit,
    const uint32_t* __restrict__ trellis_u32,
    const uint8_t* __restrict__ plain8_u8,
    const float* __restrict__ srow,
    float* __restrict__ rot_nk,
    int N, int K) {
    const int ti = blockIdx.x;
    const int tj = blockIdx.y;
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
            for (int c = 0; c < 16; ++c) dst[c] = (float(src[c]) - centre) * rs;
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
                    dst[w * 4 + b] = (float(uint8_t((u >> (8 * b)) & 0xFFu)) - centre) * rs;
                }
            }
        }
    }
}

template <typename OutT, typename ScaleT>
__global__ void k_dequant_fwht_pass(
    const float* __restrict__ rot_nk,
    const ScaleT* __restrict__ suh,
    const ScaleT* __restrict__ svh,
    OutT* __restrict__ out_nk,
    float* __restrict__ tmp_nk,
    int N, int K, bool along_k) {
    const int lane = threadIdx.x & 31;
    float v[4];
    if (along_k) {
        const int n = blockIdx.y;
        const int k0 = blockIdx.x * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = rot_nk[size_t(n) * K + k0 + i];
        fwht128_warp_reg(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = (suh != nullptr) ? ld_f32(&suh[k0 + i]) : 1.0f;
            tmp_nk[size_t(n) * K + k0 + i] = v[i] * kInvSqrt128 * s;
        }
    } else {
        const int k = blockIdx.x;
        const int n0 = blockIdx.y * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tmp_nk[size_t(n0 + i) * K + k];
        fwht128_warp_reg(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = (svh != nullptr) ? ld_f32(&svh[n0 + i]) : 1.0f;
            st_f32(&out_nk[size_t(n0 + i) * K + k], v[i] * kInvSqrt128 * s);
        }
    }
}

template <typename OutT, typename ScaleT>
static inline void launch_dequant_fast(
    int32_t cid, int words_u32, int32_t centre_x2, float unit,
    const uint32_t* trellis, const uint8_t* plain8,
    const ScaleT* suh, const ScaleT* svh, const float* srow,
    OutT* out, float* rot_buf, float* tmp_buf,
    int64_t N, int64_t K, cudaStream_t st) {
    k_dequant_decode_rot<ScaleT><<<dim3(K / 16, N / 16), 32, 0, st>>>(
        cid, words_u32, centre_x2, unit, trellis, plain8, srow, rot_buf, int(N), int(K));
    k_dequant_fwht_pass<OutT, ScaleT><<<dim3(K / 128, N), 32, 0, st>>>(
        rot_buf, suh, svh, out, tmp_buf, int(N), int(K), true);
    k_dequant_fwht_pass<OutT, ScaleT><<<dim3(K, N / 128), 32, 0, st>>>(
        rot_buf, suh, svh, out, tmp_buf, int(N), int(K), false);
}

}  // namespace fitq2_fast
