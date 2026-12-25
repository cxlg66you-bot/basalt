// src/models/qwen4exp/kernels/dspine2_ops.cu - see include/basalt/models/qwen4exp/kernels/dspine2_ops.hpp.
#include "basalt/models/qwen4exp/kernels/dspine2_ops.hpp"

#include "basalt/kernels/i8p.cuh"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float sigf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_sum_all(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// Block sum over blockDim.x threads (<= 256); `red` has >= 8 floats; returns the sum to every thread.
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < nw; ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float t = red[0];
    __syncthreads();
    return t;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float block_max(float v, float* red) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (tid == 0) {
        float t = -1.0e30f;
        for (int i = 0; i < nw; ++i) t = fmaxf(t, red[i]);
        red[0] = t;
    }
    __syncthreads();
    const float t = red[0];
    __syncthreads();
    return t;
}

__global__ void to_f32_k(const uint16_t* x, float* y, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = bf2f(x[i]);
}
__global__ void to_bf16_k(const float* x, uint16_t* y, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = f2bf(x[i]);
}
__global__ void i64_to_i32_k(const int64_t* x, int32_t* y, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = (int32_t) x[i];
}
__global__ void add_bf16_k(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
}
__global__ void add_to_f32_k(const uint16_t* a, const uint16_t* b, float* out, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = bf2f(f2bf(bf2f(a[i]) + bf2f(b[i])));
}
__global__ void scale_bf16_k(uint16_t* y, float s, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = f2bf(bf2f(y[i]) * s);
}
__global__ void scale_rows_k(uint16_t* y, const uint16_t* gate, int64_t rows, int D) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= rows * D) return;
    y[i] = f2bf(bf2f(y[i]) * bf2f(gate[i % (int64_t) D]));
}
__global__ void silu_k(const uint16_t* x, uint16_t* out, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = bf2f(x[i]);
        out[i] = f2bf(v * sigf(v));
    }
}
__global__ void swiglu_k(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float gv = bf2f(g[i]);
        out[i] = f2bf(gv * sigf(gv) * bf2f(u[i]));
    }
}

// RMSNorm of one row per block, D <= 16 * blockDim.x. w is bf16.
template <int MODE>
__global__ void rmsnorm_k(const uint16_t* x, const uint16_t* w, uint16_t* out, int64_t rows, int D, float eps) {
    __shared__ float red[8];
    const int64_t row = MODE == 0 ? (int64_t) blockIdx.x : (int64_t) (blockIdx.x / 5) * 5 + (blockIdx.x % 5);
    const uint16_t* xr = x + row * D;
    uint16_t* yr = out + row * D;
    float v[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        v[n] = bf2f(xr[d]);
        ss += v[n] * v[n];
        ++n;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n) yr[d] = f2bf(v[n] * inv * bf2f(w[d]));
}
__global__ void aux_norm5_k(const uint16_t* aux, const uint16_t* w5, const uint8_t* valid, uint16_t* out, int D, float eps) {
    __shared__ float red[8];
    const int row = blockIdx.x;   // m * 5 + t
    const int t = row % 5;
    const uint16_t* xr = aux + (int64_t) row * D;
    uint16_t* yr = out + (int64_t) row * D;
    if (!valid[row / 5]) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) yr[d] = 0;
        return;
    }
    const uint16_t* wr = w5 + (int64_t) t * D;
    float v[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        v[n] = bf2f(xr[d]);
        ss += v[n] * v[n];
        ++n;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n) yr[d] = f2bf(v[n] * inv * bf2f(wr[d]));
}

__global__ void entry_norm_k(const uint16_t* ea, const uint16_t* h_fused, const uint8_t* valid, const uint16_t* mtp_ew,
                             const uint16_t* mtp_hw, const uint16_t* si_ew, const uint16_t* si_hw, uint16_t* mtp_cat,
                             uint16_t* si_cat, float* anc_rms, int D, float eps) {
    __shared__ float red[8];
    const int m = blockIdx.x;
    const uint16_t* er = ea + (int64_t) m * D;
    float esq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = bf2f(er[d]);
        esq += v * v;
    }
    esq = block_sum(esq, red) / (float) D;
    if (threadIdx.x == 0) anc_rms[m] = sqrtf(fmaxf(esq, 1.0e-6f));
    const float einv = rsqrtf(esq + eps);
    uint16_t* mo = mtp_cat + (int64_t) m * 2 * D;
    uint16_t* so = si_cat + (int64_t) m * 2 * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float e = bf2f(er[d]) * einv;
        mo[d] = f2bf(e * bf2f(mtp_ew[d]));
        so[d] = f2bf(e * bf2f(si_ew[d]));
    }
    const bool vp = valid[m] != 0;
    float hsq = 0.0f;
    if (vp) {
        const uint16_t* hr = h_fused + (int64_t) m * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float v = bf2f(hr[d]);
            hsq += v * v;
        }
    }
    hsq = block_sum(hsq, red) / (float) D;
    if (!vp) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            mo[D + d] = 0;
            so[D + d] = 0;
        }
        return;
    }
    const float hinv = rsqrtf(hsq + eps);
    const uint16_t* hr = h_fused + (int64_t) m * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float h = bf2f(hr[d]) * hinv;
        mo[D + d] = f2bf(h * bf2f(mtp_hw[d]));
        so[D + d] = f2bf(h * bf2f(si_hw[d]));
    }
}

__global__ void slot_init_k(const uint16_t* ea, const uint16_t* mtp_delta, const uint16_t* tail_delta,
                            const uint16_t* slot_embed, const float* anc_rms, const uint8_t* valid, const uint16_t* ctx0,
                            const uint16_t* in_norm, uint16_t* h, uint16_t* hn, int D, float eps) {
    __shared__ float red[8];
    const int row = blockIdx.x;   // m * 7 + s
    const int m = row / 7, s = row % 7;
    const bool vp = valid[m] != 0;
    float v[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        uint16_t hv;
        if (s == 0) {
            const uint16_t e = ea[(int64_t) m * D + d];
            hv = vp ? f2bf(bf2f(e) + bf2f(mtp_delta[(int64_t) m * D + d])) : e;
        } else {            const float se = bf2f(slot_embed[(int64_t) (s - 1) * D + d]);
            const float arms = anc_rms[m];
            if (vp) {
                const float td = bf2f(tail_delta[((int64_t) m * 6 + (s - 1)) * D + d]);
                hv = f2bf(arms * (se + td));
            } else {
                hv = f2bf(arms * se);
            }
        }
        if (vp) hv = f2bf(bf2f(hv) + bf2f(ctx0[(int64_t) m * D + d]));
        h[(int64_t) row * D + d] = hv;
        v[n] = bf2f(hv);
        ss += v[n] * v[n];
        ++n;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n)
        hn[(int64_t) row * D + d] = f2bf(v[n] * inv * bf2f(in_norm[d]));
}

// ---- conv2 ----
__global__ void conv2_prep_k(const uint16_t* x, const uint16_t* c, const uint16_t* base, uint16_t* out, int D) {
    const int row = blockIdx.x;   // m * B + s (B = 7)
    const int s = row % 7;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int g = d >> 4;
        float acc = (bf2f(base[d]) + bf2f(c[(int64_t) row * 512 + g])) * bf2f(x[(int64_t) row * D + d]);
        if (s > 0) {
            acc += (bf2f(base[D + d]) + bf2f(c[(int64_t) row * 512 + 128 + g])) * bf2f(x[(int64_t) (row - 1) * D + d]);
        }
        out[(int64_t) row * D + d] = f2bf(acc);
    }
}
__global__ void conv2_finish_k(const uint16_t* sub, const uint16_t* c, const uint16_t* base, const uint16_t* res,
                               const uint16_t* extra, const uint16_t* norm_w, uint16_t* out, uint16_t* norm_out, int D,
                               float eps, int has_extra, int do_norm) {
    __shared__ float red[8];
    const int row = blockIdx.x;
    const int m = row / 7, s = row % 7;
    uint16_t hv[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int g = d >> 4;
        float acc = (bf2f(base[2 * D + d]) + bf2f(c[(int64_t) row * 512 + 256 + g])) * bf2f(sub[(int64_t) row * D + d]);
        if (s > 0) {
            acc += (bf2f(base[3 * D + d]) + bf2f(c[(int64_t) row * 512 + 384 + g])) *
                   bf2f(sub[(int64_t) (row - 1) * D + d]);
        }
        uint16_t hsum = f2bf(bf2f(res[(int64_t) row * D + d]) + bf2f(f2bf(acc)));
        if (has_extra) hsum = f2bf(bf2f(hsum) + bf2f(extra[(int64_t) m * D + d]));
        out[(int64_t) row * D + d] = hsum;
        hv[n] = hsum;
        const float hf = bf2f(hsum);
        ss += hf * hf;
        ++n;
    }
    if (!do_norm) return;
    const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n)
        norm_out[(int64_t) row * D + d] = f2bf(bf2f(hv[n]) * inv * bf2f(norm_w[d]));
}

// ---- QSA prep ----
__global__ void qsa_prep_k(const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw, const int32_t* pos,
                           const uint16_t* q_norm, const uint16_t* k_norm, const uint16_t* q_scale, uint16_t* q_grp,
                           uint16_t* k_blk, uint16_t* v_blk, int B, float eps) {
    __shared__ float red[8];
    const int row = blockIdx.x, m = row / B, s = row % B, hid = blockIdx.y;   // hid 0..15 q, 16..17 kv
    const int d = threadIdx.x;   // 0..255
    const float p = (float) (pos[m] + s);
    const float inv_freq_scale = 23.253496664211536f;   // log2(1e7)
    if (hid < 16) {
        const int h = hid, kvh = h >> 3, gsub = h & 7;
        const uint16_t* qb = q_raw + (int64_t) row * 8192 + (int64_t) h * 512;
        const float qf = bf2f(qb[d]);
        const float sq = block_sum(qf * qf, red);
        const float inv = rsqrtf(sq / 256.0f + eps);
        const uint16_t qn = f2bf(qf * inv * (1.0f + bf2f(q_norm[d])));
        const uint16_t qs = f2bf(1.0f + bf2f(q_scale[(int64_t) h * 256 + d]));
        uint16_t o;
        if (d < 64) {
            const int r = d < 32 ? d : d - 32;
            const float ang = p * exp2f(-(float) r / 32.0f * inv_freq_scale);
            const float cs = cosf(ang), sn = sinf(ang);
            const int dd = d < 32 ? d : d - 32;
            const float x1 = bf2f(f2bf(bf2f(qb[dd]) * inv * (1.0f + bf2f(q_norm[dd]))));
            const float x2 = bf2f(f2bf(bf2f(qb[dd + 32]) * inv * (1.0f + bf2f(q_norm[dd + 32]))));
            const float rot = d < 32 ? x1 * cs - x2 * sn : x2 * cs + x1 * sn;
            o = f2bf(bf2f(f2bf(rot)) * bf2f(qs));
        } else {
            o = f2bf(bf2f(qn) * bf2f(qs));
        }
        q_grp[(((int64_t) (m * 2 + kvh) * 56) + s * 8 + gsub) * 256 + d] = o;
    } else {
        const int kvh = hid - 16;
        const uint16_t* kb = k_raw + (int64_t) row * 512 + (int64_t) kvh * 256;
        const float kf = bf2f(kb[d]);
        const float sq = block_sum(kf * kf, red);
        const float inv = rsqrtf(sq / 256.0f + eps);
        const uint16_t kn = f2bf(kf * inv * (1.0f + bf2f(k_norm[d])));
        uint16_t o;
        if (d < 64) {
            const int r = d < 32 ? d : d - 32;
            const float ang = p * exp2f(-(float) r / 32.0f * inv_freq_scale);
            const float cs = cosf(ang), sn = sinf(ang);
            const int dd = d < 32 ? d : d - 32;
            const float x1 = bf2f(f2bf(bf2f(kb[dd]) * inv * (1.0f + bf2f(k_norm[dd]))));
            const float x2 = bf2f(f2bf(bf2f(kb[dd + 32]) * inv * (1.0f + bf2f(k_norm[dd + 32]))));
            o = f2bf(d < 32 ? x1 * cs - x2 * sn : x2 * cs + x1 * sn);
        } else {
            o = kn;
        }
        const int64_t grp = (int64_t) (m * 2 + kvh) * B + s;
        k_blk[grp * 256 + d] = o;
        v_blk[grp * 256 + d] = v_raw[(int64_t) row * 512 + (int64_t) kvh * 256 + d];
    }
}

// ---- QSA cache decoding (fp16 / int8 / NVFP4 / Q4_0 / k8v4 / k8v5) ----
__device__ __forceinline__ float f16v(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ static constexpr float kE2m1Lut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                                   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
// E2M1 code (sign bit 3) to its value (LUT: no exp2f in the KV inner loop).
__device__ __forceinline__ float e2m1v(int n) {
    return kE2m1Lut[n & 15];
}
// E4M3FN byte to its value (bit construction: no exp2f; NaN encodings read 0).
__device__ __forceinline__ float e4m3v(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 0) {
        const float mag = (float) m * 0.001953125f;
        return (b & 128) ? -mag : mag;
    }
    if (e == 15 && m == 7) return 0.0f;
    return __uint_as_float(((uint32_t) (b & 128) << 24) | ((uint32_t) (e + 120) << 23) | ((uint32_t) m << 20));
}
__device__ __forceinline__ float q4_block_at(const uint8_t* blk, int e, int fp4) {
    if (fp4) {
        const uint16_t dw = *reinterpret_cast<const uint16_t*>(blk);
        const uint8_t byte = blk[2 + (e & 15)];
        const int nib = (e < 16) ? (byte & 15) : (byte >> 4);
        return e2m1v(nib) * e4m3v((e < 16) ? (dw & 0xff) : ((dw >> 8) & 0xff));
    }
    const float d = f16v(*reinterpret_cast<const uint16_t*>(blk));
    const uint8_t byte = blk[2 + (e & 15)];
    const int nib = (e < 16) ? (byte & 15) : (byte >> 4);
    return ((float) nib - 8.0f) * d;
}
// One element of a selected KV cell's head row (d in 0..255).
__device__ __forceinline__ float kv_elem(const Dspine2KvCache& kv, int64_t row, int d, int is_v) {
    switch (kv.mode) {
    case 0: return f16v(*(const uint16_t*) ((is_v ? kv.v_pool : kv.k_pool) + (row * 256 + d) * 2));
    case 1: {
        const int8_t* q = (is_v ? kv.v_q : kv.k_q) + row * 256 + d;
        const uint16_t* sc = is_v ? kv.v_scale : kv.k_scale;
        return (float) (*q) * f16v(sc[row * 4 + (d >> 6)]);
    }
    case 2: {
        const uint8_t* pool = is_v ? kv.v_q4 : kv.k_q4;
        return q4_block_at(pool + row * 144 + (size_t) (d >> 5) * 18, d & 31, kv.fp4);
    }
    case 3: {
        if (!is_v) {
            const int8_t* q = kv.k_q + row * 256 + d;
            return (float) (*q) * f16v(kv.k_scale[row * 4 + (d >> 6)]);
        }
        return q4_block_at(kv.v_q4 + row * 144 + (size_t) (d >> 5) * 18, d & 31, 0);
    }
    case 4: {
        if (!is_v) {
            const uint8_t* blk = kv.k_q80 + row * 272 + (size_t) (d >> 5) * 34;
            return f16v(*reinterpret_cast<const uint16_t*>(blk)) * (float) (int8_t) blk[2 + (d & 31)];
        }
        const uint8_t* blk = kv.v_q51 + row * 192 + (size_t) (d >> 5) * 24;
        const float dd = f16v(*reinterpret_cast<const uint16_t*>(blk));
        const float mm = f16v(*reinterpret_cast<const uint16_t*>(blk + 2));
        const uint8_t* qh = blk + 4;
        const uint8_t* qs = blk + 8;
        const int e = d & 31;
        const int lo = (e < 16) ? (qs[e] & 15) : (qs[e - 16] >> 4);
        const int hi = (qh[e >> 3] >> (e & 7)) & 1;
        return dd * (float) (lo | (hi << 4)) + mm;
    }
    }
    return 0.0f;
}
// The orthonormal 256-point fast Walsh-Hadamard transform over shared `xs` (scale 1/16; its own inverse); block of 256.
__device__ __forceinline__ void fwht256(float* xs, int t) {
#pragma unroll
    for (int len = 1; len < 256; len <<= 1) {
        __syncthreads();
        if ((t & len) == 0) {
            const float a = xs[t], b = xs[t | len];
            xs[t] = a + b;
            xs[t | len] = a - b;
        }
    }
    __syncthreads();
    xs[t] *= 0.0625f;
    __syncthreads();
}

// Prefix + block + sink attention: one block per (row, query head), 8 warps split the prefix cells (no __syncthreads()
// inside the cell loop; each lane reads one element per 32-value block so NVFP4/Q4/Q8 blocks are uniform per warp).
__global__ void qsa_attn_k(const uint16_t* q_grp, const uint16_t* k_blk, const uint16_t* v_blk, const uint16_t* q_raw,
                           Dspine2KvCache kv, const int32_t* sel, const int32_t* cnt, const float* sink,
                           uint16_t* ao_heads, float* stats, int B, int K_SEL) {
    __shared__ float red[8];
    __shared__ float sh[256];
    __shared__ float sh_mw[8];
    __shared__ float sh_lw[8];
    __shared__ float sh_ow[8 * 256];
    const int row = blockIdx.x, h = blockIdx.y;
    const int m = row / B, s = row % B;
    const int kvh = h >> 3, gsub = h & 7;
    const int d = threadIdx.x;   // 0..255
    const int lane = d & 31, warp = d >> 5;
    const uint16_t* qrow = q_grp + (((int64_t) (m * 2 + kvh) * 56) + s * 8 + gsub) * 256;
    const float qv = bf2f(qrow[d]);
    sh[d] = qv;
    if (kv.rot == 1) {   // K stored rotated: prefix scores use the rotated query (block attention stays unrotated)
        fwht256(sh, d);
    } else {
        __syncthreads();
    }
    float qp_r[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qp_r[i] = sh[lane + i * 32];
    int n = cnt ? cnt[m] : K_SEL;
    if (n > K_SEL) n = K_SEL;
    const int32_t* selm = sel + (int64_t) m * K_SEL;
    float mw = -1.0e30f, lw = 0.0f;
    float ow[8] = {};
    for (int k = warp; k < n; k += 8) {
        const int cell = selm[k];
        if (cell < 0) continue;
        const int page = cell / kv.page_size, poff = cell - page * kv.page_size;
        const int phys = kv.page_table ? kv.page_table[page] : page;
        const int64_t rw = (int64_t) (phys * 2 + kvh) * kv.page_size + poff;
        float psum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) psum += qp_r[i] * kv_elem(kv, rw, lane + i * 32, 0);
        const float dot = warp_sum_all(psum) * 0.0625f;
        const float mn = fmaxf(mw, dot);
        const float a = expf(mw - mn), p = expf(dot - mn);
#pragma unroll
        for (int i = 0; i < 8; ++i) ow[i] = ow[i] * a + p * kv_elem(kv, rw, lane + i * 32, 1);
        lw = lw * a + p;
        mw = mn;
    }
    if (lane == 0) {
        sh_mw[warp] = mw;
        sh_lw[warp] = lw;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sh_ow[warp * 256 + lane + i * 32] = ow[i];
    __syncthreads();
    float mpre = -1.0e30f, lpre = 0.0f, opre = 0.0f;
    for (int w = 0; w < 8; ++w) {
        const float lw_k = sh_lw[w];
        if (lw_k <= 0.0f) continue;
        const float mw_k = sh_mw[w];
        const float mn = fmaxf(mpre, mw_k);
        const float a = expf(mpre - mn), b = expf(mw_k - mn);
        opre = opre * a + sh_ow[w * 256 + d] * b;
        lpre = lpre * a + lw_k * b;
        mpre = mn;
    }
    float lse_pre = lpre > 0.0f ? mpre + logf(lpre) : -1.0e30f;
    if (lpre > 0.0f) opre /= lpre;
    if (kv.rot == 1 || kv.rot == 2) {   // V stored rotated: turn the prefix output back before the merge
        sh[d] = opre;
        fwht256(sh, d);
        opre = sh[d];
    }
    float mblk = -1.0e30f, lblk = 0.0f, oblk = 0.0f;
    for (int j = 0; j <= s; ++j) {
        const int64_t g2 = (int64_t) (m * 2 + kvh) * B + j;
        const float dot = block_sum(qv * bf2f(k_blk[g2 * 256 + d]) * 0.0625f, red);
        const float mn = fmaxf(mblk, dot);
        const float a = expf(mblk - mn), p = expf(dot - mn);
        oblk = oblk * a + p * bf2f(v_blk[g2 * 256 + d]);
        lblk = lblk * a + p;
        mblk = mn;
    }
    const float lse_blk = mblk + logf(lblk);
    oblk /= lblk;
    float lse_kv;
    if (lse_pre > -1.0e20f) {
        const float mx = fmaxf(lse_pre, lse_blk);
        lse_kv = mx + logf(expf(lse_pre - mx) + expf(lse_blk - mx));
    } else {
        lse_kv = lse_blk;
    }
    const float sk = sink[h];
    const float lse_all_m = fmaxf(lse_kv, sk);
    const float lse_all = lse_all_m + logf(expf(lse_kv - lse_all_m) + expf(sk - lse_all_m));
    const float w_pre = lse_pre > -1.0e20f ? expf(lse_pre - lse_all) : 0.0f;
    const float w_blk = expf(lse_blk - lse_all);
    const float gate = bf2f(q_raw[(int64_t) row * 8192 + (int64_t) h * 512 + 256 + d]);
    ao_heads[(int64_t) row * 4096 + (int64_t) h * 256 + d] = f2bf((w_pre * opre + w_blk * oblk) * sigf(gate));
    if (d == 0) {
        stats[(int64_t) row * 32 + h] = sigf(sk - lse_kv);
        stats[(int64_t) row * 32 + 16 + h] = 2.0f * sigf(0.2f * lse_kv) - 1.0f;
    }
}

// ---- QSP bridge ----
__global__ void qsp_attn_k(const uint16_t* hn_all, const uint16_t* en_all, const float* alibi, float* agg) {
    __shared__ float red[8];
    const int m = blockIdx.x, h = blockIdx.y;   // 8 heads of 64 dims
    const int d = threadIdx.x;                   // 0..63
    for (int i = 0; i < 7; ++i) {
        const float qv = bf2f(hn_all[(int64_t) (m * 7 + i) * 1536 + h * 64 + d]);
        float mval = -1.0e30f, l = 0.0f, acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float kv = bf2f(en_all[(int64_t) (m * 7 + j) * 2560 + h * 64 + d]);
            const float vj = bf2f(en_all[(int64_t) (m * 7 + j) * 2560 + 512 + h * 64 + d]);
            const float dot = block_sum(qv * kv, red);
            const float sc = dot * 0.125f + alibi[(h * 7 + i) * 7 + j];
            const float mn = fmaxf(mval, sc);
            const float a = expf(mval - mn), p = expf(sc - mn);
            l = l * a + p;
            acc = acc * a + p * vj;
            mval = mn;
        }
        agg[(int64_t) (m * 7 + i) * 512 + h * 64 + d] = acc / l;
    }
}
__global__ void qsp_gate_k(const uint16_t* hn_all, const uint16_t* en_all, const float* agg, const float* gate_bias,
                           const float* rec_bias, float* u, uint16_t* u_mod, uint16_t* steer_in, int has_uprev) {
    const int row = blockIdx.x, m = row / 7;
    const int d = threadIdx.x;   // 0..511
    const uint16_t* hnr = hn_all + (int64_t) row * 1536;
    const uint16_t* enr = en_all + (int64_t) row * 2560;
    const float gqi = bf2f(hnr[512 + d]), cxi = bf2f(hnr[1024 + d]);
    const float gei = bf2f(enr[1536 + d]), adji = bf2f(enr[1024 + d]);
    const float gate = sigf(gqi + gei + gate_bias[d]);
    const float msg = gate * (agg[(int64_t) row * 512 + d] + adji);
    const float prev = has_uprev ? u[(int64_t) row * 512 + d] : 0.0f;
    const float ui = (has_uprev ? sigf(rec_bias[d]) * prev : 0.0f) + msg;
    u[(int64_t) row * 512 + d] = ui;
    const float cm = 2.0f * sigf(2.0f * cxi) - 1.0f;
    u_mod[(int64_t) row * 512 + d] = f2bf(ui * (1.0f + cm));
    steer_in[(int64_t) row * 1024 + d] = enr[2048 + d];
    steer_in[(int64_t) row * 1024 + 512 + d] = f2bf(ui);
}
__global__ void qsp_writeback_k(const uint16_t* h, const uint16_t* wproj, const uint16_t* ctx_next,
                                 const uint8_t* valid, const uint16_t* norm_w, uint16_t* h_out, uint16_t* hn_out, int D,
                                 float w_scale, float eps) {
    __shared__ float red[8];
    const int row = blockIdx.x, m = row / 7;
    float hf[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        hf[n] = bf2f(h[(int64_t) row * D + d]);
        ss += hf[n] * hf[n];
        ++n;
    }
    const float rms = sqrtf(fmaxf(block_sum(ss, red) / (float) D, 1.0e-30f));
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n) {
        uint16_t hw = f2bf(hf[n] + rms * w_scale * bf2f(wproj[(int64_t) row * D + d]));
        if (valid[m]) hw = f2bf(bf2f(hw) + bf2f(ctx_next[(int64_t) m * D + d]));
        h_out[(int64_t) row * D + d] = hw;
    }
    __syncthreads();
    float ss2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = bf2f(h_out[(int64_t) row * D + d]);
        ss2 += v * v;
    }
    const float inv = rsqrtf(block_sum(ss2, red) / (float) D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        hn_out[(int64_t) row * D + d] = f2bf(bf2f(h_out[(int64_t) row * D + d]) * inv * bf2f(norm_w[d]));
}

__global__ void qsp_softmax_k(const float* core, const float* dyn, uint16_t* p_core, uint16_t* p_dyn, int k_dyn,
                              float beta, const uint8_t* nov) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const float* cr = core + (int64_t) r * 8192;
    const float* dr = dyn + (int64_t) r * k_dyn;
    // non-novel clusters read as the -1e9 d2_mask_neg_inf leaves (value times beta, before the max and the sums)
    const auto dv = [&](int i) { return (nov != nullptr && !nov[(int64_t) r * k_dyn + i]) ? -1.0e9f : dr[i]; };
    float mx = -1.0e30f;
    for (int i = threadIdx.x; i < 8192; i += blockDim.x) mx = fmaxf(mx, cr[i] * beta);
    for (int i = threadIdx.x; i < k_dyn; i += blockDim.x) mx = fmaxf(mx, dv(i) * beta);
    mx = block_max(mx, red);
    float s = 0.0f;
    for (int i = threadIdx.x; i < 8192; i += blockDim.x) s += expf(cr[i] * beta - mx);
    for (int i = threadIdx.x; i < k_dyn; i += blockDim.x) s += expf(dv(i) * beta - mx);
    const float inv = 1.0f / block_sum(s, red);
    for (int i = threadIdx.x; i < 8192; i += blockDim.x)
        p_core[(int64_t) r * 8192 + i] = f2bf(expf(cr[i] * beta - mx) * inv);
    for (int i = threadIdx.x; i < k_dyn; i += blockDim.x)
        p_dyn[(int64_t) r * k_dyn + i] = f2bf(expf(dv(i) * beta - mx) * inv);
}
__global__ void weighted_acc_k(const uint16_t* p_dyn, const float* e_rows, uint16_t* out, int k_dyn, int D) {
    const int r = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = bf2f(out[(int64_t) r * D + d]);
    for (int k = 0; k < k_dyn; ++k) {
        const float p = bf2f(p_dyn[(int64_t) r * k_dyn + k]);
        if (p != 0.0f) acc += p * e_rows[((int64_t) r * k_dyn + k) * D + d];
    }
    out[(int64_t) r * D + d] = f2bf(acc);
}
__global__ void gather_logits_k(const float* logits, const int32_t* ids, float* out, int K, int V, int64_t ids_ld,
                                int64_t out_ld) {
    const int64_t r = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int id = ids[r * ids_ld + k];
        if (id < 0) id = 0;
        if (id >= V) id = V - 1;
        out[r * out_ld + k] = logits[r * (int64_t) V + id];
    }
}
__global__ void clsm_gate_add_k(uint16_t* ao, const uint16_t* go, const uint16_t* dyn_g, const float* base, int D) {
    const int64_t r = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int64_t i = r * D + d;
    const float th = tanhf(bf2f(dyn_g[i]));
    const uint16_t gated = f2bf(bf2f(go[i]) * (base[d] + 0.5f * th));
    ao[i] = f2bf(bf2f(ao[i]) + bf2f(gated));
}

// The same prep with the i8p head row dequantized in-kernel (i8p::Block layout), matching the separate kernels' bits.
__global__ void tail_prep_i8p_k(const float* __restrict__ e_f32, const uint8_t* __restrict__ planes, int64_t n_out,
                                const int32_t* __restrict__ row_ptr, const uint16_t* __restrict__ eh,
                                const float* __restrict__ u, const uint16_t* __restrict__ en_w,
                                const uint16_t* __restrict__ lm_w, const uint16_t* __restrict__ in_w,
                                const uint16_t* __restrict__ sp_w, uint16_t* __restrict__ cat,
                                float* __restrict__ ew_max, uint16_t* __restrict__ innov_cat, int D, float eps) {
    __shared__ float red[8];
    __shared__ int8_t sc[i8p::kBlocks * 32];
    const int m = blockIdx.x;
    const float* ef = e_f32 + (int64_t) m * D;
    const uint16_t* ehrow = eh + (int64_t) m * D;
    const float* urow = u + (int64_t) m * 512;
    int r = row_ptr ? *row_ptr : 0;
    if (r < 0) r = 0;
    if (r >= n_out) r = (int) (n_out - 1);
    for (int b = threadIdx.x; b < i8p::kBlocks; b += blockDim.x) {
        const uint8_t* rp = planes + (size_t) r * i8p::kRowBytes;
        i8p::Block blk;
        blk.nib = *reinterpret_cast<const uint4*>(rp + i8p::nib_at(b));
        blk.top = *reinterpret_cast<const uint2*>(rp + i8p::top_at(b));
        blk.low = *reinterpret_cast<const uint2*>(rp + i8p::low_at(b));
        uint32_t q[8];
        i8p::codes(blk, q);
        for (int t = 0; t < 32; ++t) sc[b * 32 + t] = (int8_t) ((q[t >> 2] >> ((t & 3) * 8)) & 0xff);
    }
    const float sw = ((const float*) (planes + (size_t) n_out * i8p::kRowBytes))[r];
    __syncthreads();
    float ev[16], wv[16];
    float esq = 0.0f, wsq = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        ev[n] = bf2f(f2bf(ef[d]));
        wv[n] = (float) sc[d] * sw;
        esq += ev[n] * ev[n];
        wsq += wv[n] * wv[n];
        ++n;
    }
    esq = block_sum(esq, red) / (float) D;
    wsq = block_sum(wsq, red) / (float) D;
    const float einv = rsqrtf(esq + eps), winv = rsqrtf(wsq + eps);
    float emax = 0.0f;
    uint16_t* cr = cat + (int64_t) m * 3 * D;
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n) {
        const uint16_t en = f2bf(ev[n] * einv * bf2f(en_w[d]));
        const uint16_t wn = f2bf(wv[n] * winv * bf2f(lm_w[d]));
        cr[D + d] = en;
        cr[2 * D + d] = wn;
        emax = fmaxf(emax, fmaxf(fabsf(bf2f(en)), fabsf(bf2f(wn))));
    }
    if (threadIdx.x == 0) ew_max[m] = emax;
    float dsq = 0.0f;
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        ev[n] = bf2f(f2bf(bf2f(f2bf(ef[d])) - bf2f(ehrow[d])));
        dsq += ev[n] * ev[n];
        ++n;
    }
    dsq = block_sum(dsq, red) / (float) D;
    const float dinv = rsqrtf(dsq + eps);
    float usq = 0.0f;
    for (int ds = threadIdx.x; ds < 512; ds += blockDim.x) {
        const float ub = bf2f(f2bf(urow[ds]));
        usq += ub * ub;
    }
    usq = block_sum(usq, red) / 512.0f;
    const float uinv = rsqrtf(usq + eps);
    uint16_t* ir = innov_cat + (int64_t) m * (D + 512);
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n) ir[d] = f2bf(ev[n] * dinv * bf2f(in_w[d]));
    for (int ds = threadIdx.x; ds < 512; ds += blockDim.x) {
        const float ub = bf2f(f2bf(urow[ds]));
        ir[D + ds] = f2bf(ub * uinv * bf2f(sp_w[ds]));
    }
}

// ---- tail ----
__global__ void cat_norm_prep_k(const uint16_t* e, const float* w, const uint16_t* eh, const float* u,
                                const uint16_t* en_w, const uint16_t* lm_w, const uint16_t* in_w, const uint16_t* sp_w,
                                uint16_t* cat, float* ew_max, uint16_t* innov_cat, int D, float eps) {
    __shared__ float red[8];
    const int m = blockIdx.x;
    float ev[16], wv[16];
    float esq = 0.0f, wsq = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        ev[n] = bf2f(e[(int64_t) m * D + d]);
        wv[n] = w[(int64_t) m * D + d];
        esq += ev[n] * ev[n];
        wsq += wv[n] * wv[n];
        ++n;
    }
    esq = block_sum(esq, red) / (float) D;
    wsq = block_sum(wsq, red) / (float) D;
    const float einv = rsqrtf(esq + eps), winv = rsqrtf(wsq + eps);
    float emax = 0.0f;
    uint16_t* cr = cat + (int64_t) m * 3 * D;
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n) {
        const uint16_t en = f2bf(ev[n] * einv * bf2f(en_w[d]));
        const uint16_t wn = f2bf(wv[n] * winv * bf2f(lm_w[d]));
        cr[D + d] = en;
        cr[2 * D + d] = wn;
        emax = fmaxf(emax, fmaxf(fabsf(bf2f(en)), fabsf(bf2f(wn))));
    }
    if (threadIdx.x == 0) ew_max[m] = emax;
    // innovation: diff = bf16(e - eh), u_bf = bf16(u), each RMS-normalized
    float dsq = 0.0f;
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        ev[n] = bf2f(f2bf(bf2f(e[(int64_t) m * D + d]) - bf2f(eh[(int64_t) m * D + d])));
        dsq += ev[n] * ev[n];
        ++n;
    }
    dsq = block_sum(dsq, red) / (float) D;
    const float dinv = rsqrtf(dsq + eps);
    float usq = 0.0f;
    for (int ds = threadIdx.x; ds < 512; ds += blockDim.x) {
        const float ub = bf2f(f2bf(u[(int64_t) m * 512 + ds]));
        usq += ub * ub;
    }
    usq = block_sum(usq, red) / 512.0f;
    const float uinv = rsqrtf(usq + eps);
    uint16_t* ir = innov_cat + (int64_t) m * (D + 512);
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n)
        ir[d] = f2bf(ev[n] * dinv * bf2f(in_w[d]));
    for (int ds = threadIdx.x; ds < 512; ds += blockDim.x) {
        const float ub = bf2f(f2bf(u[(int64_t) m * 512 + ds]));
        ir[D + ds] = f2bf(ub * uinv * bf2f(sp_w[ds]));
    }
}
__global__ void tail_finish_k(const uint16_t* hs, const uint16_t* in_delta, const uint16_t* h_norm_w, uint16_t* m_out,
                              uint16_t* hn, uint16_t* cat, int D, float eps) {
    __shared__ float red[8];
    const int m = blockIdx.x;
    uint16_t mb[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        mb[n] = f2bf(bf2f(hs[(int64_t) m * D + d]) + bf2f(in_delta[(int64_t) m * D + d]));
        m_out[(int64_t) m * D + d] = mb[n];
        const float v = bf2f(mb[n]);
        ss += v * v;
        ++n;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
    uint16_t* cr = cat + (int64_t) m * 3 * D;
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n) {
        const uint16_t hn_v = f2bf(bf2f(mb[n]) * inv * bf2f(h_norm_w[d]));
        hn[(int64_t) m * D + d] = hn_v;
        cr[d] = hn_v;
    }
}
__global__ void add_and_rmsnorm_k(const uint16_t* a, const uint16_t* b, const uint16_t* nw, uint16_t* sum_out,
                                  uint16_t* norm_out, int D, float eps) {
    __shared__ float red[8];
    const int m = blockIdx.x;
    uint16_t sv[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sv[n] = f2bf(bf2f(a[(int64_t) m * D + d]) + bf2f(b[(int64_t) m * D + d]));
        if (sum_out) sum_out[(int64_t) m * D + d] = sv[n];
        else ((uint16_t*) a)[(int64_t) m * D + d] = sv[n];
        const float v = bf2f(sv[n]);
        ss += v * v;
        ++n;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) D + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++n)
        norm_out[(int64_t) m * D + d] = f2bf(bf2f(sv[n]) * inv * bf2f(nw[d]));
}
__global__ void pfx7_attn_k(const uint16_t* qkv, float* k_buf, float* v_buf, const float* alibi, uint16_t* out,
                            int step, int D) {
    __shared__ float red[8];
    const int m = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x;   // 0..127
    const uint16_t* row = qkv + (int64_t) m * 3 * D;
    const float q = bf2f(row[(int64_t) h * 128 + d]);
    const float k = bf2f(row[D + (int64_t) h * 128 + d]);
    const float v = bf2f(row[2 * D + (int64_t) h * 128 + d]);
    const int64_t base = ((int64_t) m * 16 + h) * 7;
    k_buf[(base + step) * 128 + d] = k;
    v_buf[(base + step) * 128 + d] = v;
    if (step == 0) {
        out[(int64_t) m * D + (int64_t) h * 128 + d] = f2bf(v);
        return;
    }
    float mval = -1.0e30f, l = 0.0f, acc = 0.0f;
    for (int j = 0; j <= step; ++j) {
        const float dot = block_sum(q * k_buf[(base + j) * 128 + d], red);
        const float sc = dot * 0.08838834764831845f + alibi[(h * 7 + step) * 7 + j];
        const float mn = fmaxf(mval, sc);
        const float a = expf(mval - mn), p = expf(sc - mn);
        l = l * a + p;
        acc = acc * a + p * v_buf[(base + j) * 128 + d];
        mval = mn;
    }
    out[(int64_t) m * D + (int64_t) h * 128 + d] = f2bf(acc / l);
}

// The int8 head's row `row` (or clamped `*row_ptr`) dequantized: code * row scale.
__global__ void i8p_row_k(const uint8_t* planes, int64_t n_out, int row, const int32_t* row_ptr, float* out) {
    __shared__ uint32_t q[8];
    const int b = blockIdx.x;   // 0..63, 32 values each
    const int t = threadIdx.x;  // 0..31
    int r = row_ptr ? *row_ptr : row;
    if (r < 0) r = 0;
    if (r >= n_out) r = (int) (n_out - 1);
    if (t == 0) {
        const uint8_t* rp = planes + (size_t) r * i8p::kRowBytes;
        i8p::Block blk;
        blk.nib = *reinterpret_cast<const uint4*>(rp + i8p::nib_at(b));
        blk.top = *reinterpret_cast<const uint2*>(rp + i8p::top_at(b));
        blk.low = *reinterpret_cast<const uint2*>(rp + i8p::low_at(b));
        i8p::codes(blk, q);
    }
    __syncthreads();
    const float* scales = reinterpret_cast<const float*>(planes + (size_t) n_out * i8p::kIn);
    const int8_t c = (int8_t) ((q[t >> 2] >> ((t & 3) * 8)) & 0xff);
    out[b * 32 + t] = (float) c * scales[r];
}

__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void topk_vocab_k(const float* logits, int32_t* ids, int V, int K) {
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix, remain;
    const int r = blockIdx.x, tid = threadIdx.x, nth = blockDim.x;
    const float* row = logits + (int64_t) r * V;
    int32_t* out = ids + (int64_t) r * K;
    unsigned pre = 0, kth = (unsigned) K;
    for (int pass = 3; pass >= 0; --pass) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < V; i += nth) {
            const uint32_t k = order_key(row[i]);
            if (pass < 3) {
                const uint32_t mask = 0xffffffffu << ((pass + 1) * 8);
                if ((k & mask) != pre) continue;
            }
            atomicAdd(&hist[(k >> (pass * 8)) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned cum = 0;
            int b = 255;
            for (; b >= 0; --b) {
                if (cum + hist[b] >= kth) break;
                cum += hist[b];
            }
            prefix = (pre & ~(0xffu << (pass * 8))) | ((unsigned) b << (pass * 8));
            remain = kth - cum;
        }
        __syncthreads();
        pre = prefix;
        kth = remain;
    }
    __shared__ unsigned cnt;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int i = tid; i < V; i += nth) {
        const uint32_t k = order_key(row[i]);
        if (k > pre) {
            const unsigned pos = atomicAdd(&cnt, 1u);
            if (pos < (unsigned) K) out[pos] = i;
        }
    }
    __syncthreads();
    for (int i = tid; i < V; i += nth) {
        const uint32_t k = order_key(row[i]);
        if (k == pre) {
            const unsigned pos = atomicAdd(&cnt, 1u);
            if (pos < (unsigned) K) out[pos] = i;
        }
    }
}
__global__ void cand_argmax_k(const float* logits, const int32_t* ids, int32_t* out, int K, int V, int64_t ids_ld) {
    __shared__ float bv[256];
    __shared__ int32_t bi[256];
    const int r = blockIdx.x, tid = threadIdx.x, nth = blockDim.x;
    const float* lr = logits + (int64_t) r * V;
    const int32_t* cr = ids + (int64_t) r * ids_ld;
    float best = -1.0e30f;
    int32_t bt = 0;
    for (int k = tid; k < K; k += nth) {
        int id = cr[k];
        if (id < 0) id = 0;
        if (id >= V) id = V - 1;
        const float v = lr[id];
        if (v > best) {
            best = v;
            bt = id;
        }
    }
    bv[tid] = best;
    bi[tid] = bt;
    __syncthreads();
    if (tid == 0) {
        float b = -1.0e30f;
        int32_t t2 = 0;
        for (int i = 0; i < nth; ++i)
            if (bv[i] > b) {
                b = bv[i];
                t2 = bi[i];
            }
        out[r] = t2;
    }
}
__global__ void cand_argmax_dense_k(const float* scores, const int32_t* ids, int32_t* out, int K) {
    __shared__ float bv[256];
    __shared__ int32_t bi[256];
    const int r = blockIdx.x, tid = threadIdx.x, nth = blockDim.x;
    const float* lr = scores + (int64_t) r * K;
    const int32_t* cr = ids + (int64_t) r * K;
    float best = -1.0e30f;
    int32_t bt = cr[0];
    for (int k = tid; k < K; k += nth) {
        const float v = lr[k];
        if (v > best) {
            best = v;
            bt = cr[k];
        }
    }
    bv[tid] = best;
    bi[tid] = bt;
    __syncthreads();
    if (tid == 0) {
        float b = -1.0e30f;
        int32_t t2 = cr[0];
        for (int i = 0; i < nth; ++i)
            if (bv[i] > b) {
                b = bv[i];
                t2 = bi[i];
            }
        out[r] = t2;
    }
}

// Pick one proposal from the K candidate scores: the argmax when p->drawn is false, else a sample at
// p->temp/top_k/top_p from a uniform seeded by (p->seed, step). One block, one row, K <= 1024.
__global__ void cand_pick_k(const float* scores, const int32_t* ids, int32_t* out, int K,
                            const Dspine2SampleParams* p, int step) {
    const int tid = threadIdx.x;
    __shared__ float red[32];
    __shared__ int32_t red_i[32];
    if (!p->drawn) {   // greedy: parallel argmax over the K candidate scores (lowest index breaks ties)
        float bv = (tid < K) ? scores[tid] : -1.0e30f;
        int32_t bi = tid;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { red[tid >> 5] = bv; red_i[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float b = red[0];
            int32_t bt = red_i[0];
            for (int i = 1; i < 32; ++i)
                if (red[i] > b || (red[i] == b && red_i[i] < bt)) { b = red[i]; bt = red_i[i]; }
            out[0] = ids[bt];
            if (p->out != nullptr) p->out[step] = out[0];
            red[0] = b;
        }
        __syncthreads();
        if (p->conf != nullptr) {   // the argmax's softmax probability among the K candidates (its draft confidence)
            const float mx = red[0];
            __syncthreads();   // every warp has read mx before warp 0 writes its sum into red[0]
            float sg = (tid < K) ? expf(scores[tid] - mx) : 0.0f;
            for (int o = 16; o > 0; o >>= 1) sg += __shfl_xor_sync(0xffffffffu, sg, o);
            if ((tid & 31) == 0) red[tid >> 5] = sg;
            __syncthreads();
            if (tid == 0) {
                float w = 0.0f;
                for (int i = 0; i < (K + 31) / 32; ++i) w += red[i];
                p->conf[step] = w > 0.0f ? 1.0f / w : 0.0f;
            }
        }
        return;
    }
    const float inv_t = 1.0f / p->temp;
    __shared__ float sp[1024];
    __shared__ int32_t si[1024];
    __shared__ int s_keep;
    __shared__ float s_kmass;
    const float v = (tid < K) ? scores[tid] * inv_t : -1.0e30f;
    float m = v;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        float w = red[0];
        for (int i = 1; i < (K + 31) / 32; ++i) w = fmaxf(w, red[i]);
        red[0] = w;
    }
    __syncthreads();
    const float e = (tid < K) ? expf(v - red[0]) : 0.0f;
    float s = e;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float w = 0.0f;
        for (int i = 0; i < (K + 31) / 32; ++i) w += red[i];
        red[0] = w;
    }
    __syncthreads();
    // Sort all 1024 lanes descending by (prob, -idx) via bitonic sort (no O(K^2) rank scan or serial insertion sort).
    sp[tid] = (tid < K) ? e / red[0] : -1.0f;
    si[tid] = tid;
    __syncthreads();
    for (int k = 2; k <= 1024; k <<= 1) {
        const bool desc = (tid & k) == 0;
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const float pa = sp[tid], pb = sp[ixj];
                const int32_t ia = si[tid], ib = si[ixj];
                const bool a_better = (pa > pb) || (pa == pb && ia < ib);
                if (desc ? !a_better : a_better) {
                    sp[tid] = pb;
                    si[tid] = ib;
                    sp[ixj] = pa;
                    si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        int n = (p->top_k > 0 && p->top_k < K) ? p->top_k : K;
        if (n <= 0) n = 1;
        uint32_t h = p->seed ^ ((uint32_t) step * 2654435761u);
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        const float u = (float) (h & 0xffffffu) / 16777216.0f;
        float mass = 0.0f;
        int cutoff = n - 1;
        for (int i = 0; i < n; ++i) {
            mass += sp[i];
            if (mass >= p->top_p) {
                cutoff = i;
                break;
            }
        }
        // The proposal support: the top-p prefix, at most q_n entries. The pick and q use this renormalised law, so
        // the sampler's min(1, p(d)/q(d)) sees the distribution the token came from.
        const int qn = (p->q_ids != nullptr && p->q_p != nullptr && p->q_n > 0)
                           ? (p->q_n < 1024 ? p->q_n : 1024)
                           : 1024;
        int keep = cutoff + 1;
        if (keep > qn) keep = qn;
        float kmass = 0.0f;
        for (int i = 0; i < keep; ++i) kmass += sp[i];
        s_keep = keep;
        s_kmass = kmass;
        int picked = si[keep - 1];
        if (kmass > 0.0f) {
            const float target = u * kmass;
            float cum = 0.0f;
            for (int i = 0; i < keep; ++i) {
                cum += sp[i];
                if (target < cum) {
                    picked = si[i];
                    break;
                }
            }
        }
        out[0] = ids[picked];
        if (p->out != nullptr) p->out[step] = out[0];
        if (p->q_ids != nullptr && p->q_p != nullptr && p->q_n > 0) {
            int32_t* qids = p->q_ids + (size_t) step * p->q_n;
            float* qprob = p->q_p + (size_t) step * p->q_n;
            for (int i = 0; i < p->q_n; ++i) {
                if (i < keep && kmass > 0.0f) {
                    qids[i] = ids[si[i]];
                    qprob[i] = sp[i] / kmass;
                } else {
                    qids[i] = -1;
                    qprob[i] = 0.0f;
                }
            }
        }
    }
    if (p->conf != nullptr) {   // the draw's expected probability under the full candidate law: sum_r q(r) p(r)
        __syncthreads();
        const int keep = s_keep;
        const float pv = (tid < keep) ? sp[tid] : 0.0f;
        float sq = pv * pv;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((tid & 31) == 0) red[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float w = 0.0f;
            for (int i = 0; i < (keep + 31) / 32; ++i) w += red[i];
            p->conf[step] = s_kmass > 0.0f ? w / s_kmass : 0.0f;
        }
    }
}

__global__ void scale_add_bf16_k(const uint16_t* a, const uint16_t* b, float scale, uint16_t* out, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint16_t sb = f2bf(bf2f(b[i]) * scale);
        out[i] = f2bf(bf2f(a[i]) + bf2f(sb));
    }
}
// The QSP hop's 7 embedding rows normalized at once: rows 0..6 are [ea, e_pred[0..5]]; e_out is the concatenated
// rows and n_out their rmsnorm (the bits of d2_rmsnorm_bf16 on the concatenation).
__global__ void rmsnorm_e7_k(const uint16_t* __restrict__ ea, const uint16_t* __restrict__ e_pred,
                             const uint16_t* __restrict__ w, uint16_t* __restrict__ e_out, uint16_t* __restrict__ n_out,
                             float eps) {
    __shared__ float red[8];
    const int row = blockIdx.x;
    const uint16_t* xr = row == 0 ? ea : e_pred + (int64_t) (row - 1) * 2048;
    uint16_t* yr = e_out + (int64_t) row * 2048;
    uint16_t* ny = n_out + (int64_t) row * 2048;
    float v[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < 2048; d += blockDim.x) {
        v[n] = bf2f(xr[d]);
        ss += v[n] * v[n];
        ++n;
    }
    const float inv = rsqrtf(block_sum(ss, red) / 2048.0f + eps);
    n = 0;
    for (int d = threadIdx.x; d < 2048; d += blockDim.x, ++n) {
        const uint16_t y = f2bf(v[n] * inv * bf2f(w[d]));
        yr[d] = y;
        ny[d] = y;
    }
}

int blocks_for(int64_t n, int t) { return (int) ((n + t - 1) / t); }

}  // namespace

__global__ void bf16_to_q8_1_k(const uint16_t* __restrict__ x, uint8_t* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * kThreads + int(threadIdx.x);
    if (i >= n_in) return;   // n_in is a multiple of 32: only whole warps return.
    const int row = int(blockIdx.y);
    const float xi = bf2f(x[(size_t) row * n_in + i]);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    const size_t blk = ((size_t) row * (n_in >> 5) + (i >> 5)) * 36;
    y[blk + 4 + (i & 31)] = (uint8_t) q;
    if ((i & 31) == 0) *reinterpret_cast<half2*>(y + blk) = q8_1_ds(d, sum);
}

void d2_to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    to_f32_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(x, y, n);
}
void d2_to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    to_bf16_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(x, y, n);
}
void d2_bf16_to_q8_1(const uint16_t* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    bf16_to_q8_1_k<<<dim3((unsigned) blocks_for(n_in, kThreads), (unsigned) ncols), kThreads, 0, (cudaStream_t) stream>>>(
        x, (uint8_t*) x_q8_1, n_in);
}
void d2_i64_to_i32(const int64_t* x, int32_t* y, int64_t n, void* stream) {
    i64_to_i32_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(x, y, n);
}
void d2_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n, void* stream) {
    add_bf16_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(a, b, out, n);
}
void d2_add_to_f32(const uint16_t* a, const uint16_t* b, float* out, int64_t n, void* stream) {
    add_to_f32_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(a, b, out, n);
}
void d2_scale_bf16(uint16_t* y, float scale, int64_t n, void* stream) {
    scale_bf16_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(y, scale, n);
}
void d2_scale_add_bf16(const uint16_t* a, const uint16_t* b, float scale, uint16_t* out, int64_t n, void* stream) {
    scale_add_bf16_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(a, b, scale, out, n);
}
void d2_scale_rows_bf16(uint16_t* y, const uint16_t* gate, int64_t rows, int D, void* stream) {
    scale_rows_k<<<blocks_for(rows * D, kThreads), kThreads, 0, (cudaStream_t) stream>>>(y, gate, rows, D);
}
void d2_silu_bf16(const uint16_t* x, uint16_t* out, int64_t n, void* stream) {
    silu_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(x, out, n);
}
void d2_swiglu_bf16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t n, void* stream) {
    swiglu_k<<<blocks_for(n, kThreads), kThreads, 0, (cudaStream_t) stream>>>(g, u, out, n);
}
void d2_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out, int64_t rows, int D, float eps, void* stream) {
    rmsnorm_k<0><<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, out, rows, D, eps);
}
void d2_rmsnorm_e7(const uint16_t* ea, const uint16_t* e_pred, const uint16_t* w, uint16_t* out, uint16_t* norm_out,
                   float eps, void* stream) {
    rmsnorm_e7_k<<<7, kThreads, 0, (cudaStream_t) stream>>>(ea, e_pred, w, out, norm_out, eps);
}
void d2_aux_norm5(const uint16_t* aux, const uint16_t* w5, const uint8_t* valid, uint16_t* out, int M, int D, float eps,
                  void* stream) {
    aux_norm5_k<<<(unsigned) (M * 5), kThreads, 0, (cudaStream_t) stream>>>(aux, w5, valid, out, D, eps);
}
void d2_entry_norm(const uint16_t* ea, const uint16_t* h_fused, const uint8_t* valid, const uint16_t* mtp_ew,
                   const uint16_t* mtp_hw, const uint16_t* si_ew, const uint16_t* si_hw, uint16_t* mtp_cat,
                   uint16_t* si_cat, float* anc_rms, int M, int D, float eps, void* stream) {
    entry_norm_k<<<(unsigned) M, kThreads, 0, (cudaStream_t) stream>>>(ea, h_fused, valid, mtp_ew, mtp_hw, si_ew, si_hw,
                                                                      mtp_cat, si_cat, anc_rms, D, eps);
}
void d2_slot_init(const uint16_t* ea, const uint16_t* mtp_delta, const uint16_t* tail_delta, const uint16_t* slot_embed,
                  const float* anc_rms, const uint8_t* valid, const uint16_t* ctx0, const uint16_t* in_norm,
                  uint16_t* h, uint16_t* hn, int M, int D, float eps, void* stream) {
    slot_init_k<<<(unsigned) (M * 7), kThreads, 0, (cudaStream_t) stream>>>(ea, mtp_delta, tail_delta, slot_embed, anc_rms,
                                                                          valid, ctx0, in_norm, h, hn, D, eps);
}
void d2_conv2_prep(const uint16_t* x, const uint16_t* c, const uint16_t* base, uint16_t* out, int M, int D, void* stream) {
    conv2_prep_k<<<(unsigned) (M * 7), kThreads, 0, (cudaStream_t) stream>>>(x, c, base, out, D);
}
void d2_conv2_finish(const uint16_t* sub, const uint16_t* c, const uint16_t* base, const uint16_t* res,
                     const uint16_t* extra, const uint16_t* norm_w, uint16_t* out, uint16_t* norm_out, int M, int D,
                     float eps, int has_extra, int do_norm, void* stream) {
    conv2_finish_k<<<(unsigned) (M * 7), kThreads, 0, (cudaStream_t) stream>>>(sub, c, base, res, extra, norm_w, out,
                                                                             norm_out, D, eps, has_extra, do_norm);
}
void d2_qsa_prep(const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw, const int32_t* pos,
                 const uint16_t* q_norm, const uint16_t* k_norm, const uint16_t* q_scale, uint16_t* q_grp,
                 uint16_t* k_blk, uint16_t* v_blk, int M, int B, float eps, void* stream) {
    qsa_prep_k<<<dim3((unsigned) (M * B), 18), 256, 0, (cudaStream_t) stream>>>(q_raw, k_raw, v_raw, pos, q_norm, k_norm,
                                                                               q_scale, q_grp, k_blk, v_blk, B, eps);
}
// The target's QSA selection of the anchor row, curated the way the reference drafter reads it: the last w_loc
// positions of the sequence (the local window, always kept) plus up to k_sel - w_loc sparse cells from the raw
// ascending selection that fall before that window, -1 padded out to k_sel. raw5 points at layer 0's captured
// row; layer_stride separates the five QSA layers' rows; out5 is [5][k_sel].
__global__ void qsa_curate_k(const int32_t* raw5, int64_t layer_stride, int pos, int w_loc, int k_sel, int32_t* out5) {
    const int layer = blockIdx.x;
    const int32_t* raw = raw5 + (int64_t) layer * layer_stride;
    int32_t* out = out5 + (int64_t) layer * k_sel;
    const int n_tail = pos < w_loc ? pos : w_loc;
    const int tail_start = pos - n_tail;
    const int cap = k_sel - n_tail;
    int n_sp = 0;
    for (int k = 0; k < k_sel && n_sp < cap; ++k) {
        const int c = raw[k];
        if (c < 0 || c >= tail_start) break;   // ascending: the rest are inside the window or invalid
        out[n_sp++] = c;
    }
    for (int j = 0; j < n_tail; ++j) out[n_sp + j] = tail_start + j;
    for (int j = n_sp + n_tail; j < k_sel; ++j) out[j] = -1;
}
void d2_qsa_curate(const int32_t* raw5, int64_t layer_stride, int pos, int w_loc, int k_sel, int32_t* out5, void* stream) {
    qsa_curate_k<<<5, 1, 0, (cudaStream_t) stream>>>(raw5, layer_stride, pos, w_loc, k_sel, out5);
}
// ponytail: 46 splits * 2 KV heads = 92 blocks fills all 46 SMs of RTX 5070 Ti (2 blocks/SM, 0 wave tail) and fits
// im.logits7 (5.06 MiB <= 6.63 MiB); query sm_count capped at 60 if porting to wider GPUs.
constexpr int kQsaSplits = 46;

// Orthonormal 256-point FWHT inside one warp (lane holds indices lane + i * 32): zero shared memory, zero barriers.
__device__ __forceinline__ void warp_fwht256(float (&v)[8], int lane) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], len);
            v[i] = (lane & len) ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & step) == 0) {
                const float a = v[i], b = v[i | step];
                v[i] = a + b;
                v[i | step] = a - b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

// Split-K prefix scan sharing every KV cell load across all 8 GQA query heads and all B<=7 rows of a KV head
// (56x fewer KV cache reads than qsa_attn_k); warps 0..3 load K and 4..7 load V for 4 cells per batch.
// partials layout: [M][2][kQsaSplits][8][B][258] = (mw, lw, ow[256]).
// BT is the row count when known at compile time (7 for the block drafter): the per-row accumulators then stay in
// registers and the row loops unroll; BT = 0 reads the runtime B (the accumulators spill to local memory there).
template <int BT>
__global__ void qsa_attn_split_k(const uint16_t* q_grp, Dspine2KvCache kv, const int32_t* sel, const int32_t* cnt,
                                 float* partials, int B_rt, int K_SEL) {
    constexpr int BR = BT > 0 ? BT : 7;
    const int B = BT > 0 ? BT : B_rt;
    __shared__ float sh_k[4][256];
    __shared__ float sh_v[4][256];
    __shared__ uint16_t sh_q[8][BR][256];
    __shared__ int sh_valid[4];
    const int mk = blockIdx.x, sp = blockIdx.y;
    const int m = mk >> 1, kvh = mk & 1;
    const int d = threadIdx.x, lane = d & 31, warp = d >> 5;
    for (int s = 0; s < B; ++s) {
        const uint16_t* qrow = q_grp + (((int64_t) (m * 2 + kvh) * 56) + s * 8 + warp) * 256;
        if (kv.rot == 1) {
            float qv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = bf2f(qrow[lane + i * 32]);
            warp_fwht256(qv, lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) sh_q[warp][s][lane + i * 32] = f2bf(qv[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sh_q[warp][s][lane + i * 32] = qrow[lane + i * 32];
        }
    }
    __syncthreads();
    int n = cnt ? cnt[m] : K_SEL;
    if (n > K_SEL) n = K_SEL;
    const int chunk = (n + kQsaSplits - 1) / kQsaSplits;
    const int k0 = sp * chunk;
    const int k1 = k0 + chunk < n ? k0 + chunk : n;
    const int32_t* selm = sel + (int64_t) m * K_SEL;
    const bool ps_pow2 = kv.page_size > 0 && (kv.page_size & (kv.page_size - 1)) == 0;
    const int ps_shift = __ffs(kv.page_size) - 1;
    const int ps_mask = kv.page_size - 1;
    float mw[BR], lw[BR], ow[BR][8];
#pragma unroll
    for (int s = 0; s < BR; ++s) {
        mw[s] = -1.0e30f;
        lw[s] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ow[s][i] = 0.0f;
    }
    for (int kb = k0; kb < k1; kb += 4) {
        const int cw = warp & 3, is_v = warp >> 2;
        const int k = kb + cw;
        const int cell = (k < k1) ? selm[k] : -1;
        if (is_v == 0 && lane == 0) sh_valid[cw] = cell >= 0;
        if (cell >= 0) {
            const int page = ps_pow2 ? (cell >> ps_shift) : (cell / kv.page_size);
            const int poff = ps_pow2 ? (cell & ps_mask) : (cell - page * kv.page_size);
            const int phys = kv.page_table ? kv.page_table[page] : page;
            const int64_t rw = (int64_t) (phys * 2 + kvh) * kv.page_size + poff;
            float* dst = is_v ? sh_v[cw] : sh_k[cw];
            if (kv.mode == 2 && kv.fp4) {
                const uint8_t* rowp = (is_v ? kv.v_q4 : kv.k_q4) + rw * 144;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint8_t* blk = rowp + i * 18;
                    const uint16_t dw = *reinterpret_cast<const uint16_t*>(blk);
                    const float sc = e4m3v(lane < 16 ? (dw & 0xff) : ((dw >> 8) & 0xff));
                    const uint8_t byte = blk[2 + (lane & 15)];
                    dst[lane + i * 32] = e2m1v(lane < 16 ? (byte & 15) : (byte >> 4)) * sc;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst[lane + i * 32] = kv_elem(kv, rw, lane + i * 32, is_v);
            }
        }
        __syncthreads();
        for (int c = 0; c < 4; ++c) {
            if (!sh_valid[c]) continue;
            float kv_r[8], vv_r[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kv_r[i] = sh_k[c][lane + i * 32];
                vv_r[i] = sh_v[c][lane + i * 32];
            }
#pragma unroll
            for (int s = 0; s < BR; ++s) {
                if (BT == 0 && s >= B) continue;
                float psum = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) psum += bf2f(sh_q[warp][s][lane + i * 32]) * kv_r[i];
                const float dot = warp_sum_all(psum) * 0.0625f;
                const float mn = fmaxf(mw[s], dot);
                const float a = __expf(mw[s] - mn), p = __expf(dot - mn);
#pragma unroll
                for (int i = 0; i < 8; ++i) ow[s][i] = ow[s][i] * a + p * vv_r[i];
                lw[s] = lw[s] * a + p;
                mw[s] = mn;
            }
        }
        __syncthreads();
    }
    const size_t base = (((size_t) (m * 2 + kvh) * kQsaSplits + sp) * 8 + warp) * (size_t) B;
    for (int s = 0; s < B; ++s) {
        float* out = partials + (base + s) * 258;
        if (lane == 0) {
            out[0] = mw[s];
            out[1] = lw[s];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) out[2 + lane + i * 32] = ow[s][i];
    }
}

__global__ void qsa_attn_merge_k(const uint16_t* q_grp, const uint16_t* k_blk, const uint16_t* v_blk,
                                 const uint16_t* q_raw, const float* partials, const float* sink,
                                 uint16_t* ao_heads, float* stats, int B, int rot) {
    __shared__ float red[8];
    __shared__ float sh[256];
    const int row = blockIdx.x, h = blockIdx.y;
    const int m = row / B, s = row % B;
    const int kvh = h >> 3, gsub = h & 7;
    const int d = threadIdx.x;
    const uint16_t* qrow = q_grp + (((int64_t) (m * 2 + kvh) * 56) + s * 8 + gsub) * 256;
    const float qv = bf2f(qrow[d]);
    float mpre = -1.0e30f, lpre = 0.0f, opre = 0.0f;
    for (int sp = 0; sp < kQsaSplits; ++sp) {
        const size_t idx = ((((size_t) (m * 2 + kvh) * kQsaSplits + sp) * 8 + gsub) * (size_t) B + s) * 258;
        const float lw_k = partials[idx + 1];
        if (lw_k <= 0.0f) continue;
        const float mw_k = partials[idx];
        const float mn = fmaxf(mpre, mw_k);
        const float a = expf(mpre - mn), b = expf(mw_k - mn);
        opre = opre * a + partials[idx + 2 + d] * b;
        lpre = lpre * a + lw_k * b;
        mpre = mn;
    }
    const float lse_pre = lpre > 0.0f ? mpre + logf(lpre) : -1.0e30f;
    if (lpre > 0.0f) opre /= lpre;
    if (rot == 1 || rot == 2) {
        sh[d] = opre;
        fwht256(sh, d);
        opre = sh[d];
    }
    float mblk = -1.0e30f, lblk = 0.0f, oblk = 0.0f;
    for (int j = 0; j <= s; ++j) {
        const int64_t g2 = (int64_t) (m * 2 + kvh) * B + j;
        const float dot = block_sum(qv * bf2f(k_blk[g2 * 256 + d]) * 0.0625f, red);
        const float mn = fmaxf(mblk, dot);
        const float a = expf(mblk - mn), p = expf(dot - mn);
        oblk = oblk * a + p * bf2f(v_blk[g2 * 256 + d]);
        lblk = lblk * a + p;
        mblk = mn;
    }
    const float lse_blk = mblk + logf(lblk);
    oblk /= lblk;
    float lse_kv;
    if (lse_pre > -1.0e20f) {
        const float mx = fmaxf(lse_pre, lse_blk);
        lse_kv = mx + logf(expf(lse_pre - mx) + expf(lse_blk - mx));
    } else {
        lse_kv = lse_blk;
    }
    const float sk = sink[h];
    const float lse_all_m = fmaxf(lse_kv, sk);
    const float lse_all = lse_all_m + logf(expf(lse_kv - lse_all_m) + expf(sk - lse_all_m));
    const float w_pre = lse_pre > -1.0e20f ? expf(lse_pre - lse_all) : 0.0f;
    const float w_blk = expf(lse_blk - lse_all);
    const float gate = bf2f(q_raw[(int64_t) row * 8192 + (int64_t) h * 512 + 256 + d]);
    ao_heads[(int64_t) row * 4096 + (int64_t) h * 256 + d] = f2bf((w_pre * opre + w_blk * oblk) * sigf(gate));
    if (d == 0) {
        stats[(int64_t) row * 32 + h] = sigf(sk - lse_kv);
        stats[(int64_t) row * 32 + 16 + h] = 2.0f * sigf(0.2f * lse_kv) - 1.0f;
    }
}

void d2_qsa_attn(const uint16_t* q_grp, const uint16_t* k_blk, const uint16_t* v_blk, const uint16_t* q_raw,
                 const Dspine2KvCache& kv, const int32_t* sel, const int32_t* cnt, const float* sink,
                 uint16_t* ao_heads, float* stats, int M, int B, int k_sel, void* stream, float* partials) {
    if (partials != nullptr && B <= 7) {
        const dim3 grid((unsigned) (2 * M), kQsaSplits);
        if (B == 7)   // compile-time row count: the row accumulators stay in registers
            qsa_attn_split_k<7><<<grid, 256, 0, (cudaStream_t) stream>>>(q_grp, kv, sel, cnt, partials, 7, k_sel);
        else
            qsa_attn_split_k<0><<<grid, 256, 0, (cudaStream_t) stream>>>(q_grp, kv, sel, cnt, partials, B, k_sel);
        qsa_attn_merge_k<<<dim3((unsigned) (M * B), 16), 256, 0, (cudaStream_t) stream>>>(
            q_grp, k_blk, v_blk, q_raw, partials, sink, ao_heads, stats, B, kv.rot);
        return;
    }
    qsa_attn_k<<<dim3((unsigned) (M * B), 16), 256, 0, (cudaStream_t) stream>>>(q_grp, k_blk, v_blk, q_raw, kv, sel, cnt,
                                                                               sink, ao_heads, stats, B, k_sel);
}
void d2_clsm_gate_add(uint16_t* ao, const uint16_t* go, const uint16_t* dyn_g, const float* base_scale, int64_t rows,
                      int D, void* stream) {
    clsm_gate_add_k<<<dim3((unsigned) rows, (unsigned) ((D + kThreads - 1) / kThreads)), kThreads, 0,
                      (cudaStream_t) stream>>>(ao, go, dyn_g, base_scale, D);
}
void d2_qsp_attn(const uint16_t* hn_all, const uint16_t* en_all, const float* alibi, float* agg, int M, void* stream) {
    qsp_attn_k<<<dim3((unsigned) M, 8), 64, 0, (cudaStream_t) stream>>>(hn_all, en_all, alibi, agg);
}
void d2_qsp_gate(const uint16_t* hn_all, const uint16_t* en_all, const float* agg, const float* gate_bias,
                 const float* rec_bias, float* u, uint16_t* u_mod, uint16_t* steer_in, int M, int has_uprev,
                 void* stream) {
    qsp_gate_k<<<(unsigned) (M * 7), 512, 0, (cudaStream_t) stream>>>(hn_all, en_all, agg, gate_bias, rec_bias, u, u_mod,
                                                                     steer_in, has_uprev);
}
void d2_qsp_writeback(const uint16_t* h, const uint16_t* wproj, const uint16_t* ctx_next, const uint8_t* valid,
                      const uint16_t* norm_w, uint16_t* h_out, uint16_t* hn_out, int M, int D, float w_scale, float eps,
                      void* stream) {
    qsp_writeback_k<<<(unsigned) (M * 7), kThreads, 0, (cudaStream_t) stream>>>(h, wproj, ctx_next, valid, norm_w, h_out,
                                                                               hn_out, D, w_scale, eps);
}
void d2_qsp_softmax(const float* core, const float* dyn, uint16_t* p_core, uint16_t* p_dyn, int64_t rows, int k_dyn,
                    float beta, void* stream, const uint8_t* nov) {
    qsp_softmax_k<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(core, dyn, p_core, p_dyn, k_dyn, beta, nov);
}
void d2_weighted_acc(const uint16_t* p_dyn, const float* e_rows, uint16_t* out, int64_t rows, int k_dyn, int D,
                     void* stream) {
    dim3 g((unsigned) rows, (unsigned) ((D + kThreads - 1) / kThreads));
    weighted_acc_k<<<g, kThreads, 0, (cudaStream_t) stream>>>(p_dyn, e_rows, out, k_dyn, D);
}
void d2_gather_logits(const float* logits, const int32_t* ids, float* out, int64_t rows, int K, int V, int64_t ids_ld,
                      int64_t out_ld, void* stream) {
    gather_logits_k<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(logits, ids, out, K, V, ids_ld, out_ld);
}
void d2_cat_norm_prep(const uint16_t* e, const float* w, const uint16_t* eh, const float* u, const uint16_t* en_w,
                      const uint16_t* lm_w, const uint16_t* in_w, const uint16_t* sp_w, uint16_t* cat, float* ew_max,
                      uint16_t* innov_cat, int M, int D, float eps, void* stream) {
    cat_norm_prep_k<<<(unsigned) M, kThreads, 0, (cudaStream_t) stream>>>(e, w, eh, u, en_w, lm_w, in_w, sp_w, cat, ew_max,
                                                                         innov_cat, D, eps);
}
void d2_tail_prep_i8p(const float* e_f32, const void* planes, int64_t n_out, const int32_t* row_ptr, const uint16_t* eh,
                      const float* u, const uint16_t* en_w, const uint16_t* lm_w, const uint16_t* in_w,
                      const uint16_t* sp_w, uint16_t* cat, float* ew_max, uint16_t* innov_cat, int M, int D, float eps,
                      void* stream) {
    tail_prep_i8p_k<<<(unsigned) M, kThreads, 0, (cudaStream_t) stream>>>(
        e_f32, (const uint8_t*) planes, n_out, row_ptr, eh, u, en_w, lm_w, in_w, sp_w, cat, ew_max, innov_cat, D, eps);
}
void d2_tail_finish(const uint16_t* hs, const uint16_t* in_delta, const uint16_t* h_norm_w, uint16_t* m_out,
                    uint16_t* hn, uint16_t* cat, int M, int D, float eps, void* stream) {
    tail_finish_k<<<(unsigned) M, kThreads, 0, (cudaStream_t) stream>>>(hs, in_delta, h_norm_w, m_out, hn, cat, D, eps);
}
void d2_add_and_rmsnorm(uint16_t* a, const uint16_t* b, const uint16_t* nw, uint16_t* norm_out, int M, int D, float eps,
                        void* stream) {
    add_and_rmsnorm_k<<<(unsigned) M, kThreads, 0, (cudaStream_t) stream>>>(a, b, nw, nullptr, norm_out, D, eps);
}
void d2_pfx7_attn(const uint16_t* qkv, float* k_buf, float* v_buf, const float* alibi, uint16_t* out, int M, int step,
                  void* stream) {
    pfx7_attn_k<<<dim3((unsigned) M, 16), 128, 0, (cudaStream_t) stream>>>(qkv, k_buf, v_buf, alibi, out, step, 2048);
}
void d2_i8p_row(const void* planes, int64_t n_out, int row, float* out, void* stream) {
    i8p_row_k<<<64, 32, 0, (cudaStream_t) stream>>>((const uint8_t*) planes, n_out, row, nullptr, out);
}
void d2_i8p_row_dev(const void* planes, int64_t n_out, const int32_t* row_ptr, float* out, void* stream) {
    i8p_row_k<<<64, 32, 0, (cudaStream_t) stream>>>((const uint8_t*) planes, n_out, 0, row_ptr, out);
}
void d2_topk_vocab(const float* logits, int32_t* ids, int64_t rows, int V, int K, void* stream) {
    // 1024 threads: the radix select scans the whole vocabulary four times per row, and seven rows on seven
    // blocks otherwise leave the card mostly idle.
    topk_vocab_k<<<(unsigned) rows, 1024, 0, (cudaStream_t) stream>>>(logits, ids, V, K);
}
void d2_cand_argmax(const float* logits, const int32_t* ids, int32_t* out, int64_t rows, int K, int V, int64_t ids_ld,
                    void* stream) {
    cand_argmax_k<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(logits, ids, out, K, V, ids_ld);
}
void d2_cand_argmax_dense(const float* scores, const int32_t* ids, int32_t* out, int64_t rows, int K, void* stream) {
    cand_argmax_dense_k<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(scores, ids, out, K);
}
void d2_cand_pick(const float* scores, const int32_t* ids, int32_t* out, int K, const Dspine2SampleParams* p, int step,
                  void* stream) {
    cand_pick_k<<<1, 1024, 0, (cudaStream_t) stream>>>(scores, ids, out, K, p, step);
}
void d2_alibi_table(float* out, int n_heads, int rows) {
    std::vector<float> v((size_t) n_heads * rows * rows);
    for (int h = 0; h < n_heads; ++h) {
        const float slope = -0.25f * powf(2.0f, (float) h / (float) std::max(1, n_heads - 1));
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < rows; ++j) v[(size_t) (h * rows + i) * rows + j] = slope * (float) std::max(0, i - j);
    }
    cudaMemcpy(out, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
}

// defined in dspine2_ops_gdn.cu
}  // namespace basalt::kernels
