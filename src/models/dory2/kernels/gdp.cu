// src/models/dory2/kernels/gdp.cu - see gdp.hpp: the gated delta product front, recurrence and output norm.
//
// front: a conv kernel with one thread per channel looping over the rows (the three raw history rows in registers),
// then a norm kernel with one block per (row, key slot) that normalises each key-head slot in place.
// scan: one block per (value head, group of value rows), one thread per state row held in registers; the token's
// k_s and q are staged in shared memory with a sync on each side.
// close: one block per (row, key group), a fixed-order partial sum per thread then one sequential total; y may be o.
#include "models/dory2/kernels/gdp.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace basalt::models::dory2 {

using basalt::kernels::launch_pdl;
using basalt::kernels::pdl_launch_dependents;
using basalt::kernels::pdl_wait;
namespace {

constexpr int kMaxM = 4;
constexpr int kMaxK = 128;
constexpr int kCloseThreads = 256;

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void store_bf16x4_gdp(uint16_t* act, size_t idx4, float4 v) {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    reinterpret_cast<uint2*>(act)[idx4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                                     *reinterpret_cast<const uint32_t*>(&b1));
}
__host__ __device__ __forceinline__ bool aligned16_gdp(const void* p) { return !p || (((uintptr_t) p) & 15u) == 0; }

// Fused conv + SiLU + L2-norm (+ q scaling) for k == 64 and m*vd % 128 == 0: 1 warp per block.
// First v_blocks warps handle 128 v channels each (4 per thread, float4 I/O); next (m+1)*hk warps handle one
// 64-wide k/q slot each (2 channels per thread, warp-shuffle L2 norm). All weights and history load before pdl_wait().
__device__ __forceinline__ void front_fused_k64_body(const float* __restrict__ mixed, const float* __restrict__ conv,
                                                     float* __restrict__ history, float* __restrict__ fronts,
                                                     int rows, int channels, int m, int hk, int vd, int v_blocks,
                                                     bool store) {
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    const size_t C = (size_t) channels;
    const int mvd = m * vd;
    if (blk < v_blocks) {
        const int cbase = blk * 128 + tid * 4;
        float w0[4], w1[4], w2[4], w3[4], p0[4], p1[4], p2[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const size_t c = (size_t) (cbase + u);
            const float4 cw = reinterpret_cast<const float4*>(conv)[c];
            w0[u] = cw.x, w1[u] = cw.y, w2[u] = cw.z, w3[u] = cw.w;
            p0[u] = history[3 * c];
            p1[u] = history[3 * c + 1];
            p2[u] = history[3 * c + 2];
        }
        pdl_launch_dependents();
        pdl_wait();
        const bool vec_io = ((C & 3u) == 0) && aligned16_gdp(mixed) && aligned16_gdp(fronts);
        for (int t = 0; t < rows; ++t) {
            float4 cur;
            if (vec_io) {
                cur = reinterpret_cast<const float4*>(mixed + (size_t) t * C + (size_t) cbase)[0];
            } else {
                const float* mp = mixed + (size_t) t * C + (size_t) cbase;
                cur = make_float4(mp[0], mp[1], mp[2], mp[3]);
            }
            const float cv[4] = {cur.x, cur.y, cur.z, cur.w};
            float ov[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float acc = fmaf(w0[u], p0[u], 0.0f);
                acc = fmaf(w1[u], p1[u], acc);
                acc = fmaf(w2[u], p2[u], acc);
                acc = fmaf(w3[u], cv[u], acc);
                ov[u] = silu(acc);
                p0[u] = p1[u];
                p1[u] = p2[u];
                p2[u] = cv[u];
            }
            if (vec_io) {
                reinterpret_cast<float4*>(fronts + (size_t) t * C + (size_t) cbase)[0] =
                    make_float4(ov[0], ov[1], ov[2], ov[3]);
            } else {
                float* fp = fronts + (size_t) t * C + (size_t) cbase;
                fp[0] = ov[0], fp[1] = ov[1], fp[2] = ov[2], fp[3] = ov[3];
            }
        }
        if (store) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const size_t c = (size_t) (cbase + u);
                history[3 * c] = p0[u];
                history[3 * c + 1] = p1[u];
                history[3 * c + 2] = p2[u];
            }
        }
        return;
    }
    const int slot = blk - v_blocks;
    const size_t c0 = (size_t) mvd + (size_t) slot * 64 + (size_t) tid;
    const size_t c1 = c0 + 32;
    const float4 cw0 = reinterpret_cast<const float4*>(conv)[c0];
    const float4 cw1 = reinterpret_cast<const float4*>(conv)[c1];
    float p00 = history[3 * c0], p01 = history[3 * c0 + 1], p02 = history[3 * c0 + 2];
    float p10 = history[3 * c1], p11 = history[3 * c1 + 1], p12 = history[3 * c1 + 2];
    const float qscale = slot >= m * hk ? 0.125f : 1.0f;   // 1 / sqrt(64)
    pdl_launch_dependents();
    pdl_wait();
    for (int t = 0; t < rows; ++t) {
        const float cur0 = mixed[(size_t) t * C + c0];
        const float cur1 = mixed[(size_t) t * C + c1];
        float a0 = fmaf(cw0.x, p00, 0.0f);
        a0 = fmaf(cw0.y, p01, a0);
        a0 = fmaf(cw0.z, p02, a0);
        a0 = fmaf(cw0.w, cur0, a0);
        a0 = silu(a0);
        float a1 = fmaf(cw1.x, p10, 0.0f);
        a1 = fmaf(cw1.y, p11, a1);
        a1 = fmaf(cw1.z, p12, a1);
        a1 = fmaf(cw1.w, cur1, a1);
        a1 = silu(a1);
        const float sq = warp_sum_f(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(sq + 1e-6f) * qscale;
        fronts[(size_t) t * C + c0] = a0 * inv;
        fronts[(size_t) t * C + c1] = a1 * inv;
        p00 = p01; p01 = p02; p02 = cur0;
        p10 = p11; p11 = p12; p12 = cur1;
    }
    if (store) {
        history[3 * c0] = p00; history[3 * c0 + 1] = p01; history[3 * c0 + 2] = p02;
        history[3 * c1] = p10; history[3 * c1 + 1] = p11; history[3 * c1 + 2] = p12;
    }
}

__global__ void __launch_bounds__(32)
front_fused_k64_kernel(const float* __restrict__ mixed, const float* __restrict__ conv,
                       float* __restrict__ history, float* __restrict__ fronts, int rows, int channels, int m, int hk,
                       int vd, int v_blocks, bool store) {
    front_fused_k64_body(mixed, conv, history, fronts, rows, channels, m, hk, vd, v_blocks, store);
}

__global__ void __launch_bounds__(32)
front_fused_k64_lanes_kernel(GdpLanes lanes, int64_t history_off, const float* __restrict__ mixed,
                             const float* __restrict__ conv, float* __restrict__ fronts, int channels, int m, int hk,
                             int vd, int v_blocks) {
    const int l = blockIdx.y;
    const size_t off = (size_t) lanes.first[l] * (size_t) channels;
    front_fused_k64_body(mixed + off, conv, lanes.state[l] + history_off, fronts + off, lanes.rows[l], channels, m, hk,
                         vd, v_blocks, (lanes.store >> l) & 1);
}

// One channel c over `rows` rows: mixed and fronts at the first row, history [channels][3] of the lane.
__device__ __forceinline__ void front_conv_body(size_t c, const float* __restrict__ mixed,
                                                const float* __restrict__ conv, float* __restrict__ history,
                                                float* __restrict__ fronts, int rows, int channels, bool store) {
    const float w0 = conv[4 * c], w1 = conv[4 * c + 1], w2 = conv[4 * c + 2], w3 = conv[4 * c + 3];
    float p0 = history[3 * c], p1 = history[3 * c + 1], p2 = history[3 * c + 2];
    const size_t C = (size_t) channels;
    for (size_t t = 0; t < (size_t) rows; ++t) {
        const float cur = mixed[t * C + c];
        float acc = 0.0f;
        acc = fmaf(w0, p0, acc);
        acc = fmaf(w1, p1, acc);
        acc = fmaf(w2, p2, acc);
        acc = fmaf(w3, cur, acc);
        fronts[t * C + c] = silu(acc);
        p0 = p1;
        p1 = p2;
        p2 = cur;
    }
    if (!store) return;
    history[3 * c] = p0;
    history[3 * c + 1] = p1;
    history[3 * c + 2] = p2;
}

__global__ void front_conv_kernel(const float* __restrict__ mixed, const float* __restrict__ conv,
                                  float* __restrict__ history, float* __restrict__ fronts, int rows, int channels,
                                  bool store) {
    const size_t c = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t) channels) return;
    front_conv_body(c, mixed, conv, history, fronts, rows, channels, store);
}

// One block per (channel group, lane); the lane's rows start at first[l] of mixed and fronts.
__global__ void front_conv_lanes_kernel(GdpLanes lanes, int64_t history_off, const float* __restrict__ mixed,
                                        const float* __restrict__ conv, float* __restrict__ fronts, int channels) {
    const size_t c = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t) channels) return;
    const int l = blockIdx.y;
    const size_t off = (size_t) lanes.first[l] * (size_t) channels;
    front_conv_body(c, mixed + off, conv, lanes.state[l] + history_off, fronts + off, lanes.rows[l], channels,
                    (lanes.store >> l) & 1);
}

// One block per (row, key slot), blockDim.x == k. Slot j < (m+1)*hk; the last hk slots are q, also scaled by k^-0.5.
__global__ void front_norm_kernel(float* __restrict__ fronts, int channels, int m, int hk, int k, int value_dim) {
    __shared__ float sq[kMaxK];
    __shared__ float denom;
    const int slots = (m + 1) * hk;
    const size_t blk = blockIdx.x;
    const size_t row = blk / slots;
    const int j = (int) (blk % slots);
    float* x = fronts + row * (size_t) channels + (size_t) m * value_dim + (size_t) j * k;
    const int tid = threadIdx.x;
    const float v = x[tid];
    sq[tid] = v * v;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < k; ++i) s = s + sq[i];
        denom = sqrtf(s + 1e-6f);
    }
    __syncthreads();
    float y = v / denom;
    if (j >= m * hk) y = y * (1.0f / sqrtf((float) k));
    x[tid] = y;
}

// A state row of K floats, 32 bytes an access where the card and its address allow: with many chats the scan waits for these bytes.
template <int K>
__device__ __forceinline__ void load_row(float* __restrict__ row, const float* __restrict__ p) {
    if (((uintptr_t) p & 31) == 0) {
#pragma unroll
        for (int j = 0; j < K; j += 8) {
            asm volatile("ld.global.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                         : "=f"(row[j]), "=f"(row[j + 1]), "=f"(row[j + 2]), "=f"(row[j + 3]), "=f"(row[j + 4]),
                           "=f"(row[j + 5]), "=f"(row[j + 6]), "=f"(row[j + 7])
                         : "l"(p + j));
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < K; ++j) row[j] = p[j];
}

template <int K>
__device__ __forceinline__ void store_row(float* __restrict__ p, const float* __restrict__ row) {
    if (((uintptr_t) p & 31) == 0) {
#pragma unroll
        for (int j = 0; j < K; j += 8) {
            asm volatile("st.global.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                         :
                         : "l"(p + j), "f"(row[j]), "f"(row[j + 1]), "f"(row[j + 2]), "f"(row[j + 3]), "f"(row[j + 4]),
                           "f"(row[j + 5]), "f"(row[j + 6]), "f"(row[j + 7])
                         : "memory");
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < K; ++j) p[j] = row[j];
}

// The same for a row held in bf16: K values in K / 16 accesses of 32 bytes.
template <int K>
__device__ __forceinline__ void load_row(float* __restrict__ row, const __nv_bfloat16* __restrict__ p) {
    if (((uintptr_t) p & 31) == 0) {
#pragma unroll
        for (int j = 0; j < K; j += 16) {
            uint32_t w[8];
            asm volatile("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                         : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]), "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
                         : "l"(p + j));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                row[j + 2 * i] = __uint_as_float(w[i] << 16);
                row[j + 2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
            }
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < K; ++j) row[j] = __bfloat162float(p[j]);
}

// `row` holds bf16 values (scan_body rounds them), so taking the high halves is exact.
template <int K>
__device__ __forceinline__ void store_row(__nv_bfloat16* __restrict__ p, const float* __restrict__ row) {
    if (((uintptr_t) p & 31) == 0) {
#pragma unroll
        for (int j = 0; j < K; j += 16) {
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                w[i] = (__float_as_uint(row[j + 2 * i]) >> 16) | (__float_as_uint(row[j + 2 * i + 1]) & 0xffff0000u);
            asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                         :
                         : "l"(p + j), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7])
                         : "memory");
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < K; ++j) p[j] = __float2bfloat16(row[j]);
}

// One value row of head `head` (thread vr of the block) over `rows` rows from row `first`. srow is its K state values,
// in and out; sk is the block's staging of the token's k_s and q; store false leaves srow untouched. A bf16 state (S) is
// rounded after every token, so a row's bits do not depend on how many rows a pass takes.
template <int K, class S>
__device__ __forceinline__ void scan_body(S* __restrict__ srow, float* __restrict__ sk,
                                          const float* __restrict__ fronts, const float* __restrict__ b,
                                          const float* __restrict__ a, const float* __restrict__ a_log,
                                          const float* __restrict__ dt, float* __restrict__ o, int first, int rows,
                                          int channels, int head, int vr, int hv, int hk, int v, int m, bool store) {
    const int G = blockDim.x;
    const int kh = head / (hv / hk);
    const size_t vd = (size_t) hv * v, kd = (size_t) hk * K, C = (size_t) channels;
    const int nslot = m + 1;
    fronts += (size_t) first * C;
    b += (size_t) first * m * hv;
    a += (size_t) first * hv;
    o += (size_t) first * vd;
    float row[K];
    load_row<K>(row, srow);
    const float al = expf(a_log[head]), dtv = dt[head];
    pdl_launch_dependents();
    pdl_wait();
    for (size_t t = 0; t < (size_t) rows; ++t) {
        const float* f = fronts + t * C;
        if (G == 32) __syncwarp();
        else __syncthreads();
        for (int idx = threadIdx.x; idx < nslot * K; idx += G) {
            const int s = idx / K, j = idx % K;
            sk[idx] = f[(size_t) m * vd + (size_t) s * kd + (size_t) kh * K + j];
        }
        if (G == 32) __syncwarp();
        else __syncthreads();
        const float sp = softplus(a[t * hv + head] + dtv);
        const float g = expf(-al * sp);
#pragma unroll
        for (int j = 0; j < K; ++j) row[j] = row[j] * g;
        for (int s = 0; s < m; ++s) {
            const float* ks = sk + s * K;
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < K; ++j) d = fmaf(row[j], ks[j], d);
            const float vs = f[(size_t) s * vd + (size_t) head * v + vr];
            const float bs = b[t * (size_t) m * hv + (size_t) s * hv + head];
            const float beta = 1.0f / (1.0f + expf(-bs));
            const float u = beta * (vs - d);
#pragma unroll
            for (int j = 0; j < K; ++j) row[j] = fmaf(u, ks[j], row[j]);
        }
        const float* qv = sk + m * K;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < K; ++j) acc = fmaf(row[j], qv[j], acc);
        o[t * vd + (size_t) head * v + vr] = acc;
        if constexpr (!std::is_same_v<S, float>) {
#pragma unroll
            for (int j = 0; j < K; ++j) row[j] = __bfloat162float(__float2bfloat16(row[j]));
        }
    }
    if (!store) return;
    store_row<K>(srow, row);
}

// One block per (value head, group of G value rows); blockDim.x == G, one thread per value row.
template <int K, class S>
__global__ void __launch_bounds__(32)
scan_kernel(float* __restrict__ state, const float* __restrict__ fronts, const float* __restrict__ b,
            const float* __restrict__ a, const float* __restrict__ a_log, const float* __restrict__ dt,
            float* __restrict__ o, int rows, int channels, int hv, int hk, int v, int m, int groups, bool store) {
    __shared__ float sk[(kMaxM + 1) * kMaxK];
    const int G = blockDim.x;
    const int head = blockIdx.x / groups, grp = blockIdx.x % groups;
    const int vr = grp * G + threadIdx.x;
    S* srow = reinterpret_cast<S*>(state) + ((size_t) head * v + vr) * K;
    scan_body<K, S>(srow, sk, fronts, b, a, a_log, dt, o, 0, rows, channels, head, vr, hv, hk, v, m, store);
}

// One block per (value head, group of G value rows, lane); the lane's rows and state are lanes.first[l] and state[l].
template <int K, class S>
__global__ void __launch_bounds__(32)
scan_lanes_kernel(GdpLanes lanes, const float* __restrict__ fronts, const float* __restrict__ b,
                  const float* __restrict__ a, const float* __restrict__ a_log, const float* __restrict__ dt,
                  float* __restrict__ o, int channels, int hv, int hk, int v, int m, int groups) {
    __shared__ float sk[(kMaxM + 1) * kMaxK];
    const int G = blockDim.x;
    const int head = blockIdx.x / groups, grp = blockIdx.x % groups;
    const int vr = grp * G + threadIdx.x;
    const int l = blockIdx.y;
    S* srow = reinterpret_cast<S*>(lanes.state[l]) + ((size_t) head * v + vr) * K;
    scan_body<K, S>(srow, sk, fronts, b, a, a_log, dt, o, lanes.first[l], lanes.rows[l], channels, head, vr, hv, hk, v, m,
                 (lanes.store >> l) & 1);
}

// Applies a logged update: the decay, then each rank-1 term, by scan_body's operations. ks [m][K].
template <int K, class S>
__device__ __forceinline__ void replay(float* __restrict__ row, float g, const float* __restrict__ u,
                                       const float* __restrict__ ks, int m) {
#pragma unroll
    for (int j = 0; j < K; ++j) row[j] = row[j] * g;
#pragma unroll
    for (int s = 0; s < kMaxM; ++s) {
        if (s >= m) break;
#pragma unroll
        for (int j = 0; j < K; ++j) row[j] = fmaf(u[s], ks[s * K + j], row[j]);
    }
    if constexpr (!std::is_same_v<S, float>) {
#pragma unroll
        for (int j = 0; j < K; ++j) row[j] = __bfloat162float(__float2bfloat16(row[j]));
    }
}

// Where a lane's log keeps its parts (GdpShape::log_*).
struct LogAt {
    int64_t keys, factors;
};

// scan_lanes_kernel for lanes of one row (see gdp_scan_defer). Every load goes out before the first wait.
template <int K, class S>
__global__ void __launch_bounds__(32)
scan_defer_kernel(GdpLanes lanes, LogAt at, const int32_t* __restrict__ pending, const float* __restrict__ fronts,
                  const float* __restrict__ b, const float* __restrict__ a, const float* __restrict__ a_log,
                  const float* __restrict__ dt, float* __restrict__ o, int channels, int hv, int hk, int v, int m, int groups) {
    __shared__ float sk[(kMaxM + 1) * K];   // the token's keys, then its query
    __shared__ float pk[kMaxM * K];         // the logged keys
    const int G = blockDim.x, tid = threadIdx.x;
    const int head = blockIdx.x / groups, grp = blockIdx.x % groups, l = blockIdx.y;
    const int vr = grp * G + tid, kh = head / (hv / hk);
    const size_t vd = (size_t) hv * v, kd = (size_t) hk * K, vrow = (size_t) head * v + vr, t = lanes.first[l];
    const float* f = fronts + t * (size_t) channels;
    float* log = lanes.log[l];
    S* srow = reinterpret_cast<S*>(lanes.state[l]) + vrow * K;
    const bool full = pending[l] != 0;
    for (int i = tid; i < (m + 1) * K; i += G) sk[i] = f[(size_t) m * vd + (size_t) (i / K) * kd + (size_t) kh * K + i % K];
    float pg = 0.0f, pu[4] = {};
    if (full) {
        for (int i = tid; i < m * K; i += G) pk[i] = log[at.keys + (size_t) (i / K) * kd + (size_t) kh * K + i % K];
        pg = log[head];
        const float4 u = *reinterpret_cast<const float4*>(log + at.factors + vrow * 4);
        pu[0] = u.x, pu[1] = u.y, pu[2] = u.z, pu[3] = u.w;
    }
    const float av = a[t * hv + head] + dt[head], al = a_log[head];
    float vs[kMaxM], bs[kMaxM];
#pragma unroll
    for (int s = 0; s < kMaxM; ++s) {
        if (s >= m) break;
        vs[s] = f[(size_t) s * vd + vrow];
        bs[s] = b[t * (size_t) m * hv + (size_t) s * hv + head];
    }
    float row[K];
    load_row<K>(row, srow);
    __syncthreads();
    if (full) replay<K, S>(row, pg, pu, pk, m);
    const float g = expf(-expf(al) * softplus(av));
#pragma unroll
    for (int j = 0; j < K; ++j) row[j] = row[j] * g;
    float u[4] = {};
#pragma unroll
    for (int s = 0; s < kMaxM; ++s) {
        if (s >= m) break;
        const float* ks = sk + s * K;
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < K; ++j) d = fmaf(row[j], ks[j], d);
        const float beta = 1.0f / (1.0f + expf(-bs[s]));
        u[s] = beta * (vs[s] - d);
#pragma unroll
        for (int j = 0; j < K; ++j) row[j] = fmaf(u[s], ks[j], row[j]);
    }
    const float* qv = sk + m * K;
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < K; ++j) acc = fmaf(row[j], qv[j], acc);
    o[t * vd + vrow] = acc;
    if (full) {
        if constexpr (!std::is_same_v<S, float>) {
#pragma unroll
            for (int j = 0; j < K; ++j) row[j] = __bfloat162float(__float2bfloat16(row[j]));
        }
        store_row<K>(srow, row);
        return;
    }
    *reinterpret_cast<float4*>(log + at.factors + vrow * 4) = make_float4(u[0], u[1], u[2], u[3]);
    if (vr == 0) log[head] = g;
    if (head % (hv / hk) == 0 && grp == 0)   // the key head's first block logs its keys
        for (int i = tid; i < m * K; i += G) log[at.keys + (size_t) (i / K) * kd + (size_t) kh * K + i % K] = sk[i];
}

template <int K, class S>
__global__ void __launch_bounds__(32) flush_kernel(GdpLanes lanes, LogAt at, int hv, int hk, int v, int m, int groups) {
    __shared__ float pk[kMaxM * K];
    const int G = blockDim.x, tid = threadIdx.x;
    const int head = blockIdx.x / groups, l = blockIdx.y, kh = head / (hv / hk);
    const size_t vrow = (size_t) head * v + (blockIdx.x % groups) * G + tid;
    const float* log = lanes.log[l];
    S* srow = reinterpret_cast<S*>(lanes.state[l]) + vrow * K;
    for (int i = tid; i < m * K; i += G) pk[i] = log[at.keys + (size_t) (i / K) * hk * K + (size_t) kh * K + i % K];
    const float g = log[head];
    const float4 u4 = *reinterpret_cast<const float4*>(log + at.factors + vrow * 4);
    const float u[4] = {u4.x, u4.y, u4.z, u4.w};
    float row[K];
    load_row<K>(row, srow);
    __syncthreads();
    replay<K, S>(row, g, u, pk, m);
    store_row<K>(srow, row);
}

// Specialized vectorized close kernel when n == 384 (Dory2: vd=3072, hk=8): 3 warps (96 threads), 1 float4/thread.
__global__ void __launch_bounds__(96)
close_kernel_vec4_384(const float* __restrict__ o, const float* __restrict__ z, const float* __restrict__ w,
                      float* __restrict__ y, int hk, int vd, float eps, uint16_t* __restrict__ act) {
    const size_t row = (size_t) blockIdx.x / (size_t) hk;
    const int grp = (int) (blockIdx.x % (size_t) hk);
    const int tid = threadIdx.x;
    const float4 w4 = reinterpret_cast<const float4*>(w + (size_t) grp * 384)[tid];
    pdl_launch_dependents();
    pdl_wait();
    const size_t base4 = (row * (size_t) vd + (size_t) grp * 384) / 4 + (size_t) tid;
    const float4 o4 = reinterpret_cast<const float4*>(o)[base4];
    const float4 z4 = reinterpret_cast<const float4*>(z)[base4];
    const float4 xv = make_float4(o4.x * silu(z4.x), o4.y * silu(z4.y), o4.z * silu(z4.z), o4.w * silu(z4.w));
    float s = fmaf(xv.x, xv.x, 0.0f);
    s = fmaf(xv.y, xv.y, s);
    s = fmaf(xv.z, xv.z, s);
    s = fmaf(xv.w, xv.w, s);
    s = warp_sum_f(s);
    __shared__ float ws[3];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    const float inv = rsqrtf((ws[0] + ws[1] + ws[2]) * (1.0f / 384.0f) + eps);
    const float4 v = make_float4(xv.x * inv * w4.x, xv.y * inv * w4.y, xv.z * inv * w4.z, xv.w * inv * w4.w);
    reinterpret_cast<float4*>(y)[base4] = v;
    if (act) store_bf16x4_gdp(act, base4, v);
}

// One block per (row, key group); blockDim.x == kCloseThreads. Warp-shuffle reduction in fixed warp order.
__global__ void __launch_bounds__(kCloseThreads)
close_kernel(const float* o, const float* __restrict__ z, const float* __restrict__ w, float* y, int hk, int n, int vd,
             float eps, uint16_t* act) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float part[kCloseThreads / 32];
    __shared__ float inv_sh;
    const size_t row = blockIdx.x / hk;
    const int grp = blockIdx.x % hk;
    const size_t base = row * vd + (size_t) grp * n;
    const int tid = threadIdx.x;
    float s = 0.0f;
    for (int i = tid; i < n; i += kCloseThreads) {
        const float xv = o[base + i] * silu(z[base + i]);
        s = fmaf(xv, xv, s);
    }
    s = warp_sum_f(s);
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) part[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < kCloseThreads / 32; ++i) total += part[i];
        if (lane == 0) inv_sh = rsqrtf(total / (float) n + eps);
    }
    __syncthreads();
    const float inv = inv_sh;
    for (int i = tid; i < n; i += kCloseThreads) {
        const float xv = o[base + i] * silu(z[base + i]);
        const float v = xv * inv * w[(size_t) grp * n + i];
        y[base + i] = v;
        if (act) act[base + i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
}

}  // namespace

bool gdp_supported(const GdpShape& s) {
    if (s.hk <= 0 || s.hv <= 0 || s.hv % s.hk != 0) return false;
    if (!(s.k == 16 || s.k == 32 || s.k == 64 || s.k == 128)) return false;
    if (s.v <= 0 || !(s.v == 16 || s.v % 32 == 0)) return false;
    if (s.m < 1 || s.m > kMaxM) return false;
    if (s.value_dim() % s.hk != 0) return false;
    return true;
}

bool gdp_front(const float* mixed, const float* conv, float* history, float* fronts, int rows, const GdpShape& s,
               cudaStream_t stream, bool store) {
    if (rows <= 0 || !gdp_supported(s) || !mixed || !conv || !history || !fronts) return false;
    const int channels = s.channels();
    const int vd = s.value_dim();
    if (s.k == 64 && ((s.m * vd) % 128 == 0) && aligned16_gdp(conv)) {
        const int v_blocks = (s.m * vd) / 128;
        const int slots = (s.m + 1) * s.hk;
        launch_pdl(front_fused_k64_kernel, dim3((unsigned) (v_blocks + slots)), dim3(32), 0, stream,
                   mixed, conv, history, fronts, rows, channels, s.m, s.hk, vd, v_blocks, store);
        return true;
    }
    const size_t blocks = (size_t) rows * (size_t) (s.m + 1) * s.hk;
    if (blocks > 0x7fffffffu) return false;
    front_conv_kernel<<<(channels + 255) / 256, 256, 0, stream>>>(mixed, conv, history, fronts, rows, channels,
                                                                  store);
    front_norm_kernel<<<(unsigned) blocks, s.k, 0, stream>>>(fronts, channels, s.m, s.hk, s.k, vd);
    return true;
}

// Each lane needs a first row from 0, rows and a state.
static bool lanes_ok(const GdpLanes& lanes) {
    if (lanes.n <= 0 || lanes.n > kGdpLanes) return false;
    for (int l = 0; l < lanes.n; ++l) {
        if (lanes.first[l] < 0 || lanes.rows[l] <= 0 || !lanes.state[l]) return false;
    }
    return true;
}

bool gdp_front_lanes(const float* mixed, const float* conv, int64_t history_off, const GdpLanes& lanes, float* fronts,
                     const GdpShape& s, cudaStream_t stream) {
    if (!lanes_ok(lanes) || !gdp_supported(s) || !mixed || !conv || !fronts || history_off < 0) return false;
    const int channels = s.channels();
    const int vd = s.value_dim();
    if (s.k == 64 && ((s.m * vd) % 128 == 0) && aligned16_gdp(conv)) {
        const int v_blocks = (s.m * vd) / 128;
        const int slots = (s.m + 1) * s.hk;
        launch_pdl(front_fused_k64_lanes_kernel, dim3((unsigned) (v_blocks + slots), (unsigned) lanes.n), dim3(32), 0,
                   stream, lanes, history_off, mixed, conv, fronts, channels, s.m, s.hk, vd, v_blocks);
        return true;
    }
    const int span = lanes.span();
    const size_t blocks = (size_t) span * (size_t) (s.m + 1) * s.hk;
    if (blocks > 0x7fffffffu) return false;
    front_conv_lanes_kernel<<<dim3((channels + 255) / 256, lanes.n), 256, 0, stream>>>(
        lanes, history_off, mixed, conv, fronts, channels);
    front_norm_kernel<<<(unsigned) blocks, s.k, 0, stream>>>(fronts, channels, s.m, s.hk, s.k, vd);
    return true;
}

bool gdp_scan(float* state, const float* fronts, const float* b, const float* a, const float* a_log, const float* dt,
              float* o, int rows, const GdpShape& s, cudaStream_t stream, bool store) {
    if (rows <= 0 || !gdp_supported(s) || !state || !fronts || !b || !a || !a_log || !dt || !o) return false;
    const int G = s.v < 32 ? s.v : 32;
    const int groups = s.v / G;
    const int blocks = s.hv * groups;
    const int channels = s.channels();
    const auto go = [&](auto tag) {
        constexpr int K = decltype(tag)::value;
        const auto launch = [&](auto fmt) {
            launch_pdl(scan_kernel<K, decltype(fmt)>, dim3((unsigned) blocks), dim3((unsigned) G), 0, stream,
                       state, fronts, b, a, a_log, dt, o, rows, channels, s.hv, s.hk, s.v, s.m, groups, store);
        };
        if (s.bf16) launch(__nv_bfloat16{});
        else launch(float{});
        return true;
    };
    switch (s.k) {
        case 16: return go(std::integral_constant<int, 16>{});
        case 32: return go(std::integral_constant<int, 32>{});
        case 64: return go(std::integral_constant<int, 64>{});
        case 128: return go(std::integral_constant<int, 128>{});
        default: return false;
    }
}

bool gdp_scan_lanes(const GdpLanes& lanes, const float* fronts, const float* b, const float* a, const float* a_log,
                    const float* dt, float* o, const GdpShape& s, cudaStream_t stream) {
    if (!lanes_ok(lanes) || !gdp_supported(s) || !fronts || !b || !a || !a_log || !dt || !o) return false;
    const int G = s.v < 32 ? s.v : 32;
    const int groups = s.v / G;
    const int blocks = s.hv * groups;
    const int channels = s.channels();
    const dim3 grid(blocks, lanes.n);
    const auto go = [&](auto tag) {
        constexpr int K = decltype(tag)::value;
        const auto launch = [&](auto fmt) {
            launch_pdl(scan_lanes_kernel<K, decltype(fmt)>, grid, dim3((unsigned) G), 0, stream,
                       lanes, fronts, b, a, a_log, dt, o, channels, s.hv, s.hk, s.v, s.m, groups);
        };
        if (s.bf16) launch(__nv_bfloat16{});
        else launch(float{});
        return true;
    };
    switch (s.k) {
        case 16: return go(std::integral_constant<int, 16>{});
        case 32: return go(std::integral_constant<int, 32>{});
        case 64: return go(std::integral_constant<int, 64>{});
        case 128: return go(std::integral_constant<int, 128>{});
        default: return false;
    }
}

// Calls go(K, S) with the shape's key width and state format as tag values.
template <class Go>
static bool with_format(const GdpShape& s, const Go& go) {
    const auto fmt = [&](auto k) {
        if (s.bf16) go(k, __nv_bfloat16{});
        else go(k, float{});
        return true;
    };
    switch (s.k) {
        case 16: return fmt(std::integral_constant<int, 16>{});
        case 32: return fmt(std::integral_constant<int, 32>{});
        case 64: return fmt(std::integral_constant<int, 64>{});
        case 128: return fmt(std::integral_constant<int, 128>{});
        default: return false;
    }
}

static bool logs_ok(const GdpLanes& lanes) {
    for (int l = 0; l < lanes.n; ++l)
        if (!lanes.log[l] || ((uintptr_t) lanes.log[l] & 15) != 0) return false;
    return true;
}

bool gdp_scan_defer(const GdpLanes& lanes, const int32_t* pending, const float* fronts, const float* b, const float* a,
                    const float* a_log, const float* dt, float* o, const GdpShape& s, cudaStream_t stream) {
    if (!lanes_ok(lanes) || !logs_ok(lanes) || !gdp_supported(s) || !pending || !fronts || !b || !a || !a_log || !dt || !o) return false;
    for (int l = 0; l < lanes.n; ++l)
        if (lanes.rows[l] != 1 || !((lanes.store >> l) & 1)) return false;
    const int G = s.v < 32 ? s.v : 32, groups = s.v / G;
    return with_format(s, [&](auto k, auto fmt) {
        scan_defer_kernel<decltype(k)::value, decltype(fmt)><<<dim3(s.hv * groups, lanes.n), G, 0, stream>>>(
            lanes, LogAt{s.log_keys(), s.log_factors()}, pending, fronts, b, a, a_log, dt, o, s.channels(), s.hv, s.hk, s.v, s.m, groups);
    });
}

bool gdp_flush(const GdpLanes& lanes, const GdpShape& s, cudaStream_t stream) {
    if (lanes.n <= 0 || lanes.n > kGdpLanes || !logs_ok(lanes) || !gdp_supported(s)) return false;
    for (int l = 0; l < lanes.n; ++l)
        if (!lanes.state[l]) return false;
    const int G = s.v < 32 ? s.v : 32, groups = s.v / G;
    return with_format(s, [&](auto k, auto fmt) {
        flush_kernel<decltype(k)::value, decltype(fmt)><<<dim3(s.hv * groups, lanes.n), G, 0, stream>>>(
            lanes, LogAt{s.log_keys(), s.log_factors()}, s.hv, s.hk, s.v, s.m, groups);
    });
}

bool gdp_close(const float* o, const float* z, const float* w, float* y, int rows, float eps, const GdpShape& s,
               cudaStream_t stream, uint16_t* act) {
    if (rows <= 0 || !gdp_supported(s) || !o || !z || !w || !y) return false;
    const int vd = s.value_dim();
    const size_t blocks = (size_t) rows * s.hk;
    if (blocks > 0x7fffffffu) return false;
    const int n = vd / s.hk;
    if (n == 384 && (vd & 3) == 0 && aligned16_gdp(o) && aligned16_gdp(z) && aligned16_gdp(w) && aligned16_gdp(y) &&
        aligned16_gdp(act)) {
        launch_pdl(close_kernel_vec4_384, dim3((unsigned) blocks), dim3(96), 0, stream, o, z, w, y, s.hk, vd, eps, act);
        return true;
    }
    launch_pdl(close_kernel, dim3((unsigned) blocks), dim3(kCloseThreads), 0, stream, o, z, w, y, s.hk, n, vd, eps, act);
    return true;
}

}  // namespace basalt::models::dory2
