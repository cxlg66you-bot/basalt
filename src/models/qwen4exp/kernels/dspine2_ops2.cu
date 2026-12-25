// src/models/qwen4exp/kernels/dspine2_ops2.cu - the DSpine2 drafter's small assembly helpers.
#include "basalt/models/qwen4exp/kernels/dspine2_ops.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float sigf(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void taps6_k(const uint16_t* aux, const uint16_t* hp, const uint8_t* valid, uint16_t* out, int D) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const bool vp = valid[0] != 0;
    out[(int64_t) t * D + d] = !vp ? 0 : (t < 5 ? aux[(int64_t) t * D + d] : hp[d]);
}
__global__ void ctx5_k(const uint16_t* base_ctx, const uint16_t* taps6, const uint16_t* probs, uint16_t* out, int D) {
    const int l = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int t = 0; t < 6; ++t) acc += bf2f(taps6[(int64_t) t * D + d]) * bf2f(probs[l * 6 + t]);
    out[(int64_t) l * D + d] = f2bf(bf2f(base_ctx[d]) + bf2f(f2bf(acc)));
}
__global__ void rmsnorm_snd6_k(const uint16_t* h, const uint16_t* w, uint16_t* out, int D, float eps) {
    __shared__ float red[8];
    const int row = blockIdx.x;   // 0..5
    const uint16_t* xr = h + (int64_t) row * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = bf2f(xr[d]);
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < (int) ((blockDim.x + 31) >> 5); ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float) D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        out[(int64_t) row * D + d] = f2bf(bf2f(xr[d]) * inv * bf2f(w[d]));
}
__global__ void steer_add_k(const uint16_t* hn, const uint16_t* st, uint16_t* hq, uint16_t* hkv, int64_t n,
                            float qscale) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float a = bf2f(hn[i]);
        if (st) {
            // the steer projection's output scale applied here (the bf16 rounding the separate scale kernel made)
            const float s = bf2f(f2bf(bf2f(st[i]) * qscale));
            hq[i] = f2bf(a + s);
            hkv[i] = f2bf(a + 0.5f * s);
        } else {
            hq[i] = hn[i];
            hkv[i] = hn[i];
        }
    }
}
__device__ __forceinline__ void top2_insert(float v, int idx, float& b1, int& i1, float& b2, int& i2) {
    if (v > b1 || (v == b1 && idx < i1)) {
        b2 = b1;
        i2 = i1;
        b1 = v;
        i1 = idx;
    } else if (v > b2 || (v == b2 && idx < i2)) {
        b2 = v;
        i2 = idx;
    }
}
__global__ void top2_k(const uint16_t* logits, int32_t* out) {
    __shared__ float sv1[256], sv2[256];
    __shared__ int32_t si1[256], si2[256];
    const int r = blockIdx.x, tid = threadIdx.x;
    const uint16_t* lr = logits + (int64_t) r * 1024;
    // 256 threads x 4 elements = 1024: start from two real indices so ties and -inf match serial scan.
    float b1 = bf2f(lr[tid]), b2 = bf2f(lr[tid + 256]);
    int i1 = tid, i2 = tid + 256;
    if (b2 > b1 || (b2 == b1 && i2 < i1)) {
        const float tf = b1; b1 = b2; b2 = tf;
        const int ti = i1; i1 = i2; i2 = ti;
    }
    top2_insert(bf2f(lr[tid + 512]), tid + 512, b1, i1, b2, i2);
    top2_insert(bf2f(lr[tid + 768]), tid + 768, b1, i1, b2, i2);
    sv1[tid] = b1; si1[tid] = i1;
    sv2[tid] = b2; si2[tid] = i2;
    __syncthreads();
    if (tid == 0) {
        b1 = sv1[0]; i1 = si1[0];
        b2 = sv2[0]; i2 = si2[0];
        for (int t = 1; t < 256; ++t) {
            top2_insert(sv1[t], si1[t], b1, i1, b2, i2);
            top2_insert(sv2[t], si2[t], b1, i1, b2, i2);
        }
        out[r * 2 + 0] = i1;
        out[r * 2 + 1] = i2;
    }
}
__global__ void cluster_select_k(const int32_t* top2, const int32_t* tok, const uint8_t* novel, int32_t* ids,
                                 uint8_t* nov, int64_t rows) {
    const int c = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 256) return;
    int cl = top2[c];
    if (cl < 0 || cl >= 1024) cl = 0;
    ids[(int64_t) c * 256 + j] = tok[(int64_t) cl * 256 + j];
    nov[(int64_t) c * 256 + j] = novel[(int64_t) cl * 256 + j];
    (void) rows;
}
__global__ void clamp_ids_k(int32_t* ids, int64_t n, int V) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        int v = ids[i];
        if (v < 0) v = 0;
        if (v >= V) v = V - 1;
        ids[i] = v;
    }
}
__global__ void lat_g_k(const uint16_t* hd, const float* sl, uint16_t* out, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = bf2f(hd[i]) + sl[i];
        out[i] = f2bf(v * sigf(v));
    }
}
__global__ void slat_k(const float* stats, const float* sd, const float* bias, float* out) {
    const int c = blockIdx.y * blockDim.x + threadIdx.x;   // 0..127
    if (c >= 128) return;
    const int r = blockIdx.x;
    float v = bias[c];
    for (int j = 0; j < 32; ++j) v += stats[r * 32 + j] * sd[c * 32 + j];
    out[r * 128 + c] = v;
}
__global__ void mask_k(float* out, const uint8_t* nov, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        if (!nov[i]) out[i] = -1.0e9f;
}
// top2_k's scan, then cluster_select_k's two rows (clamped into [0, V)) for the row's two clusters, in one block a row.
__global__ void dyn_ids_prep_k(const uint16_t* logits, int32_t* top2_out, const int32_t* tok, const uint8_t* novel,
                               int32_t* ids, uint8_t* nov, int V) {
    __shared__ float sv1[256], sv2[256];
    __shared__ int32_t si1[256], si2[256];
    __shared__ int32_t sel[2];
    const int r = blockIdx.x, tid = threadIdx.x;
    const uint16_t* lr = logits + (int64_t) r * 1024;
    float b1 = bf2f(lr[tid]), b2 = bf2f(lr[tid + 256]);
    int i1 = tid, i2 = tid + 256;
    if (b2 > b1 || (b2 == b1 && i2 < i1)) {
        const float tf = b1; b1 = b2; b2 = tf;
        const int ti = i1; i1 = i2; i2 = ti;
    }
    top2_insert(bf2f(lr[tid + 512]), tid + 512, b1, i1, b2, i2);
    top2_insert(bf2f(lr[tid + 768]), tid + 768, b1, i1, b2, i2);
    sv1[tid] = b1; si1[tid] = i1;
    sv2[tid] = b2; si2[tid] = i2;
    __syncthreads();
    if (tid == 0) {
        b1 = sv1[0]; i1 = si1[0];
        b2 = sv2[0]; i2 = si2[0];
        for (int t = 1; t < 256; ++t) {
            top2_insert(sv1[t], si1[t], b1, i1, b2, i2);
            top2_insert(sv2[t], si2[t], b1, i1, b2, i2);
        }
        top2_out[r * 2 + 0] = i1;
        top2_out[r * 2 + 1] = i2;
        sel[0] = (i1 < 0 || i1 >= 1024) ? 0 : i1;
        sel[1] = (i2 < 0 || i2 >= 1024) ? 0 : i2;
    }
    __syncthreads();
    for (int s = 0; s < 2; ++s) {
        const int cl = sel[s];
        int v = tok[(int64_t) cl * 256 + tid];
        if (v < 0) v = 0;
        if (v >= V) v = V - 1;
        ids[(int64_t) (r * 2 + s) * 256 + tid] = v;
        nov[(int64_t) (r * 2 + s) * 256 + tid] = novel[(int64_t) cl * 256 + tid];
    }
}
// slat_k then lat_g_k at the same (r, c) element: s = bias + stats . s_down; out = silu(bf16(hd) + s)
__global__ void slat_latg_k(const float* stats, const float* sd, const float* bias, const uint16_t* hd, uint16_t* out) {
    const int c = threadIdx.x, r = blockIdx.x;
    float v = bias[c];
    for (int j = 0; j < 32; ++j) v += stats[r * 32 + j] * sd[c * 32 + j];
    const float u = bf2f(hd[r * 128 + c]) + v;
    out[r * 128 + c] = f2bf(u * sigf(u));
}
}  // namespace

void d2_taps6(const uint16_t* aux_prev, const uint16_t* h_prev, const uint8_t* valid, uint16_t* out, int D,
              void* stream) {
    taps6_k<<<dim3((D + 255) / 256, 6), 256, 0, (cudaStream_t) stream>>>(aux_prev, h_prev, valid, out, D);
}
void d2_ctx5(const uint16_t* base_ctx, const uint16_t* taps6, const uint16_t* probs, uint16_t* out, int D, void* stream) {
    ctx5_k<<<dim3((D + 255) / 256, 5), 256, 0, (cudaStream_t) stream>>>(base_ctx, taps6, probs, out, D);
}
void d2_rmsnorm_snd6(const uint16_t* h, const uint16_t* norm_w, uint16_t* out, int D, float eps, void* stream) {
    rmsnorm_snd6_k<<<6, 256, 0, (cudaStream_t) stream>>>(h, norm_w, out, D, eps);
}
void d2_steer_add(const uint16_t* hn_conv, const uint16_t* steer, uint16_t* hq, uint16_t* hkv, int64_t n, float qscale,
                  void* stream) {
    steer_add_k<<<256, 256, 0, (cudaStream_t) stream>>>(hn_conv, steer, hq, hkv, n, qscale);
}
void d2_top2(const uint16_t* logits, int32_t* out, int64_t rows, void* stream) {
    top2_k<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(logits, out);
}
void d2_cluster_select(const int32_t* top2, const int32_t* cluster_token_ids, const uint8_t* cluster_is_novel,
                       int32_t* dyn_ids, uint8_t* dyn_nov, int64_t rows, void* stream) {
    cluster_select_k<<<dim3(1, (unsigned) (rows * 2)), 256, 0, (cudaStream_t) stream>>>(
        top2, cluster_token_ids, cluster_is_novel, dyn_ids, dyn_nov, rows);
}
void d2_clamp_ids(int32_t* ids, int64_t n, int V, void* stream) {
    clamp_ids_k<<<256, 256, 0, (cudaStream_t) stream>>>(ids, n, V);
}
void d2_lat_g(const uint16_t* hd, const float* s_lat, uint16_t* out, int64_t n, void* stream) {
    lat_g_k<<<256, 256, 0, (cudaStream_t) stream>>>(hd, s_lat, out, n);
}
void d2_slat(const float* stats, const float* s_down, const float* bias, float* out, int64_t rows, void* stream) {
    slat_k<<<dim3((unsigned) rows, 1), 128, 0, (cudaStream_t) stream>>>(stats, s_down, bias, out);
}
void d2_mask_neg_inf(float* out, const uint8_t* nov, int64_t n, void* stream) {
    mask_k<<<256, 256, 0, (cudaStream_t) stream>>>(out, nov, n);
}
void d2_dyn_ids_prep(const uint16_t* logits, int32_t* top2, const int32_t* cluster_token_ids,
                     const uint8_t* cluster_is_novel, int32_t* dyn_ids, uint8_t* dyn_nov, int64_t rows, int V,
                     void* stream) {
    dyn_ids_prep_k<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(logits, top2, cluster_token_ids, cluster_is_novel,
                                                                      dyn_ids, dyn_nov, V);
}
void d2_slat_latg(const float* stats, const float* s_down, const float* bias, const uint16_t* hd, uint16_t* out,
                  int64_t rows, void* stream) {
    slat_latg_k<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(stats, s_down, bias, hd, out);
}

}  // namespace basalt::kernels
