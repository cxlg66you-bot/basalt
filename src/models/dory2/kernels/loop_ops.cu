// src/models/dory2/kernels/loop_ops.cu - see loop_ops.hpp: vectorized elementwise & fused kernels around a sublayer.
//
// Every kernel uses a 2D grid (blocks_x, rows) instead of 1D i % n, and takes a float4 path whenever n % 4 == 0 and
// pointers are 16-byte aligned. A value reads only its own row, with fixed warp-reduction order, so bits never depend on
// how rows are split across calls.
#include "models/dory2/kernels/loop_ops.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>

namespace basalt::models::dory2 {

using basalt::kernels::launch_pdl;
using basalt::kernels::pdl_launch_dependents;
using basalt::kernels::pdl_wait;

namespace {

constexpr unsigned kThreads = 256;
constexpr int kWarps = kThreads / 32;

inline unsigned blocks_x(size_t n) { return (unsigned) ((n + kThreads - 1) / kThreads); }
inline bool aligned16(const void* p) { return !p || (((uintptr_t) p) & 15u) == 0; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[kWarps];
    __shared__ float total;
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) s += part[i];
        if (lane == 0) total = s;
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ void store_bf16x4(uint16_t* act, size_t idx4, float4 v) {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    reinterpret_cast<uint2*>(act)[idx4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                                     *reinterpret_cast<const uint32_t*>(&b1));
}

__device__ __forceinline__ void store1(float* x, uint16_t* act, size_t i, float v, bool write_fp32 = true) {
    if (write_fp32) x[i] = v;
    if (act) act[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ void store4(float* x, uint16_t* act, size_t idx4, float4 v, bool write_fp32 = true) {
    if (write_fp32) reinterpret_cast<float4*>(x)[idx4] = v;
    if (act) store_bf16x4(act, idx4, v);
}

// ---- scalar 2D fallbacks -----------------------------------------------------------------------------------------------
__global__ void cond_affine_scalar(float* x, const float* scale, const float* shift, int n, uint16_t* act) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    const float sc = scale[c], sh = shift[c];
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.y * (size_t) n + (size_t) c;
    store1(x, act, i, fmaf(sc, x[i], sh));
}

__global__ void cond_affine_vec4(float* x, const float* scale, const float* shift, int n4, uint16_t* act) {
    const int c4 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= n4) return;
    const float4 sc = reinterpret_cast<const float4*>(scale)[c4];
    const float4 sh = reinterpret_cast<const float4*>(shift)[c4];
    pdl_launch_dependents();
    pdl_wait();
    const size_t i4 = (size_t) blockIdx.y * (size_t) n4 + (size_t) c4;
    const float4 xv = reinterpret_cast<const float4*>(x)[i4];
    store4(x, act, i4, make_float4(fmaf(sc.x, xv.x, sh.x), fmaf(sc.y, xv.y, sh.y),
                                   fmaf(sc.z, xv.z, sh.z), fmaf(sc.w, xv.w, sh.w)));
}

__global__ void mul_rows_scalar(float* x, const float* v, int n, uint16_t* act) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    const float vc = v[c];
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.y * (size_t) n + (size_t) c;
    store1(x, act, i, vc * x[i]);
}

__global__ void mul_rows_vec4(float* x, const float* v, int n4, uint16_t* act) {
    const int c4 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= n4) return;
    const float4 vc = reinterpret_cast<const float4*>(v)[c4];
    pdl_launch_dependents();
    pdl_wait();
    const size_t i4 = (size_t) blockIdx.y * (size_t) n4 + (size_t) c4;
    const float4 xv = reinterpret_cast<const float4*>(x)[i4];
    store4(x, act, i4, make_float4(vc.x * xv.x, vc.y * xv.y, vc.z * xv.z, vc.w * xv.w));
}

__global__ void relu_squared_scalar(float* x, size_t total, uint16_t* act, bool write_fp32) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float r = fmaxf(x[i], 0.0f);
    store1(x, act, i, r * r, write_fp32);
}

__global__ void relu_squared_vec4(float* x, size_t total4, uint16_t* act, bool write_fp32) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i4 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= total4) return;
    const float4 xv = reinterpret_cast<const float4*>(x)[i4];
    const float rx = fmaxf(xv.x, 0.0f), ry = fmaxf(xv.y, 0.0f), rz = fmaxf(xv.z, 0.0f), rw = fmaxf(xv.w, 0.0f);
    store4(x, act, i4, make_float4(rx * rx, ry * ry, rz * rz, rw * rw), write_fp32);
}

__global__ void gated_add_scalar(float* x, const float* y, const float* gate, int n) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    const float gc = gate ? gate[c] : 1.0f;
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.y * (size_t) n + (size_t) c;
    x[i] = gate ? fmaf(gc, y[i], x[i]) : x[i] + y[i];
}

__global__ void gated_add_vec4(float* x, const float* y, const float* gate, int n4) {
    const int c4 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= n4) return;
    float4 gc;
    if (gate) gc = reinterpret_cast<const float4*>(gate)[c4];
    pdl_launch_dependents();
    pdl_wait();
    const size_t i4 = (size_t) blockIdx.y * (size_t) n4 + (size_t) c4;
    const float4 xv = reinterpret_cast<const float4*>(x)[i4];
    const float4 yv = reinterpret_cast<const float4*>(y)[i4];
    float4 o;
    if (gate) {
        o = make_float4(fmaf(gc.x, yv.x, xv.x), fmaf(gc.y, yv.y, xv.y),
                        fmaf(gc.z, yv.z, xv.z), fmaf(gc.w, yv.w, xv.w));
    } else {
        o = make_float4(xv.x + yv.x, xv.y + yv.y, xv.z + yv.z, xv.w + yv.w);
    }
    reinterpret_cast<float4*>(x)[i4] = o;
}

__global__ void add_rows_scalar(const float* a, const float* b, float* out, size_t total, uint16_t* act) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    store1(out, act, i, a[i] + b[i]);
}

__global__ void add_rows_vec4(const float* a, const float* b, float* out, size_t total4, uint16_t* act) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i4 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= total4) return;
    const float4 av = reinterpret_cast<const float4*>(a)[i4];
    const float4 bv = reinterpret_cast<const float4*>(b)[i4];
    store4(out, act, i4, make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w));
}

__global__ void add_rows_dup_vec4(const float* a, const float* b, float* out1, float* out2, size_t total4) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i4 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= total4) return;
    const float4 av = reinterpret_cast<const float4*>(a)[i4];
    const float4 bv = reinterpret_cast<const float4*>(b)[i4];
    const float4 o = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    reinterpret_cast<float4*>(out1)[i4] = o;
    reinterpret_cast<float4*>(out2)[i4] = o;
}

__global__ void add_rows_dup_scalar(const float* a, const float* b, float* out1, float* out2, size_t total) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = a[i] + b[i];
    out1[i] = v;
    out2[i] = v;
}

__global__ void loop_entry_vec4(const float* normed, const float* input, const float* scale, const float* shift,
                                const float* mix, float* out, int n4) {
    const int c4 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= n4) return;
    const float4 sc = reinterpret_cast<const float4*>(scale)[c4];
    const float4 sh = reinterpret_cast<const float4*>(shift)[c4];
    float4 mx;
    if (mix) mx = reinterpret_cast<const float4*>(mix)[c4];
    pdl_launch_dependents();
    pdl_wait();
    const size_t i4 = (size_t) blockIdx.y * (size_t) n4 + (size_t) c4;
    const float4 nv = reinterpret_cast<const float4*>(normed)[i4];
    float4 v = make_float4(fmaf(sc.x, nv.x, sh.x), fmaf(sc.y, nv.y, sh.y),
                           fmaf(sc.z, nv.z, sh.z), fmaf(sc.w, nv.w, sh.w));
    if (mix) {
        const float4 iv = reinterpret_cast<const float4*>(input)[i4];
        v = make_float4(fmaf(mx.x, iv.x, v.x), fmaf(mx.y, iv.y, v.y),
                        fmaf(mx.z, iv.z, v.z), fmaf(mx.w, iv.w, v.w));
    }
    reinterpret_cast<float4*>(out)[i4] = v;
}

__global__ void loop_entry_scalar(const float* normed, const float* input, const float* scale, const float* shift,
                                  const float* mix, float* out, int n) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    const float sc = scale[c], sh = shift[c];
    const float mx = mix ? mix[c] : 0.0f;
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.y * (size_t) n + (size_t) c;
    float v = fmaf(sc, normed[i], sh);
    if (mix) v = fmaf(mx, input[i], v);
    out[i] = v;
}

__global__ void loop_exit_vec4(float* state, const float* init_state, const float* x, const float* logits,
                               const float* alpha, const float* exit, int n4) {
    const int c4 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= n4) return;
    const float4 al = reinterpret_cast<const float4*>(alpha)[c4];
    const float4 ex = reinterpret_cast<const float4*>(exit)[c4];
    pdl_launch_dependents();
    pdl_wait();
    const size_t i4 = (size_t) blockIdx.y * (size_t) n4 + (size_t) c4;
    const float4 s0 = reinterpret_cast<const float4*>(init_state ? init_state : state)[i4];
    const float4 xv = reinterpret_cast<const float4*>(x)[i4];
    const float4 lv = reinterpret_cast<const float4*>(logits)[i4];
    const float sigx = 1.0f / (1.0f + expf(-lv.x)), sigy = 1.0f / (1.0f + expf(-lv.y));
    const float sigz = 1.0f / (1.0f + expf(-lv.z)), sigw = 1.0f / (1.0f + expf(-lv.w));
    const float dx = sigx * al.x * (xv.x - s0.x), dy = sigy * al.y * (xv.y - s0.y);
    const float dz = sigz * al.z * (xv.z - s0.z), dw = sigw * al.w * (xv.w - s0.w);
    reinterpret_cast<float4*>(state)[i4] = make_float4(fmaf(ex.x, dx, s0.x), fmaf(ex.y, dy, s0.y),
                                                       fmaf(ex.z, dz, s0.z), fmaf(ex.w, dw, s0.w));
}

__global__ void loop_exit_scalar(float* state, const float* init_state, const float* x, const float* logits,
                                 const float* alpha, const float* exit, int n) {
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    const float al = alpha[c], ex = exit[c];
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.y * (size_t) n + (size_t) c;
    const float s0 = init_state ? init_state[i] : state[i];
    const float sig = 1.0f / (1.0f + expf(-logits[i]));
    const float d = sig * al * (x[i] - s0);
    state[i] = fmaf(ex, d, s0);
}

// ---- fused residual + RMS norm + optional conditioning + bf16 act pack -------------------------------------------------
// Specialized register-resident path when n == 3072 (3 float4s per thread across 256 threads): single read of x,
// prev_y, constants; zero second pass!
template <bool HasPrev, bool HasGate, bool HasCond>
__global__ void __launch_bounds__(kThreads)
fused_res_norm_cond_3072_kernel(float* __restrict__ x, const float* __restrict__ prev_y,
                                const float* __restrict__ prev_gate, const float* __restrict__ norm_w,
                                const float* __restrict__ scale, const float* __restrict__ shift, float eps,
                                float* __restrict__ out_y, uint16_t* __restrict__ act) {
    constexpr int n4 = 3072 / 4;
    const size_t row = (size_t) blockIdx.x;
    float4* x4 = reinterpret_cast<float4*>(x) + row * n4;
    const float4* py4 = HasPrev ? reinterpret_cast<const float4*>(prev_y) + row * n4 : nullptr;
    float4* oy4 = reinterpret_cast<float4*>(out_y) + row * n4;
    uint16_t* act_row = act ? act + row * 3072 : nullptr;
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    const float4* pg4 = HasGate ? reinterpret_cast<const float4*>(prev_gate) : nullptr;
    const float4* sc4 = HasCond ? reinterpret_cast<const float4*>(scale) : nullptr;
    const float4* sh4 = HasCond ? reinterpret_cast<const float4*>(shift) : nullptr;

    // Constant vectors are L2-resident and never depend on the previous kernel: read before pdl_wait().
    float4 nw[3], pg[3], sc[3], sh[3];
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int c4 = threadIdx.x + u * (int) kThreads;
        nw[u] = nw4[c4];
        if constexpr (HasGate) pg[u] = pg4[c4];
        if constexpr (HasCond) {
            sc[u] = sc4[c4];
            sh[u] = sh4[c4];
        }
    }
    pdl_launch_dependents();
    pdl_wait();

    float4 xv[3];
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int c4 = threadIdx.x + u * (int) kThreads;
        float4 v = x4[c4];
        if constexpr (HasPrev) {
            const float4 p = py4[c4];
            if constexpr (HasGate) {
                v = make_float4(fmaf(pg[u].x, p.x, v.x), fmaf(pg[u].y, p.y, v.y),
                                fmaf(pg[u].z, p.z, v.z), fmaf(pg[u].w, p.w, v.w));
            } else {
                v = make_float4(v.x + p.x, v.y + p.y, v.z + p.z, v.w + p.w);
            }
            x4[c4] = v;
        }
        xv[u] = v;
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    const float inv = rsqrtf(block_sum(ss) * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int c4 = threadIdx.x + u * (int) kThreads;
        float4 o = make_float4(xv[u].x * inv * nw[u].x, xv[u].y * inv * nw[u].y,
                               xv[u].z * inv * nw[u].z, xv[u].w * inv * nw[u].w);
        if constexpr (HasCond) {
            o = make_float4(fmaf(sc[u].x, o.x, sh[u].x), fmaf(sc[u].y, o.y, sh[u].y),
                            fmaf(sc[u].z, o.z, sh[u].z), fmaf(sc[u].w, o.w, sh[u].w));
        }
        oy4[c4] = o;
        if (act_row) store_bf16x4(act_row, c4, o);
    }
}

// General fallback for any n (tests / non-3072 widths).
__global__ void __launch_bounds__(kThreads)
fused_res_norm_cond_gen_kernel(float* x, const float* prev_y, const float* prev_gate, const float* norm_w,
                               const float* scale, const float* shift, float eps, int n, float* out_y, uint16_t* act) {
    const size_t row = (size_t) blockIdx.x;
    float* xr = x + row * (size_t) n;
    const float* pyr = prev_y ? prev_y + row * (size_t) n : nullptr;
    float* oyr = out_y + row * (size_t) n;
    uint16_t* ar = act ? act + row * (size_t) n : nullptr;
    pdl_launch_dependents();
    pdl_wait();
    float ss = 0.0f;
    for (int c = threadIdx.x; c < n; c += (int) kThreads) {
        float v = xr[c];
        if (pyr) {
            v = prev_gate ? fmaf(prev_gate[c], pyr[c], v) : v + pyr[c];
            xr[c] = v;
        }
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss) / (float) n + eps);
    for (int c = threadIdx.x; c < n; c += (int) kThreads) {
        float o = xr[c] * inv * norm_w[c];
        if (scale) o = fmaf(scale[c], o, shift[c]);
        oyr[c] = o;
        if (ar) ar[c] = __bfloat16_as_ushort(__float2bfloat16_rn(o));
    }
}

// Fused rms_norm(loop_in, entry_norm, eps) -> loop_entry for n == 3072 (3 float4s per thread).
__global__ void __launch_bounds__(kThreads)
loop_entry_norm_3072_kernel(const float* __restrict__ loop_in, const float* __restrict__ input,
                            const float* __restrict__ entry_norm, const float* __restrict__ scale,
                            const float* __restrict__ shift, const float* __restrict__ mix, float eps,
                            float* __restrict__ out) {
    constexpr int n4 = 3072 / 4;
    const size_t row = (size_t) blockIdx.x;
    const float4* li4 = reinterpret_cast<const float4*>(loop_in) + row * n4;
    const float4* in4 = mix ? reinterpret_cast<const float4*>(input) + row * n4 : nullptr;
    float4* o4 = reinterpret_cast<float4*>(out) + row * n4;
    float4 nw[3], sc[3], sh[3], mx[3];
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int c4 = threadIdx.x + u * (int) kThreads;
        nw[u] = reinterpret_cast<const float4*>(entry_norm)[c4];
        sc[u] = reinterpret_cast<const float4*>(scale)[c4];
        sh[u] = reinterpret_cast<const float4*>(shift)[c4];
        if (mix) mx[u] = reinterpret_cast<const float4*>(mix)[c4];
    }
    pdl_launch_dependents();
    pdl_wait();
    float4 lv[3];
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int c4 = threadIdx.x + u * (int) kThreads;
        const float4 v = li4[c4];
        lv[u] = v;
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    const float inv = rsqrtf(block_sum(ss) * (1.0f / 3072.0f) + eps);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int c4 = threadIdx.x + u * (int) kThreads;
        float4 o = make_float4(fmaf(sc[u].x, lv[u].x * inv * nw[u].x, sh[u].x),
                               fmaf(sc[u].y, lv[u].y * inv * nw[u].y, sh[u].y),
                               fmaf(sc[u].z, lv[u].z * inv * nw[u].z, sh[u].z),
                               fmaf(sc[u].w, lv[u].w * inv * nw[u].w, sh[u].w));
        if (mix) {
            const float4 iv = in4[c4];
            o = make_float4(fmaf(mx[u].x, iv.x, o.x), fmaf(mx[u].y, iv.y, o.y),
                            fmaf(mx[u].z, iv.z, o.z), fmaf(mx[u].w, iv.w, o.w));
        }
        o4[c4] = o;
    }
}

__global__ void __launch_bounds__(kThreads)
loop_entry_norm_gen_kernel(const float* loop_in, const float* input, const float* entry_norm, const float* scale,
                           const float* shift, const float* mix, float eps, int n, float* out) {
    const size_t row = (size_t) blockIdx.x;
    const float* lir = loop_in + row * (size_t) n;
    const float* inr = mix ? input + row * (size_t) n : nullptr;
    float* outr = out + row * (size_t) n;
    pdl_launch_dependents();
    pdl_wait();
    float ss = 0.0f;
    for (int c = threadIdx.x; c < n; c += (int) kThreads) ss = fmaf(lir[c], lir[c], ss);
    const float inv = rsqrtf(block_sum(ss) / (float) n + eps);
    for (int c = threadIdx.x; c < n; c += (int) kThreads) {
        float v = fmaf(scale[c], lir[c] * inv * entry_norm[c], shift[c]);
        if (mix) v = fmaf(mix[c], inr[c], v);
        outr[c] = v;
    }
}

}  // namespace

void cond_affine(float* x, const float* scale, const float* shift, int rows, int n, cudaStream_t stream, uint16_t* act) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 3) == 0 && aligned16(x) && aligned16(scale) && aligned16(shift) && aligned16(act)) {
        const int n4 = n / 4;
        launch_pdl(cond_affine_vec4, dim3(blocks_x((size_t) n4), (unsigned) rows), dim3(kThreads), 0, stream,
                   x, scale, shift, n4, act);
    } else {
        launch_pdl(cond_affine_scalar, dim3(blocks_x((size_t) n), (unsigned) rows), dim3(kThreads), 0, stream,
                   x, scale, shift, n, act);
    }
}

void mul_rows(float* x, const float* v, int rows, int n, cudaStream_t stream, uint16_t* act) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 3) == 0 && aligned16(x) && aligned16(v) && aligned16(act)) {
        const int n4 = n / 4;
        launch_pdl(mul_rows_vec4, dim3(blocks_x((size_t) n4), (unsigned) rows), dim3(kThreads), 0, stream,
                   x, v, n4, act);
    } else {
        launch_pdl(mul_rows_scalar, dim3(blocks_x((size_t) n), (unsigned) rows), dim3(kThreads), 0, stream,
                   x, v, n, act);
    }
}

void relu_squared(float* x, int rows, int n, cudaStream_t stream, uint16_t* act, bool write_fp32) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    if ((total & 3u) == 0 && aligned16(x) && aligned16(act)) {
        const size_t total4 = total / 4;
        launch_pdl(relu_squared_vec4, dim3(blocks_x(total4)), dim3(kThreads), 0, stream, x, total4, act, write_fp32);
    } else {
        launch_pdl(relu_squared_scalar, dim3(blocks_x(total)), dim3(kThreads), 0, stream, x, total, act, write_fp32);
    }
}

void gated_add(float* x, const float* y, const float* gate, int rows, int n, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 3) == 0 && aligned16(x) && aligned16(y) && aligned16(gate)) {
        const int n4 = n / 4;
        launch_pdl(gated_add_vec4, dim3(blocks_x((size_t) n4), (unsigned) rows), dim3(kThreads), 0, stream,
                   x, y, gate, n4);
    } else {
        launch_pdl(gated_add_scalar, dim3(blocks_x((size_t) n), (unsigned) rows), dim3(kThreads), 0, stream,
                   x, y, gate, n);
    }
}

void add_rows(const float* a, const float* b, float* out, int rows, int n, cudaStream_t stream, uint16_t* act) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    if ((total & 3u) == 0 && aligned16(a) && aligned16(b) && aligned16(out) && aligned16(act)) {
        const size_t total4 = total / 4;
        launch_pdl(add_rows_vec4, dim3(blocks_x(total4)), dim3(kThreads), 0, stream, a, b, out, total4, act);
    } else {
        launch_pdl(add_rows_scalar, dim3(blocks_x(total)), dim3(kThreads), 0, stream, a, b, out, total, act);
    }
}

void add_rows_dup(const float* a, const float* b, float* out1, float* out2, int rows, int n, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    if ((total & 3u) == 0 && aligned16(a) && aligned16(b) && aligned16(out1) && aligned16(out2)) {
        const size_t total4 = total / 4;
        launch_pdl(add_rows_dup_vec4, dim3(blocks_x(total4)), dim3(kThreads), 0, stream, a, b, out1, out2, total4);
    } else {
        launch_pdl(add_rows_dup_scalar, dim3(blocks_x(total)), dim3(kThreads), 0, stream, a, b, out1, out2, total);
    }
}

void loop_entry(const float* normed, const float* input, const float* scale, const float* shift, const float* mix,
                float* out, int rows, int n, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 3) == 0 && aligned16(normed) && aligned16(input) && aligned16(scale) && aligned16(shift) &&
        aligned16(mix) && aligned16(out)) {
        const int n4 = n / 4;
        launch_pdl(loop_entry_vec4, dim3(blocks_x((size_t) n4), (unsigned) rows), dim3(kThreads), 0, stream,
                   normed, input, scale, shift, mix, out, n4);
    } else {
        launch_pdl(loop_entry_scalar, dim3(blocks_x((size_t) n), (unsigned) rows), dim3(kThreads), 0, stream,
                   normed, input, scale, shift, mix, out, n);
    }
}

void loop_entry_norm(const float* loop_in, const float* input, const float* entry_norm, const float* scale,
                     const float* shift, const float* mix, float eps, float* out, int rows, int n, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    if (n == 3072 && aligned16(loop_in) && aligned16(input) && aligned16(entry_norm) && aligned16(scale) &&
        aligned16(shift) && aligned16(mix) && aligned16(out)) {
        launch_pdl(loop_entry_norm_3072_kernel, dim3((unsigned) rows), dim3(kThreads), 0, stream,
                   loop_in, input, entry_norm, scale, shift, mix, eps, out);
    } else {
        launch_pdl(loop_entry_norm_gen_kernel, dim3((unsigned) rows), dim3(kThreads), 0, stream,
                   loop_in, input, entry_norm, scale, shift, mix, eps, n, out);
    }
}

void loop_exit(float* state, const float* x, const float* logits, const float* alpha, const float* exit, int rows, int n,
               cudaStream_t stream, const float* init_state) {
    if (rows <= 0 || n <= 0) return;
    if ((n & 3) == 0 && aligned16(state) && aligned16(init_state) && aligned16(x) && aligned16(logits) &&
        aligned16(alpha) && aligned16(exit)) {
        const int n4 = n / 4;
        launch_pdl(loop_exit_vec4, dim3(blocks_x((size_t) n4), (unsigned) rows), dim3(kThreads), 0, stream,
                   state, init_state, x, logits, alpha, exit, n4);
    } else {
        launch_pdl(loop_exit_scalar, dim3(blocks_x((size_t) n), (unsigned) rows), dim3(kThreads), 0, stream,
                   state, init_state, x, logits, alpha, exit, n);
    }
}

void rms_norm_cond_pack(const float* x, const float* norm_w, const float* scale, const float* shift, float eps, int rows,
                        int n, float* out_y, uint16_t* act, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    if (n == 3072 && aligned16(x) && aligned16(norm_w) && aligned16(scale) && aligned16(shift) &&
        aligned16(out_y) && aligned16(act)) {
        if (scale)
            launch_pdl(fused_res_norm_cond_3072_kernel<false, false, true>, dim3((unsigned) rows), dim3(kThreads), 0,
                       stream, const_cast<float*>(x), nullptr, nullptr, norm_w, scale, shift, eps, out_y, act);
        else
            launch_pdl(fused_res_norm_cond_3072_kernel<false, false, false>, dim3((unsigned) rows), dim3(kThreads), 0,
                       stream, const_cast<float*>(x), nullptr, nullptr, norm_w, nullptr, nullptr, eps, out_y, act);
    } else {
        launch_pdl(fused_res_norm_cond_gen_kernel, dim3((unsigned) rows), dim3(kThreads), 0, stream,
                   const_cast<float*>(x), nullptr, nullptr, norm_w, scale, shift, eps, n, out_y, act);
    }
}

void gated_add_rms_norm_cond(float* x, const float* prev_y, const float* prev_gate, const float* next_norm,
                             const float* scale, const float* shift, float eps, int rows, int n, float* next_y,
                             uint16_t* act, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    if (n == 3072 && aligned16(x) && aligned16(prev_y) && aligned16(prev_gate) && aligned16(next_norm) &&
        aligned16(scale) && aligned16(shift) && aligned16(next_y) && aligned16(act)) {
        if (prev_gate && scale)
            launch_pdl(fused_res_norm_cond_3072_kernel<true, true, true>, dim3((unsigned) rows), dim3(kThreads), 0,
                       stream, x, prev_y, prev_gate, next_norm, scale, shift, eps, next_y, act);
        else if (prev_gate)
            launch_pdl(fused_res_norm_cond_3072_kernel<true, true, false>, dim3((unsigned) rows), dim3(kThreads), 0,
                       stream, x, prev_y, prev_gate, next_norm, nullptr, nullptr, eps, next_y, act);
        else if (scale)
            launch_pdl(fused_res_norm_cond_3072_kernel<true, false, true>, dim3((unsigned) rows), dim3(kThreads), 0,
                       stream, x, prev_y, nullptr, next_norm, scale, shift, eps, next_y, act);
        else
            launch_pdl(fused_res_norm_cond_3072_kernel<true, false, false>, dim3((unsigned) rows), dim3(kThreads), 0,
                       stream, x, prev_y, nullptr, next_norm, nullptr, nullptr, eps, next_y, act);
    } else {
        launch_pdl(fused_res_norm_cond_gen_kernel, dim3((unsigned) rows), dim3(kThreads), 0, stream,
                   x, prev_y, prev_gate, next_norm, scale, shift, eps, n, next_y, act);
    }
}

}  // namespace basalt::models::dory2
