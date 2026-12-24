// src/models/qwen4exp/kernels/dspine2_ops_gdn.cu - the DSpine2 CLSM GDN reader (readonly state read and the inblock WY
// state advance), one block per (slot, value head).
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
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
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

constexpr float kScale = 0.08838834764831845f;   // 128 ** -0.5

__global__ void __launch_bounds__(128) gdn_reader_k(
    const uint16_t* q_d, const uint16_t* z_src, const uint16_t* k_src, const uint16_t* v_src, const uint16_t* ab_src,
    const uint16_t* conv_q, const uint16_t* conv_kv, const float* dt_bias, const float* a_log, const uint16_t* bnd_q,
    const uint16_t* bnd_k, const uint16_t* bnd_v, const uint8_t* bnd_valid, const uint16_t* norm_w, const float* state,
    int64_t ss_slot, int64_t ss_head, const int32_t* slot, const uint8_t* valid_prev, uint16_t* out, int wy, float eps) {
    const int m = blockIdx.x, hv = blockIdx.y;
    const int d = threadIdx.x;   // 0..127
    const int hk = hv >> 1;
    __shared__ float sh_q[7][128];
    __shared__ float sh_k[7][128];
    __shared__ float sh_v[7][128];
    __shared__ float sh_inv[7][7];
    __shared__ float sh_qkm[7][7];
    __shared__ float sh_cg[7];
    __shared__ float sh_g[7];
    __shared__ float sh_beta[7];
    __shared__ float red[8];

    const int rows0 = m * 7;
    const uint8_t bv0 = bnd_valid ? bnd_valid[m * 3 + 0] : 0;
    const uint8_t bv1 = bnd_valid ? bnd_valid[m * 3 + 1] : 0;
    const uint8_t bv2 = bnd_valid ? bnd_valid[m * 3 + 2] : 0;

    // q: the four-tap convolution over the target's boundary rows then the block's own, SiLU, L2 norm over 128.
    float cwq[4];
    for (int t = 0; t < 4; ++t) cwq[t] = bf2f(conv_q[((size_t) (hk * 128 + d)) * 4 + t]);
    float qm3 = bv0 ? bf2f(bnd_q[(size_t) (m * 3 + 0) * 2048 + hk * 128 + d]) : 0.0f;
    float qm2 = bv1 ? bf2f(bnd_q[(size_t) (m * 3 + 1) * 2048 + hk * 128 + d]) : 0.0f;
    float qm1 = bv2 ? bf2f(bnd_q[(size_t) (m * 3 + 2) * 2048 + hk * 128 + d]) : 0.0f;
    for (int s = 0; s < 7; ++s) {
        const float qcur = bf2f(q_d[(size_t) (rows0 + s) * 2048 + hk * 128 + d]);
        const float qc = cwq[3] * qcur + cwq[2] * qm1 + cwq[1] * qm2 + cwq[0] * qm3;
        const float qs = qc * sigf(qc);
        const float sq = block_sum(qs * qs, red);
        sh_q[s][d] = qs * rsqrtf(sq + 1.0e-6f);
        qm3 = qm2;
        qm2 = qm1;
        qm1 = qcur;
    }
    if (wy) {
        float cwk[4], cwv[4];
        for (int t = 0; t < 4; ++t) {
            cwk[t] = bf2f(conv_kv[((size_t) (hk * 128 + d)) * 4 + t]);
            cwv[t] = bf2f(conv_kv[((size_t) (2048 + hv * 128 + d)) * 4 + t]);
        }
        float km3 = bv0 ? bf2f(bnd_k[(size_t) (m * 3 + 0) * 2048 + hk * 128 + d]) : 0.0f;
        float km2 = bv1 ? bf2f(bnd_k[(size_t) (m * 3 + 1) * 2048 + hk * 128 + d]) : 0.0f;
        float km1 = bv2 ? bf2f(bnd_k[(size_t) (m * 3 + 2) * 2048 + hk * 128 + d]) : 0.0f;
        float vm3 = bv0 ? bf2f(bnd_v[(size_t) (m * 3 + 0) * 4096 + hv * 128 + d]) : 0.0f;
        float vm2 = bv1 ? bf2f(bnd_v[(size_t) (m * 3 + 1) * 4096 + hv * 128 + d]) : 0.0f;
        float vm1 = bv2 ? bf2f(bnd_v[(size_t) (m * 3 + 2) * 4096 + hv * 128 + d]) : 0.0f;
        for (int s = 0; s < 7; ++s) {
            const float kcur = bf2f(k_src[(size_t) (rows0 + s) * 2048 + hk * 128 + d]);
            const float kc = cwk[3] * kcur + cwk[2] * km1 + cwk[1] * km2 + cwk[0] * km3;
            const float ks = kc * sigf(kc);
            const float sq = block_sum(ks * ks, red);
            sh_k[s][d] = ks * rsqrtf(sq + 1.0e-6f);
            km3 = km2;
            km2 = km1;
            km1 = kcur;
            const float vcur = bf2f(v_src[(size_t) (rows0 + s) * 4096 + hv * 128 + d]);
            const float vc = cwv[3] * vcur + cwv[2] * vm1 + cwv[1] * vm2 + cwv[0] * vm3;
            sh_v[s][d] = vc * sigf(vc);
            vm3 = vm2;
            vm2 = vm1;
            vm1 = vcur;
        }
        if (d == 0) {
            const float expa = expf(a_log[hv]);
            const float dtb = dt_bias[hv];
            for (int s = 0; s < 7; ++s) {
                const float a = bf2f(ab_src[(size_t) (rows0 + s) * 64 + hv]);
                const float b = bf2f(ab_src[(size_t) (rows0 + s) * 64 + 32 + hv]);
                const float x = a + dtb;
                const float sp = x > 20.0f ? x : log1pf(expf(x));
                sh_g[s] = -expa * sp;
                sh_beta[s] = sigf(b);
            }
        }
    }
    __syncthreads();

    // the target GDN state read: Basalt stores state as [S=128, h_v=32, S=128] with value heads permuted by
    // gdn_block_source(32, 16) = (h % 16) * 2 + h / 16 (tools/convert/model_sections.py), so HF head hv lives at
    // (hv & 1) * 16 + (hv >> 1) and r_q[s][d] = sum_j q[s][j] * state[j][b_head][d].
    (void) ss_head;
    float rq[7] = {}, rk[7] = {};
    if (valid_prev[m] && slot[m] >= 0) {
        const int b_head = (hv & 1) * 16 + hk;
        const float* st = state + (size_t) slot[m] * ss_slot;
        for (int s = 0; s < 7; ++s) {
            float a = 0.0f, b = 0.0f;
            for (int j = 0; j < 128; ++j) {
                const float sv = st[((size_t) j * 32 + b_head) * 128 + d];
                a += sh_q[s][j] * sv;
                if (wy) b += sh_k[s][j] * sv;
            }
            rq[s] = a;
            rk[s] = b;
        }
    }

    if (wy && d == 0) {
        float cgv[7], acc = 0.0f;
        for (int s = 0; s < 7; ++s) {
            acc += sh_g[s];
            cgv[s] = acc;
            sh_cg[s] = expf(acc);
        }
        float pd[7][7], kk[7][7], qk[7][7];
        for (int s = 0; s < 7; ++s)
            for (int t = 0; t < 7; ++t) {
                pd[s][t] = s > t ? expf(cgv[s] - cgv[t]) : 0.0f;
                float ak = 0.0f, aq = 0.0f;
                for (int j = 0; j < 128; ++j) {
                    const float kt = sh_k[t][j];
                    ak += sh_k[s][j] * kt;
                    aq += (sh_q[s][j] * kScale) * kt;
                }
                kk[s][t] = ak;
                qk[s][t] = aq;
            }
        float L[7][7], L2[7][7], L4[7][7], t1[7][7];
        for (int s = 0; s < 7; ++s)
            for (int t = 0; t < 7; ++t) L[s][t] = kk[s][t] * sh_beta[s] * pd[s][t];
        for (int s = 0; s < 7; ++s)
            for (int t = 0; t < 7; ++t) {
                float v = 0.0f;
                for (int j = 0; j < 7; ++j) v += L[s][j] * L[j][t];
                L2[s][t] = v;
            }
        for (int s = 0; s < 7; ++s)
            for (int t = 0; t < 7; ++t) {
                float v = 0.0f;
                for (int j = 0; j < 7; ++j) v += L2[s][j] * L2[j][t];
                L4[s][t] = v;
            }
        for (int s = 0; s < 7; ++s)
            for (int t = 0; t < 7; ++t) {
                float v = 0.0f;
                for (int j = 0; j < 7; ++j) v += ((s == j ? 1.0f : 0.0f) - L[s][j]) * ((j == t ? 1.0f : 0.0f) + L2[j][t]);
                t1[s][t] = v;
            }
        for (int s = 0; s < 7; ++s)
            for (int t = 0; t < 7; ++t) {
                float v = 0.0f;
                for (int j = 0; j < 7; ++j) v += t1[s][j] * ((j == t ? 1.0f : 0.0f) + L4[j][t]);
                sh_inv[s][t] = v;
            }
        for (int s = 0; s < 7; ++s)
            for (int t = 0; t < 7; ++t) sh_qkm[s][t] = qk[s][t] * (pd[s][t] + (s == t ? 1.0f : 0.0f));
    }
    __syncthreads();

    float o[7];
    if (wy) {
        float rhs[7], dlt[7] = {};
        for (int s = 0; s < 7; ++s) rhs[s] = (sh_v[s][d] - rk[s] * sh_cg[s]) * sh_beta[s];
        for (int s = 0; s < 7; ++s)
            for (int j = 0; j < 7; ++j) dlt[s] += sh_inv[s][j] * rhs[j];
        for (int s = 0; s < 7; ++s) {
            float in = 0.0f;
            for (int j = 0; j < 7; ++j) in += sh_qkm[s][j] * dlt[j];
            o[s] = rq[s] * kScale * sh_cg[s] + in;
        }
    } else {
        for (int s = 0; s < 7; ++s) o[s] = rq[s] * kScale;
    }
    for (int s = 0; s < 7; ++s) {
        const float sq = block_sum(o[s] * o[s], red);
        const float inv = rsqrtf(sq / 128.0f + eps);
        const float z = bf2f(z_src[(size_t) (rows0 + s) * 4096 + hv * 128 + d]);
        const float y = o[s] * inv * bf2f(norm_w[d]) * sigf(z);
        out[(size_t) (rows0 + s) * 4096 + hv * 128 + d] = f2bf(y);
    }
}

}  // namespace

void d2_gdn_reader(const uint16_t* q_d, const uint16_t* z_src, const uint16_t* k_src, const uint16_t* v_src,
                   const uint16_t* ab_src, const uint16_t* conv_q, const uint16_t* conv_kv, const float* dt_bias,
                   const float* a_log, const uint16_t* bnd_q, const uint16_t* bnd_k, const uint16_t* bnd_v,
                   const uint8_t* bnd_valid, const uint16_t* norm_w, const float* state, int64_t state_stride_slot,
                   int64_t state_stride_head, const int32_t* slot, const uint8_t* valid_prev, uint16_t* out, int M,
                   int B, int wy, float eps, void* stream) {
    gdn_reader_k<<<dim3((unsigned) M, 32), 128, 0, (cudaStream_t) stream>>>(
        q_d, z_src, k_src, v_src, ab_src, conv_q, conv_kv, dt_bias, a_log, bnd_q, bnd_k, bnd_v, bnd_valid, norm_w, state,
        state_stride_slot, state_stride_head, slot, valid_prev, out, wy, eps);
}

}  // namespace basalt::kernels
