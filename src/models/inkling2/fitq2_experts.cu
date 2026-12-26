#include "models/inkling2/fitq2_experts.hpp"
#include "basalt/kernels/cpu/fitq2_basalt_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>

namespace basalt::models::inkling2::fitq2_exp {

namespace {

using namespace basalt_fitq2;

struct Fitq2GatedDesc {
    uint32_t up_off;
    uint32_t down_off;
    uint32_t tail_off;
    uint16_t gu_type;
    uint16_t d_type;
};

static inline Fitq2GatedDesc make_gated_desc(int gu_type, int d_type, int64_t E, int64_t F) noexcept {
    const uint64_t b_gu = fitq2_trellis_bytes(gu_type, E, F);
    const uint64_t b_d  = fitq2_trellis_bytes(d_type, F, E);
    Fitq2GatedDesc d{};
    d.up_off   = uint32_t(b_gu);
    d.down_off = uint32_t(2 * b_gu);
    d.tail_off = uint32_t(2 * b_gu + b_d);
    d.gu_type  = uint16_t(gu_type);
    d.d_type   = uint16_t(d_type);
    return d;
}

// Tail layout inside gated blob at blob + desc.tail_off:
//   su_g: fp16[E]  @ 0
//   sv_g: fp16[F]  @ 2*E
//   sr_g: fp32[F]  @ 2*E + 2*F
//   su_u: fp16[E]  @ 2*E + 6*F
//   sv_u: fp16[F]  @ 4*E + 6*F
//   sr_u: fp32[F]  @ 4*E + 8*F
//   su_d: fp16[F]  @ 4*E + 12*F
//   sv_d: fp16[E]  @ 4*E + 14*F
//   sr_d: fp32[E]  @ 6*E + 14*F
//   total tail     = 10*E + 14*F bytes

template <bool IsUp>
__global__ void k_gated_prep_w1(
    const float* __restrict__ x_f32,
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    Fitq2GatedDesc desc,
    int8_t* __restrict__ xq,
    int8_t* __restrict__ xr,
    float* __restrict__ dx_arr,
    int32_t* __restrict__ xs_arr,
    int32_t* __restrict__ rs_arr,
    int E, int F) {
    __shared__ float sm[128];
    const int kb = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;
    const int g0 = grp_start[g], g1 = grp_start[g + 1];
    if (g0 >= g1) return;
    const uint8_t* tail = blob + desc.tail_off;
    const size_t su_off = IsUp ? (2 * size_t(E) + 6 * size_t(F)) : 0;
    const __half* su = reinterpret_cast<const __half*>(tail + su_off) + (kb << 7);
    const int lane = threadIdx.x;
    const int k0 = kb << 7;
    const int nb_k = E >> 7;
    for (int s = g0; s < g1; ++s) {
        const float* xrow = x_f32 + size_t(ent_tok[s]) * E + k0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = 4 * lane + i;
            sm[c] = xrow[c] * __half2float(su[c]);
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
        reinterpret_cast<uint32_t*>(xq + size_t(s) * E + k0)[lane] = packed;
        reinterpret_cast<uint32_t*>(xr + size_t(s) * E + k0)[lane] = rpacked;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
        if (lane == 0) {
            dx_arr[size_t(s) * nb_k + kb] = dx;
            xs_arr[size_t(s) * nb_k + kb] = lsum;
            rs_arr[size_t(s) * nb_k + kb] = rsum;
        }
    }
}

template <int Which> // 0 = gate, 1 = up, 2 = down
__global__ void __launch_bounds__(128) k_gated_imma(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    Fitq2GatedDesc desc,
    const int8_t* __restrict__ xq,
    const int8_t* __restrict__ xr,
    const float* __restrict__ dx_arr,
    const int32_t* __restrict__ xs_arr,
    const int32_t* __restrict__ rs_arr,
    float* __restrict__ part_out,
    int N, int K) {
    const int n_blk = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;
    const int g0 = grp_start[g], g1 = grp_start[g + 1];
    if (g0 >= g1) return;

    const int btype = (Which == 2) ? int(desc.d_type) : int(desc.gu_type);
    const int cidx = code_idx_from_type(btype);
    if (cidx < 0) return;
    const auto info = fitq2::kCodeTable[cidx];
    const size_t mat_off = (Which == 0) ? 0 : (Which == 1 ? size_t(desc.up_off) : size_t(desc.down_off));
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(blob + mat_off);
    const float centre = 0.5f * float(info.centre_x2);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp_lane = lane >> 2;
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
                    b[0] = xp[t]; b[1] = xp[4 + t];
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

__global__ void k_gated_mid_swiglu(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    Fitq2GatedDesc desc,
    const float* __restrict__ part_g,
    const float* __restrict__ part_u,
    int8_t* __restrict__ xq2,
    int8_t* __restrict__ xr2,
    float* __restrict__ dx2,
    int32_t* __restrict__ xs2,
    int32_t* __restrict__ rs2,
    int E, int F, float gate_cap, float up_cap) {
    __shared__ float sm_g[128];
    __shared__ float sm_u[128];
    const int nb = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;
    const int g0 = grp_start[g], g1 = grp_start[g + 1];
    if (g0 >= g1) return;
    const int cidx = code_idx_from_type(int(desc.gu_type));
    if (cidx < 0) return;
    const float unit1 = fitq2::bits_to_f32(fitq2::kCodeTable[cidx].unit_bits);
    const uint8_t* tail = blob + desc.tail_off;
    const int c0 = nb << 7;
    const __half* sv_g = reinterpret_cast<const __half*>(tail + 2 * size_t(E)) + c0;
    const float*  sr_g = reinterpret_cast<const float*>(tail + 2 * size_t(E) + 2 * size_t(F)) + c0;
    const __half* sv_u = reinterpret_cast<const __half*>(tail + 4 * size_t(E) + 6 * size_t(F)) + c0;
    const float*  sr_u = reinterpret_cast<const float*>(tail + 4 * size_t(E) + 8 * size_t(F)) + c0;
    const __half* su_d = reinterpret_cast<const __half*>(tail + 4 * size_t(E) + 12 * size_t(F)) + c0;
    const int lane = threadIdx.x;
    const int nb_f = F >> 7;
    for (int s = g0; s < g1; ++s) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lc = 4 * lane + i;
            sm_g[lc] = part_g[size_t(s) * F + c0 + lc] * (unit1 * sr_g[lc]);
            sm_u[lc] = part_u[size_t(s) * F + c0 + lc] * (unit1 * sr_u[lc]);
        }
        __syncwarp();
        fwht128_warp(sm_g, lane);
        fwht128_warp(sm_u, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lc = 4 * lane + i;
            const float gv = sm_g[lc] * (kHadScale * __half2float(sv_g[lc]));
            const float uv = sm_u[lc] * (kHadScale * __half2float(sv_u[lc]));
            // Exact Inkling-2 softcapped SwiGLU (expert_tile.cuh:159):
            //   (cg * tanh(g/cg)) * sigmoid(g) * (cu * tanh(u/cu))
            const float gc = gate_cap > 0.0f ? (gate_cap * tanhf(gv / gate_cap)) : gv;
            const float uc = up_cap   > 0.0f ? (up_cap   * tanhf(uv / up_cap))   : uv;
            const float h  = (gc / (1.0f + expf(-gv))) * uc;
            sm_g[lc] = h * __half2float(su_d[lc]);
        }
        __syncwarp();
        fwht128_warp(sm_g, lane);
        const float v0 = sm_g[4 * lane + 0] * kHadScale;
        const float v1 = sm_g[4 * lane + 1] * kHadScale;
        const float v2 = sm_g[4 * lane + 2] * kHadScale;
        const float v3 = sm_g[4 * lane + 3] * kHadScale;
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
        reinterpret_cast<uint32_t*>(xq2 + size_t(s) * F + c0)[lane] = packed;
        reinterpret_cast<uint32_t*>(xr2 + size_t(s) * F + c0)[lane] = rpacked;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
        if (lane == 0) {
            dx2[size_t(s) * nb_f + nb] = dx;
            xs2[size_t(s) * nb_f + nb] = lsum;
            rs2[size_t(s) * nb_f + nb] = rsum;
        }
    }
}

__global__ void k_gated_epilogue(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    Fitq2GatedDesc desc,
    const float* __restrict__ part2,
    float* __restrict__ out,
    int E, int F) {
    __shared__ float sm[128];
    const int nb = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;
    const int g0 = grp_start[g], g1 = grp_start[g + 1];
    if (g0 >= g1) return;
    const int cidx2 = code_idx_from_type(int(desc.d_type));
    if (cidx2 < 0) return;
    const float unit2 = fitq2::bits_to_f32(fitq2::kCodeTable[cidx2].unit_bits);
    const uint8_t* tail = blob + desc.tail_off;
    const int c0 = nb << 7;
    const __half* sv_d = reinterpret_cast<const __half*>(tail + 4 * size_t(E) + 14 * size_t(F)) + c0;
    const float*  sr_d = reinterpret_cast<const float*>(tail + 6 * size_t(E) + 14 * size_t(F)) + c0;
    const int lane = threadIdx.x;
    for (int s = g0; s < g1; ++s) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lc = 4 * lane + i;
            sm[lc] = part2[size_t(s) * E + c0 + lc] * (unit2 * sr_d[lc]);
        }
        __syncwarp();
        fwht128_warp(sm, lane);
        float* dst = out + size_t(ent_dst[s]) * E + c0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lc = 4 * lane + i;
            dst[lc] = sm[lc] * (kHadScale * __half2float(sv_d[lc]));
        }
    }
}

__global__ void k_fill_prompt_ptrs(
    const uint8_t* base, uint64_t stride, int n_experts,
    unsigned long long* ptrs, int32_t* ng) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_experts) ptrs[i] = reinterpret_cast<unsigned long long>(base + uint64_t(i) * stride);
    if (i == 0) *ng = n_experts;
}

struct DevScratch {
    // Separate decode_buf (immutable address for captured CUDA graphs) from prompt_buf (resizable for long prefills).
    void* decode_buf = nullptr;
    size_t decode_cap = 0;
    void* prompt_buf = nullptr;
    size_t prompt_cap = 0;
    unsigned long long* ptrs = nullptr;
    int32_t* ng = nullptr;
    int max_exp = 0;
};

constexpr int kMaxDevs = 16;
DevScratch g_scr[kMaxDevs];
std::mutex g_mu;

static size_t needed_bytes(int64_t cap_entries, int64_t E, int64_t F) noexcept {
    auto al = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    return 2 * al(size_t(cap_entries) * size_t(E)) +
           al(size_t(cap_entries) * size_t(E >> 7) * sizeof(float)) +
           2 * al(size_t(cap_entries) * size_t(E >> 7) * sizeof(int32_t)) +
           2 * al(size_t(cap_entries) * size_t(F) * sizeof(float)) +
           2 * al(size_t(cap_entries) * size_t(F)) +
           al(size_t(cap_entries) * size_t(F >> 7) * sizeof(float)) +
           2 * al(size_t(cap_entries) * size_t(F >> 7) * sizeof(int32_t)) +
           al(size_t(cap_entries) * size_t(E) * sizeof(float));
}

static DevScratch& get_scratch(int64_t cap_entries, int64_t E, int64_t F, int64_t max_experts, bool is_prompt) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDevs) throw std::runtime_error("fitq2_exp: bad device");
    // Pre-size decode_buf generously (at least 1024 entries) so captured graphs never need reallocation.
    const int64_t eff_entries = is_prompt ? cap_entries : std::max<int64_t>(cap_entries, 1024);
    const size_t need = needed_bytes(eff_entries, E, F);
    std::lock_guard<std::mutex> lk(g_mu);
    DevScratch& s = g_scr[dev];
    void*& buf = is_prompt ? s.prompt_buf : s.decode_buf;
    size_t& cap = is_prompt ? s.prompt_cap : s.decode_cap;
    if (cap < need) {
        if (buf) cudaFree(buf);
        buf = nullptr;
        cap = 0;
        if (cudaMalloc(&buf, need) != cudaSuccess)
            throw std::runtime_error("fitq2_exp: cudaMalloc scratch failed (" + std::to_string(need) + " B)");
        cap = need;
    }
    if (s.max_exp < int(max_experts)) {
        if (s.ptrs) cudaFree(s.ptrs);
        if (s.ng) cudaFree(s.ng);
        s.ptrs = nullptr; s.ng = nullptr; s.max_exp = 0;
        if (cudaMalloc(&s.ptrs, size_t(max_experts) * sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&s.ng, sizeof(int32_t)) != cudaSuccess)
            throw std::runtime_error("fitq2_exp: cudaMalloc ptrs failed");
        s.max_exp = int(max_experts);
    }
    return s;
}

static void launch_gated(
    int gu_type, int d_type, int64_t E, int64_t F,
    float gate_cap, float up_cap,
    const unsigned long long* grp_ptr,
    const int32_t* grp_start,
    const int32_t* n_groups,
    const int32_t* ent_dst,
    const int32_t* ent_tok,
    int64_t gg, int64_t pairs,
    const float* x, float* y,
    void* scratch_buf, cudaStream_t stream) {
    if (gg <= 0 || pairs <= 0) return;
    const Fitq2GatedDesc desc = make_gated_desc(gu_type, d_type, E, F);
    auto al = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    uint8_t* cur = static_cast<uint8_t*>(scratch_buf);
    int8_t*  xq1    = reinterpret_cast<int8_t*>(cur);  cur += al(size_t(pairs) * size_t(E));
    int8_t*  xr1    = reinterpret_cast<int8_t*>(cur);  cur += al(size_t(pairs) * size_t(E));
    float*   dx1    = reinterpret_cast<float*>(cur);   cur += al(size_t(pairs) * size_t(E >> 7) * sizeof(float));
    int32_t* xs1    = reinterpret_cast<int32_t*>(cur); cur += al(size_t(pairs) * size_t(E >> 7) * sizeof(int32_t));
    int32_t* rs1    = reinterpret_cast<int32_t*>(cur); cur += al(size_t(pairs) * size_t(E >> 7) * sizeof(int32_t));
    float*   part_g = reinterpret_cast<float*>(cur);   cur += al(size_t(pairs) * size_t(F) * sizeof(float));
    float*   part_u = reinterpret_cast<float*>(cur);   cur += al(size_t(pairs) * size_t(F) * sizeof(float));
    int8_t*  xq2    = reinterpret_cast<int8_t*>(cur);  cur += al(size_t(pairs) * size_t(F));
    int8_t*  xr2    = reinterpret_cast<int8_t*>(cur);  cur += al(size_t(pairs) * size_t(F));
    float*   dx2    = reinterpret_cast<float*>(cur);   cur += al(size_t(pairs) * size_t(F >> 7) * sizeof(float));
    int32_t* xs2    = reinterpret_cast<int32_t*>(cur); cur += al(size_t(pairs) * size_t(F >> 7) * sizeof(int32_t));
    int32_t* rs2    = reinterpret_cast<int32_t*>(cur); cur += al(size_t(pairs) * size_t(F >> 7) * sizeof(int32_t));
    float*   part2  = reinterpret_cast<float*>(cur);

    const int iE = int(E), iF = int(F);
    // 1. Gate
    k_gated_prep_w1<false><<<dim3(iE >> 7, int(gg)), 32, 0, stream>>>(
        x, grp_ptr, grp_start, n_groups, ent_tok, desc, xq1, xr1, dx1, xs1, rs1, iE, iF);
    k_gated_imma<0><<<dim3(iF >> 7, int(gg)), 128, 0, stream>>>(
        grp_ptr, grp_start, n_groups, desc, xq1, xr1, dx1, xs1, rs1, part_g, iF, iE);
    // 2. Up (reuses xq1..rs1 buffer!)
    k_gated_prep_w1<true><<<dim3(iE >> 7, int(gg)), 32, 0, stream>>>(
        x, grp_ptr, grp_start, n_groups, ent_tok, desc, xq1, xr1, dx1, xs1, rs1, iE, iF);
    k_gated_imma<1><<<dim3(iF >> 7, int(gg)), 128, 0, stream>>>(
        grp_ptr, grp_start, n_groups, desc, xq1, xr1, dx1, xs1, rs1, part_u, iF, iE);
    // 3. Softcapped SwiGLU + quantize h with su_d
    k_gated_mid_swiglu<<<dim3(iF >> 7, int(gg)), 32, 0, stream>>>(
        grp_ptr, grp_start, n_groups, desc, part_g, part_u, xq2, xr2, dx2, xs2, rs2, iE, iF, gate_cap, up_cap);
    // 4. Down + epilogue into y[ent_dst[s]][E]
    k_gated_imma<2><<<dim3(iE >> 7, int(gg)), 128, 0, stream>>>(
        grp_ptr, grp_start, n_groups, desc, xq2, xr2, dx2, xs2, rs2, part2, iE, iF);
    k_gated_epilogue<<<dim3(iE >> 7, int(gg)), 32, 0, stream>>>(
        grp_ptr, grp_start, n_groups, ent_dst, desc, part2, y, iE, iF);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("inkling2 fitq2_exp launch failed: ") + cudaGetErrorString(err));
}

}  // namespace

uint64_t gated_blob_bytes(int gu_type, int d_type, int64_t E, int64_t F) noexcept {
    const uint64_t b_gu = fitq2_trellis_bytes(gu_type, E, F);
    const uint64_t b_d  = fitq2_trellis_bytes(d_type, F, E);
    if (!b_gu || !b_d) return 0;
    return 2 * b_gu + b_d + uint64_t(10 * E + 14 * F);
}

uint64_t gated_down_off(int gu_type, int d_type, int64_t E, int64_t F) noexcept {
    const uint64_t b_gu = fitq2_trellis_bytes(gu_type, E, F);
    return b_gu ? (2 * b_gu) : 0;
}

void ensure_scratch(int64_t cap_entries, int64_t E, int64_t F, int64_t max_experts) {
    (void) get_scratch(cap_entries, E, F, max_experts, false);
}

void decode_grouped(
    int gu_type, int d_type, int64_t E, int64_t F,
    float gate_softcap, float up_softcap,
    const unsigned long long* grp_ptr,
    const int32_t* grp_start,
    const int32_t* n_groups,
    const int32_t* ent_dst,
    const int32_t* ent_tok,
    int64_t cap_groups, int64_t pairs,
    const float* x, float* y,
    void* stream) {
    DevScratch& s = get_scratch(pairs, E, F, std::max<int64_t>(cap_groups, 128), false);
    launch_gated(gu_type, d_type, E, F, gate_softcap, up_softcap,
                 grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                 cap_groups, pairs, x, y, s.decode_buf, (cudaStream_t) stream);
}

void prompt_grouped(
    int gu_type, int d_type, int64_t E, int64_t F,
    float gate_softcap, float up_softcap,
    const uint8_t* experts_base, uint64_t expert_stride, int n_experts,
    const int32_t* bounds, const int32_t* ent_tok, const int32_t* ent_dst,
    int64_t pairs, const float* x, float* y,
    void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    DevScratch& s = get_scratch(pairs, E, F, std::max(n_experts, 128), true);
    k_fill_prompt_ptrs<<<(n_experts + 63) / 64, 64, 0, st>>>(experts_base, expert_stride, n_experts, s.ptrs, s.ng);
    launch_gated(gu_type, d_type, E, F, gate_softcap, up_softcap,
                 s.ptrs, bounds, s.ng, ent_dst, ent_tok,
                 n_experts, pairs, x, y, s.prompt_buf, st);
}

}  // namespace basalt::models::inkling2::fitq2_exp
