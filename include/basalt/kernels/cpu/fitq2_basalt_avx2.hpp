#pragma once
// IP-609: Portable C++20 x86-64 AVX2 (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`) + scalar fallback CPU expert
// execution engine for Basalt FITQ 2.0 routed experts using `fitq2_swar.h`.
//
// Output-major tile layout: `[N/16, K/16, words_u32]` (`plain8`: `[N/16, K/16, 16_n, 16_k]`).
// Expert blob layout: `[trellis_w1 | trellis_w2 | suh1 fp16[K] | svh1 fp16[N] | srow1 fp32[N] | suh2 fp16[N] | svh2 fp16[K] | srow2 fp32[K]]`.

#include "fitq2_swar.h"
#include "fitq2_basalt_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

namespace basalt_fitq2::cpu {

struct Fitq2Act {
    static constexpr int kMaxN = 8192;
    static constexpr int kHad = 128;
    alignas(32) int8_t xq[kMaxN];
    alignas(32) int8_t xr[kMaxN];
    float d[kMaxN / kHad];
    int32_t xsum[kMaxN / kHad];
    int32_t rsum[kMaxN / kHad];
    int n_in = 0;
    float q_max = 127.0f;
};

static inline void hadamard128_rows_f32(float* x, int n) noexcept {
    const float sc = 1.0f / std::sqrt(128.0f);
    for (int b = 0; b < n; b += 128) {
        float* v = x + b;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j];
                    const float c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
            }
        }
        for (int i = 0; i < 128; ++i) v[i] *= sc;
    }
}

// Quantize rotated activation into 128-element signed int8 blocks.
// Note: Codes up to fq4p5 have u8 <= 63 (no overflow with xq in [-127, 127] under maddubs: 63*127*2 = 16002 < 32767).
// High-rate codes fq5..plain8 can reach u8 = 255, so clamping q_max = 64.0f ensures 255*64*2 = 32640 < 32767 (zero saturation!).
static inline void prep_activation(int type_id, const float* x_f32, const uint16_t* suh_f16, int n_in, Fitq2Act& out) noexcept {
    const int cidx = basalt_fitq2::code_idx_from_type(type_id);
    const bool wide_u8 = (cidx >= 0 && fitq2::kCodeTable[cidx].centre_x2 >= 160);
    const float qmax = wide_u8 ? 64.0f : 127.0f;
    out.n_in = n_in;
    out.q_max = qmax;

    alignas(64) float v[Fitq2Act::kMaxN];
    for (int i = 0; i < n_in; ++i) {
        v[i] = x_f32[i] * basalt_fitq2::f16_bits_to_f32(suh_f16[i]);
    }
    hadamard128_rows_f32(v, n_in);

    const int nb = n_in / 128;
    for (int b = 0; b < nb; ++b) {
        const float* vb = v + b * 128;
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float a = std::fabs(vb[i]);
            if (a > amax) amax = a;
        }
        const float scale = (amax > 1e-30f) ? (amax / qmax) : 0.0f;
        const float inv = (amax > 1e-30f) ? (qmax / amax) : 0.0f;
        out.d[b] = scale;
        int32_t s = 0;
        const int iq_lim = int(qmax);
        for (int i = 0; i < 128; ++i) {
            long q = std::lrintf(vb[i] * inv);
            if (q < -iq_lim) q = -iq_lim;
            if (q > iq_lim) q = iq_lim;
            out.xq[b * 128 + i] = int8_t(q);
            s += int32_t(q);
            long r = std::lrintf((vb[i] * inv - float(q)) * 128.0f);
            if (r < -128) r = -128;
            if (r > 127) r = 127;
            out.xr[b * 128 + i] = int8_t(r);
        }
        out.xsum[b] = s;
        int32_t rs = 0;
        for (int i = 0; i < 128; ++i) rs += int32_t(out.xr[b * 128 + i]);
        out.rsum[b] = rs;
    }
}

static inline void eval_matrix_rows_scalar(
    int type_id,
    const uint8_t* trellis_bytes,
    const uint16_t* svh_f16,
    const float* srow_f32,
    int n_in,
    const Fitq2Act* const* acts,
    int nt,
    float* const* out,
    int r0, int r1) noexcept {
    const int cidx = basalt_fitq2::code_idx_from_type(type_id);
    if (cidx < 0 || nt <= 0 || r0 >= r1) return;
    const auto info = fitq2::kCodeTable[cidx];
    const float centre = 0.5f * float(info.centre_x2);
    const float unit = fitq2::bits_to_f32(info.unit_bits);
    const int kt_n = n_in / 16;
    const int nb_k = n_in / 128;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_bytes);

    std::vector<float> acc(size_t(nt) * size_t(r1 - r0), 0.0f);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint32_t* wb = trellis + size_t(band) * kt_n * info.words_u32;
        for (int kb = 0; kb < nb_k; ++kb) {
            std::vector<int32_t> isum(size_t(nt) * 16, 0);
            std::vector<int32_t> irsum(size_t(nt) * 16, 0);
            for (int kt = 8 * kb; kt < 8 * kb + 8; ++kt) {
                const uint32_t* tp = wb + size_t(kt) * info.words_u32;
                for (int r = 0; r < 16; ++r) {
                    uint32_t r4[4];
                    fitq2::decode_row_by_id(info.code_id, tp, r, r4);
                    for (int t = 0; t < nt; ++t) {
                        const int8_t* xp = acts[t]->xq + kt * 16;
                        const int8_t* rp = acts[t]->xr + kt * 16;
                        int32_t dot = 0;
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t w = r4[i];
                            dot += int32_t(uint8_t((w >>  0) & 0xFFu)) * int32_t(xp[4 * i + 0]) +
                                   int32_t(uint8_t((w >>  8) & 0xFFu)) * int32_t(xp[4 * i + 1]) +
                                   int32_t(uint8_t((w >> 16) & 0xFFu)) * int32_t(xp[4 * i + 2]) +
                                   int32_t(uint8_t((w >> 24) & 0xFFu)) * int32_t(xp[4 * i + 3]);
                        }
                        isum[size_t(t) * 16 + r] += dot;
                        dot = 0;
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t w = r4[i];
                            dot += int32_t(uint8_t((w >>  0) & 0xFFu)) * int32_t(rp[4 * i + 0]) +
                                   int32_t(uint8_t((w >>  8) & 0xFFu)) * int32_t(rp[4 * i + 1]) +
                                   int32_t(uint8_t((w >> 16) & 0xFFu)) * int32_t(rp[4 * i + 2]) +
                                   int32_t(uint8_t((w >> 24) & 0xFFu)) * int32_t(rp[4 * i + 3]);
                        }
                        irsum[size_t(t) * 16 + r] += dot;
                    }
                }
            }
            const int row_base = band * 16 - r0;
            for (int t = 0; t < nt; ++t) {
                const float dx = acts[t]->d[kb];
                const float csum = centre * (float(acts[t]->xsum[kb]) + float(acts[t]->rsum[kb]) / 128.0f);
                for (int r = 0; r < 16; ++r) {
                    acc[size_t(t) * size_t(r1 - r0) + size_t(row_base + r)] +=
                        (float(isum[size_t(t) * 16 + r]) + float(irsum[size_t(t) * 16 + r]) / 128.0f - csum) * dx;
                }
            }
        }
    }

    const int n_rows = r1 - r0;
    for (int t = 0; t < nt; ++t) {
        float* buf = acc.data() + size_t(t) * size_t(n_rows);
        for (int r = 0; r < n_rows; ++r) {
            buf[r] *= unit * srow_f32[r0 + r];
        }
        hadamard128_rows_f32(buf, n_rows);
        for (int r = 0; r < n_rows; ++r) {
            out[t][r0 + r] = buf[r] * basalt_fitq2::f16_bits_to_f32(svh_f16[r0 + r]);
        }
    }
}

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
static inline void eval_matrix_rows_avx2(
    int type_id,
    const uint8_t* trellis_bytes,
    const uint16_t* svh_f16,
    const float* srow_f32,
    int n_in,
    const Fitq2Act* const* acts,
    int nt,
    float* const* out,
    int r0, int r1) noexcept {
    const int cidx = basalt_fitq2::code_idx_from_type(type_id);
    if (cidx < 0 || nt <= 0 || r0 >= r1) return;
    const auto info = fitq2::kCodeTable[cidx];
    const float centre = 0.5f * float(info.centre_x2);
    const float unit = fitq2::bits_to_f32(info.unit_bits);
    const int kt_n = n_in / 16;
    const int nb_k = n_in / 128;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_bytes);
    const __m256i ones16 = _mm256_set1_epi16(1);

    std::vector<float> acc(size_t(nt) * size_t(r1 - r0), 0.0f);
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint32_t* wb = trellis + size_t(band) * kt_n * info.words_u32;
        for (int kb = 0; kb < nb_k; ++kb) {
            std::vector<int32_t> isum(size_t(nt) * 16, 0);
            std::vector<int32_t> irsum(size_t(nt) * 16, 0);
            for (int pair = 0; pair < 4; ++pair) {
                const int kt0 = 8 * kb + 2 * pair;
                const uint32_t* tp0 = wb + size_t(kt0) * info.words_u32;
                const uint32_t* tp1 = wb + size_t(kt0 + 1) * info.words_u32;
                alignas(32) uint32_t row_pair[16][8];
                for (int r = 0; r < 16; ++r) {
                    fitq2::decode_row_by_id(info.code_id, tp0, r, *reinterpret_cast<uint32_t(*)[4]>(&row_pair[r][0]));
                    fitq2::decode_row_by_id(info.code_id, tp1, r, *reinterpret_cast<uint32_t(*)[4]>(&row_pair[r][4]));
                }
                for (int t = 0; t < nt; ++t) {
                    const __m256i vx = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(acts[t]->xq + kt0 * 16));
                    const __m256i vr = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(acts[t]->xr + kt0 * 16));
                    for (int r = 0; r < 16; ++r) {
                        const __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(row_pair[r]));
                        const __m256i p16 = _mm256_maddubs_epi16(vw, vx);
                        const __m256i p32 = _mm256_madd_epi16(p16, ones16);
                        const __m128i lo = _mm256_castsi256_si128(p32);
                        const __m128i hi = _mm256_extracti128_si256(p32, 1);
                        __m128i s4 = _mm_add_epi32(lo, hi);
                        s4 = _mm_hadd_epi32(s4, s4);
                        s4 = _mm_hadd_epi32(s4, s4);
                        isum[size_t(t) * 16 + r] += _mm_cvtsi128_si32(s4);
                        const __m256i rp16 = _mm256_maddubs_epi16(vw, vr);
                        const __m256i rp32 = _mm256_madd_epi16(rp16, ones16);
                        const __m128i rlo = _mm256_castsi256_si128(rp32);
                        const __m128i rhi = _mm256_extracti128_si256(rp32, 1);
                        __m128i rs4 = _mm_add_epi32(rlo, rhi);
                        rs4 = _mm_hadd_epi32(rs4, rs4);
                        rs4 = _mm_hadd_epi32(rs4, rs4);
                        irsum[size_t(t) * 16 + r] += _mm_cvtsi128_si32(rs4);
                    }
                }
            }
            const int row_base = band * 16 - r0;
            for (int t = 0; t < nt; ++t) {
                const float dx = acts[t]->d[kb];
                const float csum = centre * (float(acts[t]->xsum[kb]) + float(acts[t]->rsum[kb]) / 128.0f);
                for (int r = 0; r < 16; ++r) {
                    acc[size_t(t) * size_t(r1 - r0) + size_t(row_base + r)] +=
                        (float(isum[size_t(t) * 16 + r]) + float(irsum[size_t(t) * 16 + r]) / 128.0f - csum) * dx;
                }
            }
        }
    }

    const int n_rows = r1 - r0;
    for (int t = 0; t < nt; ++t) {
        float* buf = acc.data() + size_t(t) * size_t(n_rows);
        for (int r = 0; r < n_rows; ++r) buf[r] *= unit * srow_f32[r0 + r];
        hadamard128_rows_f32(buf, n_rows);
        for (int r = 0; r < n_rows; ++r) {
            out[t][r0 + r] = buf[r] * basalt_fitq2::f16_bits_to_f32(svh_f16[r0 + r]);
        }
    }
}
#endif

static inline void eval_matrix_rows(
    int type_id,
    const uint8_t* trellis_bytes,
    const uint16_t* svh_f16,
    const float* srow_f32,
    int n_in,
    const Fitq2Act* const* acts,
    int nt,
    float* const* out,
    int r0, int r1) noexcept {
#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
    eval_matrix_rows_avx2(type_id, trellis_bytes, svh_f16, srow_f32, n_in, acts, nt, out, r0, r1);
#else
    eval_matrix_rows_scalar(type_id, trellis_bytes, svh_f16, srow_f32, n_in, acts, nt, out, r0, r1);
#endif
}

static inline void fitq2_eval_gateless_expert(
    int up_type,
    int down_type,
    const uint8_t* blob,
    const float* const* x,
    int nt,
    int n_in,
    int n_out,
    float relu2_cap,
    float* const* out) {
    if (nt <= 0 || n_in <= 0 || n_out <= 0) return;
    const uint64_t t1 = basalt_fitq2::fitq2_trellis_bytes(up_type, n_in, n_out);
    const uint64_t t2 = basalt_fitq2::fitq2_trellis_bytes(down_type, n_out, n_in);
    const uint8_t* tail = blob + t1 + t2;
    const uint16_t* suh1 = reinterpret_cast<const uint16_t*>(tail);
    const uint16_t* svh1 = suh1 + n_in;
    const float* srow1 = reinterpret_cast<const float*>(svh1 + n_out);
    const uint16_t* suh2 = reinterpret_cast<const uint16_t*>(srow1 + n_out);
    const uint16_t* svh2 = suh2 + n_out;
    const float* srow2 = reinterpret_cast<const float*>(svh2 + n_in);

    std::vector<Fitq2Act> acts(static_cast<size_t>(nt));
    std::vector<const Fitq2Act*> act_ptrs(static_cast<size_t>(nt));
    std::vector<float> mid_buf(size_t(nt) * size_t(n_out));
    std::vector<float*> mid_ptrs(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        prep_activation(up_type, x[t], suh1, n_in, acts[size_t(t)]);
        act_ptrs[size_t(t)] = &acts[size_t(t)];
        mid_ptrs[size_t(t)] = mid_buf.data() + size_t(t) * size_t(n_out);
    }
    eval_matrix_rows(up_type, blob, svh1, srow1, n_in, act_ptrs.data(), nt, mid_ptrs.data(), 0, n_out);

    for (int t = 0; t < nt; ++t) {
        float* m = mid_ptrs[size_t(t)];
        for (int r = 0; r < n_out; ++r) m[r] = basalt_fitq2::clamped_relu2(m[r], relu2_cap);
        prep_activation(down_type, m, suh2, n_out, acts[size_t(t)]);
    }
    eval_matrix_rows(down_type, blob + t1, svh2, srow2, n_out, act_ptrs.data(), nt, out, 0, n_in);
}

static inline void fitq2_eval_up(int type_id, int down_type, const uint8_t* blob, const float* const* x, int nt,
                                 int n_in, int n_out, float cap, float* const* out) {
    const uint64_t t1 = basalt_fitq2::fitq2_trellis_bytes(type_id, n_in, n_out);
    const uint64_t t2 = basalt_fitq2::fitq2_trellis_bytes(down_type, n_out, n_in);
    if (!t1 || nt <= 0) return;
    const uint8_t* tail = blob + t1 + t2;
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(tail);
    const uint16_t* svh = suh + n_in;
    const float* srow = reinterpret_cast<const float*>(svh + n_out);
    std::vector<Fitq2Act> acts(static_cast<size_t>(nt));
    std::vector<const Fitq2Act*> ptrs(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) { prep_activation(type_id, x[t], suh, n_in, acts[t]); ptrs[t] = &acts[t]; }
    eval_matrix_rows(type_id, blob, svh, srow, n_in, ptrs.data(), nt, out, 0, n_out);
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < n_out; ++r) out[t][r] = basalt_fitq2::clamped_relu2(out[t][r], cap);
}

static inline void fitq2_eval_down(int type_id, int up_type, const uint8_t* blob, const float* const* x, int nt,
                                   int n_in, int n_out, float* const* out) {
    const uint64_t up = basalt_fitq2::fitq2_trellis_bytes(up_type, n_in, n_out);
    const uint64_t down = basalt_fitq2::fitq2_trellis_bytes(type_id, n_out, n_in);
    if (!up || !down || nt <= 0) return;
    const uint8_t* tail = blob + up + down;
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(tail + 2 * n_in + 6 * n_out);
    const uint16_t* svh = suh + n_out;
    const float* srow = reinterpret_cast<const float*>(svh + n_in);
    std::vector<Fitq2Act> acts(static_cast<size_t>(nt));
    std::vector<const Fitq2Act*> ptrs(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) { prep_activation(type_id, x[t], suh, n_out, acts[t]); ptrs[t] = &acts[t]; }
    eval_matrix_rows(type_id, blob + up, svh, srow, n_out, ptrs.data(), nt, out, 0, n_in);
}

}  // namespace basalt_fitq2::cpu
