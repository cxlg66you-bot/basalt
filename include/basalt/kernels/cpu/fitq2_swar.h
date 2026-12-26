// SPDX-License-Identifier: Apache-2.0
// IP-609 Shared Portable FITQ 2.0 SWAR Tile Decoder & Metadata Header
// Compiles identically under nvcc (CUDA), hipcc (ROCm gfx1151/gfx1200), clang++/g++ (x86_64 AVX2 & ARM64 Oryon I8MM).
// Zero lookup tables, zero shared memory / LDS required.
// Normative constants match Morrowmake/fitq FORMAT.md + FITQ 2.0 V2_CODES (16 codes: fq0p5..fq6 + plain8).
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
  #define FITQ2_HD  __host__ __device__ __forceinline__
  #define FITQ2_MHD __host__ __device__ __forceinline__
#else
  #define FITQ2_HD  static inline
  #define FITQ2_MHD inline
#endif

namespace fitq2 {

// GPTQModel / EXL3-FITQ2 `.fitq` scalar int32 marker IDs (docs/exl3-fitq-layout.md + fitq.py CODES_BY_ID)
enum CodeId : int32_t {
    CODE_FQ0P5  = 20050,
    CODE_FQ0P75 = 20075,
    CODE_FQ1    = 20100,
    CODE_FQ1P25 = 20125,
    CODE_FQ1P5  = 20150,
    CODE_FQ1P75 = 20175,
    CODE_FQ2    = 2020,
    CODE_FQ2P5  = 10325,  // q3k2p5
    CODE_FQ3    = 2030,
    CODE_FQ3P5  = 10235,  // q2k3p5
    CODE_FQ4    = 4,      // t4
    CODE_FQ4P5  = 10345,  // q3k4p5
    CODE_FQ5    = 1035,   // q3k5
    CODE_FQ5P5  = 10355,  // q3k5p5
    CODE_FQ6    = 1046,   // q4k6
    CODE_PLAIN8 = 8,
};

struct CodeMeta {
    int32_t  code_id;
    int32_t  k_x4;       // 4 * bits_per_weight (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 32)
    int32_t  words_u32;  // u32 words per 16x16 tile (2 * k_x4; 64 for plain8 tile view)
    int32_t  centre_x2;  // exact 2 * centre (integer for every FITQ 2.0 code)
    uint32_t unit_bits;  // IEEE-754 binary32 hex bits (0x3F800000 = 1.0f for plain8 where s_row carries full scale)
    const char* v2_name;
};

// Runtime code ids require addressable storage in device translation passes.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
static __device__ __constant__ const CodeMeta kCodeTable[16] = {
#else
static constexpr CodeMeta kCodeTable[16] = {
#endif
    {CODE_FQ0P5,   2,  4,   3, 0x3F40BFF2u, "fq0p5"},
    {CODE_FQ0P75,  3,  6,   2, 0x3FA43882u, "fq0p75"},
    {CODE_FQ1,     4,  8,  15, 0x3E56958Au, "fq1"},
    {CODE_FQ1P25,  5, 10,  30, 0x3E18AD25u, "fq1p25"},
    {CODE_FQ1P5,   6, 12,  30, 0x3E19EED5u, "fq1p5"},
    {CODE_FQ1P75,  7, 14,  30, 0x3E24ED9Bu, "fq1p75"},
    {CODE_FQ2,     8, 16,  45, 0x3E004030u, "fq2"},
    {CODE_FQ2P5,  10, 20,  45, 0x3E05617Au, "fq2p5"},
    {CODE_FQ3,    12, 24,  38, 0x3E18A01Cu, "fq3"},
    {CODE_FQ3P5,  14, 28,  42, 0x3E14F4B8u, "fq3p5"},
    {CODE_FQ4,    16, 32,  57, 0x3DF62ACFu, "fq4"},
    {CODE_FQ4P5,  18, 36,  57, 0x3DFCE181u, "fq4p5"},
    {CODE_FQ5,    20, 40, 229, 0x3D073D59u, "fq5"},
    {CODE_FQ5P5,  22, 44, 195, 0x3D1DDC2Bu, "fq5p5"},
    {CODE_FQ6,    24, 48, 240, 0x3D116618u, "fq6"},
    {CODE_PLAIN8, 32, 64, 256, 0x3F800000u, "plain8"},
};

FITQ2_HD float bits_to_f32(uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, b);
#else
    float f;
    memcpy(&f, &b, sizeof(float));
    return f;
#endif
}

FITQ2_HD int code_index_from_id(int32_t code_id) {
    switch (code_id) {
        case CODE_FQ0P5:  return 0;
        case CODE_FQ0P75: return 1;
        case CODE_FQ1:    return 2;
        case CODE_FQ1P25: return 3;
        case CODE_FQ1P5:  return 4;
        case CODE_FQ1P75: return 5;
        case CODE_FQ2:    return 6;
        case CODE_FQ2P5:  return 7;
        case CODE_FQ3:    return 8;
        case CODE_FQ3P5:  return 9;
        case CODE_FQ4:    return 10;
        case CODE_FQ4P5:  return 11;
        case CODE_FQ5:    return 12;
        case CODE_FQ5P5:  return 13;
        case CODE_FQ6:    return 14;
        case CODE_PLAIN8: return 15;
        default:          return -1;
    }
}

FITQ2_HD uint32_t fshl32(uint32_t hi, uint32_t lo, int r) {
    if (r == 0) return hi;
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(lo, hi, static_cast<unsigned>(r));
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, static_cast<unsigned>(32 - r));
#else
    return (hi << r) | (lo >> (32 - r));
#endif
}

FITQ2_HD constexpr uint32_t k0_mul(int p) {
    return p == 0 ? 0xA4B0A0D3u : p == 1 ? 0x56A38BFBu : p == 2 ? 0x67BC822Du : 0xED744423u;
}
FITQ2_HD constexpr uint32_t k1_mul(int p) {
    return p == 0 ? 0xCA260199u : p == 1 ? 0xE0A3BAE7u : p == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// V=4 split-trellis family (fq1p75..fq6)
template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA>
struct SplitV4 {
    static constexpr int W_C   = 2 * KS_C;
    static constexpr int WORDS = W_C + 8 * F_BITS;

    FITQ2_MHD static uint32_t win_c(const uint32_t* w, int e) {
        const int b  = (e < 32) ? (e + (32 * W_C - 32)) : (e - 32);
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == W_C) ? 0 : (i0 + 1);
        const int r  = b & 31;
        uint32_t x   = fshl32(w[i0], w[i1], r);
        if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
        return x;
    }

    FITQ2_MHD static uint32_t fine_raw(const uint32_t* w, int t) {
        if constexpr (F_BITS == 0) {
            return 0u;
        } else if constexpr (F_BITS == 1) {
            const uint32_t wf = w[W_C + (t >> 3)];
            const int s = t & 7;
            return (wf >> s) & 0x01010101u;
        } else if constexpr (F_BITS == 2) {
            const uint32_t wf = w[W_C + (t >> 2)];
            const int s = t & 3;
            return (wf >> (2 * s)) & 0x03030303u;
        } else if constexpr (F_BITS == 3) {
            const int g = t >> 3, s = t & 7;
            const uint32_t u0 = w[W_C + 3 * g], u1 = w[W_C + 3 * g + 1], u2 = w[W_C + 3 * g + 2];
            if (s == 0) return u0 & 0x07070707u;
            if (s == 1) return (u0 >> 3) & 0x07070707u;
            if (s == 2) return u1 & 0x07070707u;
            if (s == 3) return (u1 >> 3) & 0x07070707u;
            if (s == 4) return u2 & 0x07070707u;
            if (s == 5) return (u2 >> 3) & 0x07070707u;
            if (s == 6) return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        } else {
            const uint32_t wf = w[W_C + (t >> 1)];
            return (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
        }
    }

    FITQ2_MHD static void decode_row(const uint32_t* w, int f, uint32_t (&a)[4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t      = 4 * f + i;
            const uint32_t x = win_c(w, (t + 1) * KS_C);
            const uint32_t A = x * k0_mul(t & 3);
            uint32_t c       = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            if constexpr (N_NIBBLES == 3) {
                const uint32_t B = x * k1_mul(t & 3);
                c += (B & 0x0F0F0F0Fu);
            } else if constexpr (N_NIBBLES == 4) {
                const uint32_t B = x * k1_mul(t & 3);
                c += B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
            }
            if constexpr (F_BITS == 0) {
                a[i] = (SC == 1) ? c : (SC * c);
            } else {
                const uint32_t fv = fine_raw(w, t);
                a[i] = (SC == 1) ? (c + DELTA * fv) : (SC * c + DELTA * fv);
            }
        }
    }

    FITQ2_MHD static uint32_t decode_t(const uint32_t* w, int t) {
        const uint32_t x = win_c(w, (t + 1) * KS_C);
        const uint32_t A = x * k0_mul(t & 3);
        uint32_t c       = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
        if constexpr (N_NIBBLES == 3) {
            const uint32_t B = x * k1_mul(t & 3);
            c += (B & 0x0F0F0F0Fu);
        } else if constexpr (N_NIBBLES == 4) {
            const uint32_t B = x * k1_mul(t & 3);
            c += B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        }
        if constexpr (F_BITS == 0) {
            return (SC == 1) ? c : (SC * c);
        } else {
            const uint32_t fv = fine_raw(w, t);
            return (SC == 1) ? (c + DELTA * fv) : (SC * c + DELTA * fv);
        }
    }

    FITQ2_MHD static void decode_half(const uint32_t* w, int f, int half, uint32_t& a0, uint32_t& a1) {
        const int t0 = 4 * f + (half ? 2 : 0);
        a0 = decode_t(w, t0);
        a1 = decode_t(w, t0 + 1);
    }
};

// V=8 trellis family (fq1, fq1p25, fq1p5)
template <int KS, bool Q2>
struct TrellisV8 {
    static constexpr int WORDS = KS;

    FITQ2_MHD static uint32_t win_c(const uint32_t* w, int e) {
        const int b  = (e < 32) ? (e + (32 * WORDS - 32)) : (e - 32);
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
        const int r  = b & 31;
        return fshl32(w[i0], w[i1], r);
    }

    FITQ2_MHD static void decode_row(const uint32_t* w, int f, uint32_t (&a)[4]) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            decode_half(w, f, h, a[2 * h], a[2 * h + 1]);
        }
    }

    FITQ2_MHD static void decode_half(const uint32_t* w, int f, int half, uint32_t& a0, uint32_t& a1) {
        const int t      = 2 * f + half;
        const uint32_t x = win_c(w, (t + 1) * KS);
        const uint32_t A = x * k0_mul(t & 3);
        if constexpr (Q2) {
            const uint32_t B = x * k1_mul(t & 3);
            a0 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            a1 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
        } else {
            a0 = A & 0x0F0F0F0Fu;
            a1 = (A >> 4) & 0x0F0F0F0Fu;
        }
    }
};

// V=16 trellis family (fq0p5, fq0p75)
template <int KS, bool TERN>
struct TrellisV16 {
    static constexpr int WORDS = KS / 2;

    FITQ2_MHD static uint32_t win_c(const uint32_t* w, int e) {
        const int b  = (e < 32) ? (e + (32 * WORDS - 32)) : (e - 32);
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
        const int r  = b & 31;
        return fshl32(w[i0], w[i1], r);
    }

    FITQ2_MHD static void decode_row(const uint32_t* w, int f, uint32_t (&a)[4]) {
        const uint32_t x = win_c(w, (f + 1) * KS);
        const uint32_t A = x * k0_mul(f & 3);
        const uint32_t S = TERN ? (A - ((A >> 1) & 0x55555555u)) : A;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a[q] = (S >> (2 * q)) & 0x03030303u;
        }
    }

    FITQ2_MHD static void decode_half(const uint32_t* w, int f, int half, uint32_t& a0, uint32_t& a1) {
        const uint32_t x = win_c(w, (f + 1) * KS);
        const uint32_t A = x * k0_mul(f & 3);
        const uint32_t S = TERN ? (A - ((A >> 1) & 0x55555555u)) : A;
        const int s = half ? 4 : 0;
        a0 = (S >> s) & 0x03030303u;
        a1 = (S >> (s + 2)) & 0x03030303u;
    }
};

using DecFq0p5  = TrellisV16<8, false>;
using DecFq0p75 = TrellisV16<12, true>;
using DecFq1    = TrellisV8<8, false>;
using DecFq1p25 = TrellisV8<10, true>;
using DecFq1p5  = TrellisV8<12, true>;
using DecFq1p75 = SplitV4<32, 7, 0, 2, 1, 0>;
using DecFq2    = SplitV4<32, 8, 0, 3, 1, 0>;
using DecFq2p5  = SplitV4<32, 10, 0, 3, 1, 0>;
using DecFq3    = SplitV4<32, 8, 1, 2, 1, 8>;
using DecFq3p5  = SplitV4<24, 6, 2, 2, 1, 4>;
using DecFq4    = SplitV4<32, 8, 2, 3, 1, 4>;
using DecFq4p5  = SplitV4<32, 10, 2, 3, 1, 4>;
using DecFq5    = SplitV4<32, 8, 3, 3, 4, 7>;
using DecFq5p5  = SplitV4<24, 6, 4, 3, 3, 4>;
using DecFq6    = SplitV4<32, 8, 4, 4, 3, 4>;

// Decode one output row `f` (0..15) of a 16x16 FITQ 2.0 trellis tile into four packed u32 words (16 u8 values).
FITQ2_HD void decode_row_by_id(int32_t code_id, const uint32_t* tile_words, int f, uint32_t (&a)[4]) {
    switch (code_id) {
        case CODE_FQ0P5:  DecFq0p5::decode_row(tile_words, f, a);  break;
        case CODE_FQ0P75: DecFq0p75::decode_row(tile_words, f, a); break;
        case CODE_FQ1:    DecFq1::decode_row(tile_words, f, a);    break;
        case CODE_FQ1P25: DecFq1p25::decode_row(tile_words, f, a); break;
        case CODE_FQ1P5:  DecFq1p5::decode_row(tile_words, f, a);  break;
        case CODE_FQ1P75: DecFq1p75::decode_row(tile_words, f, a); break;
        case CODE_FQ2:    DecFq2::decode_row(tile_words, f, a);    break;
        case CODE_FQ2P5:  DecFq2p5::decode_row(tile_words, f, a);  break;
        case CODE_FQ3:    DecFq3::decode_row(tile_words, f, a);    break;
        case CODE_FQ3P5:  DecFq3p5::decode_row(tile_words, f, a);  break;
        case CODE_FQ4:    DecFq4::decode_row(tile_words, f, a);    break;
        case CODE_FQ4P5:  DecFq4p5::decode_row(tile_words, f, a);  break;
        case CODE_FQ5:    DecFq5::decode_row(tile_words, f, a);    break;
        case CODE_FQ5P5:  DecFq5p5::decode_row(tile_words, f, a);  break;
        case CODE_FQ6:    DecFq6::decode_row(tile_words, f, a);    break;
        case CODE_PLAIN8:
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = tile_words[4 * f + i];
            break;
        default:
            a[0] = a[1] = a[2] = a[3] = 0u;
            break;
    }
}

// Decode one half (half=0: cols 0..7, half=1: cols 8..15) of output row `f` (0..15).
FITQ2_HD void decode_half_by_id(int32_t code_id, const uint32_t* tile_words, int f, int half,
                                uint32_t& a0, uint32_t& a1) {
    switch (code_id) {
        case CODE_FQ0P5:  DecFq0p5::decode_half(tile_words, f, half, a0, a1);  break;
        case CODE_FQ0P75: DecFq0p75::decode_half(tile_words, f, half, a0, a1); break;
        case CODE_FQ1:    DecFq1::decode_half(tile_words, f, half, a0, a1);    break;
        case CODE_FQ1P25: DecFq1p25::decode_half(tile_words, f, half, a0, a1); break;
        case CODE_FQ1P5:  DecFq1p5::decode_half(tile_words, f, half, a0, a1);  break;
        case CODE_FQ1P75: DecFq1p75::decode_half(tile_words, f, half, a0, a1); break;
        case CODE_FQ2:    DecFq2::decode_half(tile_words, f, half, a0, a1);    break;
        case CODE_FQ2P5:  DecFq2p5::decode_half(tile_words, f, half, a0, a1);  break;
        case CODE_FQ3:    DecFq3::decode_half(tile_words, f, half, a0, a1);    break;
        case CODE_FQ3P5:  DecFq3p5::decode_half(tile_words, f, half, a0, a1);  break;
        case CODE_FQ4:    DecFq4::decode_half(tile_words, f, half, a0, a1);    break;
        case CODE_FQ4P5:  DecFq4p5::decode_half(tile_words, f, half, a0, a1);  break;
        case CODE_FQ5:    DecFq5::decode_half(tile_words, f, half, a0, a1);    break;
        case CODE_FQ5P5:  DecFq5p5::decode_half(tile_words, f, half, a0, a1);  break;
        case CODE_FQ6:    DecFq6::decode_half(tile_words, f, half, a0, a1);    break;
        case CODE_PLAIN8: {
            const int o = 4 * f + (half ? 2 : 0);
            a0 = tile_words[o];
            a1 = tile_words[o + 1];
            break;
        }
        default:
            a0 = a1 = 0u;
            break;
    }
}

// Decode a full 16x16 FITQ 2.0 tile into 256 u8 values in FITQ 2.0 row-major order p = 16*n + k (n=out 0..15, k=in 0..15).
FITQ2_HD void decode_tile_u8(int32_t code_id, const uint32_t* tile_words, uint8_t* out_q256) {
    for (int f = 0; f < 16; ++f) {
        uint32_t a[4];
        decode_row_by_id(code_id, tile_words, f, a);
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = a[i];
            out_q256[16 * f + 4 * i + 0] = static_cast<uint8_t>(v & 0xFFu);
            out_q256[16 * f + 4 * i + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            out_q256[16 * f + 4 * i + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            out_q256[16 * f + 4 * i + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        }
    }
}

// Normalized 128-wide Sylvester Walsh-Hadamard transform in-place (scale = 1 / sqrt(128) = 0.08838834764831845f).
FITQ2_HD void hadamard128_f32(float* x) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                const float u = x[j];
                const float v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831844655f;
    for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

}  // namespace fitq2
