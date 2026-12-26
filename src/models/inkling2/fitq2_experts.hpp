#pragma once
#include <cstdint>
#include <cstddef>

namespace basalt::models::inkling2::fitq2_exp {

/// Byte size of one gated FITQ 2.0 expert blob (gate[E->F] + up[E->F] + down[F->E] + vectors).
uint64_t gated_blob_bytes(int gu_type, int d_type, int64_t E, int64_t F) noexcept;
uint64_t gated_down_off(int gu_type, int d_type, int64_t E, int64_t F) noexcept;

/// Ensure persistent per-device scratch for decode/prefill (CUDA-graph-safe if called before graph capture).
void ensure_scratch(int64_t cap_entries, int64_t E, int64_t F, int64_t max_experts = 128);

/// CUDA-graph-safe grouped gated MoE decode: writes y[ent_dst[s]][E] for s in active groups.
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
    void* stream);

/// Grouped gated MoE prefill: runs over experts base + g*stride for g in [0, n), writing y[ent_dst[s]][E].
void prompt_grouped(
    int gu_type, int d_type, int64_t E, int64_t F,
    float gate_softcap, float up_softcap,
    const uint8_t* experts_base, uint64_t expert_stride, int n_experts,
    const int32_t* bounds, const int32_t* ent_tok, const int32_t* ent_dst,
    int64_t pairs, const float* x, float* y,
    void* stream);

}  // namespace basalt::models::inkling2::fitq2_exp
