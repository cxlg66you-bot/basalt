#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    const int64_t l = v.layer();
    // DSpine2's GDN reader needs the last three mixer inputs of layers 34 and 38, including prompt rows the
    // first decode window never sees. Slot position % 3; the next decode window continues the same ring.
    if (owner.ds_gdn_bnd_ != nullptr && m.mixed_h != nullptr && (l == 34 || l == 38)) {
        const int plane = l == 34 ? 0 : 1;
        const int64_t nkeep = std::min<int64_t>(3, T);
        for (int64_t t = T - nkeep; t < T; ++t) {
            const int64_t pos = p0 + t;
            const int ring = (int) (((pos % 3) + 3) % 3);
            cudaMemcpyAsync(owner.ds_gdn_bnd_ + ((size_t) plane * 3 + ring) * 2048, m.mixed_h + (size_t) t * N,
                            2048 * 2, cudaMemcpyDeviceToDevice, cs);
        }
        if (l == 38 && owner.ds_gdn_last_pos_ != nullptr && owner.ds_gdn_filled_ != nullptr) {
            // the ring's valid tail: contiguous positions ending at last_pos, at most 3 (a chunk that does not follow
            // what the ring held starts the tail over at this chunk's last rows)
            const int64_t old_last = *owner.ds_gdn_last_pos_;
            const int old_fill = *owner.ds_gdn_filled_;
            if (old_fill > 0 && p0 >= old_last - 2 && p0 <= old_last + 1) {
                const int64_t start = old_last - old_fill + 1 < p0 ? old_last - old_fill + 1 : p0;
                const int64_t last = p0 + T - 1 > old_last ? p0 + T - 1 : old_last;
                *owner.ds_gdn_filled_ = (int) std::min<int64_t>(3, last - start + 1);
                *owner.ds_gdn_last_pos_ = last;
            } else {
                *owner.ds_gdn_filled_ = (int) nkeep;
                *owner.ds_gdn_last_pos_ = p0 + T - 1;
            }
        }
    }
    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native Q6_K blocks, the FP16 product's)
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    using basalt::models::qwen4exp::Proj;
    adapt(l, {{Proj::Qkv, m.qkv, C}, {Proj::Z, m.z, ZV}}, m.mixed_h);
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    adapt(l, {{Proj::Alpha, m.ab, 2 * HV}, {Proj::Beta, m.ab + HV, 2 * HV}}, m.mixed_h, true);
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    if (!g.native_dense) {
        // the norm writes ssm_out's int8 activations into the bound plane; under TP each token's scale is the full
        // row's (both ranks' heads), and the product's FP32 partial goes to the all-reduce
        void* plane = m.gemm.i8_plane();
        basalt::kernels::GdnRowAmaxHook hook;
        if (m.tp_sync != nullptr) {
            hook.buf = m.tp_amax;
            hook.rank = m.tp_sync->rank;
            hook.user = (void*) m.tp_sync;
            hook.exchange = tp_amax_exchange;
            basalt::kernels::gdn_row_amax_hook(&hook);
        }
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, (int8_t*) plane,
                            i8::plane_scales(plane, T, K), adapted(l, Proj::Out) ? m.yn : nullptr);
        if (m.tp_sync != nullptr) basalt::kernels::gdn_row_amax_hook(nullptr);
        if (!defer_output(wo) && !dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
    } else {
        // native GGUF blocks: the norm's BF16 rows as the FP16 rows of the dequantized product
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, nullptr, nullptr, m.yn);
        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
    }
    adapt(l, {{Proj::Out, m.bo, N}}, m.yn);
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
