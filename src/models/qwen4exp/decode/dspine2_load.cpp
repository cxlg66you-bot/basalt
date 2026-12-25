// src/models/qwen4exp/decode/dspine2_load.cpp - the DSpine2 drafter's byte plan and load (CUDA); the config parser is
// dspine2_config.cpp.
#include "basalt/models/qwen4exp/decode/dspine2.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

using namespace dspine2;

constexpr int kMaxSessions = 64;

// One tensor of the section: its dtype, exact shape and span are checked against what the engine reads.
struct TensorCheck {
    const std::map<std::string, Json>* tens = nullptr;
    uint64_t section_bytes = 0;
    const std::vector<uint8_t>* host = nullptr;   // null: only the table is checked
    std::string err;

    static int dtype_size(const std::string& t) {
        if (t == "BF16") return 2;
        if (t == "F32" || t == "I32") return 4;
        if (t == "I64") return 8;
        if (t == "BOOL") return 1;
        return 0;
    }

    bool operator()(const std::string& name, const char* dtype, std::initializer_list<int64_t> shape) {
        const auto it = tens->find(name);
        if (it == tens->end()) { err = "dspine2: the pack lacks the tensor " + name; return false; }
        const Json& t = it->second;
        const Json* dt = t.get("dtype");
        const Json* sh = t.get("shape");
        const Json* of = t.get("offset");
        const Json* by = t.get("bytes");
        if (dt == nullptr || !dt->is_string() || dt->s != dtype) {
            err = "dspine2: tensor " + name + " is not " + dtype;
            return false;
        }
        if (sh == nullptr || !sh->is_array() || sh->count != shape.size() || sh->items.size() != shape.size()) {
            err = "dspine2: tensor " + name + " has the wrong rank";
            return false;
        }
        size_t i = 0;
        uint64_t elems = 1;
        for (int64_t d : shape) {
            const Json& x = sh->items[i++];
            if (x.type != Json::Type::Int || x.neg || (int64_t) x.u != d) {
                err = "dspine2: tensor " + name + " has the wrong shape";
                return false;
            }
            elems *= (uint64_t) d;
        }
        const uint64_t bytes = elems * (uint64_t) dtype_size(dtype);
        if (of == nullptr || of->type != Json::Type::Int || of->neg || by == nullptr || by->type != Json::Type::Int ||
            by->neg || by->u != bytes) {
            err = "dspine2: tensor " + name + " has the wrong byte count";
            return false;
        }
        const uint64_t off = of->u;
        if (off > section_bytes || bytes > section_bytes - off) {
            err = "dspine2: tensor " + name + " lies past the section's end";
            return false;
        }
        if (host != nullptr && !host->empty() && off + bytes > host->size()) {
            err = "dspine2: tensor " + name + " lies past the bytes read";
            return false;
        }
        return true;
    }
};

// Every tensor the runtime reads, with the dtype and exact shape the checkpoint has (tools/convert/dspine2_attach.py's
// table): the parser refuses a section whose table differs before a byte lands on the device.
bool check_all_tensors(const std::map<std::string, Json>& tens, uint64_t section_bytes, const std::vector<uint8_t>* host,
                       std::string& err) {
    TensorCheck t{&tens, section_bytes, host, {}};
    const auto chk = [&](const std::string& name, const char* dtype, std::initializer_list<int64_t> shape) {
        return t.err.empty() && t(name, dtype, shape);
    };
    const int64_t H = kHidden, T = kLayers;
    bool ok = true;
    ok = ok && chk("norm.weight", "BF16", {H});
    ok = ok && chk("context_norm.weight", "BF16", {H});
    ok = ok && chk("context_proj.weight", "BF16", {H, H * 6});
    ok = ok && chk("layer_fusion_weights", "F32", {kLayers, 6});
    ok = ok && chk("aux_fusion.down.weight", "BF16", {kAuxRank, H * T});
    ok = ok && chk("aux_fusion.up.weight", "BF16", {H, kAuxRank});
    for (int i = 0; i < T; ++i)
        ok = ok && chk("aux_fusion.norms." + std::to_string(i) + ".weight", "BF16", {H});
    ok = ok && chk("slot_init.down.weight", "BF16", {6 * kCtxRank, 2 * H});
    ok = ok && chk("slot_init.enorm.weight", "BF16", {H});
    ok = ok && chk("slot_init.hnorm.weight", "BF16", {H});
    ok = ok && chk("slot_init.slot_embed", "BF16", {6, H});
    ok = ok && chk("slot_init.up", "BF16", {6, kCtxRank, H});
    ok = ok && chk("mtp_slot0.eh_proj.weight", "BF16", {H, 2 * H});
    ok = ok && chk("mtp_slot0.enorm.weight", "BF16", {H});
    ok = ok && chk("mtp_slot0.hnorm.weight", "BF16", {H});
    ok = ok && chk("mtp_slot0.gate", "BF16", {H});
    ok = ok && chk("tail_corrector.down_proj.weight", "BF16", {H, H});
    ok = ok && chk("tail_corrector.up_proj.weight", "BF16", {H, kFf});
    ok = ok && chk("tail_corrector.gate_proj.weight", "BF16", {H, kFf});
    ok = ok && chk("tail_corrector.embed_norm.weight", "BF16", {H});
    ok = ok && chk("tail_corrector.h_norm.weight", "BF16", {H});
    ok = ok && chk("tail_corrector.lm_norm.weight", "BF16", {H});
    ok = ok && chk("tail_corrector.pfx_k.weight", "BF16", {H, H});
    ok = ok && chk("tail_corrector.pfx_o.weight", "BF16", {H, H});
    ok = ok && chk("tail_corrector.pfx_q.weight", "BF16", {H, H});
    ok = ok && chk("tail_corrector.pfx_v.weight", "BF16", {H, H});
    ok = ok && chk("tail_corrector.pfx_norm.weight", "BF16", {H});
    // the QSP bridge's shared tensors
    ok = ok && chk("bridge.core_ids", "I64", {kQspCoreK});
    ok = ok && chk("bridge.cluster_token_ids", "I32", {kQspClusters, kQspCap});
    ok = ok && chk("bridge.cluster_valid_mask", "BOOL", {kQspClusters, kQspCap});
    ok = ok && chk("bridge.cluster_is_novel", "BOOL", {kQspClusters, kQspCap});
    ok = ok && chk("bridge.centroids_unit", "BF16", {kQspClusters, H});
    ok = ok && chk("bridge.centroids_raw", "BF16", {kQspClusters, H});
    ok = ok && chk("bridge.gate_e.weight", "BF16", {kQspSpine, H});
    ok = ok && chk("bridge.gate_q.weight", "BF16", {kQspSpine, H});
    ok = ok && chk("bridge.gate_biases", "F32", {4, kQspSpine});
    ok = ok && chk("bridge.rec_gate_biases", "F32", {3, kQspSpine});
    ok = ok && chk("bridge.raw_inv_temp", "F32", {4});
    ok = ok && chk("bridge.read_res_scales", "F32", {4});
    ok = ok && chk("bridge.steer_scales", "F32", {4});
    ok = ok && chk("bridge.write_scales", "F32", {4});
    ok = ok && chk("bridge.adj_v.weight", "BF16", {kQspSpine, H});
    ok = ok && chk("bridge.innov_down.weight", "BF16", {kQspTranslator, 5 * kQspSpine});
    ok = ok && chk("bridge.innov_norm.weight", "BF16", {H});
    ok = ok && chk("bridge.innov_up.weight", "BF16", {H, kQspTranslator});
    ok = ok && chk("bridge.pfx_k.weight", "BF16", {kQspSpine, H});
    ok = ok && chk("bridge.pfx_q.weight", "BF16", {kQspSpine, H});
    ok = ok && chk("bridge.pfx_v.weight", "BF16", {kQspSpine, H});
    ok = ok && chk("bridge.spine_norm.weight", "BF16", {kQspSpine});
    for (int h = 0; h < 4; ++h) {
        const std::string p = "bridge.";
        const std::string i = std::to_string(h) + ".";
        ok = ok && chk(p + "cluster_routers." + i + "weight", "BF16", {kQspClusters, H});
        ok = ok && chk(p + "ctx_mods." + i + "weight", "BF16", {kQspSpine, H});
        ok = ok && chk(p + "emb_norms." + i + "weight", "BF16", {H});
        ok = ok && chk(p + "read_norms." + i + "weight", "BF16", {H});
        ok = ok && chk(p + "state_norms." + i + "weight", "BF16", {H});
        ok = ok && chk(p + "read_down." + i + "weight", "BF16", {kQspTranslator, H});
        ok = ok && chk(p + "read_gate." + i + "weight", "BF16", {kQspTranslator, H});
        ok = ok && chk(p + "read_up." + i + "weight", "BF16", {H, kQspTranslator});
        ok = ok && chk(p + "steer_e_projs." + i + "weight", "BF16", {kQspSpine, H});
        ok = ok && chk(p + "steer_out_projs." + i + "weight", "BF16", {H, 2 * kQspSpine});
        ok = ok && chk(p + "write_projs." + i + "weight", "BF16", {H, kQspSpine});
    }
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        ok = ok && chk(p + "input_layernorm.weight", "BF16", {H});
        ok = ok && chk(p + "post_attention_layernorm.weight", "BF16", {H});
        ok = ok && chk(p + "mlp.gate_proj.weight", "BF16", {kFf, H});
        ok = ok && chk(p + "mlp.up_proj.weight", "BF16", {kFf, H});
        ok = ok && chk(p + "mlp.down_proj.weight", "BF16", {H, kFf});
        ok = ok && chk(p + "attn_conv.base_kernel", "BF16", {kConvKernel, kConvKernel, H});
        ok = ok && chk(p + "attn_conv.kernel_projection.weight", "BF16", {512, H});
        ok = ok && chk(p + "mlp_conv.base_kernel", "BF16", {kConvKernel, kConvKernel, H});
        ok = ok && chk(p + "mlp_conv.kernel_projection.weight", "BF16", {512, H});
        ok = ok && chk(p + "ctx_inject_gate", "BF16", {H});
        ok = ok && chk(p + "ctx_inject_proj.weight", "BF16", {H, H});
        ok = ok && chk(p + "qsa_reader.q_proj.weight", "BF16", {8192, H});
        ok = ok && chk(p + "qsa_reader.k_proj.weight", "BF16", {512, H});
        ok = ok && chk(p + "qsa_reader.v_proj.weight", "BF16", {512, H});
        ok = ok && chk(p + "qsa_reader.o_proj.weight", "BF16", {H, kHeads * kHeadDim});
        ok = ok && chk(p + "qsa_reader.q_norm.weight", "BF16", {kHeadDim});
        ok = ok && chk(p + "qsa_reader.k_norm.weight", "BF16", {kHeadDim});
        ok = ok && chk(p + "qsa_reader.o_adapt_down.weight", "BF16", {kHeadDim, H});
        ok = ok && chk(p + "qsa_reader.o_adapt_up.weight", "BF16", {H, kHeadDim});
        ok = ok && chk(p + "qsa_reader.q_scale", "BF16", {kHeads, kHeadDim});
        ok = ok && chk(p + "qsa_reader.sink_logits", "F32", {kHeads});
    }
    // the CLSM GDN reader: layers 2 (readonly), 3 and 4 (inblock_wy)
    for (int l : {2, 3, 4}) {
        const std::string p = "layers." + std::to_string(l) + ".";
        ok = ok && chk(p + "clsm_gate.base_scale", "F32", {H});
        ok = ok && chk(p + "clsm_gate.gate_up.weight", "BF16", {H, 128});
        ok = ok && chk(p + "clsm_gate.h_down.weight", "BF16", {128, H});
        ok = ok && chk(p + "clsm_gate.s_down.bias", "F32", {128});
        ok = ok && chk(p + "clsm_gate.s_down.weight", "F32", {128, 32});
        ok = ok && chk(p + "gdn_reader.conv_q_weight", "BF16", {H, 4});
        ok = ok && chk(p + "gdn_reader.in_proj_z.weight", "BF16", {2 * H, H});
        ok = ok && chk(p + "gdn_reader.norm.weight", "BF16", {128});
        ok = ok && chk(p + "gdn_reader.out_proj.weight", "BF16", {H, 2 * H});
        ok = ok && chk(p + "gdn_reader.q_proj.weight", "BF16", {H, H});
    }
    for (int l : {3, 4}) {
        const std::string p = "layers." + std::to_string(l) + ".";
        ok = ok && chk(p + "gdn_reader.A_log", "F32", {32});
        ok = ok && chk(p + "gdn_reader.conv_kv_weight", "BF16", {3 * H, 4});
        ok = ok && chk(p + "gdn_reader.dt_bias", "F32", {32});
        ok = ok && chk(p + "gdn_reader.in_proj_a.weight", "BF16", {32, H});
        ok = ok && chk(p + "gdn_reader.in_proj_b.weight", "BF16", {32, H});
        ok = ok && chk(p + "gdn_reader.kv_proj.weight", "BF16", {3 * H, H});
    }
    if (!t.err.empty()) { err = t.err; return false; }
    return ok;
}

// Packs the validated BF16 section into kNativeI8Row (int8 codes [out][in] + float row_scales [out], aligned to
// 256 bytes) for every linear weight with k % 256 == 0, pre-concatenating w_ena/w_hna/gdn_ab and transposing
// slot_init.up so bind() duplicates nothing and drops unread tensors (centroids, cluster_valid_mask).
float bf16_to_f32_h(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void quant_rows_i8(const uint16_t* src, int64_t out_r, int64_t in_c, int8_t* codes, float* scales) {
    for (int64_t r = 0; r < out_r; ++r) {
        const uint16_t* row = src + r * in_c;
        float amax = 0.0f;
        for (int64_t c = 0; c < in_c; ++c) amax = std::fmax(amax, std::fabs(bf16_to_f32_h(row[c])));
        const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        scales[r] = sc;
        int8_t* q = codes + r * in_c;
        for (int64_t c = 0; c < in_c; ++c) {
            const float v = std::nearbyint(bf16_to_f32_h(row[c]) * inv);
            q[c] = (int8_t) (v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v);
        }
    }
}

struct PackedOffsets {
    size_t norm = 0, context_norm = 0, context_proj = 0, layer_fusion = 0;
    size_t aux_down = 0, aux_up = 0, aux_norms[5] = {};
    size_t slot_init_down = 0, slot_init_enorm = 0, slot_init_hnorm = 0, slot_init_embed = 0, slot_init_up_t[6] = {};
    size_t mtp_eh = 0, mtp_enorm = 0, mtp_hnorm = 0, mtp_gate = 0;
    size_t tail_down = 0, tail_up = 0, tail_gate = 0;
    size_t tail_embed_norm = 0, tail_h_norm = 0, tail_lm_norm = 0;
    size_t tail_pfx_k = 0, tail_pfx_q = 0, tail_pfx_v = 0, tail_pfx_o = 0, tail_pfx_norm = 0;
    size_t core_ids = 0, cluster_token_ids = 0, cluster_is_novel = 0;
    size_t gate_biases = 0, rec_gate_biases = 0, raw_inv_temp = 0, read_res_scales = 0, steer_scales = 0, write_scales = 0;
    size_t innov_down = 0, innov_norm = 0, innov_up = 0, spine_norm = 0;
    struct LayerOff {
        size_t in_norm = 0, post_norm = 0, mlp_gate = 0, mlp_up = 0, mlp_down = 0;
        size_t attn_conv_base = 0, attn_conv_proj = 0, mlp_conv_base = 0, mlp_conv_proj = 0;
        size_t ctx_inject_gate = 0, ctx_inject_proj = 0;
        size_t qsa_q_proj = 0, qsa_k_proj = 0, qsa_v_proj = 0, qsa_o_proj = 0;
        size_t qsa_q_norm = 0, qsa_k_norm = 0, qsa_o_adapt_down = 0, qsa_o_adapt_up = 0;
        size_t qsa_q_scale = 0, qsa_sink_logits = 0;
        size_t gate_base_scale = 0, gate_up = 0, gate_h_down = 0, gate_s_down_bias = 0, gate_s_down = 0;
        size_t gdn_conv_q = 0, gdn_in_proj_z = 0, gdn_norm = 0, gdn_out_proj = 0, gdn_q_proj = 0;
        size_t gdn_A_log = 0, gdn_conv_kv = 0, gdn_dt_bias = 0, gdn_ab = 0, gdn_k_proj = 0, gdn_v_proj = 0;
    } layers[kLayers];
    struct HopOff {
        size_t read_norm = 0, read_gate = 0, read_down = 0, read_up = 0, cluster_router = 0;
        size_t w_ena = 0, w_hna = 0, emb_norm = 0, state_norm = 0, steer_out_proj = 0, write_proj = 0;
    } hops[4];
};

PackedOffsets pack_weights(const std::map<std::string, Json>& tens, const std::vector<uint8_t>& host,
                           std::vector<uint8_t>& out) {
    out.clear();
    out.reserve((host.size() / 2) + (64ull << 20));
    auto align_push = [&](size_t bytes) -> size_t {
        const size_t off = (out.size() + 255) & ~(size_t) 255;
        out.resize(off + bytes);
        return off;
    };
    auto span_ptr = [&](const std::string& name) -> const uint8_t* {
        return host.data() + tens.at(name).get("offset")->u;
    };
    auto raw = [&](const std::string& name) -> size_t {
        const Json& t = tens.at(name);
        const size_t bytes = (size_t) t.get("bytes")->u;
        const size_t off = align_push(bytes);
        std::memcpy(out.data() + off, host.data() + t.get("offset")->u, bytes);
        return off;
    };
    auto i8_from = [&](const uint16_t* src, int64_t out_r, int64_t in_c) -> size_t {
        const size_t cbytes = (size_t) out_r * (size_t) in_c;
        const size_t off = align_push(cbytes + (size_t) out_r * 4);
        quant_rows_i8(src, out_r, in_c, (int8_t*) (out.data() + off), (float*) (out.data() + off + cbytes));
        return off;
    };
    auto i8 = [&](const std::string& name, int64_t out_r, int64_t in_c) -> size_t {
        return i8_from((const uint16_t*) span_ptr(name), out_r, in_c);
    };
    auto i8_concat = [&](std::initializer_list<std::pair<const uint16_t*, int64_t>> parts, int64_t in_c) -> size_t {
        int64_t tot_r = 0;
        for (const auto& p : parts) tot_r += p.second;
        const size_t cbytes = (size_t) tot_r * (size_t) in_c;
        const size_t off = align_push(cbytes + (size_t) tot_r * 4);
        int64_t r0 = 0;
        for (const auto& p : parts) {
            quant_rows_i8(p.first, p.second, in_c, (int8_t*) (out.data() + off) + r0 * in_c,
                          (float*) (out.data() + off + cbytes) + r0);
            r0 += p.second;
        }
        return off;
    };
    const int64_t H = kHidden;
    PackedOffsets p{};
    p.norm = raw("norm.weight");
    p.context_norm = raw("context_norm.weight");
    p.context_proj = i8("context_proj.weight", H, H * 6);
    p.layer_fusion = raw("layer_fusion_weights");
    p.aux_down = i8("aux_fusion.down.weight", kAuxRank, H * kLayers);
    p.aux_up = i8("aux_fusion.up.weight", H, kAuxRank);
    for (int i = 0; i < kLayers; ++i)
        p.aux_norms[i] = raw("aux_fusion.norms." + std::to_string(i) + ".weight");
    p.slot_init_down = i8("slot_init.down.weight", 6 * kCtxRank, 2 * H);
    p.slot_init_enorm = raw("slot_init.enorm.weight");
    p.slot_init_hnorm = raw("slot_init.hnorm.weight");
    p.slot_init_embed = raw("slot_init.slot_embed");
    {
        const uint16_t* su = (const uint16_t*) span_ptr("slot_init.up");
        std::vector<uint16_t> tr((size_t) H * kCtxRank);
        for (int j = 0; j < 6; ++j) {
            const uint16_t* sj = su + (size_t) j * kCtxRank * H;
            for (int64_t k = 0; k < kCtxRank; ++k)
                for (int64_t n = 0; n < H; ++n) tr[(size_t) n * kCtxRank + k] = sj[(size_t) k * H + n];
            p.slot_init_up_t[j] = i8_from(tr.data(), H, kCtxRank);
        }
    }
    p.mtp_eh = i8("mtp_slot0.eh_proj.weight", H, 2 * H);
    p.mtp_enorm = raw("mtp_slot0.enorm.weight");
    p.mtp_hnorm = raw("mtp_slot0.hnorm.weight");
    p.mtp_gate = raw("mtp_slot0.gate");
    p.tail_down = i8("tail_corrector.down_proj.weight", H, H);
    p.tail_up = i8("tail_corrector.up_proj.weight", H, kFf);
    p.tail_gate = i8("tail_corrector.gate_proj.weight", H, kFf);
    p.tail_embed_norm = raw("tail_corrector.embed_norm.weight");
    p.tail_h_norm = raw("tail_corrector.h_norm.weight");
    p.tail_lm_norm = raw("tail_corrector.lm_norm.weight");
    p.tail_pfx_k = i8("tail_corrector.pfx_k.weight", H, H);
    p.tail_pfx_q = i8("tail_corrector.pfx_q.weight", H, H);
    p.tail_pfx_v = i8("tail_corrector.pfx_v.weight", H, H);
    p.tail_pfx_o = i8("tail_corrector.pfx_o.weight", H, H);
    p.tail_pfx_norm = raw("tail_corrector.pfx_norm.weight");
    p.core_ids = raw("bridge.core_ids");
    p.cluster_token_ids = raw("bridge.cluster_token_ids");
    p.cluster_is_novel = raw("bridge.cluster_is_novel");
    p.gate_biases = raw("bridge.gate_biases");
    p.rec_gate_biases = raw("bridge.rec_gate_biases");
    p.raw_inv_temp = raw("bridge.raw_inv_temp");
    p.read_res_scales = raw("bridge.read_res_scales");
    p.steer_scales = raw("bridge.steer_scales");
    p.write_scales = raw("bridge.write_scales");
    p.innov_down = i8("bridge.innov_down.weight", kQspTranslator, 5 * kQspSpine);
    p.innov_norm = raw("bridge.innov_norm.weight");
    p.innov_up = raw("bridge.innov_up.weight");
    p.spine_norm = raw("bridge.spine_norm.weight");
    for (int l = 0; l < kLayers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        auto& L = p.layers[l];
        L.in_norm = raw(pre + "input_layernorm.weight");
        L.post_norm = raw(pre + "post_attention_layernorm.weight");
        L.mlp_gate = i8(pre + "mlp.gate_proj.weight", kFf, H);
        L.mlp_up = i8(pre + "mlp.up_proj.weight", kFf, H);
        L.mlp_down = i8(pre + "mlp.down_proj.weight", H, kFf);
        L.attn_conv_base = raw(pre + "attn_conv.base_kernel");
        L.attn_conv_proj = i8(pre + "attn_conv.kernel_projection.weight", 512, H);
        L.mlp_conv_base = raw(pre + "mlp_conv.base_kernel");
        L.mlp_conv_proj = i8(pre + "mlp_conv.kernel_projection.weight", 512, H);
        L.ctx_inject_gate = raw(pre + "ctx_inject_gate");
        L.ctx_inject_proj = i8(pre + "ctx_inject_proj.weight", H, H);
        L.qsa_q_proj = i8(pre + "qsa_reader.q_proj.weight", 8192, H);
        L.qsa_k_proj = i8(pre + "qsa_reader.k_proj.weight", 512, H);
        L.qsa_v_proj = i8(pre + "qsa_reader.v_proj.weight", 512, H);
        L.qsa_o_proj = i8(pre + "qsa_reader.o_proj.weight", H, kHeads * kHeadDim);
        L.qsa_q_norm = raw(pre + "qsa_reader.q_norm.weight");
        L.qsa_k_norm = raw(pre + "qsa_reader.k_norm.weight");
        L.qsa_o_adapt_down = i8(pre + "qsa_reader.o_adapt_down.weight", kHeadDim, H);
        L.qsa_o_adapt_up = i8(pre + "qsa_reader.o_adapt_up.weight", H, kHeadDim);
        L.qsa_q_scale = raw(pre + "qsa_reader.q_scale");
        L.qsa_sink_logits = raw(pre + "qsa_reader.sink_logits");
        if (l >= 2) {
            L.gate_base_scale = raw(pre + "clsm_gate.base_scale");
            L.gate_up = raw(pre + "clsm_gate.gate_up.weight");
            L.gate_h_down = i8(pre + "clsm_gate.h_down.weight", 128, H);
            L.gate_s_down_bias = raw(pre + "clsm_gate.s_down.bias");
            L.gate_s_down = raw(pre + "clsm_gate.s_down.weight");
            L.gdn_conv_q = raw(pre + "gdn_reader.conv_q_weight");
            L.gdn_in_proj_z = i8(pre + "gdn_reader.in_proj_z.weight", 2 * H, H);
            L.gdn_norm = raw(pre + "gdn_reader.norm.weight");
            L.gdn_out_proj = i8(pre + "gdn_reader.out_proj.weight", H, 2 * H);
            L.gdn_q_proj = i8(pre + "gdn_reader.q_proj.weight", H, H);
        }
        if (l >= 3) {
            L.gdn_A_log = raw(pre + "gdn_reader.A_log");
            L.gdn_conv_kv = raw(pre + "gdn_reader.conv_kv_weight");
            L.gdn_dt_bias = raw(pre + "gdn_reader.dt_bias");
            L.gdn_ab = i8_concat({{(const uint16_t*) span_ptr(pre + "gdn_reader.in_proj_a.weight"), 32},
                                  {(const uint16_t*) span_ptr(pre + "gdn_reader.in_proj_b.weight"), 32}},
                                 H);
            const uint16_t* kv = (const uint16_t*) span_ptr(pre + "gdn_reader.kv_proj.weight");
            L.gdn_k_proj = i8_from(kv, H, H);
            L.gdn_v_proj = i8_from(kv + (size_t) H * H, 2 * H, H);
        }
    }
    const uint16_t* pfx_k = (const uint16_t*) span_ptr("bridge.pfx_k.weight");
    const uint16_t* pfx_v = (const uint16_t*) span_ptr("bridge.pfx_v.weight");
    const uint16_t* adj_v = (const uint16_t*) span_ptr("bridge.adj_v.weight");
    const uint16_t* gate_e = (const uint16_t*) span_ptr("bridge.gate_e.weight");
    const uint16_t* pfx_q = (const uint16_t*) span_ptr("bridge.pfx_q.weight");
    const uint16_t* gate_q = (const uint16_t*) span_ptr("bridge.gate_q.weight");
    for (int h = 0; h < 4; ++h) {
        const std::string i = std::to_string(h) + ".";
        auto& Hw = p.hops[h];
        Hw.read_norm = raw("bridge.read_norms." + i + "weight");
        Hw.read_gate = i8("bridge.read_gate." + i + "weight", kQspTranslator, H);
        Hw.read_down = i8("bridge.read_down." + i + "weight", kQspTranslator, H);
        Hw.read_up = raw("bridge.read_up." + i + "weight");
        Hw.cluster_router = i8("bridge.cluster_routers." + i + "weight", kQspClusters, H);
        Hw.w_ena = i8_concat({{pfx_k, 512}, {pfx_v, 512}, {adj_v, 512}, {gate_e, 512},
                              {(const uint16_t*) span_ptr("bridge.steer_e_projs." + i + "weight"), 512}},
                             H);
        Hw.w_hna = i8_concat({{pfx_q, 512}, {gate_q, 512},
                              {(const uint16_t*) span_ptr("bridge.ctx_mods." + i + "weight"), 512}},
                             H);
        Hw.emb_norm = raw("bridge.emb_norms." + i + "weight");
        Hw.state_norm = raw("bridge.state_norms." + i + "weight");
        Hw.steer_out_proj = i8("bridge.steer_out_projs." + i + "weight", H, 2 * kQspSpine);
        Hw.write_proj = i8("bridge.write_projs." + i + "weight", H, kQspSpine);
    }
    return p;
}

void resolve_weights(const PackedOffsets& p, uint8_t* w, Weights& t) {
    const auto b = [&](size_t off) -> const uint16_t* { return (const uint16_t*) (w + off); };
    const auto f = [&](size_t off) -> const float* { return (const float*) (w + off); };
    const auto q = [&](size_t off) -> const int8_t* { return (const int8_t*) (w + off); };
    t.norm = b(p.norm);
    t.context_norm = b(p.context_norm);
    t.context_proj = q(p.context_proj);
    t.layer_fusion = f(p.layer_fusion);
    t.aux_down = q(p.aux_down);
    t.aux_up = q(p.aux_up);
    for (int i = 0; i < kLayers; ++i) t.aux_norms[i] = b(p.aux_norms[i]);
    t.slot_init_down = q(p.slot_init_down);
    t.slot_init_enorm = b(p.slot_init_enorm);
    t.slot_init_hnorm = b(p.slot_init_hnorm);
    t.slot_init_embed = b(p.slot_init_embed);
    for (int j = 0; j < 6; ++j) t.slot_init_up_t[j] = q(p.slot_init_up_t[j]);
    t.mtp_eh = q(p.mtp_eh);
    t.mtp_enorm = b(p.mtp_enorm);
    t.mtp_hnorm = b(p.mtp_hnorm);
    t.mtp_gate = b(p.mtp_gate);
    t.tail_down = q(p.tail_down);
    t.tail_up = q(p.tail_up);
    t.tail_gate = q(p.tail_gate);
    t.tail_embed_norm = b(p.tail_embed_norm);
    t.tail_h_norm = b(p.tail_h_norm);
    t.tail_lm_norm = b(p.tail_lm_norm);
    t.tail_pfx_k = q(p.tail_pfx_k);
    t.tail_pfx_q = q(p.tail_pfx_q);
    t.tail_pfx_v = q(p.tail_pfx_v);
    t.tail_pfx_o = q(p.tail_pfx_o);
    t.tail_pfx_norm = b(p.tail_pfx_norm);
    t.core_ids = (const int64_t*) (w + p.core_ids);
    t.cluster_token_ids = (const int32_t*) (w + p.cluster_token_ids);
    t.cluster_is_novel = w + p.cluster_is_novel;
    t.gate_biases = f(p.gate_biases);
    t.rec_gate_biases = f(p.rec_gate_biases);
    t.raw_inv_temp = f(p.raw_inv_temp);
    t.read_res_scales = f(p.read_res_scales);
    t.steer_scales = f(p.steer_scales);
    t.write_scales = f(p.write_scales);
    t.innov_down = q(p.innov_down);
    t.innov_norm = b(p.innov_norm);
    t.innov_up = b(p.innov_up);
    t.spine_norm = b(p.spine_norm);
    for (int l = 0; l < kLayers; ++l) {
        const auto& Lp = p.layers[l];
        LayerWeights& L = t.layers[l];
        L.in_norm = b(Lp.in_norm);
        L.post_norm = b(Lp.post_norm);
        L.mlp_gate = q(Lp.mlp_gate);
        L.mlp_up = q(Lp.mlp_up);
        L.mlp_down = q(Lp.mlp_down);
        L.attn_conv_base = b(Lp.attn_conv_base);
        L.attn_conv_proj = q(Lp.attn_conv_proj);
        L.mlp_conv_base = b(Lp.mlp_conv_base);
        L.mlp_conv_proj = q(Lp.mlp_conv_proj);
        L.ctx_inject_gate = b(Lp.ctx_inject_gate);
        L.ctx_inject_proj = q(Lp.ctx_inject_proj);
        L.qsa_q_proj = q(Lp.qsa_q_proj);
        L.qsa_k_proj = q(Lp.qsa_k_proj);
        L.qsa_v_proj = q(Lp.qsa_v_proj);
        L.qsa_o_proj = q(Lp.qsa_o_proj);
        L.qsa_q_norm = b(Lp.qsa_q_norm);
        L.qsa_k_norm = b(Lp.qsa_k_norm);
        L.qsa_o_adapt_down = q(Lp.qsa_o_adapt_down);
        L.qsa_o_adapt_up = q(Lp.qsa_o_adapt_up);
        L.qsa_q_scale = b(Lp.qsa_q_scale);
        L.qsa_sink_logits = f(Lp.qsa_sink_logits);
        if (l >= 2) {
            L.gate_base_scale = f(Lp.gate_base_scale);
            L.gate_up = b(Lp.gate_up);
            L.gate_h_down = q(Lp.gate_h_down);
            L.gate_s_down_bias = f(Lp.gate_s_down_bias);
            L.gate_s_down = f(Lp.gate_s_down);
            L.gdn_conv_q = b(Lp.gdn_conv_q);
            L.gdn_in_proj_z = q(Lp.gdn_in_proj_z);
            L.gdn_norm = b(Lp.gdn_norm);
            L.gdn_out_proj = q(Lp.gdn_out_proj);
            L.gdn_q_proj = q(Lp.gdn_q_proj);
        }
        if (l >= 3) {
            L.gdn_A_log = f(Lp.gdn_A_log);
            L.gdn_conv_kv = b(Lp.gdn_conv_kv);
            L.gdn_dt_bias = f(Lp.gdn_dt_bias);
            L.gdn_ab = q(Lp.gdn_ab);
            L.gdn_k_proj = q(Lp.gdn_k_proj);
            L.gdn_v_proj = q(Lp.gdn_v_proj);
        }
    }
    for (int h = 0; h < 4; ++h) {
        const auto& Hp = p.hops[h];
        HopWeights& Hw = t.hops[h];
        Hw.read_norm = b(Hp.read_norm);
        Hw.read_gate = q(Hp.read_gate);
        Hw.read_down = q(Hp.read_down);
        Hw.read_up = b(Hp.read_up);
        Hw.cluster_router = q(Hp.cluster_router);
        Hw.w_ena = q(Hp.w_ena);
        Hw.w_hna = q(Hp.w_hna);
        Hw.emb_norm = b(Hp.emb_norm);
        Hw.state_norm = b(Hp.state_norm);
        Hw.steer_out_proj = q(Hp.steer_out_proj);
        Hw.write_proj = q(Hp.write_proj);
    }
}

}  // namespace

uint64_t Dspine2Drafter::plan_bytes(const Dspine2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                                    uint64_t section_bytes, uint64_t head_bytes) {
    (void) c;
    (void) g;
    (void) sessions;
    (void) window_rows;
    (void) head_bytes;
    // Quantized kNativeI8Row weights (~section/2 + ~30 MiB kept/concatenated), emb_core (32 MiB) + transient
    // emb_core gather buffer (64 MiB), and the 32 MiB draft scratch.
    return (section_bytes / 2) + (192ull << 20);
}

uint64_t Dspine2Drafter::bind_bytes(const Dspine2Config& c, const FileRange& vocab, int64_t n_embd, int sessions,
                                    const NativeHead::Form& head, int64_t n_vocab) {
    (void) c;
    (void) vocab;
    (void) sessions;
    (void) head;
    // bind's own allocations come out of plan_bytes' fixed part; plus the full Q8_0 copy of the target embedding table
    // that map_full_device places in VRAM (the bridge mixes 512 dynamic rows a sender a hop, read over PCIe otherwise).
    const uint64_t row = (uint64_t) n_embd + (uint64_t) (n_embd / 32) * 2;
    return n_embd > 0 && n_vocab > 0 ? row * (uint64_t) n_vocab : 0;
}

bool Dspine2Drafter::load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g,
                          int sessions, int window_rows, std::string& err, bool mapped_shared) {
    mapped_shared_ = mapped_shared;
    Dspine2Config parsed;
    if (!Dspine2Config::from_meta(meta, g, section.bytes, parsed, err)) return false;
    c_ = parsed;
    vocab_ = vocab;
    n_embd_ = g.n_embd;
    const Json* tens = meta.get("dspine2")->get("tensors");
    // the table must list every tensor the runtime reads, each with its dtype, shape and span inside the section
    if (!check_all_tensors(tens->members, section.bytes, nullptr, err)) return false;
    std::vector<uint8_t> packed;
    PackedOffsets offs{};
    {
        std::vector<uint8_t> host((size_t) section.bytes);
        if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
        if (!check_all_tensors(tens->members, section.bytes, &host, err)) return false;
        offs = pack_weights(tens->members, host, packed);
    }
    bool ok = true;
    w_ = (uint8_t*) core::device_take(allocs_, packed.size(), ok);
    if (!ok || w_ == nullptr ||
        cudaMemcpy(w_, packed.data(), packed.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (err.empty()) err = "dspine2: the weights do not fit on the device";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dspine2: load failed on the device"; return false; }
    resolve_weights(offs, w_, wts_);
    (void) sessions;
    (void) window_rows;
    loaded_ = true;
    basalt::log::info("basalt dspine2",
                      "DSpine2 drafter loaded: %d layers, block %d, %d proposals, %.1f MiB on device (from %.1f MiB BF16)",
                      c_.layers, c_.block, c_.proposals, (double) packed.size() / 1048576.0,
                      (double) section.bytes / 1048576.0);
    return true;
}

}  // namespace basalt::core
