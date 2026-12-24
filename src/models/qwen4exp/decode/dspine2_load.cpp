// src/models/qwen4exp/decode/dspine2_load.cpp - the DSpine2 drafter's byte plan and load (CUDA); the config parser is
// dspine2_config.cpp.
#include "basalt/models/qwen4exp/decode/dspine2.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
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

// Resolves every tensor the runtime reads from the validated table: the pointers point into `w` (the section's bytes
// on the device), each at the offset meta.dspine2.tensors records.
void resolve_weights(const std::map<std::string, Json>& tens, uint8_t* w, Weights& t) {
    const auto byte = [&](const std::string& name) -> uint8_t* {
        const auto it = tens.find(name);
        return w + (it == tens.end() ? 0 : it->second.get("offset")->u);
    };
    const auto b = [&](const std::string& name) -> const uint16_t* { return (const uint16_t*) byte(name); };
    const auto f = [&](const std::string& name) -> const float* { return (const float*) byte(name); };
    t.norm = b("norm.weight");
    t.context_norm = b("context_norm.weight");
    t.context_proj = b("context_proj.weight");
    t.layer_fusion = f("layer_fusion_weights");
    t.aux_down = b("aux_fusion.down.weight");
    t.aux_up = b("aux_fusion.up.weight");
    for (int i = 0; i < kLayers; ++i)
        t.aux_norms[i] = b("aux_fusion.norms." + std::to_string(i) + ".weight");
    t.slot_init_down = b("slot_init.down.weight");
    t.slot_init_enorm = b("slot_init.enorm.weight");
    t.slot_init_hnorm = b("slot_init.hnorm.weight");
    t.slot_init_embed = b("slot_init.slot_embed");
    t.slot_init_up = b("slot_init.up");
    t.mtp_eh = b("mtp_slot0.eh_proj.weight");
    t.mtp_enorm = b("mtp_slot0.enorm.weight");
    t.mtp_hnorm = b("mtp_slot0.hnorm.weight");
    t.mtp_gate = b("mtp_slot0.gate");
    t.tail_down = b("tail_corrector.down_proj.weight");
    t.tail_up = b("tail_corrector.up_proj.weight");
    t.tail_gate = b("tail_corrector.gate_proj.weight");
    t.tail_embed_norm = b("tail_corrector.embed_norm.weight");
    t.tail_h_norm = b("tail_corrector.h_norm.weight");
    t.tail_lm_norm = b("tail_corrector.lm_norm.weight");
    t.tail_pfx_k = b("tail_corrector.pfx_k.weight");
    t.tail_pfx_q = b("tail_corrector.pfx_q.weight");
    t.tail_pfx_v = b("tail_corrector.pfx_v.weight");
    t.tail_pfx_o = b("tail_corrector.pfx_o.weight");
    t.tail_pfx_norm = b("tail_corrector.pfx_norm.weight");
    t.core_ids = (const int64_t*) byte("bridge.core_ids");
    t.cluster_token_ids = (const int32_t*) byte("bridge.cluster_token_ids");
    t.cluster_valid_mask = byte("bridge.cluster_valid_mask");
    t.cluster_is_novel = byte("bridge.cluster_is_novel");
    t.centroids_unit = b("bridge.centroids_unit");
    t.centroids_raw = b("bridge.centroids_raw");
    t.gate_e = b("bridge.gate_e.weight");
    t.gate_q = b("bridge.gate_q.weight");
    t.gate_biases = f("bridge.gate_biases");
    t.rec_gate_biases = f("bridge.rec_gate_biases");
    t.raw_inv_temp = f("bridge.raw_inv_temp");
    t.read_res_scales = f("bridge.read_res_scales");
    t.steer_scales = f("bridge.steer_scales");
    t.write_scales = f("bridge.write_scales");
    t.adj_v = b("bridge.adj_v.weight");
    t.innov_down = b("bridge.innov_down.weight");
    t.innov_norm = b("bridge.innov_norm.weight");
    t.innov_up = b("bridge.innov_up.weight");
    t.pfx_k = b("bridge.pfx_k.weight");
    t.pfx_q = b("bridge.pfx_q.weight");
    t.pfx_v = b("bridge.pfx_v.weight");
    t.spine_norm = b("bridge.spine_norm.weight");
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        LayerWeights& L = t.layers[l];
        L.in_norm = b(p + "input_layernorm.weight");
        L.post_norm = b(p + "post_attention_layernorm.weight");
        L.mlp_gate = b(p + "mlp.gate_proj.weight");
        L.mlp_up = b(p + "mlp.up_proj.weight");
        L.mlp_down = b(p + "mlp.down_proj.weight");
        L.attn_conv_base = b(p + "attn_conv.base_kernel");
        L.attn_conv_proj = b(p + "attn_conv.kernel_projection.weight");
        L.mlp_conv_base = b(p + "mlp_conv.base_kernel");
        L.mlp_conv_proj = b(p + "mlp_conv.kernel_projection.weight");
        L.ctx_inject_gate = b(p + "ctx_inject_gate");
        L.ctx_inject_proj = b(p + "ctx_inject_proj.weight");
        L.qsa_q_proj = b(p + "qsa_reader.q_proj.weight");
        L.qsa_k_proj = b(p + "qsa_reader.k_proj.weight");
        L.qsa_v_proj = b(p + "qsa_reader.v_proj.weight");
        L.qsa_o_proj = b(p + "qsa_reader.o_proj.weight");
        L.qsa_q_norm = b(p + "qsa_reader.q_norm.weight");
        L.qsa_k_norm = b(p + "qsa_reader.k_norm.weight");
        L.qsa_o_adapt_down = b(p + "qsa_reader.o_adapt_down.weight");
        L.qsa_o_adapt_up = b(p + "qsa_reader.o_adapt_up.weight");
        L.qsa_q_scale = b(p + "qsa_reader.q_scale");
        L.qsa_sink_logits = f(p + "qsa_reader.sink_logits");
        if (l >= 2) {
            L.gate_base_scale = f(p + "clsm_gate.base_scale");
            L.gate_up = b(p + "clsm_gate.gate_up.weight");
            L.gate_h_down = b(p + "clsm_gate.h_down.weight");
            L.gate_s_down_bias = f(p + "clsm_gate.s_down.bias");
            L.gate_s_down = f(p + "clsm_gate.s_down.weight");
            L.gdn_conv_q = b(p + "gdn_reader.conv_q_weight");
            L.gdn_in_proj_z = b(p + "gdn_reader.in_proj_z.weight");
            L.gdn_norm = b(p + "gdn_reader.norm.weight");
            L.gdn_out_proj = b(p + "gdn_reader.out_proj.weight");
            L.gdn_q_proj = b(p + "gdn_reader.q_proj.weight");
        }
        if (l >= 3) {
            L.gdn_A_log = f(p + "gdn_reader.A_log");
            L.gdn_conv_kv = b(p + "gdn_reader.conv_kv_weight");
            L.gdn_dt_bias = f(p + "gdn_reader.dt_bias");
            L.gdn_in_proj_a = b(p + "gdn_reader.in_proj_a.weight");
            L.gdn_in_proj_b = b(p + "gdn_reader.in_proj_b.weight");
            L.gdn_kv_proj = b(p + "gdn_reader.kv_proj.weight");
        }
    }
    for (int h = 0; h < 4; ++h) {
        const std::string i = std::to_string(h) + ".";
        HopWeights& H = t.hops[h];
        H.read_norm = b("bridge.read_norms." + i + "weight");
        H.read_gate = b("bridge.read_gate." + i + "weight");
        H.read_down = b("bridge.read_down." + i + "weight");
        H.read_up = b("bridge.read_up." + i + "weight");
        H.cluster_router = b("bridge.cluster_routers." + i + "weight");
        H.ctx_mod = b("bridge.ctx_mods." + i + "weight");
        H.emb_norm = b("bridge.emb_norms." + i + "weight");
        H.state_norm = b("bridge.state_norms." + i + "weight");
        H.steer_e_proj = b("bridge.steer_e_projs." + i + "weight");
        H.steer_out_proj = b("bridge.steer_out_projs." + i + "weight");
        H.write_proj = b("bridge.write_projs." + i + "weight");
    }
}

}  // namespace

uint64_t Dspine2Drafter::plan_bytes(const Dspine2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                                    uint64_t section_bytes, uint64_t head_bytes) {
    using namespace dspine2;
    (void) g;
    (void) window_rows;
    (void) head_bytes;
    // The weights are the whole section on the device.  The runtime's scratch (the block's activations, the QSP
    // state and the tail walk) grows with the batch slots; the fixed part is the five layers' projections' tiles.
    const uint64_t slots = (uint64_t) std::min(std::max(sessions, 1), kMaxSessions);
    return section_bytes + (96ull << 20) + slots * ((uint64_t) c.block * (64ull << 10) + (1ull << 20));
}

uint64_t Dspine2Drafter::bind_bytes(const Dspine2Config& c, const FileRange& vocab, int64_t n_embd, int sessions,
                                    const NativeHead::Form& head, int64_t n_vocab) {
    (void) c;
    (void) vocab;
    (void) n_embd;
    (void) sessions;
    (void) head;
    (void) n_vocab;
    // The target's head and embedding are bound in place (the drafter reads them through NativeHead / NativeEmbed):
    // the binding allocates nothing yet; the QSP bridge's core rows are gathered into the scratch plan_bytes reserves.
    return 0;
}

Dspine2Drafter::~Dspine2Drafter() {
    for (void* p : allocs_) cudaFree(p);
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
    std::vector<uint8_t> host((size_t) section.bytes);
    if (!read_range_at(section, 0, host.data(), section.bytes, err)) return false;
    if (!check_all_tensors(tens->members, section.bytes, &host, err)) return false;
    bool ok = true;
    w_ = (uint8_t*) core::device_take(allocs_, (size_t) section.bytes, ok);
    if (!ok || w_ == nullptr ||
        cudaMemcpy(w_, host.data(), (size_t) section.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (err.empty()) err = "dspine2: the weights do not fit on the device";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dspine2: load failed on the device"; return false; }
    resolve_weights(tens->members, w_, wts_);
    (void) sessions;
    (void) window_rows;
    loaded_ = true;
    basalt::log::info("basalt dspine2", "DSpine2 drafter loaded: %d layers, block %d, %d proposals, %.1f MiB in the section",
                      c_.layers, c_.block, c_.proposals, (double) section.bytes / 1048576.0);
    return true;
}

bool Dspine2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (!loaded_) { err = "dspine2: the drafter is not loaded"; return false; }
    if (head == nullptr || !head->loaded() || (head->i8p() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dspine2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (n_vocab != c_.vocab) { err = "dspine2: the target's vocabulary is not the drafter's"; return false; }
    if (native_embed() == nullptr) { err = "dspine2: the target's embedding is not the native table"; return false; }
    return true;
}

}  // namespace basalt::core
