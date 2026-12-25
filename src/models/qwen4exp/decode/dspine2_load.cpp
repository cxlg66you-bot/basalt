// src/models/qwen4exp/decode/dspine2_load.cpp - the DSpine2 drafter's byte plan and load (CUDA); the config parser is
// dspine2_config.cpp.
#include "basalt/models/qwen4exp/decode/dspine2.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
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
namespace nvfp4p = basalt::kernels::nvfp4p;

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

// ---- NVFP4 planes (include/basalt/kernels/nvfp4_planes.hpp) from a BF16 matrix, on the host. The steps mirror
// nvfp4_planes.cu's to_planes_kernel: a global scale gs = the matrix's largest |v| / (6 * 448) (the device FP32
// multiplier kept right after the planes), per 16 values the UE4M3 scale of their largest |v| / (6 gs), codes
// v / (scale * gs) rounded to E2M1 nearest with ties to the even code, saturating.
float ue4m3_decode(unsigned b) {
    const int e = (int) ((b >> 3) & 15u), m = (int) (b & 7u);
    if (e == 0) return (float) m / 512.0f;   // 2^-6 * m / 8
    return (1.0f + (float) m * 0.125f) * std::ldexp(1.0f, e - 7);
}

unsigned ue4m3_encode(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 448.0f) return 0x7eu;   // satfinite: the largest finite E4M3 (0x7f is NaN)
    int e = 0;
    const float fr = std::frexp(x, &e);   // x = fr * 2^e, fr in [0.5, 1)
    const int E = e - 1;                   // x = (2 fr) * 2^E, 2 fr in [1, 2)
    if (E < -6) {                          // subnormal: value m * 2^-9
        long m = std::lrint(x * 512.0f);
        if (m >= 8) return 1u << 3;        // rounds up into the smallest normal (2^-6)
        return (unsigned) (m < 0 ? 0 : m);
    }
    long m = std::lrint((2.0f * fr - 1.0f) * 8.0f);
    int exp = E + 7;
    if (m == 8) { m = 0; ++exp; }
    if (exp > 15) { exp = 15; m = 6; }
    if (exp == 15 && m > 6) m = 6;
    return (unsigned) ((exp << 3) | m);
}

unsigned e2m1_encode(float x) {
    const float a = std::fabs(x);
    const unsigned c = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u : a <= 2.5f ? 4u
                     : a < 3.5f ? 5u : a <= 5.0f ? 6u : 7u;
    return c | (x < 0.0f && c ? 8u : 0u);
}

void quant_rows_nvfp4(const uint16_t* src, int64_t out_r, int64_t in_c, uint8_t* planes, float* scale_out) {
    float amax = 0.0f;
    for (int64_t i = 0; i < out_r * in_c; ++i) amax = std::fmax(amax, std::fabs(bf16_to_f32_h(src[i])));
    const float gs = amax > 0.0f ? amax / (6.0f * 448.0f) : 1.0f;
    *scale_out = gs;
    const size_t code_bytes = (size_t) out_r * (size_t) in_c / 2;
    std::memset(planes, 0, (size_t) nvfp4p::bytes(out_r, in_c));
    uint8_t* codes = planes;
    uint8_t* scales = planes + code_bytes;
    for (int64_t r = 0; r < out_r; ++r) {
        const uint16_t* row = src + r * in_c;
        for (int64_t g = 0; g < in_c / 16; ++g) {
            float gm = 0.0f;
            for (int k = 0; k < 16; ++k) gm = std::fmax(gm, std::fabs(bf16_to_f32_h(row[g * 16 + k])));
            const unsigned sb = ue4m3_encode(gm > 0.0f ? gm / (6.0f * gs) : 0.0f);
            scales[nvfp4p::scale_index(r, g, in_c)] = (uint8_t) sb;
            const float sd = ue4m3_decode(sb);
            const float inv = sd > 0.0f ? 1.0f / (sd * gs) : 0.0f;
            for (int k = 0; k < 16; ++k) {
                const unsigned c = e2m1_encode(bf16_to_f32_h(row[g * 16 + k]) * inv);
                const int64_t idx = r * in_c + g * 16 + k;
                uint8_t& byte = codes[idx >> 1];
                if ((idx & 1) == 0) byte = (uint8_t) ((byte & 0xf0u) | c);
                else byte = (uint8_t) ((byte & 0x0fu) | (c << 4));
            }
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
    auto nv_from = [&](const uint16_t* src, int64_t out_r, int64_t in_c) -> size_t {
        const size_t bytes = (size_t) nvfp4p::bytes(out_r, in_c);
        const size_t off = align_push(bytes + 4);
        float sc = 0.0f;
        quant_rows_nvfp4(src, out_r, in_c, out.data() + off, &sc);
        std::memcpy(out.data() + off + bytes, &sc, 4);
        return off;
    };
    auto nv = [&](const std::string& name, int64_t out_r, int64_t in_c) -> size_t {
        return nv_from((const uint16_t*) span_ptr(name), out_r, in_c);
    };
    auto nv_concat = [&](std::initializer_list<std::pair<const uint16_t*, int64_t>> parts, int64_t in_c) -> size_t {
        int64_t tot_r = 0;
        for (const auto& p : parts) tot_r += p.second;
        std::vector<uint16_t> tmp((size_t) tot_r * (size_t) in_c);
        int64_t r0 = 0;
        for (const auto& p : parts) {
            std::memcpy(tmp.data() + r0 * in_c, p.first, (size_t) p.second * (size_t) in_c * 2);
            r0 += p.second;
        }
        return nv_from(tmp.data(), tot_r, in_c);
    };
    const int64_t H = kHidden;
    PackedOffsets p{};
    p.norm = raw("norm.weight");
    p.context_norm = raw("context_norm.weight");
    p.context_proj = nv("context_proj.weight", H, H * 6);
    p.layer_fusion = raw("layer_fusion_weights");
    p.aux_down = nv("aux_fusion.down.weight", kAuxRank, H * kLayers);
    p.aux_up = nv("aux_fusion.up.weight", H, kAuxRank);
    for (int i = 0; i < kLayers; ++i)
        p.aux_norms[i] = raw("aux_fusion.norms." + std::to_string(i) + ".weight");
    p.slot_init_down = nv("slot_init.down.weight", 6 * kCtxRank, 2 * H);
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
            p.slot_init_up_t[j] = nv_from(tr.data(), H, kCtxRank);
        }
    }
    p.mtp_eh = nv("mtp_slot0.eh_proj.weight", H, 2 * H);
    p.mtp_enorm = raw("mtp_slot0.enorm.weight");
    p.mtp_hnorm = raw("mtp_slot0.hnorm.weight");
    p.mtp_gate = raw("mtp_slot0.gate");
    p.tail_down = nv("tail_corrector.down_proj.weight", H, H);
    p.tail_up = nv("tail_corrector.up_proj.weight", H, kFf);
    p.tail_gate = nv("tail_corrector.gate_proj.weight", H, kFf);
    p.tail_embed_norm = raw("tail_corrector.embed_norm.weight");
    p.tail_h_norm = raw("tail_corrector.h_norm.weight");
    p.tail_lm_norm = raw("tail_corrector.lm_norm.weight");
    p.tail_pfx_k = nv("tail_corrector.pfx_k.weight", H, H);
    p.tail_pfx_q = nv("tail_corrector.pfx_q.weight", H, H);
    p.tail_pfx_v = nv("tail_corrector.pfx_v.weight", H, H);
    p.tail_pfx_o = nv("tail_corrector.pfx_o.weight", H, H);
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
    p.innov_down = nv("bridge.innov_down.weight", kQspTranslator, 5 * kQspSpine);
    p.innov_norm = raw("bridge.innov_norm.weight");
    p.innov_up = raw("bridge.innov_up.weight");
    p.spine_norm = raw("bridge.spine_norm.weight");
    for (int l = 0; l < kLayers; ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        auto& L = p.layers[l];
        L.in_norm = raw(pre + "input_layernorm.weight");
        L.post_norm = raw(pre + "post_attention_layernorm.weight");
        L.mlp_gate = nv(pre + "mlp.gate_proj.weight", kFf, H);
        L.mlp_up = nv(pre + "mlp.up_proj.weight", kFf, H);
        L.mlp_down = nv(pre + "mlp.down_proj.weight", H, kFf);
        L.attn_conv_base = raw(pre + "attn_conv.base_kernel");
        L.attn_conv_proj = nv(pre + "attn_conv.kernel_projection.weight", 512, H);
        L.mlp_conv_base = raw(pre + "mlp_conv.base_kernel");
        L.mlp_conv_proj = nv(pre + "mlp_conv.kernel_projection.weight", 512, H);
        L.ctx_inject_gate = raw(pre + "ctx_inject_gate");
        L.ctx_inject_proj = nv(pre + "ctx_inject_proj.weight", H, H);
        L.qsa_q_proj = nv(pre + "qsa_reader.q_proj.weight", 8192, H);
        L.qsa_k_proj = nv(pre + "qsa_reader.k_proj.weight", 512, H);
        L.qsa_v_proj = nv(pre + "qsa_reader.v_proj.weight", 512, H);
        L.qsa_o_proj = nv(pre + "qsa_reader.o_proj.weight", H, kHeads * kHeadDim);
        L.qsa_q_norm = raw(pre + "qsa_reader.q_norm.weight");
        L.qsa_k_norm = raw(pre + "qsa_reader.k_norm.weight");
        L.qsa_o_adapt_down = nv(pre + "qsa_reader.o_adapt_down.weight", kHeadDim, H);
        L.qsa_o_adapt_up = nv(pre + "qsa_reader.o_adapt_up.weight", H, kHeadDim);
        L.qsa_q_scale = raw(pre + "qsa_reader.q_scale");
        L.qsa_sink_logits = raw(pre + "qsa_reader.sink_logits");
        if (l >= 2) {
            L.gate_base_scale = raw(pre + "clsm_gate.base_scale");
            L.gate_up = raw(pre + "clsm_gate.gate_up.weight");
            L.gate_h_down = nv(pre + "clsm_gate.h_down.weight", 128, H);
            L.gate_s_down_bias = raw(pre + "clsm_gate.s_down.bias");
            L.gate_s_down = raw(pre + "clsm_gate.s_down.weight");
            L.gdn_conv_q = raw(pre + "gdn_reader.conv_q_weight");
            L.gdn_in_proj_z = nv(pre + "gdn_reader.in_proj_z.weight", 2 * H, H);
            L.gdn_norm = raw(pre + "gdn_reader.norm.weight");
            L.gdn_out_proj = nv(pre + "gdn_reader.out_proj.weight", H, 2 * H);
            L.gdn_q_proj = nv(pre + "gdn_reader.q_proj.weight", H, H);
        }
        if (l >= 3) {
            L.gdn_A_log = raw(pre + "gdn_reader.A_log");
            L.gdn_conv_kv = raw(pre + "gdn_reader.conv_kv_weight");
            L.gdn_dt_bias = raw(pre + "gdn_reader.dt_bias");
            L.gdn_ab = i8_concat({{(const uint16_t*) span_ptr(pre + "gdn_reader.in_proj_a.weight"), 32},
                                  {(const uint16_t*) span_ptr(pre + "gdn_reader.in_proj_b.weight"), 32}},
                                 H);
            const uint16_t* kv = (const uint16_t*) span_ptr(pre + "gdn_reader.kv_proj.weight");
            L.gdn_k_proj = nv_from(kv, H, H);
            L.gdn_v_proj = nv_from(kv + (size_t) H * H, 2 * H, H);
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
        Hw.read_gate = nv("bridge.read_gate." + i + "weight", kQspTranslator, H);
        Hw.read_down = nv("bridge.read_down." + i + "weight", kQspTranslator, H);
        Hw.read_up = raw("bridge.read_up." + i + "weight");
        Hw.cluster_router = nv("bridge.cluster_routers." + i + "weight", kQspClusters, H);
        Hw.w_ena = nv_concat({{pfx_k, 512}, {pfx_v, 512}, {adj_v, 512}, {gate_e, 512},
                              {(const uint16_t*) span_ptr("bridge.steer_e_projs." + i + "weight"), 512}},
                             H);
        Hw.w_hna = nv_concat({{pfx_q, 512}, {gate_q, 512},
                              {(const uint16_t*) span_ptr("bridge.ctx_mods." + i + "weight"), 512}},
                             H);
        Hw.emb_norm = raw("bridge.emb_norms." + i + "weight");
        Hw.state_norm = raw("bridge.state_norms." + i + "weight");
        Hw.steer_out_proj = nv("bridge.steer_out_projs." + i + "weight", H, 2 * kQspSpine);
        Hw.write_proj = nv("bridge.write_projs." + i + "weight", H, kQspSpine);
    }
    return p;
}

void resolve_weights(const PackedOffsets& p, uint8_t* w, Weights& t) {
    const auto b = [&](size_t off) -> const uint16_t* { return (const uint16_t*) (w + off); };
    const auto f = [&](size_t off) -> const float* { return (const float*) (w + off); };
    const auto q = [&](size_t off) -> const int8_t* { return (const int8_t*) (w + off); };
    const auto nvm = [&](size_t off, int64_t rows, int64_t K) -> Nvfp4Mat {
        Nvfp4Mat m;
        m.w = w + off;
        m.scale = (const float*) (w + off + nvfp4p::bytes(rows, K));
        return m;
    };
    t.norm = b(p.norm);
    t.context_norm = b(p.context_norm);
    t.context_proj = nvm(p.context_proj, kHidden, kHidden * 6);
    t.layer_fusion = f(p.layer_fusion);
    t.aux_down = nvm(p.aux_down, kAuxRank, kHidden * kLayers);
    t.aux_up = nvm(p.aux_up, kHidden, kAuxRank);
    for (int i = 0; i < kLayers; ++i) t.aux_norms[i] = b(p.aux_norms[i]);
    t.slot_init_down = nvm(p.slot_init_down, 6 * kCtxRank, 2 * kHidden);
    t.slot_init_enorm = b(p.slot_init_enorm);
    t.slot_init_hnorm = b(p.slot_init_hnorm);
    t.slot_init_embed = b(p.slot_init_embed);
    for (int j = 0; j < 6; ++j) t.slot_init_up_t[j] = nvm(p.slot_init_up_t[j], kHidden, kCtxRank);
    t.mtp_eh = nvm(p.mtp_eh, kHidden, 2 * kHidden);
    t.mtp_enorm = b(p.mtp_enorm);
    t.mtp_hnorm = b(p.mtp_hnorm);
    t.mtp_gate = b(p.mtp_gate);
    t.tail_down = nvm(p.tail_down, kHidden, kHidden);
    t.tail_up = nvm(p.tail_up, kHidden, kFf);
    t.tail_gate = nvm(p.tail_gate, kHidden, kFf);
    t.tail_embed_norm = b(p.tail_embed_norm);
    t.tail_h_norm = b(p.tail_h_norm);
    t.tail_lm_norm = b(p.tail_lm_norm);
    t.tail_pfx_k = nvm(p.tail_pfx_k, kHidden, kHidden);
    t.tail_pfx_q = nvm(p.tail_pfx_q, kHidden, kHidden);
    t.tail_pfx_v = nvm(p.tail_pfx_v, kHidden, kHidden);
    t.tail_pfx_o = nvm(p.tail_pfx_o, kHidden, kHidden);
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
    t.innov_down = nvm(p.innov_down, kQspTranslator, 5 * kQspSpine);
    t.innov_norm = b(p.innov_norm);
    t.innov_up = b(p.innov_up);
    t.spine_norm = b(p.spine_norm);
    for (int l = 0; l < kLayers; ++l) {
        const auto& Lp = p.layers[l];
        LayerWeights& L = t.layers[l];
        L.in_norm = b(Lp.in_norm);
        L.post_norm = b(Lp.post_norm);
        L.mlp_gate = nvm(Lp.mlp_gate, kFf, kHidden);
        L.mlp_up = nvm(Lp.mlp_up, kFf, kHidden);
        L.mlp_down = nvm(Lp.mlp_down, kHidden, kFf);
        L.attn_conv_base = b(Lp.attn_conv_base);
        L.attn_conv_proj = nvm(Lp.attn_conv_proj, 512, kHidden);
        L.mlp_conv_base = b(Lp.mlp_conv_base);
        L.mlp_conv_proj = nvm(Lp.mlp_conv_proj, 512, kHidden);
        L.ctx_inject_gate = b(Lp.ctx_inject_gate);
        L.ctx_inject_proj = nvm(Lp.ctx_inject_proj, kHidden, kHidden);
        L.qsa_q_proj = nvm(Lp.qsa_q_proj, 8192, kHidden);
        L.qsa_k_proj = nvm(Lp.qsa_k_proj, 512, kHidden);
        L.qsa_v_proj = nvm(Lp.qsa_v_proj, 512, kHidden);
        L.qsa_o_proj = nvm(Lp.qsa_o_proj, kHidden, kHeads * kHeadDim);
        L.qsa_q_norm = b(Lp.qsa_q_norm);
        L.qsa_k_norm = b(Lp.qsa_k_norm);
        L.qsa_o_adapt_down = nvm(Lp.qsa_o_adapt_down, kHeadDim, kHidden);
        L.qsa_o_adapt_up = nvm(Lp.qsa_o_adapt_up, kHidden, kHeadDim);
        L.qsa_q_scale = b(Lp.qsa_q_scale);
        L.qsa_sink_logits = f(Lp.qsa_sink_logits);
        if (l >= 2) {
            L.gate_base_scale = f(Lp.gate_base_scale);
            L.gate_up = b(Lp.gate_up);
            L.gate_h_down = nvm(Lp.gate_h_down, 128, kHidden);
            L.gate_s_down_bias = f(Lp.gate_s_down_bias);
            L.gate_s_down = f(Lp.gate_s_down);
            L.gdn_conv_q = b(Lp.gdn_conv_q);
            L.gdn_in_proj_z = nvm(Lp.gdn_in_proj_z, 2 * kHidden, kHidden);
            L.gdn_norm = b(Lp.gdn_norm);
            L.gdn_out_proj = nvm(Lp.gdn_out_proj, kHidden, 2 * kHidden);
            L.gdn_q_proj = nvm(Lp.gdn_q_proj, kHidden, kHidden);
        }
        if (l >= 3) {
            L.gdn_A_log = f(Lp.gdn_A_log);
            L.gdn_conv_kv = b(Lp.gdn_conv_kv);
            L.gdn_dt_bias = f(Lp.gdn_dt_bias);
            L.gdn_ab = q(Lp.gdn_ab);
            L.gdn_k_proj = nvm(Lp.gdn_k_proj, kHidden, kHidden);
            L.gdn_v_proj = nvm(Lp.gdn_v_proj, 2 * kHidden, kHidden);
        }
    }
    for (int h = 0; h < 4; ++h) {
        const auto& Hp = p.hops[h];
        HopWeights& Hw = t.hops[h];
        Hw.read_norm = b(Hp.read_norm);
        Hw.read_gate = nvm(Hp.read_gate, kQspTranslator, kHidden);
        Hw.read_down = nvm(Hp.read_down, kQspTranslator, kHidden);
        Hw.read_up = b(Hp.read_up);
        Hw.cluster_router = nvm(Hp.cluster_router, kQspClusters, kHidden);
        Hw.w_ena = nvm(Hp.w_ena, 2560, kHidden);
        Hw.w_hna = nvm(Hp.w_hna, 1536, kHidden);
        Hw.emb_norm = b(Hp.emb_norm);
        Hw.state_norm = b(Hp.state_norm);
        Hw.steer_out_proj = nvm(Hp.steer_out_proj, kHidden, 2 * kQspSpine);
        Hw.write_proj = nvm(Hp.write_proj, kHidden, kQspSpine);
    }
}

}  // namespace

// The packed image early in the load: the same items pack_weights pushes, each starting on a 256-byte boundary.
uint64_t Dspine2Drafter::packed_bytes(const Dspine2Config& c) {
    using namespace dspine2;
    (void) c;
    uint64_t off = 0;
    auto raw = [&](uint64_t bytes) { off = ((off + 255) & ~(uint64_t) 255) + bytes; };
    auto nv = [&](int64_t rows, int64_t K) { raw((uint64_t) (rows * K / 64 * 36 + 4)); };
    auto i8 = [&](int64_t rows, int64_t K) { raw((uint64_t) rows * K + (uint64_t) rows * 4); };
    const int64_t H = kHidden, FF = kFf;
    raw(H * 2);                  // norm.weight
    raw(H * 2);                  // context_norm.weight
    nv(H, H * 6);                // context_proj
    raw(5 * 6 * 4);              // layer_fusion_weights
    nv(kAuxRank, H * kLayers);   // aux_fusion.down
    nv(H, kAuxRank);             // aux_fusion.up
    for (int i = 0; i < kLayers; ++i) raw(H * 2);
    nv(6 * kCtxRank, 2 * H);     // slot_init.down
    raw(H * 2); raw(H * 2); raw(6 * H * 2);   // slot_init enorm / hnorm / slot_embed
    for (int j = 0; j < 6; ++j) nv(H, kCtxRank);   // slot_init.up transposed
    nv(H, 2 * H);                // mtp_slot0.eh_proj
    raw(H * 2); raw(H * 2); raw(H * 2);   // mtp_slot0 enorm / hnorm / gate
    nv(H, H); nv(H, FF); nv(H, FF);       // tail down / up / gate
    raw(H * 2); raw(H * 2); raw(H * 2);   // tail embed / h / lm norms
    nv(H, H); nv(H, H); nv(H, H); nv(H, H);   // tail pfx k / q / v / o
    raw(H * 2);                  // tail pfx_norm
    raw(kQspCoreK * 8);          // core_ids
    raw((uint64_t) kQspClusters * kQspCap * 4);   // cluster_token_ids
    raw((uint64_t) kQspClusters * kQspCap);       // cluster_is_novel
    raw(4 * kQspSpine * 4);      // gate_biases
    raw(3 * kQspSpine * 4);      // rec_gate_biases
    raw(4 * 4); raw(4 * 4); raw(4 * 4); raw(4 * 4);   // raw_inv_temp, read_res/steer/write scales
    nv(kQspTranslator, 5 * kQspSpine);   // innov_down
    raw(H * 2);                  // innov_norm
    raw((uint64_t) H * kQspTranslator * 2);   // innov_up
    raw((uint64_t) kQspSpine * 2);            // spine_norm
    for (int l = 0; l < kLayers; ++l) {
        raw(H * 2); raw(H * 2);   // in / post norm
        nv(FF, H); nv(FF, H); nv(H, FF);   // mlp gate / up / down
        raw(4 * H * 2);           // attn_conv base_kernel [2][2][H]
        nv(512, H);               // attn_conv kernel_projection
        raw(4 * H * 2);           // mlp_conv base_kernel
        nv(512, H);               // mlp_conv kernel_projection
        raw(H * 2);               // ctx_inject_gate
        nv(H, H);                 // ctx_inject_proj
        nv(8192, H); nv(512, H); nv(512, H); nv(H, kHeads * kHeadDim);   // qsa q / k / v / o
        raw(256 * 2); raw(256 * 2);   // q_norm / k_norm
        nv(kHeadDim, H); nv(H, kHeadDim);   // o_adapt down / up
        raw(16 * 256 * 2);        // q_scale [16][256] bf16
        raw(16 * 4);              // sink_logits [16] f32
        if (l >= 2) {
            raw(H * 4);           // clsm_gate base_scale [H] f32
            raw((uint64_t) H * 128 * 2);   // gate_up [H][128] bf16
            nv(128, H);           // gate_h_down
            raw(128 * 4);         // s_down bias [128] f32
            raw((uint64_t) 128 * 32 * 4);   // s_down [128][32] f32
            raw(H * 4 * 2);       // conv_q [H][4] bf16
            nv(2 * H, H);         // in_proj_z
            raw(128 * 2);         // gdn norm [128] bf16
            nv(H, 2 * H);         // gdn out_proj
            nv(H, H);             // gdn q_proj
        }
        if (l >= 3) {
            raw(32 * 4);          // A_log [32] f32
            raw(3 * H * 4 * 2);   // conv_kv [3H][4] bf16
            raw(32 * 4);          // dt_bias [32] f32
            i8(64, H);            // gdn_ab (in_proj_a || in_proj_b int8 rows)
            nv(H, H);             // gdn k_proj
            nv(2 * H, H);         // gdn v_proj
        }
    }
    for (int h = 0; h < 4; ++h) {
        raw(H * 2);               // read_norm
        nv(kQspTranslator, H); nv(kQspTranslator, H);   // read_gate / read_down
        raw((uint64_t) H * kQspTranslator * 2);         // read_up
        nv(kQspClusters, H);      // cluster_router
        nv(2560, H);              // w_ena
        nv(1536, H);              // w_hna
        raw(H * 2); raw(H * 2);   // emb_norm / state_norm
        nv(H, 2 * kQspSpine);     // steer_out_proj
        nv(H, kQspSpine);         // write_proj
    }
    return off;
}

uint64_t Dspine2Drafter::plan_bytes(const Dspine2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                                    uint64_t section_bytes, uint64_t head_bytes) {
    (void) g;
    (void) sessions;
    (void) window_rows;
    (void) section_bytes;
    (void) head_bytes;
    // The section is converted at load to packed NVFP4/raw tables (packed_bytes: 342.4 MiB, not the raw BF16 section's
    // 1161 MiB).  Beside them bind holds: emb_core [8192][2048] bf16 (32 MiB), the draft scratch (16.6 MiB), the small
    // tables and the pass-1 screen scratch (<0.1 MiB), two split-K workspaces (main and side stream; each capped at
    // 8 MiB here; the plan's shapes need ~3 MiB), and the bind-time gather buffer (2048 rows of f32, 16 MiB, freed
    // once emb_core is packed).
    constexpr uint64_t kSmallBytes = 20480 + 60 + 32768 + 1568 + 3136 + 32804 + 4;
    constexpr uint64_t kGatherBytes = (uint64_t) 2048 * dspine2::kHidden * 4;
    constexpr uint64_t kWorkspaceBytes = 8ull << 20;
    return packed_bytes(c) + (uint64_t) dspine2::kQspCoreK * dspine2::kHidden * 2 + dspine2::kDraftScratchBytes +
           kSmallBytes + kGatherBytes + 2 * kWorkspaceBytes;
}

uint64_t Dspine2Drafter::bind_bytes(const Dspine2Config& c, const FileRange& vocab, int64_t n_embd, int sessions,
                                    const NativeHead::Form& head, int64_t n_vocab) {
    (void) c;
    (void) vocab;
    (void) sessions;
    (void) head;
    // The target's embedding stays in its mapped host table by default (map_full_device is not called); bind's own
    // allocations come out of plan_bytes' fixed part.  --exp ds_embed_full=1 copies the whole table to VRAM (the
    // drafter's bridge and tail read it there), and its bytes are charged here: cache sizing takes them from the
    // expert cache.  The copy is the full Q8_0 table (row = n_embd bytes + two-byte scale per 32).
    if (!(basalt::core::exp_flag("ds_embed_full", 0.0) > 0.0) || n_embd <= 0 || n_vocab <= 0) return 0;
    const uint64_t row = (uint64_t) n_embd + (uint64_t) (n_embd / 32) * 2;
    return row * (uint64_t) n_vocab;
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
