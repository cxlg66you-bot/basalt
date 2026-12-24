// src/models/qwen4exp/decode/dspine2_config.cpp - what meta.dspine2 of a pack must state for the engine to run it
// (host only: no CUDA, so the CPU tests link only this file and the model file).
#include "basalt/models/qwen4exp/decode/dspine2.hpp"

#include <climits>
#include <string>
#include <vector>

namespace basalt::core {
namespace {

// An integer setting in int's range (a value outside it is refused, not truncated).
int num(const Json& m, const char* k, bool& ok) {
    const Json* v = m.get(k);
    const bool whole = v != nullptr && v->type == Json::Type::Int && v->u <= (uint64_t) INT_MAX;
    if (!whole) { ok = false; return 0; }
    return v->neg ? -(int) v->u : (int) v->u;
}

// A float setting (an integer value is accepted: JSON has one number type).
bool fnum(const Json& m, const char* k, float& out) {
    const Json* v = m.get(k);
    if (v == nullptr || !v->is_number()) return false;
    out = v->type == Json::Type::Float ? (float) v->f : (float) (v->neg ? -(double) v->u : (double) v->u);
    return true;
}

// The int array at `key` of `m`: its size and every value in [lo, hi].  False with `err` when it is not one.
bool int_array(const Json& m, const char* key, size_t want, int lo, int hi, std::vector<int>& out, std::string& err,
               bool null_minus1 = false) {
    const Json* a = m.get(key);
    if (a == nullptr || !a->is_array() || a->count != want || a->items.size() != want) {
        err = std::string("dspine2: meta.dspine2.") + key + " is not an array of " + std::to_string(want) + " layers";
        return false;
    }
    out.clear();
    for (const Json& x : a->items) {
        if (x.type == Json::Type::Null && null_minus1) {
            out.push_back(-1);
            continue;
        }
        if (x.type != Json::Type::Int || x.u > (uint64_t) INT_MAX + 1) {
            err = std::string("dspine2: meta.dspine2.") + key + " holds a value that is not a layer";
            return false;
        }
        const int64_t v = x.neg ? -(int64_t) x.u : (int64_t) x.u;
        if (v < lo || v > hi) {
            err = std::string("dspine2: meta.dspine2.") + key + " holds a layer outside the target";
            return false;
        }
        out.push_back((int) v);
    }
    return true;
}

}  // namespace

bool Dspine2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dspine2Config& c,
                              std::string& err) {
    using namespace dspine2;
    const Json* d = meta.get("dspine2");
    if (d == nullptr || !d->is_object()) { err = "dspine2: the pack has no meta.dspine2"; return false; }
    bool ok = true;
    c.layers = num(*d, "layers", ok);
    c.block = num(*d, "block", ok);
    c.proposals = num(*d, "proposals", ok);
    c.mask_id = num(*d, "mask_token_id", ok);
    c.hidden = num(*d, "hidden", ok);
    c.vocab = num(*d, "vocab", ok);
    c.heads = num(*d, "heads", ok);
    c.kv_heads = num(*d, "kv_heads", ok);
    c.head_dim = num(*d, "head_dim", ok);
    c.rotary = num(*d, "rotary", ok);
    c.ff = num(*d, "ff", ok);
    c.conv_kernel = num(*d, "conv_kernel", ok);
    c.conv_group = num(*d, "conv_group", ok);
    if (!ok || !fnum(*d, "rope_theta", c.theta) || !fnum(*d, "eps", c.eps)) {
        err = "dspine2: meta.dspine2 lacks a setting";
        return false;
    }
    if (c.layers != kLayers || c.block != kBlock || c.proposals != kProposals || c.hidden != kHidden ||
        c.hidden != g.n_embd || c.heads != kHeads || c.kv_heads != kKvHeads || c.head_dim != kHeadDim ||
        c.rotary != kRotary || c.ff != kFf || c.conv_kernel != kConvKernel || c.conv_group != kConvGroup ||
        c.theta != 1e7f || c.eps != 1e-6f || c.vocab <= 0 || c.mask_id < 0 || c.mask_id >= c.vocab) {
        err = "dspine2: a drafter shape the engine does not run";
        return false;
    }
    if (!int_array(*d, "target_layers", (size_t) kLayers, 0, (int) g.n_layers - 1, c.targets, err) ||
        !int_array(*d, "qsa_target_layers", (size_t) kLayers, 0, (int) g.n_layers - 1, c.qsa_targets, err))
        return false;
    // the DSpine2 config the converter pinned beside the record: its widths are the engine's, and the CLSM layer map
    // names the target GDN layer every drafter layer reads (-1: none)
    const Json* cfg = d->get("config");
    if (cfg == nullptr || !cfg->is_object()) { err = "dspine2: meta.dspine2 has no config"; return false; }
    bool cok = true;
    const int cfg_ver = num(*cfg, "version", cok);
    c.qsp_core_k = num(*cfg, "qsp_core_k", cok);
    c.qsp_clusters = num(*cfg, "qsp_num_clusters", cok);
    c.qsp_cap = num(*cfg, "qsp_cluster_cap", cok);
    c.qsp_top = num(*cfg, "qsp_top_clusters", cok);
    c.qsp_translator = num(*cfg, "qsp_translator_rank", cok);
    c.qsp_spine = num(*cfg, "qsp_spine_dim", cok);
    c.qsp_heads = num(*cfg, "qsp_num_heads", cok);
    c.tail_inter = num(*cfg, "tail_intermediate_size", cok);
    c.tail_heads = num(*cfg, "tail_num_heads", cok);
    c.k_sel = num(*cfg, "k_sel", cok);
    c.w_loc = num(*cfg, "w_loc", cok);
    c.pass1_topk = num(*cfg, "pass1_topk_cand", cok);
    const int qsa_hd = num(*cfg, "qsa_head_dim", cok);
    const int qsa_rot = num(*cfg, "qsa_rotary_dim", cok);
    const int qsa_h = num(*cfg, "qsa_num_heads", cok);
    const int qsa_kv = num(*cfg, "qsa_num_kv_heads", cok);
    const int conv_k = num(*cfg, "conv_kernel_size", cok);
    const int conv_g = num(*cfg, "conv_group_size", cok);
    if (!cok || cfg_ver != 2 || c.qsp_core_k != kQspCoreK || c.qsp_clusters != kQspClusters || c.qsp_cap != kQspCap ||
        c.qsp_top != kQspTop || c.qsp_translator != kQspTranslator || c.qsp_spine != kQspSpine ||
        c.tail_inter != kTailInter || c.tail_heads != kTailHeads || c.k_sel != kKSel || c.w_loc != kWLoc ||
        c.pass1_topk != kPass1Topk || qsa_hd != kHeadDim || qsa_rot != kRotary || qsa_h != kHeads ||
        qsa_kv != kKvHeads || conv_k != kConvKernel || conv_g != kConvGroup || c.qsp_heads != kQspHeads) {
        err = "dspine2: meta.dspine2.config is not the architecture the engine runs";
        return false;
    }
    // gdn_layer_map / gdn_modes: layers 2..4 read the target's GDN state (2 readonly, 3 and 4 inblock_wy)
    std::vector<int> gdn_map;
    if (!int_array(*cfg, "gdn_layer_map", (size_t) kLayers, -1, (int) g.n_layers - 1, gdn_map, err, true)) return false;
    const Json* modes = cfg->get("gdn_modes");
    if (modes == nullptr || !modes->is_array() || modes->count != kLayers || modes->items.size() != kLayers) {
        err = "dspine2: meta.dspine2.config.gdn_modes is not an array of 5 layers";
        return false;
    }
    c.gdn_layers.assign((size_t) kLayers, -1);
    for (int l = 0; l < kLayers; ++l) {
        const Json& m = modes->items[(size_t) l];
        if (!m.is_string()) { err = "dspine2: gdn_modes holds a mode that is not a string"; return false; }
        const bool none = m.s == "none", ro = m.s == "readonly", wy = m.s == "inblock_wy";
        if (!none && !ro && !wy) { err = "dspine2: gdn_modes holds " + m.s; return false; }
        const bool want_none = l < 2, want_ro = l == 2, want_wy = l >= 3;
        if ((none && !want_none) || (ro && !want_ro) || (wy && !want_wy) || (gdn_map[(size_t) l] < 0) != none) {
            err = "dspine2: gdn_modes is not the engine's CLSM layer map";
            return false;
        }
        c.gdn_layers[(size_t) l] = none ? -1 : gdn_map[(size_t) l];
    }
    // the tensor table is validated at load (against the section too); from_meta only needs its presence
    const Json* tens = d->get("tensors");
    if (tens == nullptr || !tens->is_object()) { err = "dspine2: meta.dspine2 has no tensor table"; return false; }
    (void) section_bytes;
    return true;
}

}  // namespace basalt::core
