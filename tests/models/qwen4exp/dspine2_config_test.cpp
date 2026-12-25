// tests/models/qwen4exp/dspine2_config_test.cpp - what the DSpine2 loader accepts from meta.dspine2: the architecture's
// widths, the target layer maps and the CLSM GDN layer map (host only, no pack file).
#include "basalt/models/qwen4exp/decode/dspine2.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static const char* kBase = R"({"dspine2": {
  "section": "dspine2", "format": "safetensors", "bytes": 1217486672,
  "layers": 5, "block": 8, "proposals": 7, "mask_token_id": 248077,
  "target_layers": [19, 23, 27, 31, 35], "qsa_target_layers": [23, 27, 31, 35, 39],
  "hidden": 2048, "vocab": 248320, "heads": 16, "kv_heads": 2, "head_dim": 256, "rotary": 64, "ff": 6144,
  "rope_theta": 1e7, "eps": 1e-6, "conv_kernel": 2, "conv_group": 16,
  "config": {
    "version": 2, "qsa_head_dim": 256, "qsa_rotary_dim": 64, "qsa_num_heads": 16, "qsa_num_kv_heads": 2,
    "conv_kernel_size": 2, "conv_group_size": 16, "gdn_layer_map": [-1, -1, 34, 34, 38],
    "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
    "qsp_core_k": 8192, "qsp_num_clusters": 1024, "qsp_cluster_cap": 256, "qsp_top_clusters": 2,
    "qsp_translator_rank": 384, "qsp_spine_dim": 512, "qsp_num_heads": 8,
    "tail_intermediate_size": 2048, "tail_num_heads": 16,
    "k_sel": 2048, "w_loc": 512, "pass1_topk_cand": 1024
  },
  "tensors": {}
}})";

// The converter's own record (tools/convert/dspine2_attach.py's DSPINE2_CONFIG and dspine2_record): the full config
// dictionary with its extra keys and the no-GDN slots as JSON null. The engine must read it back unchanged.
static const char* kConverter = R"({"dspine2": {
  "section": "dspine2", "format": "safetensors", "bytes": 1217486672,
  "layers": 5, "block": 8, "proposals": 7, "mask_token_id": 248077,
  "target_layers": [19, 23, 27, 31, 35], "qsa_target_layers": [23, 27, 31, 35, 39],
  "hidden": 2048, "vocab": 248320, "heads": 16, "kv_heads": 2, "head_dim": 256, "rotary": 64, "ff": 6144,
  "rope_theta": 1e7, "eps": 1e-6, "conv_kernel": 2, "conv_group": 16,
  "config": {
    "version": 2, "block_size": 8, "num_proposals": 7, "target_layer_ids": [19, 23, 27, 31, 35],
    "qsa_target_layers": [23, 27, 31, 35, 39], "qsa_head_dim": 256, "qsa_rotary_dim": 64,
    "qsa_num_heads": 16, "qsa_num_kv_heads": 2, "qsa_use_qo_adapter": true, "lexval_layers": [],
    "use_sublayer_conv": true, "conv_kernel_size": 2, "conv_group_size": 16,
    "aux_fusion_rank": 512, "ctx_slot_rank": 512, "enable_clsm_gdn": true,
    "gdn_layer_map": [null, null, 34, 34, 38], "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
    "gdn_use_conv_silu": true,
    "clsm_use_sink_gate": true, "clsm_gate_base_init": 0.15, "enable_qsp_bridge": true, "qsp_core_k": 8192,
    "qsp_num_clusters": 1024, "qsp_cluster_cap": 256, "qsp_top_clusters": 2,
    "qsp_translator_rank": 384, "qsp_spine_dim": 512, "qsp_num_heads": 8,
    "qsp_enable_dynamic_clusters": true, "qsp_enable_query_steer": true, "qsp_enable_tail_innovation": true,
    "tail_mode": "causal_dual", "tail_intermediate_size": 2048, "tail_num_heads": 16,
    "k_sel": 2048, "w_loc": 512, "pass1_topk_cand": 1024, "use_fp8_weights": true
  },
  "tensors": {}
}})";

static std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    if (at != std::string::npos) s.replace(at, from.size(), to);
    return s;
}

static bool accepts(const std::string& text, Dspine2Config* out = nullptr, std::string* why = nullptr) {
    Json j;
    std::string err;
    if (!parse_json(text.data(), text.size(), j, err)) {
        if (why) *why = err;
        return false;
    }
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    Dspine2Config c;
    std::string e;
    const bool ok = Dspine2Config::from_meta(j, g, 1217486672ull, c, e);
    if (out) *out = c;
    if (why) *why = e;
    return ok;
}

int main() {
    Dspine2Config c;
    check(accepts(kBase, &c), "a DSpine2 record of the engine's architecture");
    check(c.layers == 5 && c.block == 8 && c.proposals == 7 && c.mask_id == 248077 && c.vocab == 248320,
          "the block and the mask token are read");
    check(c.targets == std::vector<int>({19, 23, 27, 31, 35}) &&
              c.qsa_targets == std::vector<int>({23, 27, 31, 35, 39}),
          "the target layers and the QSA target layers are read");
    check(c.gdn_layers == std::vector<int>({-1, -1, 34, 34, 38}), "the CLSM GDN layer map is read");
    check(accepts(replace_once(kBase, "[-1, -1, 34, 34, 38]", "[null, null, 34, 34, 38]")), "null GDN map entries are -1");
    {
        Dspine2Config cc;
        check(accepts(kConverter, &cc), "the converter's own record parses");
        check(cc.gdn_layers == std::vector<int>({-1, -1, 34, 34, 38}) && cc.qsp_core_k == 8192 && cc.qsp_spine == 512 &&
                  cc.k_sel == 2048 && cc.pass1_topk == 1024 && cc.block == 8 && cc.proposals == 7,
              "the converter's record reads back to the same widths");
    }
    check(c.qsp_core_k == 8192 && c.qsp_clusters == 1024 && c.qsp_cap == 256 && c.qsp_top == 2 &&
              c.qsp_translator == 384 && c.qsp_spine == 512 && c.qsp_heads == 8 && c.tail_inter == 2048 &&
              c.tail_heads == 16 && c.k_sel == 2048 && c.w_loc == 512 && c.pass1_topk == 1024,
          "the QSP bridge's and the tail corrector's widths are read");

    const std::string base = kBase;
    check(!accepts(R"({"dflash2": {}})"), "a pack without meta.dspine2");
    {
        std::string why;
        check(!accepts(replace_once(base, "\"hidden\": 2048", "\"hidden\": 1536"), nullptr, &why), "a drafter of another width");
    }
    check(!accepts(replace_once(base, "\"layers\": 5", "\"layers\": 4")), "a fourth layer");
    check(!accepts(replace_once(base, "\"block\": 8", "\"block\": 16")), "a wider block");
    check(!accepts(replace_once(base, "\"mask_token_id\": 248077", "\"mask_token_id\": 248320")), "a mask token outside the vocabulary");
    check(!accepts(replace_once(base, "\"vocab\": 248320", "\"vocab\": 0")), "an empty vocabulary");
    check(!accepts(replace_once(base, "\"rope_theta\": 1e7", "\"rope_theta\": 1e4")), "another rope base");
    check(!accepts(replace_once(base, "\"eps\": 1e-6", "\"eps\": 1e-5")), "another epsilon");
    check(!accepts(replace_once(base, "19, 23, 27, 31, 35", "19, 23, 27, 31, 40")), "a target layer outside the model");
    check(!accepts(replace_once(base, "23, 27, 31, 35, 39", "23, 27, 31, 35, -1")), "a QSA target layer below zero");
    check(!accepts(replace_once(base, "[19, 23, 27, 31, 35]", "[19, 23, 27, 31]")), "four target layers");
    check(!accepts(replace_once(base, "\"version\": 2", "\"version\": 1")), "an older dspine2 config");
    check(!accepts(replace_once(base, "\"qsa_num_heads\": 16", "\"qsa_num_heads\": 24")), "another QSA head count");
    check(!accepts(replace_once(base, "\"gdn_modes\": [\"none\", \"none\", \"readonly\", \"inblock_wy\", \"inblock_wy\"]",
                                "\"gdn_modes\": [\"none\", \"none\", \"readonly\", \"inblock_wy\", \"none\"]")),
          "a layer past the GDN map");
    check(!accepts(replace_once(base, "[-1, -1, 34, 34, 38]", "[-1, -1, -1, 34, 38]")), "a readonly layer with no target GDN layer");
    check(!accepts(replace_once(base, "\"block\": 8", "\"block\": \"8\"")), "a block that is not a number");
    check(!accepts(replace_once(base, "\"tensors\": {}", "\"other\": {}")), "a record without its tensor table");
    check(dspine2::kPass1Keep == 128 && dspine2::kPass1Topk == 1024, "pass-1 keep is 128; the pack's topk stays 1024");
    {
        auto slot = [](int64_t p) { return (int) (((p % 3) + 3) % 3); };
        check(slot(10) != slot(11) && slot(11) != slot(12) && slot(10) != slot(12), "three consecutive GDN ring slots");
        check(slot(13) == slot(10), "the fourth position overwrites the oldest");
        const float s[4] = {1.0f, 3.0f, 2.0f, 0.0f};
        const float want = 1.0f / (1.0f + std::exp(-1.0f) + std::exp(-2.0f) + std::exp(-3.0f));
        check(std::fabs(dspine2::pass1_conf16(s, 4) - want) < 1e-5f, "16-way softmax mass of the max");
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
