// include/basalt/models/qwen4exp/decode/dspine2.hpp - the DSpine2 block drafter on the GPU (the pack's `dspine2`
// section, meta.dspine2; tools/convert/dspine2_attach.py).
//
// DSpine2 (tencent/Qwen4-35B-A3B-DSpine2-b8) is a block drafter of seven proposals from one anchor, like DFlash 2, but
// its five layers read the target's own state instead of a private ring of keys and values:
//
//   * a QSA reader: every drafter layer cross-attends the target's QSA KV (the `qsa_target_layers`' selected cells) and
//     the block's own keys and values beside them (the sink gate);
//   * a CLSM GDN reader: the drafter layers the meta maps to a GDN target layer read that target layer's Gated DeltaNet
//     state (the `readonly` mode reads it, the `inblock_wy` mode advances and rolls back the block's state in the same
//     pass), gated into the attention output;
//   * a QSP bridge between the layers: a codebook of target embeddings (the core list and the dynamic clusters) is read
//     as a state and written back into the next layer's input;
//   * a causal tail corrector that walks the seven proposals as a prefix and re-scores each against the target's head.
//
// The embedding and the head are the target's.  The drafter section stores every tensor as the checkpoint does (BF16,
// F32, I32, I64 and BOOL); meta.dspine2 records where each tensor lies and the settings the engine runs it by.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

namespace dspine2 {

/// The architecture's widths: every DSpine2 checkpoint the converter accepts has them (the reference config pins all
/// of them), so the kernels address the tensors with these constants.
inline constexpr int kHidden = 2048, kLayers = 5, kHeads = 16, kKvHeads = 2, kHeadDim = 256, kRotary = 64, kFf = 6144;
inline constexpr int kBlock = 8, kProposals = 7, kConvKernel = 2, kConvGroup = 16;
inline constexpr int kQspCoreK = 8192, kQspClusters = 1024, kQspCap = 256, kQspTop = 2, kQspTranslator = 384;
inline constexpr int kQspSpine = 512, kQspHeads = 8, kTailInter = 2048, kTailHeads = 16, kKSel = 2048, kWLoc = 512;
inline constexpr int kPass1Topk = 1024, kAuxRank = 512, kCtxRank = 512;

}  // namespace dspine2

/// The architecture DSpine2's config.json describes, as the engine runs it.  Every width is fixed by the published
/// drafter (Qwen4-35B-A3B): five 2048-wide layers with 16 query heads of 256, two KV heads, a 64-wide rotary, FF 6144
/// and two-tap grouped convolutions of 16; the QSP bridge's 8192-token core, 1024 clusters of at most 256 tokens, two
/// selected clusters, a 384-wide translator and a 512-wide spine over 8 heads; the tail corrector's 2048-wide
/// intermediate over 16 heads; the QSA selection's 2048 cells.
struct Dspine2Config {
    int layers = 0, block = 0, proposals = 0, mask_id = 0;
    int hidden = 0, vocab = 0;
    int heads = 0, kv_heads = 0, head_dim = 0, rotary = 0, ff = 0, conv_kernel = 0, conv_group = 0;
    int qsp_core_k = 0, qsp_clusters = 0, qsp_cap = 0, qsp_top = 0, qsp_translator = 0, qsp_spine = 0, qsp_heads = 0;
    int tail_inter = 0, tail_heads = 0, k_sel = 0, w_loc = 0, pass1_topk = 0;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;      ///< target layers whose outputs are the aux taps, in the fc's order (target_layers)
    std::vector<int> qsa_targets;  ///< target QSA layer each drafter layer reads (qsa_target_layers)
    std::vector<int> gdn_layers;   ///< target GDN layer each drafter layer reads, -1 for none (gdn_layer_map)
    /// meta.dspine2 of a pack, checked against the target's widths; false with `err` when the engine does not run it.
    static bool from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dspine2Config& out,
                          std::string& err);
};

class Dspine2Drafter {
public:
    Dspine2Drafter() = default;
    ~Dspine2Drafter();
    Dspine2Drafter(const Dspine2Drafter&) = delete;
    Dspine2Drafter& operator=(const Dspine2Drafter&) = delete;

    /// The bytes `load` places on the device for `sessions` sessions and windows of up to `window_rows` rows (the
    /// section's weights, the scratch, the rings) and the head's binding (`bind_bytes` is counted separately).
    static uint64_t plan_bytes(const Dspine2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                               uint64_t section_bytes, uint64_t head_bytes);
    /// The device bytes `bind` allocates after a `load` of this config, for a head of this form and `n_vocab` rows.
    static uint64_t bind_bytes(const Dspine2Config& c, const FileRange& vocab, int64_t n_embd, int sessions,
                               const NativeHead::Form& head, int64_t n_vocab);
    /// Reads the section's weights to the current device, validates every tensor's type, shape and span against
    /// meta.dspine2.tensors and holds `sessions` sessions' scratch.
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
              int window_rows, std::string& err, bool mapped_shared = false);
    /// Binds the target's head (and embedding) the drafter reads its proposals and the QSP bridge through.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    bool on() const { return loaded_; }
    const Dspine2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

private:
    Dspine2Config c_;
    bool loaded_ = false;
    bool mapped_shared_ = false;
    int64_t n_embd_ = 0;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;   ///< the section's bytes on the device
    FileRange vocab_;
};

}  // namespace basalt::core
