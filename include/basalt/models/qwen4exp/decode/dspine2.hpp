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

namespace basalt::kernels {
struct Dspine2SampleParams;   // defined in kernels/dspine2_ops.hpp; only a pointer is used here
}

// cudaStream_t without pulling the CUDA headers into the host-only config test (the same typedef cuda_runtime.h gives)
struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;

#include <cmath>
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
/// Tail rescore width: pass 1 already scores the full vocabulary for the block's rows, so every candidate it keeps is
/// free to rescore (the tail reads two weight rows per candidate: 1024 costs ~0.05 ms over 128 and keeps the reference's
/// own 1024-candidate coverage, which the block-row hidden's top-128 alone does not reach).
inline constexpr int kPass1Keep = kPass1Topk;
/// The draft scratch's planned bytes (decode/dspine2.cpp bind's take() layout: the seven-row buffers, the full-vocab
/// logits [7][V] f32, [6][V] f32 and [V] f32, the candidate list and the wgemm activation rows).
inline constexpr uint64_t kDraftScratchBytes = 17380352;

/// 16-way softmax mass of the argmax among `k` candidate logits (the greedy pick's draft confidence).
inline float pass1_conf16(const float* scores, int k) {
    if (scores == nullptr || k <= 0) return 1.0f;
    float mx = scores[0];
    for (int i = 1; i < k; ++i)
        if (scores[i] > mx) mx = scores[i];
    const int n = k < 16 ? k : 16;
    float top[16];
    for (int i = 0; i < n; ++i) top[i] = -1.0e30f;
    for (int i = 0; i < k; ++i) {
        const float v = scores[i];
        if (v <= top[n - 1]) continue;
        int j = n - 1;
        while (j > 0 && v > top[j - 1]) {
            top[j] = top[j - 1];
            --j;
        }
        top[j] = v;
    }
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += std::exp(top[i] - mx);
    return s > 0.0f ? 1.0f / s : 1.0f;
}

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

namespace dspine2 {

/// A projection's weights in NVFP4 planes (nvfp4_planes.hpp) with its device FP32 tensor scale: the layout the decode
/// window products (window_gemm.hpp) read. dspine2_load.cpp converts the section's BF16 rows at load.
struct Nvfp4Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
};

/// One drafter layer's tensors, as the checkpoint stores them (BF16 tensors are uint16_t pairs, F32 tensors float):
/// the input/post-attention norms, the dense SwiGLU MLP and the two-tap convolutions, the QSA reader, and (layers 2..4)
/// the CLSM GDN reader (the last two layers' WY reader adds the state matrices).
struct LayerWeights {
    const uint16_t* in_norm = nullptr;
    const uint16_t* post_norm = nullptr;
    Nvfp4Mat mlp_gate;                          ///< [6144][H]
    Nvfp4Mat mlp_up;                            ///< [6144][H]
    Nvfp4Mat mlp_down;                          ///< [H][6144]
    const uint16_t* attn_conv_base = nullptr;   ///< [2][2][H]
    Nvfp4Mat attn_conv_proj;                    ///< [512][H]
    const uint16_t* mlp_conv_base = nullptr;    ///< [2][2][H]
    Nvfp4Mat mlp_conv_proj;                     ///< [512][H]
    const uint16_t* ctx_inject_gate = nullptr;
    Nvfp4Mat ctx_inject_proj;                   ///< [H][H]
    Nvfp4Mat qsa_q_proj;                        ///< [8192][H]
    Nvfp4Mat qsa_k_proj;                        ///< [512][H]
    Nvfp4Mat qsa_v_proj;                        ///< [512][H]
    Nvfp4Mat qsa_o_proj;                        ///< [H][4096]
    const uint16_t* qsa_q_norm = nullptr;       ///< [256]
    const uint16_t* qsa_k_norm = nullptr;       ///< [256]
    Nvfp4Mat qsa_o_adapt_down;                  ///< [256][H]
    Nvfp4Mat qsa_o_adapt_up;                    ///< [H][256]
    const uint16_t* qsa_q_scale = nullptr;      ///< [16][256]
    const float* qsa_sink_logits = nullptr;     ///< [16]
    // the CLSM GDN reader (layers 2..4): the gate, the shared q/z/out projections and the q convolution
    const float* gate_base_scale = nullptr;     ///< [H]
    const uint16_t* gate_up = nullptr;          ///< [H][128] (bf16: k=128)
    Nvfp4Mat gate_h_down;                       ///< [128][H]
    const float* gate_s_down_bias = nullptr;    ///< [128]
    const float* gate_s_down = nullptr;         ///< [128][32]
    const uint16_t* gdn_conv_q = nullptr;       ///< [H][4]
    Nvfp4Mat gdn_in_proj_z;                     ///< [2H][H]
    const uint16_t* gdn_norm = nullptr;         ///< [128]
    Nvfp4Mat gdn_out_proj;                      ///< [H][2H]
    Nvfp4Mat gdn_q_proj;                        ///< [H][H]
    // the WY reader (layers 3 and 4): the kv projections, the conv and the gating vectors
    const float* gdn_A_log = nullptr;           ///< [32]
    const uint16_t* gdn_conv_kv = nullptr;      ///< [3H][4]
    const float* gdn_dt_bias = nullptr;         ///< [32]
    const int8_t* gdn_ab = nullptr;             ///< kNativeI8Row [64][H] (in_proj_a || in_proj_b; rows 64 are not a plane's 128)
    Nvfp4Mat gdn_k_proj;                        ///< [H][H]
    Nvfp4Mat gdn_v_proj;                        ///< [2H][H]
};

/// One QSP bridge hop's (0..3) tensors.
struct HopWeights {
    const uint16_t* read_norm = nullptr;        ///< [H]
    Nvfp4Mat read_gate;                         ///< [384][H]
    Nvfp4Mat read_down;                         ///< [384][H]
    const uint16_t* read_up = nullptr;          ///< [H][384] (bf16: k=384)
    Nvfp4Mat cluster_router;                    ///< [1024][H]
    Nvfp4Mat w_ena;                             ///< [2560][H] (pfx_k/v, adj_v, gate_e, steer_e_proj)
    Nvfp4Mat w_hna;                             ///< [1536][H] (pfx_q, gate_q, ctx_mod)
    const uint16_t* emb_norm = nullptr;         ///< [H]
    const uint16_t* state_norm = nullptr;       ///< [H]
    Nvfp4Mat steer_out_proj;                    ///< [H][1024]
    Nvfp4Mat write_proj;                        ///< [H][512]
};

/// Every tensor of the drafter's section, resolved from meta.dspine2.tensors by `load` (the targets' layer names and
/// widths are the fixed architecture's).
struct Weights {
    // entry and context
    const uint16_t* norm = nullptr;              ///< final norm, [H]
    const uint16_t* context_norm = nullptr;      ///< [H]
    Nvfp4Mat context_proj;                       ///< [H][6H]
    const float* layer_fusion = nullptr;         ///< [5][6]
    Nvfp4Mat aux_down;                           ///< [512][5H]
    Nvfp4Mat aux_up;                             ///< [H][512]
    const uint16_t* aux_norms[5] = {};           ///< [H] each
    Nvfp4Mat slot_init_down;                     ///< [6*512][2H]
    const uint16_t* slot_init_enorm = nullptr;   ///< [H]
    const uint16_t* slot_init_hnorm = nullptr;   ///< [H]
    const uint16_t* slot_init_embed = nullptr;   ///< [6][H]
    Nvfp4Mat slot_init_up_t[6];                  ///< [H][512] each (transposed from [6][512][H])
    Nvfp4Mat mtp_eh;                             ///< [H][2H]
    const uint16_t* mtp_enorm = nullptr;         ///< [H]
    const uint16_t* mtp_hnorm = nullptr;         ///< [H]
    const uint16_t* mtp_gate = nullptr;          ///< [H]
    // the causal tail corrector
    Nvfp4Mat tail_down;                          ///< [H][H]
    Nvfp4Mat tail_up;                            ///< [H][FF]
    Nvfp4Mat tail_gate;                          ///< [H][FF]
    const uint16_t* tail_embed_norm = nullptr;   ///< [H]
    const uint16_t* tail_h_norm = nullptr;       ///< [H]
    const uint16_t* tail_lm_norm = nullptr;      ///< [H]
    Nvfp4Mat tail_pfx_k;                         ///< [H][H]
    Nvfp4Mat tail_pfx_q;                         ///< [H][H]
    Nvfp4Mat tail_pfx_v;                         ///< [H][H]
    Nvfp4Mat tail_pfx_o;                         ///< [H][H]
    const uint16_t* tail_pfx_norm = nullptr;     ///< [H]
    // the QSP bridge's shared tensors
    const int64_t* core_ids = nullptr;           ///< [8192]
    const int32_t* cluster_token_ids = nullptr;  ///< [1024][256]
    const uint8_t* cluster_is_novel = nullptr;   ///< [1024][256]
    const float* gate_biases = nullptr;          ///< [4][512]
    const float* rec_gate_biases = nullptr;      ///< [3][512]
    const float* raw_inv_temp = nullptr;         ///< [4]
    const float* read_res_scales = nullptr;      ///< [4]
    const float* steer_scales = nullptr;         ///< [4]
    const float* write_scales = nullptr;         ///< [4]
    Nvfp4Mat innov_down;                         ///< [384][5*512]
    const uint16_t* innov_norm = nullptr;        ///< [H]
    const uint16_t* innov_up = nullptr;          ///< [H][384] (bf16: k=384)
    const uint16_t* spine_norm = nullptr;        ///< [512]
    LayerWeights layers[kLayers];
    HopWeights hops[4];
};

}  // namespace dspine2

/// One target QSA layer's cache for the drafter's reader: the stored form (QsaState's flags), its pools and the page
/// table.  mode: 0 fp16 pools; 1 int8 codes + fp16 scale per 64 values; 2 18-byte q4 blocks (fp4: NVFP4, else Q4_0);
/// 3 k8v4 (K int8, V q4_0); 4 k8v5 (K Q8_0, V Q5_1).  rot: 0 none, 1 K and V rotated by the normalized 256-point
/// Hadamard (the reader rotates q and turns the output back), 2 only V rotated.
struct Dspine2QsaKvRef {
    const uint8_t* k_pool = nullptr;   ///< mode 0: fp16 [pages][2][page_size][256]
    const uint8_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;       ///< modes 1, 3: int8 codes [pages][2][page_size][256]
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr; ///< modes 1, 3: fp16 [pages][2][page_size][4]
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;     ///< modes 2, 3: 18-byte blocks, 8 per head row
    const uint8_t* v_q4 = nullptr;
    const uint8_t* k_q80 = nullptr;    ///< mode 4: Q8_0 blocks, 8x34 bytes per head row
    const uint8_t* v_q51 = nullptr;    ///< mode 4: Q5_1 blocks, 8x24 bytes per head row
    const int32_t* page_table = nullptr;
    int mode = 0;
    int fp4 = 0;
    int rot = 0;
};

/// The target state one draft step reads (device pointers, `slots` sequences of up to 64 in one call; the drafter runs
/// slot by slot): the anchor token and its position, whether the previous position is valid, the target's last hidden
/// (h_prev) and five aux layer taps, the five target QSA caches (fp16 paged pools, page tables, the selected cells and
/// their counts) and the target GDN state with its three boundary hidden rows per drafter layer 2..4.
struct Dspine2Inputs {
    int slots = 0;
    const int32_t* anc_tok = nullptr;       ///< [slots]
    const int32_t* anc_pos = nullptr;       ///< [slots]
    const uint8_t* valid_prev = nullptr;    ///< [slots]
    const uint16_t* h_prev = nullptr;       ///< [slots][2048] bf16
    const uint16_t* aux_prev = nullptr;     ///< [slots][5][2048] bf16
    Dspine2QsaKvRef qsa[5];                 ///< the target QSA cache of each drafter layer (layer i reads 23,27,31,35,39)
    int qsa_page_size = 1;
    const int32_t* qsa_sel[5] = {};         ///< [slots][2048] logical cells
    const int32_t* qsa_cnt = nullptr;       ///< [slots]
    const float* gdn_state[3] = {};         ///< per drafter layer 2..4: [state slots][32][128][128] f32
    int64_t gdn_state_slot_stride = 0, gdn_state_head_stride = 0;
    const int32_t* gdn_slot = nullptr;      ///< [slots]
    const uint16_t* gdn_bnd[3] = {};        ///< per drafter layer 2..4: [slots][3][2048] bf16 target GDN inputs
    const uint8_t* gdn_bnd_valid = nullptr; ///< [slots][3]
    // The tail walk's proposal draw, in device memory so a captured graph reads it per launch: drawn false takes
    // the argmax, true samples at temp/top_k/top-p. Null: the greedy argmax. For a lone slot the params' `out` may
    // name out_tok, so the pick kernel stores each step's token there directly (no per-step copy node).
    const basalt::kernels::Dspine2SampleParams* sample = nullptr;
    float* cand_scores = nullptr;  ///< [slots][7][kPass1Keep] the tail's dense candidate logits, for draft confidence
    int steps = dspine2::kProposals;  ///< tail steps (= proposal tokens) to run, 1..7; the window asks for as many as it can verify
};

class Dspine2Drafter {
public:
    Dspine2Drafter() = default;
    ~Dspine2Drafter();
    Dspine2Drafter(const Dspine2Drafter&) = delete;
    Dspine2Drafter& operator=(const Dspine2Drafter&) = delete;

    /// The device bytes the section's packed weights take: every converted projection as NVFP4 planes, the BF16/int8/
    /// F32 tables as the checkpoint stores them (the load's `packed` image, not the raw BF16 section).
    static uint64_t packed_bytes(const Dspine2Config& c);
    /// The bytes `load` places on the device for `sessions` sessions and windows of up to `window_rows` rows (the
    /// packed weights, the runtime scratch, the bind allocations and the bind-time gather buffer) and the head's
    /// binding (`bind_bytes` is counted separately).
    static uint64_t plan_bytes(const Dspine2Config& c, const ModelGeometry& g, int sessions, int window_rows,
                               uint64_t section_bytes, uint64_t head_bytes);
    /// The device bytes `bind` allocates after a `load` of this config, for a head of this form and `n_vocab` rows.
    static uint64_t bind_bytes(const Dspine2Config& c, const FileRange& vocab, int64_t n_embd, int sessions,
                               const NativeHead::Form& head, int64_t n_vocab);
    /// Reads the section's weights to the current device, validates every tensor's type, shape and span against
    /// meta.dspine2.tensors and holds `sessions` sessions' scratch.
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
              int window_rows, std::string& err, bool mapped_shared = false);
    /// Binds the target's head (and embedding) the drafter reads its proposals and the QSP bridge through, allocates
    /// the draft scratch and pre-folded tables.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    /// One greedy draft step: `slots` sequences, each producing seven proposal tokens into out_tok [slots * 7].
    bool draft_greedy(const Dspine2Inputs& in, int32_t* out_tok, cudaStream_t s, std::string& err);
    /// Logs the last sampled draft_greedy() stage timings (call after stream sync).
    void log_prof(double commit_ms, double sync_ms);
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
    dspine2::Weights wts_;
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace basalt::core
