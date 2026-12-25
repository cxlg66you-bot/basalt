// include/basalt/models/qwen4exp/kernels/dspine2_ops.hpp - the DSpine2 drafter's GPU steps between its projections
// (decode/dspine2.cpp, decode/dspine2.hpp).  BF16 tensors are uint16_t pairs; row-major unless said otherwise.
#pragma once

#include <cstdint>

namespace basalt::kernels {

// The proof q of a drawn draft: the candidate tokens the step kept (descending probability) and their probabilities,
// over at most kQn entries a step. The sampler verifies a drawn draft by min(1, p(d)/q(d)) instead of an exact match.
inline constexpr int kQn = 64;

// The tail walk's proposal draw, in device memory so a captured graph reads it per launch: drawn false takes the
// argmax, true samples at temp/top_k/top_p from a uniform seeded by (seed, step). q_ids/q_p (device [7][q_n], null
// to skip) receive the kept candidates and their law when drawn; the same law the pick came from. conf (device [7],
// null to skip) receives each step's draft confidence: the softmax probability of the pick among the K candidates
// (greedy), or the draw's expected probability sum_r q(r) p(r) (drawn), both in [0, 1]. out (device [7], null to skip)
// receives each step's picked token id (the single-slot draft writes its output rows here, no copy node per step).
struct Dspine2SampleParams {
    int drawn = 0;
    float temp = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    uint32_t seed = 0;
    int32_t* q_ids = nullptr;
    float* q_p = nullptr;
    int q_n = 0;
    float* conf = nullptr;
    int32_t* out = nullptr;
};

// ---- conversions and element-wise rows ----
void d2_to_f32(const uint16_t* x, float* y, int64_t n, void* stream);
void d2_to_bf16(const float* x, uint16_t* y, int64_t n, void* stream);
void d2_bf16_to_q8_1(const uint16_t* x, void* x_q8_1, int n_in, int ncols, void* stream);
void d2_i64_to_i32(const int64_t* x, int32_t* y, int64_t n, void* stream);
void d2_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int64_t n, void* stream);
void d2_add_to_f32(const uint16_t* a, const uint16_t* b, float* out, int64_t n, void* stream);
void d2_scale_bf16(uint16_t* y, float scale, int64_t n, void* stream);
// out = bf16(a + bf16(scale * b)): d2_scale_bf16 on b then d2_add_bf16 into out, in one launch
void d2_scale_add_bf16(const uint16_t* a, const uint16_t* b, float scale, uint16_t* out, int64_t n, void* stream);
void d2_scale_rows_bf16(uint16_t* y, const uint16_t* gate, int64_t rows, int D, void* stream);
void d2_silu_bf16(const uint16_t* x, uint16_t* out, int64_t n, void* stream);
void d2_swiglu_bf16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t n, void* stream);

// ---- row RMSNorm (w bf16 [D], out bf16 [rows][D]) ----
void d2_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out, int64_t rows, int D, float eps, void* stream);
// The QSP hop's 7 embedding rows: row 0 = ea, rows 1..6 = e_pred [6][2048]; out (e_in7) and norm out (en7) written
// together, the norm the one d2_rmsnorm_bf16 gives the concatenated rows (D = 2048).
void d2_rmsnorm_e7(const uint16_t* ea, const uint16_t* e_pred, const uint16_t* w, uint16_t* out, uint16_t* norm_out,
                   float eps, void* stream);
// The five aux taps: out[m][t] = valid[m] ? rmsnorm(aux[m][t], w5[t]) : 0; w5 is [5][D] contiguous device.
void d2_aux_norm5(const uint16_t* aux, const uint16_t* w5, const uint8_t* valid, uint16_t* out, int M, int D, float eps,
                  void* stream);

// ---- entry ----
// mtp_cat/si_cat [M][2D] bf16, anc_rms [M] f32 from ea [M][D], h_fused [M][D], valid [M].
void d2_entry_norm(const uint16_t* ea, const uint16_t* h_fused, const uint8_t* valid, const uint16_t* mtp_ew,
                   const uint16_t* mtp_hw, const uint16_t* si_ew, const uint16_t* si_hw, uint16_t* mtp_cat,
                   uint16_t* si_cat, float* anc_rms, int M, int D, float eps, void* stream);
// h/hn [M][7][D] bf16 from the entry deltas: row 0 = anchor + mtp delta, rows 1..6 = slot_embed scaled by anc_rms (+ tail
// delta when valid), plus ctx0 on a valid row; hn = rmsnorm(h, in_norm).
void d2_slot_init(const uint16_t* ea, const uint16_t* mtp_delta, const uint16_t* tail_delta, const uint16_t* slot_embed,
                  const float* anc_rms, const uint8_t* valid, const uint16_t* ctx0, const uint16_t* in_norm,
                  uint16_t* h, uint16_t* hn, int M, int D, float eps, void* stream);

// ---- two-tap grouped convolutions (kernel 2 x 2, group 16) ----
// c [rows][512] is the projection of the normed input (attn_conv / mlp_conv kernel_projection): prep reads columns 0..255,
// finish columns 256..511; base [4][D] is base_kernel [2][2][D].
void d2_conv2_prep(const uint16_t* x, const uint16_t* c, const uint16_t* base, uint16_t* out, int M, int D,
                   void* stream);
// out = res + conv(sub, c) [+ extra[m]] (bf16 steps), norm_out = rmsnorm(out, norm_w) when do_norm.
void d2_conv2_finish(const uint16_t* sub, const uint16_t* c, const uint16_t* base, const uint16_t* res,
                     const uint16_t* extra, const uint16_t* norm_w, uint16_t* out, uint16_t* norm_out, int M, int D,
                     float eps, int has_extra, int do_norm, void* stream);

// ---- QSA reader ----
// q_raw [rows][8192] (16 heads of q[256] + gate[256]), k_raw/v_raw [rows][512] (2 heads of 256), pos [M] int32; outputs
// q_grp [M][2][56][256], k_blk/v_blk [M][2][7][256] (rotary 64 dims, NEOX pairs (r, r+32), partial RoPE theta 1e7).
void d2_qsa_prep(const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw, const int32_t* pos,
                 const uint16_t* q_norm, const uint16_t* k_norm, const uint16_t* q_scale, uint16_t* q_grp,
                 uint16_t* k_blk, uint16_t* v_blk, int M, int B, float eps, void* stream);
/// Curate the target's QSA selection of the anchor row into the reference drafter's form: the last w_loc
/// positions plus up to k_sel - w_loc sparse cells before them, -1 padded to k_sel. raw5 is layer 0's captured
/// row, layer_stride the five layers' row stride; out5 is [5][k_sel].
void d2_qsa_curate(const int32_t* raw5, int64_t layer_stride, int pos, int w_loc, int k_sel, int32_t* out5, void* stream);
/// One target QSA cache for the drafter's reader (the stored form and its pools; see decode/dspine2.hpp's ref).
struct Dspine2KvCache {
    const uint8_t* k_pool = nullptr;
    const uint8_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;
    const uint8_t* v_q4 = nullptr;
    const uint8_t* k_q80 = nullptr;
    const uint8_t* v_q51 = nullptr;
    const int32_t* page_table = nullptr;
    int page_size = 4;
    int mode = 0;
    int fp4 = 0;
    int rot = 0;
};

// Prefix + block + sink attention for one layer: q_grp/k_blk/v_blk as above; the target's paged fp16 QSA cache: k_pool and
// v_pool as [page][2][page_size][256] half, page_table maps a logical page to its physical page; sel [M][k_sel] int32 are
// logical cells, cnt [M] how many are valid; q_raw's gate half; sink [16] f32; alibi-free.
// Outputs ao_heads [rows][4096] bf16 (16 x 256) and stats [rows][32] f32 (16 sinks + 16 tanh(0.1 lse_kv)).
void d2_qsa_attn(const uint16_t* q_grp, const uint16_t* k_blk, const uint16_t* v_blk, const uint16_t* q_raw,
                 const Dspine2KvCache& kv, const int32_t* sel, const int32_t* cnt, const float* sink,
                 uint16_t* ao_heads, float* stats, int M, int B, int k_sel, void* stream, float* partials = nullptr);

// ---- CLSM GDN reader ----
// One call per drafter layer with a GDN map.  q_d [rows][2048] (16 heads of 128); z_src [rows][4096] (32 heads of 128);
// for WY: k_src [rows][2048], v_src [rows][4096], ab_src [rows][64] (a then b per head, bf16), conv_kv [6144][4], dt_bias
// [32], a_log [32]; bnd_q [M][3][2048] and (WY) bnd_k [M][3][2048], bnd_v [M][3][4096]; bnd_valid [M][3] u8; conv_q
// [2048][4]; norm_w [128]; state [slots][32][128][128] f32 with slot [M] int32 and valid_prev [M] u8; out [rows][4096].
void d2_gdn_reader(const uint16_t* q_d, const uint16_t* z_src, const uint16_t* k_src, const uint16_t* v_src,
                   const uint16_t* ab_src, const uint16_t* conv_q, const uint16_t* conv_kv, const float* dt_bias,
                   const float* a_log, const uint16_t* bnd_q, const uint16_t* bnd_k, const uint16_t* bnd_v,
                   const uint8_t* bnd_valid, const uint16_t* norm_w, const float* state, int64_t state_stride_slot,
                   int64_t state_stride_head, const int32_t* slot, const uint8_t* valid_prev, uint16_t* out, int M,
                   int B, int wy, float eps, void* stream);
// ao += bf16(go * (base_scale + 0.5 * tanh(dyn_g)))  (all [rows][D] bf16; base_scale [D] f32)
void d2_clsm_gate_add(uint16_t* ao, const uint16_t* go, const uint16_t* dyn_g, const float* base_scale, int64_t rows,
                      int D, void* stream);

// ---- QSP bridge ----
// agg [M][7][512] f32 from the 8-head 512-dim ALiBi attention over the 7 rows; alibi [8][7][7] f32.
void d2_qsp_attn(const uint16_t* hn_all, const uint16_t* en_all, const float* alibi, float* agg, int M, void* stream);
// u [M][7][512] f32 in/out (rec gate from u_prev when has_uprev); u_mod [M][7][512] bf16; steer_in [M][7][1024] bf16.
void d2_qsp_gate(const uint16_t* hn_all, const uint16_t* en_all, const float* agg, const float* gate_bias,
                 const float* rec_bias, float* u, uint16_t* u_mod, uint16_t* steer_in, int M, int has_uprev,
                 void* stream);
// h_out = bf16(h + rms(h) * w_scale * wproj) [+ ctx_next when valid]; hn_out = rmsnorm(h_out, norm_w).
void d2_qsp_writeback(const uint16_t* h, const uint16_t* wproj, const uint16_t* ctx_next, const uint8_t* valid,
                      const uint16_t* norm_w, uint16_t* h_out, uint16_t* hn_out, int M, int D, float w_scale, float eps,
                      void* stream);

// ---- QSP softmax and readout ----
// logits_core [rows][8192], logits_dyn [rows][K_DYN]; p_core/p_dyn bf16; beta a host scalar; a masked entry has been
// passed as -1e9 in logits_dyn, or is masked here when `nov` (the cluster's novelty bytes) is given (non-novel entries
// read as -1e9 before the max and the sums, as d2_mask_neg_inf would have left them).
void d2_qsp_softmax(const float* core, const float* dyn, uint16_t* p_core, uint16_t* p_dyn, int64_t rows, int k_dyn,
                    float beta, void* stream, const uint8_t* nov = nullptr);
// out[m][d] = bf16( f32(init[m][d]) + sum_k p_dyn[m][k] * e_rows[m][k][d] )  (e_rows f32)
void d2_weighted_acc(const uint16_t* p_dyn, const float* e_rows, uint16_t* out, int64_t rows, int k_dyn, int D,
                     void* stream);
// out[r][k] = logits[r][ids[r][k]] (ids clamped to [0, V)); ids_stride per row, out row stride k_out.
void d2_gather_logits(const float* logits, const int32_t* ids, float* out, int64_t rows, int K, int V, int64_t ids_ld,
                      int64_t out_ld, void* stream);

// ---- pass-1 top-k over the full vocabulary ----
// ids [rows][K] int32: the K largest logits of each row (unordered among ties).
void d2_topk_vocab(const float* logits, int32_t* ids, int64_t rows, int V, int K, void* stream);
// The argmax token among the row's K candidate ids (cand [rows][K] int32): out[r] = cand[r][argmax_k logits[r][cand]].
void d2_cand_argmax(const float* logits, const int32_t* ids, int32_t* out, int64_t rows, int K, int V, int64_t ids_ld,
                    void* stream);
// Same, when scores [rows][K] holds only the K candidate logits densely (e.g. from i8p_head_rows).
void d2_cand_argmax_dense(const float* scores, const int32_t* ids, int32_t* out, int64_t rows, int K, void* stream);
// Pick one proposal from the K dense candidate scores: the argmax when p->drawn is false, else a sample at
// p->temp/top_k/top_p from a uniform seeded by (p->seed, step). out receives the chosen candidate id.
void d2_cand_pick(const float* scores, const int32_t* ids, int32_t* out, int K, const Dspine2SampleParams* p, int step,
                  void* stream);

// ---- tail corrector ----
void d2_cat_norm_prep(const uint16_t* e, const float* w, const uint16_t* eh, const float* u, const uint16_t* en_w,
                      const uint16_t* lm_w, const uint16_t* in_w, const uint16_t* sp_w, uint16_t* cat, float* ew_max,
                      uint16_t* innov_cat, int M, int D, float eps, void* stream);
// The tail prep with the i8p head's row dequant folded in: e_f32 is the gathered embedding row (f32, rounded to bf16
// where the former path stored it), the head row comes from row_ptr (clamped, as d2_i8p_row_dev); the outputs equal
// d2_to_bf16 + d2_i8p_row_dev + d2_cat_norm_prep on those rows. D is 2048.
void d2_tail_prep_i8p(const float* e_f32, const void* planes, int64_t n_out, const int32_t* row_ptr, const uint16_t* eh,
                      const float* u, const uint16_t* en_w, const uint16_t* lm_w, const uint16_t* in_w,
                      const uint16_t* sp_w, uint16_t* cat, float* ew_max, uint16_t* innov_cat, int M, int D, float eps,
                      void* stream);
void d2_tail_finish(const uint16_t* hs, const uint16_t* in_delta, const uint16_t* h_norm_w, uint16_t* m_out,
                    uint16_t* hn, uint16_t* cat, int M, int D, float eps, void* stream);
// m_out (a) += b; norm_out = rmsnorm(m_out, nw)  (a and sum_out may be the same buffer)
void d2_add_and_rmsnorm(uint16_t* a, const uint16_t* b, const uint16_t* nw, uint16_t* norm_out, int M, int D, float eps,
                        void* stream);
// qkv [M][3D] bf16 (q,k,v of 16 heads x 128); k_buf/v_buf [M][16][7][128] f32 scratch; alibi [16][7][7]; out [M][D] bf16.
void d2_pfx7_attn(const uint16_t* qkv, float* k_buf, float* v_buf, const float* alibi, uint16_t* out, int M, int step,
                  void* stream);

// ---- head row dequantization (the pack's int8 head as bit planes) ----
// out[d] = int8 code of row r of the i8p planes times the row scale, as float.
void d2_i8p_row(const void* planes, int64_t n_out, int row, float* out, void* stream);
// Same, reading and clamping the row index from device memory (avoids a host sync).
void d2_i8p_row_dev(const void* planes, int64_t n_out, const int32_t* row_ptr, float* out, void* stream);

// ---- small assembly helpers (dspine2_ops2.cu) ----
void d2_taps6(const uint16_t* aux_prev, const uint16_t* h_prev, const uint8_t* valid, uint16_t* out, int D,
              void* stream);
void d2_ctx5(const uint16_t* base_ctx, const uint16_t* taps6, const uint16_t* probs, uint16_t* out, int D, void* stream);
void d2_rmsnorm_snd6(const uint16_t* h, const uint16_t* norm_w, uint16_t* out, int D, float eps, void* stream);
// hq = bf16(hn_conv + bf16(qscale * steer)), hkv = bf16(hn_conv + 0.5 * that)  (qscale 1: steer unscaled)
void d2_steer_add(const uint16_t* hn_conv, const uint16_t* steer, uint16_t* hq, uint16_t* hkv, int64_t n, float qscale,
                  void* stream);
void d2_top2(const uint16_t* logits, int32_t* out, int64_t rows, void* stream);
void d2_cluster_select(const int32_t* top2, const int32_t* cluster_token_ids, const uint8_t* cluster_is_novel,
                       int32_t* dyn_ids, uint8_t* dyn_nov, int64_t rows, void* stream);
void d2_clamp_ids(int32_t* ids, int64_t n, int V, void* stream);
// top2 + the two clusters' select + clamp of ids in [0, V) in one launch: writes top2 (rows*2), dyn_ids [rows*2][256]
// clamped and dyn_nov [rows*2][256] (the same values d2_top2, d2_cluster_select and d2_clamp_ids produce in turn).
void d2_dyn_ids_prep(const uint16_t* logits, int32_t* top2, const int32_t* cluster_token_ids,
                     const uint8_t* cluster_is_novel, int32_t* dyn_ids, uint8_t* dyn_nov, int64_t rows, int V,
                     void* stream);
void d2_lat_g(const uint16_t* hd, const float* s_lat, uint16_t* out, int64_t n, void* stream);
void d2_slat(const float* stats, const float* s_down, const float* bias, float* out, int64_t rows, void* stream);
// d2_slat then d2_lat_g in one launch: s = bias + stats[r] * s_down[c]; out = silu(bf16(hd) + s)
void d2_slat_latg(const float* stats, const float* s_down, const float* bias, const uint16_t* hd, uint16_t* out,
                  int64_t rows, void* stream);
void d2_mask_neg_inf(float* out, const uint8_t* nov, int64_t n, void* stream);

// ---- ALiBi tables (host computes, small device uploads handled by the caller) ----
void d2_alibi_table(float* out, int n_heads, int rows);

}  // namespace basalt::kernels
