// src/models/qwen4exp/decode/dspine2.cpp - the DSpine2 drafter's runtime: bind (pre-folded tables, scratch) and the
// greedy draft step (entry, five layers with the QSA/GDN readers and the QSP bridge, pass-1 top-k and the tail walk).
#include "basalt/models/qwen4exp/decode/dspine2.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/dspine2_ops.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::core {

struct Dspine2Drafter::Impl {
    cublasHandle_t blas = nullptr;
    const NativeHead* head = nullptr;
    int64_t n_vocab = 0;
    std::vector<void*> allocs;
    uint16_t *aux_norm5 = nullptr, *probs5x6 = nullptr, *emb_core = nullptr;
    int32_t* core_ids32 = nullptr;
    float *qsp_alibi = nullptr, *tail_alibi = nullptr;
    float beta[4] = {}, rscale[4] = {}, sscale[4] = {}, wscale[4] = {};
    // scratch
    float *ea_f32 = nullptr, *e_f32 = nullptr, *anc_rms = nullptr, *stats = nullptr, *slat = nullptr;
    float *core_logits = nullptr, *dyn_logits = nullptr, *logits_full = nullptr, *logits7 = nullptr, *logits1 = nullptr;
    float *agg = nullptr, *u = nullptr, *pfx_kbuf = nullptr, *pfx_vbuf = nullptr, *xrow_f32 = nullptr;
    float *wrow = nullptr, *ewmax = nullptr, *slat_s = nullptr;
    uint16_t *ea = nullptr, *e_bf = nullptr, *aux_cat = nullptr, *aux_lat = nullptr, *tmp_h = nullptr, *h_fused = nullptr;
    uint16_t *mtp_cat = nullptr, *si_cat = nullptr, *mtp_delta = nullptr, *si_lat = nullptr, *tail_delta = nullptr;
    uint16_t *taps6 = nullptr, *base_ctx = nullptr, *raw_ctx5 = nullptr, *ctx5_n = nullptr, *ctx_delta = nullptr;
    uint16_t *h = nullptr, *hn = nullptr, *ak = nullptr, *hn_conv = nullptr, *hq_in = nullptr, *hkv_in = nullptr;
    uint16_t *q_raw = nullptr, *k_raw = nullptr, *v_raw = nullptr, *q_grp = nullptr, *k_blk = nullptr, *v_blk = nullptr;
    uint16_t *ao_heads = nullptr, *ao = nullptr, *adapt_tmp = nullptr, *adapt_delta = nullptr;
    uint16_t *qd = nullptr, *kbuf = nullptr, *vbuf = nullptr, *zsrc = nullptr, *ab = nullptr, *bnd_q = nullptr;
    uint16_t *bnd_k = nullptr, *bnd_v = nullptr, *gdn_ogated = nullptr, *go = nullptr, *hd = nullptr, *latg = nullptr;
    uint16_t *dyng = nullptr;
    uint16_t *hq_n = nullptr, *rg = nullptr, *rd = nullptr, *vact = nullptr, *rup = nullptr, *hq = nullptr, *crl = nullptr;
    int32_t *dyn_ids = nullptr, *top2 = nullptr, *cand = nullptr, *cur_tok = nullptr;
    uint8_t* dyn_nov = nullptr;
    uint16_t *p_core = nullptr, *p_dyn = nullptr, *e_pred = nullptr, *e_in7 = nullptr, *en7 = nullptr, *en_all = nullptr;
    uint16_t *hn7 = nullptr, *hn_all = nullptr, *umod = nullptr, *steer_in = nullptr, *wproj = nullptr, *qsteer = nullptr;
    uint16_t *gbuf = nullptr, *ubuf = nullptr, *mo = nullptr, *qkv = nullptr, *ao_p = nullptr, *pfx_delta = nullptr;
    uint16_t* innov = nullptr;
    uint16_t *xrow_bf = nullptr, *cat = nullptr, *in_lat = nullptr, *in_delta = nullptr, *m_out = nullptr, *hn_t = nullptr;
    uint16_t *gu_g = nullptr, *gu_u = nullptr, *sw = nullptr, *swd = nullptr, *mn = nullptr;
    float *act_f32 = nullptr, *out_f32 = nullptr, *gu_g_f32 = nullptr, *gu_u_f32 = nullptr;
    uint16_t* act_w = nullptr;   ///< the SwiGLU epilogue's bf16 rows (the next product's activation; wgemm::act_bytes(kFf))
    uint8_t* vhead_scratch = nullptr;   ///< i8p_vhead_scratch_bytes(): the pass-1 screened head's histogram
    int32_t* vhead_keep = nullptr;      ///< [1] the pass-1 shortlist length (kPass1Keep)
    kernels::wgemm::Workspace ws{};   ///< the window products' split-K scratch (sized at bind over the calls the draft makes)
    kernels::wgemm::Workspace ws_side{};   ///< the side stream's own split-K scratch (a product in flight cannot share tickets)
    void* xq = nullptr;
    void* key = nullptr;
    cudaStream_t side = nullptr;       ///< GDN / hop-state / pass-1 beside the main draft stream; null: serial
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cudaEvent_t prof_ev[23] = {};
    cudaEvent_t qsa_ev[5][2] = {};
    cudaEvent_t gdn_ev[3][2] = {};
    int prof_n = 0;
    bool prof_pending = false;
    cudaGraphExec_t graphs[7] = {};    ///< one captured draft step per tail step count (slots=1, i8p head); null until captured
    bool graphs_ok = true;             ///< turned off for good if a capture or launch fails
};

namespace {
constexpr int H = dspine2::kHidden;

uint16_t host_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

Dspine2Drafter::~Dspine2Drafter() {
    if (impl_ != nullptr) {
        if (impl_->blas != nullptr) cublasDestroy(impl_->blas);
        if (impl_->side != nullptr) cudaStreamDestroy(impl_->side);
        if (impl_->ev_fork != nullptr) cudaEventDestroy(impl_->ev_fork);
        if (impl_->ev_join != nullptr) cudaEventDestroy(impl_->ev_join);
        for (cudaGraphExec_t g : impl_->graphs)
            if (g != nullptr) cudaGraphExecDestroy(g);
        for (cudaEvent_t ev : impl_->prof_ev)
            if (ev != nullptr) cudaEventDestroy(ev);
        for (auto& pair : impl_->qsa_ev)
            for (cudaEvent_t ev : pair)
                if (ev != nullptr) cudaEventDestroy(ev);
        for (auto& pair : impl_->gdn_ev)
            for (cudaEvent_t ev : pair)
                if (ev != nullptr) cudaEventDestroy(ev);
        for (void* p : impl_->allocs) cudaFree(p);
        delete impl_;
        impl_ = nullptr;
    }
    for (void* p : allocs_) cudaFree(p);
}

bool Dspine2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    if (!loaded_) { err = "dspine2: the drafter is not loaded"; return false; }
    if (head == nullptr || !head->loaded() || (head->i8p() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dspine2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (n_vocab != c_.vocab) { err = "dspine2: the target's vocabulary is not the drafter's"; return false; }
    const NativeEmbed* emb = native_embed();
    if (emb == nullptr) { err = "dspine2: the target's embedding is not the native table"; return false; }
    if (impl_ != nullptr) return true;
    // The embedding table stays in its mapped host memory (the first 8192 rows' VRAM copy is read for low ids): the
    // bridge's dynamic gather reads only rows whose mass passes p_min and the tail takes one row a step, while the
    // 515 MiB whole-table copy cost the expert cache ~289 slots.  --exp ds_embed_full=1 restores the copy (and
    // bind_bytes reserves its bytes again).
    static const bool embed_full = basalt::core::exp_flag("ds_embed_full", 0.0) > 0.0;
    if (embed_full) emb->map_full_device();
    Impl* im = new Impl();
    impl_ = im;
    im->head = head;
    im->n_vocab = n_vocab;
    if (cublasCreate(&im->blas) != CUBLAS_STATUS_SUCCESS) { err = "dspine2: cublasCreate failed"; return false; }
    auto alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { err = "dspine2: out of device memory for its runtime"; return nullptr; }
        im->allocs.push_back(p);
        return p;
    };
    // pre-folded tables
    if (!(im->aux_norm5 = (uint16_t*) alloc(5 * H * 2)) || !(im->probs5x6 = (uint16_t*) alloc(30 * 2)) ||
        !(im->emb_core = (uint16_t*) alloc((size_t) dspine2::kQspCoreK * H * 2)) ||
        !(im->core_ids32 = (int32_t*) alloc(dspine2::kQspCoreK * 4)))
        return false;
    for (int t = 0; t < 5; ++t)
        cudaMemcpy(im->aux_norm5 + (size_t) t * H, wts_.aux_norms[t], H * 2, cudaMemcpyDeviceToDevice);
    {
        std::vector<float> lf(30);
        cudaMemcpy(lf.data(), wts_.layer_fusion, 30 * 4, cudaMemcpyDeviceToHost);
        std::vector<uint16_t> pb(30);
        for (int l = 0; l < 5; ++l) {
            float mx = -1e30f;
            for (int t = 0; t < 6; ++t) mx = std::fmax(mx, lf[l * 6 + t]);
            float sum = 0.0f;
            for (int t = 0; t < 6; ++t) sum += std::exp(lf[l * 6 + t] - mx);
            for (int t = 0; t < 6; ++t) pb[l * 6 + t] = host_bf(std::exp(lf[l * 6 + t] - mx) / sum);
        }
        cudaMemcpy(im->probs5x6, pb.data(), 30 * 2, cudaMemcpyHostToDevice);
    }
    {
        std::vector<int64_t> ids(dspine2::kQspCoreK);
        cudaMemcpy(ids.data(), wts_.core_ids, (size_t) dspine2::kQspCoreK * 8, cudaMemcpyDeviceToHost);
        std::vector<int32_t> ids32(dspine2::kQspCoreK);
        for (int i = 0; i < dspine2::kQspCoreK; ++i) ids32[i] = (int32_t) ids[i];
        cudaMemcpy(im->core_ids32, ids32.data(), (size_t) dspine2::kQspCoreK * 4, cudaMemcpyHostToDevice);
        // gather emb_core in chunks: the f32 staging row buffer is 16 MiB, not the whole 64 MiB table
        constexpr int64_t kChunk = 2048;
        float* tmp = (float*) alloc((size_t) kChunk * H * 4);
        if (tmp == nullptr) return false;
        for (int64_t r0 = 0; r0 < dspine2::kQspCoreK; r0 += kChunk) {
            const int64_t n = std::min<int64_t>(kChunk, dspine2::kQspCoreK - r0);
            emb->gather_dev(im->core_ids32 + r0, n, tmp, nullptr);
            kernels::d2_to_bf16(tmp, im->emb_core + (size_t) r0 * H, n * H, nullptr);
        }
        cudaDeviceSynchronize();
        cudaFree(tmp);
        im->allocs.back() = nullptr;   // freed; keep the slot harmlessly (cudaFree(nullptr) is a no-op)
    }
    // host scalars and the ALiBi tables (w_ena/w_hna/gdn_ab are pre-concatenated in load() as kNativeI8Row)
    {
        float raw[4], rr[4], ss[4], ws[4];
        cudaMemcpy(raw, wts_.raw_inv_temp, 16, cudaMemcpyDeviceToHost);
        cudaMemcpy(rr, wts_.read_res_scales, 16, cudaMemcpyDeviceToHost);
        cudaMemcpy(ss, wts_.steer_scales, 16, cudaMemcpyDeviceToHost);
        cudaMemcpy(ws, wts_.write_scales, 16, cudaMemcpyDeviceToHost);
        for (int i = 0; i < 4; ++i) {
            im->beta[i] = 0.5f + 11.5f / (1.0f + std::exp(-raw[i]));
            im->rscale[i] = rr[i];
            im->sscale[i] = ss[i];
            im->wscale[i] = ws[i];
        }
        im->qsp_alibi = (float*) alloc(8 * 7 * 7 * 4);
        im->tail_alibi = (float*) alloc(16 * 7 * 7 * 4);
        if (!im->qsp_alibi || !im->tail_alibi) return false;
        im->vhead_scratch = (uint8_t*) alloc(kernels::i8p_vhead_scratch_bytes());
        im->vhead_keep = (int32_t*) alloc(4);
        if (!im->vhead_scratch || !im->vhead_keep) return false;
        cudaMemset(im->vhead_scratch, 0, kernels::i8p_vhead_scratch_bytes());
        const int32_t vkeep = dspine2::kPass1Keep;
        cudaMemcpy(im->vhead_keep, &vkeep, 4, cudaMemcpyHostToDevice);
        kernels::d2_alibi_table(im->qsp_alibi, 8, 7);
        kernels::d2_alibi_table(im->tail_alibi, 16, 7);
    }
    // scratch (one sequence = 7 rows; e_rows removed via fused gather_weighted_add). The layout is measured first (base
    // null) so the allocation is its exact size (16.6 MiB instead of the former fixed 32 MiB).
    const int V = (int) n_vocab;
    auto layout = [&](uint8_t* base) -> size_t {
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        off = (off + 255) & ~(size_t) 255;
        void* p = base != nullptr ? base + off : nullptr;
        off += bytes;
        return p;
    };
    const size_t rH = (size_t) 7 * H;
    im->ea_f32 = (float*) take(H * 4);
    im->e_f32 = (float*) take(H * 4);
    im->ea = (uint16_t*) take(H * 2);
    im->e_bf = (uint16_t*) take(H * 2);
    im->aux_cat = (uint16_t*) take(5 * H * 2);
    im->aux_lat = (uint16_t*) take(512 * 2);
    im->tmp_h = (uint16_t*) take(H * 2);
    im->h_fused = (uint16_t*) take(H * 2);
    im->mtp_cat = (uint16_t*) take(2 * H * 2);
    im->si_cat = (uint16_t*) take(2 * H * 2);
    im->mtp_delta = (uint16_t*) take(H * 2);
    im->si_lat = (uint16_t*) take(6 * 512 * 2);
    im->tail_delta = (uint16_t*) take(6 * H * 2);
    im->anc_rms = (float*) take(4);
    im->taps6 = (uint16_t*) take(6 * H * 2);
    im->base_ctx = (uint16_t*) take(H * 2);
    im->raw_ctx5 = (uint16_t*) take(5 * H * 2);
    im->ctx5_n = (uint16_t*) take(5 * H * 2);
    im->ctx_delta = (uint16_t*) take(5 * H * 2);
    im->h = (uint16_t*) take(rH * 2);
    im->hn = (uint16_t*) take(rH * 2);
    im->ak = (uint16_t*) take(7 * 512 * 2);
    im->hn_conv = (uint16_t*) take(rH * 2);
    im->hq_in = (uint16_t*) take(rH * 2);
    im->hkv_in = (uint16_t*) take(rH * 2);
    im->q_raw = (uint16_t*) take(7 * 8192 * 2);
    im->k_raw = (uint16_t*) take(7 * 512 * 2);
    im->v_raw = (uint16_t*) take(7 * 512 * 2);
    im->q_grp = (uint16_t*) take(2 * 56 * 256 * 2);
    im->k_blk = (uint16_t*) take(2 * 7 * 256 * 2);
    im->v_blk = (uint16_t*) take(2 * 7 * 256 * 2);
    im->ao_heads = (uint16_t*) take(7 * 4096 * 2);
    im->stats = (float*) take(7 * 32 * 4);
    im->ao = (uint16_t*) take(rH * 2);
    im->adapt_tmp = (uint16_t*) take(7 * 256 * 2);
    im->adapt_delta = (uint16_t*) take(rH * 2);
    im->qd = (uint16_t*) take(7 * 2048 * 2);
    im->kbuf = (uint16_t*) take(7 * 2048 * 2);
    im->vbuf = (uint16_t*) take(7 * 4096 * 2);
    im->zsrc = (uint16_t*) take(7 * 4096 * 2);
    im->ab = (uint16_t*) take(7 * 64 * 2);
    im->bnd_q = (uint16_t*) take(3 * 2048 * 2);
    im->bnd_k = (uint16_t*) take(3 * 2048 * 2);
    im->bnd_v = (uint16_t*) take(3 * 4096 * 2);
    im->gdn_ogated = (uint16_t*) take(7 * 4096 * 2);
    im->go = (uint16_t*) take(rH * 2);
    im->hd = (uint16_t*) take(7 * 128 * 2);
    im->slat = (float*) take(7 * 128 * 4);
    im->latg = (uint16_t*) take(7 * 128 * 2);
    im->dyng = (uint16_t*) take(rH * 2);
    im->hq_n = (uint16_t*) take(6 * H * 2);
    im->rg = (uint16_t*) take(6 * 384 * 2);
    im->rd = (uint16_t*) take(6 * 384 * 2);
    im->vact = (uint16_t*) take(6 * 384 * 2);
    im->rup = (uint16_t*) take(6 * H * 2);
    im->hq = (uint16_t*) take(6 * H * 2);
    im->crl = (uint16_t*) take(6 * 1024 * 2);
    im->top2 = (int32_t*) take(6 * 2 * 4);
    im->dyn_ids = (int32_t*) take(6 * 512 * 4);
    im->dyn_nov = (uint8_t*) take(6 * 512);
    im->core_logits = (float*) take(6 * 8192 * 4);
    im->dyn_logits = (float*) take(6 * 512 * 4);
    im->p_core = (uint16_t*) take(6 * 8192 * 2);
    im->p_dyn = (uint16_t*) take(6 * 512 * 2);
    im->logits_full = (float*) take((size_t) 6 * V * 4);
    im->e_pred = (uint16_t*) take(6 * H * 2);
    im->e_in7 = (uint16_t*) take(rH * 2);
    im->en7 = (uint16_t*) take(rH * 2);
    im->en_all = (uint16_t*) take(7 * 2560 * 2);
    im->hn7 = (uint16_t*) take(rH * 2);
    im->hn_all = (uint16_t*) take(7 * 1536 * 2);
    im->agg = (float*) take(7 * 512 * 4);
    im->u = (float*) take(7 * 512 * 4);
    im->umod = (uint16_t*) take(7 * 512 * 2);
    im->steer_in = (uint16_t*) take(7 * 1024 * 2);
    im->wproj = (uint16_t*) take(rH * 2);
    im->qsteer = (uint16_t*) take(rH * 2);
    im->logits7 = (float*) take((size_t) 7 * V * 4);
    im->logits1 = (float*) take((size_t) V * 4);
    im->cand = (int32_t*) take(7 * dspine2::kPass1Keep * 4);
    im->cur_tok = (int32_t*) take(4);
    im->gbuf = (uint16_t*) take(7 * 6144 * 2);
    im->ubuf = (uint16_t*) take(7 * 6144 * 2);
    im->mo = (uint16_t*) take(rH * 2);
    im->cat = (uint16_t*) take(3 * H * 2);
    im->ewmax = (float*) take(4);
    im->in_lat = (uint16_t*) take(384 * 2);
    im->innov = (uint16_t*) take((H + 512) * 2);
    im->in_delta = (uint16_t*) take(H * 2);
    im->m_out = (uint16_t*) take(H * 2);
    im->hn_t = (uint16_t*) take(H * 2);
    im->gu_g = (uint16_t*) take(2048 * 2);
    im->gu_u = (uint16_t*) take(2048 * 2);
    im->sw = (uint16_t*) take(2048 * 2);
    im->swd = (uint16_t*) take(H * 2);
    im->mn = (uint16_t*) take(H * 2);
    im->qkv = (uint16_t*) take(3 * H * 2);
    im->pfx_kbuf = (float*) take(16 * 7 * 128 * 4);
    im->pfx_vbuf = (float*) take(16 * 7 * 128 * 4);
    im->ao_p = (uint16_t*) take(H * 2);
    im->pfx_delta = (uint16_t*) take(H * 2);
    im->xrow_f32 = (float*) take(H * 4);
    im->xrow_bf = (uint16_t*) take(H * 2);
    im->wrow = (float*) take(H * 4);
    im->act_f32 = (float*) take(7 * H * 4);
    im->out_f32 = (float*) take(7 * 12288 * 4);
    im->gu_g_f32 = (float*) take(2048 * 4);
    im->gu_u_f32 = (float*) take(2048 * 4);
    const size_t xq_bytes =
        std::max({kernels::native_q8_1_bytes(6144, 7), kernels::native_q8_1_bytes(6 * H, 1), (size_t) 7 * H * 8 + 4096});
    im->xq = take(xq_bytes);
    im->key = take(256);
    im->act_w = (uint16_t*) take(kernels::wgemm::act_bytes(dspine2::kFf));
    return off;
    };
    const size_t scratch_bytes = layout(nullptr);
    uint8_t* sc = (uint8_t*) alloc(scratch_bytes);
    if (sc == nullptr) return false;
    layout(sc);
    // the window products' split-K workspace: the most any call the draft makes needs (its shapes alone plan it)
    {
        size_t need_p = 0, need_t = 0;
        auto need = [&](int nm, int64_t K, std::initializer_list<int64_t> rows, kernels::wgemm::Epilogue epi,
                        kernels::wgemm::Format fmt = kernels::wgemm::Format::Nvfp4) {
            kernels::wgemm::Call c;
            c.fmt = fmt;
            c.K = K;
            c.n = nm;
            c.epi = epi;
            int i = 0;
            for (int64_t r : rows) {
                c.m[i].w = (const uint8_t*) (uintptr_t) 256;
                c.m[i].rows = r;
                ++i;
            }
            size_t pf = 0, tk = 0;
            kernels::wgemm::workspace_need(c, pf, tk);
            need_p = std::max(need_p, pf);
            need_t = std::max(need_t, tk);
        };
        const auto SB = kernels::wgemm::Epilogue::StoreBf16;
        const auto SW = kernels::wgemm::Epilogue::SwiGLU;
        const int64_t FF = dspine2::kFf;
        need(1, 384, {H}, SB, kernels::wgemm::Format::Bf16);   // read_up, innov_up (bf16 matrices, k = 384)
        need(1, 128, {H}, SB, kernels::wgemm::Format::Bf16);   // gate_up (bf16 matrix, k = 128)
        need(1, H, {512}, SB);                          // attn_conv_proj, mlp_conv_proj
        need(3, H, {8192, 512, 512}, SB);               // layer 0 q/k/v
        need(1, H, {8192}, SB);                         // layers 1..4 q
        need(2, H, {512, 512}, SB);                     // layers 1..4 k/v
        need(1, 4096, {2048}, SB);                      // qsa_o_proj, gdn_out_proj
        need(1, H, {256}, SB);                          // qsa_o_adapt_down
        need(1, 256, {2048}, SB);                       // qsa_o_adapt_up
        need(1, H, {2048}, SB);                         // ctx_inject_proj, gdn_q_proj, tail_down, tail_pfx_o
        need(1, H, {4096}, SB);                         // gdn_in_proj_z
        need(2, H, {2048, 4096}, SB);                   // gdn k/v
        need(3, H, {2048, 2048, 4096}, SB);             // gdn boundary rows (T=3)
        need(1, H, {128}, SB);                          // gate_h_down
        need(2, H, {FF, FF}, SW);                       // mlp gate/up
        need(1, FF, {2048}, SB);                        // mlp_down
        need(2, H, {384, 384}, SB);                     // hop read_gate/read_down
        need(1, H, {1024}, SB);                         // cluster_router
        need(1, H, {2560}, SB);                         // w_ena
        need(1, H, {1536}, SB);                         // w_hna
        need(1, 512, {2048}, SB);                       // write_proj, slot_init_up, aux_up
        need(1, 1024, {2048}, SB);                      // steer_out_proj
        need(1, 5 * 512, {384}, SB);                    // innov_down
        need(2, 3 * H, {2048, 2048}, SW);               // tail gate/up
        need(3, H, {2048, 2048, 2048}, SB);             // tail pfx q/k/v
        need(1, 6 * H, {2048}, SB);                     // context_proj
        need(1, 5 * H, {512}, SB);                      // aux_down
        need(1, 2 * H, {2048}, SB);                     // mtp_eh
        need(1, 2 * H, {3072}, SB);                     // slot_init_down
        im->ws.partial_floats = im->ws_side.partial_floats = need_p;
        im->ws.tickets_n = im->ws_side.tickets_n = need_t;
        if (need_p > 0 && ((im->ws.partial = (float*) alloc(need_p * 4)) == nullptr ||
                           (im->ws_side.partial = (float*) alloc(need_p * 4)) == nullptr))
            return false;
        if (need_t > 0 && ((im->ws.tickets = (int32_t*) alloc(need_t * 4)) == nullptr ||
                           (im->ws_side.tickets = (int32_t*) alloc(need_t * 4)) == nullptr))
            return false;
        if (need_t > 0) {
            cudaMemset(im->ws.tickets, 0, need_t * 4);
            cudaMemset(im->ws_side.tickets, 0, need_t * 4);
        }
    }
    if (cudaStreamCreateWithFlags(&im->side, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&im->ev_fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&im->ev_join, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        if (im->side != nullptr) { cudaStreamDestroy(im->side); im->side = nullptr; }
        if (im->ev_fork != nullptr) { cudaEventDestroy(im->ev_fork); im->ev_fork = nullptr; }
        if (im->ev_join != nullptr) { cudaEventDestroy(im->ev_join); im->ev_join = nullptr; }
    }
    for (cudaEvent_t& ev : im->prof_ev)
        if (cudaEventCreate(&ev) != cudaSuccess) { ev = nullptr; break; }
    for (auto& pair : im->qsa_ev)
        for (cudaEvent_t& ev : pair)
            if (cudaEventCreate(&ev) != cudaSuccess) ev = nullptr;
    for (auto& pair : im->gdn_ev)
        for (cudaEvent_t& ev : pair)
            if (cudaEventCreate(&ev) != cudaSuccess) ev = nullptr;
    cudaDeviceSynchronize();
    return true;
}

bool Dspine2Drafter::draft_greedy(const Dspine2Inputs& in, int32_t* out_tok, cudaStream_t s, std::string& err) {
    Impl& im = *impl_;
    const int V = (int) c_.vocab;
    const float eps = c_.eps;
    const uint16_t* w = nullptr;
    (void) w;
    cudaStream_t gs = s;                       ///< the stream the gemm lambdas launch on (main, or the side while forked)
    kernels::wgemm::Workspace* gws = &im.ws;   ///< that stream's split-K scratch
    // BF16 matrices (the checkpoint's gate_up / read_up / innov_up keep k = 128 / 384): the window product kernel, no
    // cuBLAS handle round trip
    auto gemm_bw = [&](const uint16_t* x, const uint16_t* wt, uint16_t* y, int rows, int k, int n) -> bool {
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Bf16;
        c.K = k;
        c.n = 1;
        c.epi = kernels::wgemm::Epilogue::StoreBf16;
        c.m[0].w = (const uint8_t*) wt;
        c.m[0].rows = n;
        c.m[0].y16 = y;
        c.m[0].ld_y = n;
        kernels::wgemm::gemm(c, x, rows, *gws, gs);
        return true;
    };
    auto gemm_i8_multi = [&](const uint16_t* x, int rows, int k, const kernels::I8RowMat* mats, uint16_t* const* outs,
                             int nm) -> bool {
        kernels::d2_bf16_to_q8_1(x, im.xq, k, rows, gs);
        // the kernels round their f32 result straight into the bf16 destination: no conversion launch a matrix
        kernels::I8RowMat bm[3] = {};
        for (int m = 0; m < nm; ++m) bm[m] = {mats[m].w, reinterpret_cast<float*>(outs[m]), mats[m].n_out};
        if (rows <= 3) kernels::native_i8row_mmvq_multi_bf16(bm, nm, im.xq, k, rows, gs);
        else kernels::native_i8row_mmvq_tiles_multi_bf16(bm, nm, im.xq, k, rows, gs);
        return true;
    };
    // The decode window products (window_gemm.hpp) against the NVFP4 planes: up to three matrices of one K in a launch,
    // the f32 product rounded once into BF16 rows (StoreBf16) — no conversion launch after the product.
    auto nv_call = [&](const uint16_t* x, int rows, int k, int nm, const dspine2::Nvfp4Mat* const* wm, const int64_t* n_out,
                       uint16_t* const* ys, kernels::wgemm::Epilogue epi, uint16_t* act_out) -> bool {
        kernels::wgemm::Call c;
        c.fmt = kernels::wgemm::Format::Nvfp4;
        c.K = k;
        c.n = nm;
        c.epi = epi;
        c.act_out = act_out;
        for (int m = 0; m < nm; ++m) {
            c.m[m].w = wm[m]->w;
            c.m[m].rows = n_out[m];
            c.m[m].scale = wm[m]->scale;
            c.m[m].y16 = ys[m];
            c.m[m].ld_y = n_out[m];
        }
        kernels::wgemm::gemm(c, x, rows, *gws, gs);
        return true;
    };
    auto gemm = [&](const uint16_t* x, const dspine2::Nvfp4Mat& wt, uint16_t* y, int rows, int k, int n,
                    kernels::wgemm::Epilogue epi = kernels::wgemm::Epilogue::StoreBf16) -> bool {
        const dspine2::Nvfp4Mat* wm[1] = {&wt};
        const int64_t no[1] = {n};
        uint16_t* ys[1] = {y};
        return nv_call(x, rows, k, 1, wm, no, ys, epi, nullptr);
    };
    auto gemm2 = [&](const uint16_t* x, const dspine2::Nvfp4Mat& w0, uint16_t* y0, int n0, const dspine2::Nvfp4Mat& w1, uint16_t* y1,
                     int n1, int rows, int k) -> bool {
        const dspine2::Nvfp4Mat* wm[2] = {&w0, &w1};
        const int64_t no[2] = {n0, n1};
        uint16_t* ys[2] = {y0, y1};
        return nv_call(x, rows, k, 2, wm, no, ys, kernels::wgemm::Epilogue::StoreBf16, nullptr);
    };
    auto gemm3 = [&](const uint16_t* x, const dspine2::Nvfp4Mat& w0, uint16_t* y0, int n0, const dspine2::Nvfp4Mat& w1, uint16_t* y1,
                     int n1, const dspine2::Nvfp4Mat& w2, uint16_t* y2, int n2, int rows, int k) -> bool {
        const dspine2::Nvfp4Mat* wm[3] = {&w0, &w1, &w2};
        const int64_t no[3] = {n0, n1, n2};
        uint16_t* ys[3] = {y0, y1, y2};
        return nv_call(x, rows, k, 3, wm, no, ys, kernels::wgemm::Epilogue::StoreBf16, nullptr);
    };
    // gate/up as one SwiGLU product: the bf16 rows of silu(gate x) * (up x) land in act_out in the packed layout the
    // next product's activation reads, so the down projection follows without a swiglu or pack launch.
    auto swiglu = [&](const uint16_t* x, const dspine2::Nvfp4Mat& gate, const dspine2::Nvfp4Mat& up, uint16_t* act_out, int rows, int k,
                      int n) -> bool {
        const dspine2::Nvfp4Mat* wm[2] = {&gate, &up};
        const int64_t no[2] = {n, n};
        uint16_t* ys[2] = {nullptr, nullptr};
        return nv_call(x, rows, k, 2, wm, no, ys, kernels::wgemm::Epilogue::SwiGLU, act_out);
    };
    // the one int8-row projection left (gdn_ab: 64 rows are not a plane's 128)
    auto gemm_i8 = [&](const uint16_t* x, const int8_t* wt, uint16_t* y, int rows, int k, int n) -> bool {
        const kernels::I8RowMat m{wt, im.out_f32, n};
        return gemm_i8_multi(x, rows, k, &m, &y, 1);
    };
    auto gemm_nn = [&](const uint16_t* a, const uint16_t* b, uint16_t* y, int rows, int k, int n) -> bool {
        // y [rows][n] = a [rows][k] (row-major) @ b [k][n] (row-major)
        const float one = 1.0f, zero = 0.0f;
        cublasSetStream(im.blas, s);
        const cublasStatus_t st = cublasGemmEx(im.blas, CUBLAS_OP_N, CUBLAS_OP_N, n, rows, k, &one, b, CUDA_R_16BF, n,
                                               a, CUDA_R_16BF, k, &zero, y, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT);
        return st == CUBLAS_STATUS_SUCCESS;
    };
    auto head_logits = [&](const uint16_t* x, int rows, float* logits) -> bool {
        kernels::d2_to_f32(x, im.act_f32, (int64_t) rows * H, s);
        if (im.head->i8p() != nullptr) {
            kernels::w8a8_quantize(im.act_f32, im.key, H, rows, s);
            kernels::i8p_head(im.head->i8p(), H, V, im.key, rows, logits, s);
        } else {
            kernels::native_quantize_q8_1(im.act_f32, im.xq, H, rows, s);
            kernels::native_mmvq(im.head->type(), im.head->weights(), im.xq, logits, H, V, rows, s);
        }
        return true;
    };
    using namespace kernels;
    using namespace dspine2;
    const int steps = std::clamp(in.steps > 0 ? in.steps : 7, 1, 7);   // tail steps the window can verify
    const bool prof = in.slots == 1 && im.prof_ev[22] != nullptr &&
                      (im.prof_n == 0 || im.prof_n == 16 || (im.prof_n > 0 && (im.prof_n & 63) == 0));
    ++im.prof_n;
    im.prof_pending = false;
    auto mark = [&](int k) {
        if (prof) cudaEventRecord(im.prof_ev[k], s);
    };
    // Side-stream forks stay off on profiled passes (marks stay on one stream) and when bind could not make the stream.
    const bool overlap = !prof && in.slots == 1 && im.side != nullptr && im.ev_fork != nullptr && im.ev_join != nullptr;
    bool side_open = false;
    auto side_begin = [&]() {
        cudaEventRecord(im.ev_fork, s);
        cudaStreamWaitEvent(im.side, im.ev_fork, 0);
        gs = im.side;
        gws = &im.ws_side;
        side_open = true;
    };
    auto side_record = [&]() {   // side work queued; gemms return to the main stream; join later
        cudaEventRecord(im.ev_join, im.side);
        gs = s;
        gws = &im.ws;
    };
    auto side_wait = [&]() {
        if (!side_open) return;
        cudaStreamWaitEvent(s, im.ev_join, 0);
        side_open = false;
        pdl_state().plain = 1;   // the next main launch follows the join, not a kernel of this stream
    };
    auto body = [&]() -> bool {
    const kernels::PdlScope pdl(true, true);
    mark(0);
    bool ok = true;
    for (int i = 0; i < in.slots && ok; ++i) {
        const int32_t* atok = in.anc_tok + i;
        const int32_t* apos = in.anc_pos + i;
        const uint8_t* vp = in.valid_prev + i;
        const uint16_t* hprev = in.h_prev + (size_t) i * H;
        const uint16_t* aux = in.aux_prev + (size_t) i * 5 * H;
        int32_t* outi = out_tok + (size_t) i * 7;
        // 1. entry
        native_embed()->gather_dev(atok, 1, im.ea_f32, s);
        d2_to_bf16(im.ea_f32, im.ea, H, s);
        d2_aux_norm5(aux, im.aux_norm5, vp, im.aux_cat, 1, H, eps, s);
        ok = ok && gemm(im.aux_cat, wts_.aux_down, im.aux_lat, 1, 5 * H, 512);
        d2_silu_bf16(im.aux_lat, im.aux_lat, 512, s);
        ok = ok && gemm(im.aux_lat, wts_.aux_up, im.tmp_h, 1, 512, H);
        d2_add_bf16(hprev, im.tmp_h, im.h_fused, H, s);
        d2_entry_norm(im.ea, im.h_fused, vp, wts_.mtp_enorm, wts_.mtp_hnorm, wts_.slot_init_enorm,
                      wts_.slot_init_hnorm, im.mtp_cat, im.si_cat, im.anc_rms, 1, H, eps, s);
        ok = ok && gemm(im.mtp_cat, wts_.mtp_eh, im.mtp_delta, 1, 2 * H, H);
        d2_scale_rows_bf16(im.mtp_delta, wts_.mtp_gate, 1, H, s);
        ok = ok && gemm(im.si_cat, wts_.slot_init_down, im.si_lat, 1, 2 * H, 6 * 512);
        d2_silu_bf16(im.si_lat, im.si_lat, 6 * 512, s);
        for (int j = 0; j < 6 && ok; ++j)
            ok = ok && gemm(im.si_lat + j * 512, wts_.slot_init_up_t[j], im.tail_delta + j * H, 1, 512, H);
        d2_taps6(aux, hprev, vp, im.taps6, H, s);
        ok = ok && gemm(im.taps6, wts_.context_proj, im.base_ctx, 1, 6 * H, H);
        d2_ctx5(im.base_ctx, im.taps6, im.probs5x6, im.raw_ctx5, H, s);
        d2_rmsnorm_bf16(im.raw_ctx5, wts_.context_norm, im.ctx5_n, 5, H, eps, s);
        for (int l = 0; l < 5 && ok; ++l) {
            ok = ok && gemm(im.ctx5_n + l * H, wts_.layers[l].ctx_inject_proj, im.tmp_h, 1, H, H);
            d2_scale_rows_bf16(im.tmp_h, wts_.layers[l].ctx_inject_gate, 1, H, s);
            cudaMemcpyAsync(im.ctx_delta + l * H, im.tmp_h, H * 2, cudaMemcpyDeviceToDevice, s);
        }
        d2_slot_init(im.ea, im.mtp_delta, im.tail_delta, wts_.slot_init_embed, im.anc_rms, vp, im.ctx_delta,
                     wts_.layers[0].in_norm, im.h, im.hn, 1, H, eps, s);
        mark(1);
        // 2. five layers
        for (int li = 0; li < 5 && ok; ++li) {
            const LayerWeights& L = wts_.layers[li];
            ok = ok && gemm(im.hn, L.attn_conv_proj, im.ak, 7, H, 512);
            d2_conv2_prep(im.hn, im.ak, L.attn_conv_base, im.hn_conv, 1, H, s);
            if (li == 0) {
                ok = ok && gemm3(im.hn_conv, L.qsa_q_proj, im.q_raw, 8192, L.qsa_k_proj, im.k_raw, 512,
                                 L.qsa_v_proj, im.v_raw, 512, 7, H);
            } else {
                // the steer projection's scale is applied inside steer_add (the bf16 rounding of the separate scale
                // kernel kept: qsteer holds the unscaled projection)
                d2_steer_add(im.hn_conv, im.qsteer, im.hq_in, im.hkv_in, (int64_t) 7 * H, im.sscale[li - 1], s);
                ok = ok && gemm(im.hq_in, L.qsa_q_proj, im.q_raw, 7, H, 8192) &&
                     gemm2(im.hkv_in, L.qsa_k_proj, im.k_raw, 512, L.qsa_v_proj, im.v_raw, 512, 7, H);
            }
            const bool gdn = li >= 2;
            const bool gdn_fork = overlap && gdn && ok;
            auto gdn_read = [&](cudaStream_t t) {
                const bool wy = li >= 3;
                ok = ok && gemm(im.hq_in, L.gdn_q_proj, im.qd, 7, H, 2048) &&
                     gemm(im.hn_conv, L.gdn_in_proj_z, im.zsrc, 7, H, 4096);
                const uint16_t* bnd = in.gdn_bnd[li - 2] + (size_t) i * 3 * H;
                if (wy) {
                    ok = ok && gemm2(im.hn_conv, L.gdn_k_proj, im.kbuf, 2048, L.gdn_v_proj, im.vbuf, 4096, 7, H) &&
                         gemm_i8(im.hn_conv, L.gdn_ab, im.ab, 7, H, 64) &&
                         gemm3(bnd, L.gdn_q_proj, im.bnd_q, 2048, L.gdn_k_proj, im.bnd_k, 2048,
                               L.gdn_v_proj, im.bnd_v, 4096, 3, H);
                } else {
                    ok = ok && gemm(bnd, L.gdn_q_proj, im.bnd_q, 3, H, 2048);
                }
                if (prof && im.gdn_ev[li - 2][0] != nullptr) cudaEventRecord(im.gdn_ev[li - 2][0], t);
                d2_gdn_reader(im.qd, im.zsrc, wy ? im.kbuf : nullptr, wy ? im.vbuf : nullptr, wy ? im.ab : nullptr,
                              L.gdn_conv_q, L.gdn_conv_kv, L.gdn_dt_bias, L.gdn_A_log, im.bnd_q, wy ? im.bnd_k : nullptr,
                              wy ? im.bnd_v : nullptr, in.gdn_bnd_valid + (size_t) i * 3, L.gdn_norm,
                              in.gdn_state[li - 2], in.gdn_state_slot_stride, in.gdn_state_head_stride,
                              in.gdn_slot + i, vp, im.gdn_ogated, 1, 7, wy ? 1 : 0, eps, t);
                if (prof && im.gdn_ev[li - 2][1] != nullptr) cudaEventRecord(im.gdn_ev[li - 2][1], t);
                ok = ok && gemm(im.gdn_ogated, L.gdn_out_proj, im.go, 7, 4096, H);
            };
            auto gdn_gate = [&]() {
                ok = ok && gemm(im.hn_conv, L.gate_h_down, im.hd, 7, H, 128);
                d2_slat_latg(im.stats, L.gate_s_down, L.gate_s_down_bias, im.hd, im.latg, 7, s);
                ok = ok && gemm_bw(im.latg, L.gate_up, im.dyng, 7, 128, H);
            };
            if (gdn_fork) {
                side_begin();
                const kernels::PdlScope pdl_side(true, true);
                gdn_read(im.side);
                side_record();
            }
            d2_qsa_prep(im.q_raw, im.k_raw, im.v_raw, apos, L.qsa_q_norm, L.qsa_k_norm, L.qsa_q_scale, im.q_grp,
                        im.k_blk, im.v_blk, 1, 7, eps, s);
            {
                const Dspine2QsaKvRef& qr = in.qsa[li];
                Dspine2KvCache kvc{};
                kvc.k_pool = qr.k_pool; kvc.v_pool = qr.v_pool;
                kvc.k_q = qr.k_q; kvc.v_q = qr.v_q;
                kvc.k_scale = qr.k_scale; kvc.v_scale = qr.v_scale;
                kvc.k_q4 = qr.k_q4; kvc.v_q4 = qr.v_q4;
                kvc.k_q80 = qr.k_q80; kvc.v_q51 = qr.v_q51;
                kvc.page_table = qr.page_table;
                kvc.page_size = in.qsa_page_size;
                kvc.mode = qr.mode; kvc.fp4 = qr.fp4; kvc.rot = qr.rot;
                if (prof && im.qsa_ev[li][0] != nullptr) cudaEventRecord(im.qsa_ev[li][0], s);
                d2_qsa_attn(im.q_grp, im.k_blk, im.v_blk, im.q_raw, kvc, in.qsa_sel[li] + (size_t) i * kKSel,
                            in.qsa_cnt + i, L.qsa_sink_logits, im.ao_heads, im.stats, 1, 7, kKSel, s, im.logits7);
                if (prof && im.qsa_ev[li][1] != nullptr) cudaEventRecord(im.qsa_ev[li][1], s);
            }
            ok = ok && gemm(im.ao_heads, L.qsa_o_proj, im.ao, 7, 4096, H);
            if (gdn && ok && !gdn_fork) {
                gdn_read(s);
                gdn_gate();
            }
            // o_adapt: ao += linear(silu(linear(ao, down)), up)
            ok = ok && gemm(im.ao, L.qsa_o_adapt_down, im.adapt_tmp, 7, H, 256);
            d2_silu_bf16(im.adapt_tmp, im.adapt_tmp, 7 * 256, s);
            ok = ok && gemm(im.adapt_tmp, L.qsa_o_adapt_up, im.adapt_delta, 7, 256, H);
            d2_add_bf16(im.ao, im.adapt_delta, im.ao, 7 * H, s);
            if (gdn_fork) {
                side_wait();
                if (ok) gdn_gate();
            }
            if (gdn) d2_clsm_gate_add(im.ao, im.go, im.dyng, L.gate_base_scale, 7, H, s);
            // attention finish: h = res(h) + conv(ao), hn = rmsnorm(h, post_norm)
            d2_conv2_finish(im.ao, im.ak, L.attn_conv_base, im.h, nullptr, L.post_norm, im.h, im.hn, 1, H, eps, 0, 1, s);
            // MLP
            ok = ok && gemm(im.hn, L.mlp_conv_proj, im.ak, 7, H, 512);
            d2_conv2_prep(im.hn, im.ak, L.mlp_conv_base, im.hn_conv, 1, H, s);
            ok = ok && swiglu(im.hn_conv, L.mlp_gate, L.mlp_up, im.act_w, 7, H, 6144) &&
                 gemm(im.act_w, L.mlp_down, im.mo, 7, 6144, H);
            if (li < 4) {
                d2_conv2_finish(im.mo, im.ak, L.mlp_conv_base, im.h, nullptr, nullptr, im.h, nullptr, 1, H, eps, 0, 0, s);
                mark(2 + li * 2);
                // QSP bridge hop
                const HopWeights& hp = wts_.hops[li];
                if (overlap) {   // state norm/proj reads h alone; senders and the head run beside it
                    side_begin();
                    const kernels::PdlScope pdl_side(true, true);
                    d2_rmsnorm_bf16(im.h, hp.state_norm, im.hn7, 7, H, eps, im.side);
                    ok = ok && gemm(im.hn7, hp.w_hna, im.hn_all, 7, H, 1536);
                    side_record();
                }
                d2_rmsnorm_snd6(im.h, hp.read_norm, im.hq_n, H, eps, s);
                ok = ok && gemm2(im.hq_n, hp.read_gate, im.rg, 384, hp.read_down, im.rd, 384, 6, H);
                d2_swiglu_bf16(im.rg, im.rd, im.vact, 6 * 384, s);
                ok = ok && gemm_bw(im.vact, hp.read_up, im.rup, 6, 384, H);
                d2_scale_add_bf16(im.hq_n, im.rup, im.rscale[li], im.hq, 6 * H, s);
                // the router's cluster ids first (top2 + the two clusters + clamp in one launch), then one head launch
                // for the core list and the six dynamic lists
                ok = ok && gemm(im.hq, hp.cluster_router, im.crl, 6, H, 1024);
                d2_dyn_ids_prep(im.crl, im.top2, wts_.cluster_token_ids, wts_.cluster_is_novel, im.dyn_ids, im.dyn_nov, 6,
                                V, s);
                if (im.head->i8p() != nullptr) {
                    kernels::w8a8_quantize_bf16(im.hq, im.key, H, 6, s);
                    kernels::i8p_head_rows_core_dyn(im.head->i8p(), H, V, im.core_ids32, 8192, im.dyn_ids, 512, im.key, 6,
                                                    im.core_logits, 8192, im.dyn_logits, 512, s);
                } else {
                    ok = ok && head_logits(im.hq, 6, im.logits_full);
                    d2_gather_logits(im.logits_full, im.core_ids32, im.core_logits, 6, 8192, V, 0, 8192, s);
                    d2_gather_logits(im.logits_full, im.dyn_ids, im.dyn_logits, 6, 512, V, 512, 512, s);
                }
                // the softmax masks non-novel clusters itself (d2_mask_neg_inf folded in)
                d2_qsp_softmax(im.core_logits, im.dyn_logits, im.p_core, im.p_dyn, 6, 512, im.beta[li], s, im.dyn_nov);
                ok = ok && gemm_nn(im.p_core, im.emb_core, im.e_pred, 6, 8192, H);
                mark(3 + li * 2);
                native_embed()->gather_weighted_add(im.dyn_ids, im.p_dyn, 6, 512, im.e_pred, 1.0e-5f, s);
                mark(12 + li * 2);
                d2_rmsnorm_e7(im.ea, im.e_pred, hp.emb_norm, im.e_in7, im.en7, eps, s);
                ok = ok && gemm(im.en7, hp.w_ena, im.en_all, 7, H, 2560);
                if (overlap) side_wait();
                else {
                    d2_rmsnorm_bf16(im.h, hp.state_norm, im.hn7, 7, H, eps, s);
                    ok = ok && gemm(im.hn7, hp.w_hna, im.hn_all, 7, H, 1536);
                }
                if (!ok) break;
                d2_qsp_attn(im.hn_all, im.en_all, im.qsp_alibi, im.agg, 1, s);
                d2_qsp_gate(im.hn_all, im.en_all, im.agg, wts_.gate_biases + li * 512,
                            wts_.rec_gate_biases + (li > 0 ? li - 1 : 0) * 512, im.u, im.umod, im.steer_in, 1,
                            li > 0 ? 1 : 0, s);
                ok = ok && gemm(im.umod, hp.write_proj, im.wproj, 7, 512, H);
                d2_qsp_writeback(im.h, im.wproj, im.ctx_delta + (li + 1) * H, vp, wts_.layers[li + 1].in_norm, im.h,
                                 im.hn, 1, H, im.wscale[li], eps, s);
                ok = ok && gemm(im.steer_in, hp.steer_out_proj, im.qsteer, 7, 1024, H);
                mark(13 + li * 2);
            } else {
                d2_conv2_finish(im.mo, im.ak, L.mlp_conv_base, im.h, nullptr, wts_.norm, im.h, im.hn, 1, H, eps, 0, 1, s);
                mark(10);
            }
        }
        if (!ok) break;
        // 3. pass-1 top-k over the full vocabulary, only the rows the tail will use (steps <= 7).
        //    ds_pass1_screen=2 (default): the 6-bit screen's midpoint logits alone (3/4 of the head's bytes, no exact
        //    pass), top-1024 shortlist the tail rescores exactly; =1: the screened two-stage head with the exact pass
        //    (1.5 ms at this K: the threshold lists too many rows); =0: the exact full-vocab head (0.87 ms).
        static const int pass1_mode = (int) basalt::core::exp_flag("ds_pass1_screen", 2.0);
        const bool pass_fork = overlap && im.head->i8p() != nullptr;
        auto run_pass1 = [&](cudaStream_t t) {
            if (im.head->i8p() != nullptr && pass1_mode == 2) {
                kernels::w8a8_quantize_bf16(im.hn, im.key, H, steps, t);
                kernels::i8p_screen_scores(im.head->i8p(), H, V, im.key, steps, im.logits7, V, t);
            } else if (im.head->i8p() != nullptr && pass1_mode == 1) {
                kernels::w8a8_quantize_bf16(im.hn, im.key, H, steps, t);
                kernels::i8p_vhead(im.head->i8p(), H, V, im.key, steps, im.logits7, im.vhead_keep, im.vhead_scratch, t);
            } else {
                head_logits(im.hn, steps, im.logits7);
            }
            mark(20);
            d2_topk_vocab(im.logits7, im.cand, steps, V, dspine2::kPass1Keep, t);
            mark(21);
        };
        if (pass_fork) {
            side_begin();
            const kernels::PdlScope pdl_side(true, true);
            run_pass1(im.side);
            side_record();
        } else {
            run_pass1(s);
        }
        // 4. the tail walk (only the steps the next window can carry)
        for (int step = 0; step < steps && ok; ++step) {
            if (step == 0) cudaMemcpyAsync(im.cur_tok, atok, 4, cudaMemcpyDeviceToDevice, s);
            native_embed()->gather_dev(im.cur_tok, 1, im.e_f32, s);
            if (im.head->i8p() != nullptr) {
                // the embedding row, the head row (i8p planes) and the norms/innovation cat in one kernel
                d2_tail_prep_i8p(im.e_f32, im.head->i8p(), V, im.cur_tok, im.e_in7 + (size_t) step * H,
                                 im.u + step * 512, wts_.tail_embed_norm, wts_.tail_lm_norm, wts_.innov_norm,
                                 wts_.spine_norm, im.cat, im.ewmax, im.innov, 1, H, eps, s);
            } else {
                d2_to_bf16(im.e_f32, im.e_bf, H, s);
                cudaStreamSynchronize(s);
                int32_t tid = 0;
                cudaMemcpy(&tid, im.cur_tok, 4, cudaMemcpyDeviceToHost);
                if (tid < 0) tid = 0;
                if (tid >= V) tid = V - 1;
                kernels::iq_dequant_f32(im.head->type(),
                                        (const uint8_t*) im.head->weights() + (size_t) tid * im.head->row_bytes(), H,
                                        im.wrow, s);
                d2_cat_norm_prep(im.e_bf, im.wrow, im.e_in7 + (size_t) step * H, im.u + step * 512,
                                 wts_.tail_embed_norm, wts_.tail_lm_norm, wts_.innov_norm, wts_.spine_norm, im.cat,
                                 im.ewmax, im.innov, 1, H, eps, s);
            }
            // innovation: down with the bf16+SiLU epilogue, then the bf16 up projection through the window kernel
            ok = ok && gemm(im.innov, wts_.innov_down, im.vact, 1, H + 512, 384,
                            kernels::wgemm::Epilogue::SiluBf16);
            ok = ok && gemm_bw(im.vact, wts_.innov_up, im.in_delta, 1, 384, H);
            d2_tail_finish(im.hn + (size_t) step * H, im.in_delta, wts_.tail_h_norm, im.m_out, im.hn_t, im.cat, 1, H,
                           eps, s);
            // tail SwiGLU + down projection: cat -> (gate, up) SwiGLU into packed bf16 -> down (bf16)
            ok = ok && swiglu(im.cat, wts_.tail_gate, wts_.tail_up, im.act_w, 1, 3 * H, 2048) &&
                 gemm(im.act_w, wts_.tail_down, im.swd, 1, 2048, H);
            d2_add_and_rmsnorm(im.m_out, im.swd, wts_.tail_pfx_norm, im.mn, 1, H, eps, s);
            {
                const Nvfp4Mat* pw[3] = {&wts_.tail_pfx_q, &wts_.tail_pfx_k, &wts_.tail_pfx_v};
                const int64_t pn[3] = {H, H, H};
                uint16_t* py[3] = {im.qkv, im.qkv + H, im.qkv + 2 * H};
                ok = ok && nv_call(im.mn, 1, H, 3, pw, pn, py, kernels::wgemm::Epilogue::StoreBf16, nullptr);
            }
            d2_pfx7_attn(im.qkv, im.pfx_kbuf, im.pfx_vbuf, im.tail_alibi, im.ao_p, 1, step, s);
            ok = ok && gemm(im.ao_p, wts_.tail_pfx_o, im.pfx_delta, 1, H, H);
            if (step == 0 && pass_fork) side_wait();   // candidates ready; step 0's dots read them
            if (!ok) break;
            const int K1 = dspine2::kPass1Keep;
            if (im.head->i8p() != nullptr) {
                // the tail's m_out + pfx_delta add, the BF16 quantize and the candidate rows in one kernel (the same
                // bits as d2_add_bf16 into xrow_bf then i8p_head_rows_bf16)
                kernels::i8p_head_rows_add_bf16(im.head->i8p(), H, V, im.cand + step * K1, K1, im.m_out, im.pfx_delta, 1,
                                                im.logits1, s);
                // the pick kernel reads the draw params from device memory, so a captured graph replays it per draft
                if (in.sample != nullptr)
                    d2_cand_pick(im.logits1, im.cand + step * K1, im.cur_tok, K1, in.sample, step, s);
                else
                    d2_cand_argmax_dense(im.logits1, im.cand + step * K1, im.cur_tok, 1, K1, s);
                if (in.cand_scores != nullptr)
                    cudaMemcpyAsync(in.cand_scores + (size_t) i * 7 * K1 + (size_t) step * K1, im.logits1,
                                    (size_t) K1 * 4, cudaMemcpyDeviceToDevice, s);
            } else {
                d2_add_bf16(im.m_out, im.pfx_delta, im.xrow_bf, H, s);
                head_logits(im.xrow_bf, 1, im.logits1);
                d2_cand_argmax(im.logits1, im.cand + step * K1, im.cur_tok, 1, K1, V, K1, s);
            }
            // the sample params' `out` receives each step's pick for a lone slot (the model's out_tok is [7] for it);
            // other calls copy the pick after the step
            if (in.sample == nullptr || in.slots != 1)
                cudaMemcpyAsync(outi + step, im.cur_tok, 4, cudaMemcpyDeviceToDevice, s);
        }
        if (side_open) side_wait();
    }
    if (side_open) side_wait();
    if (ok && prof) {
        mark(22);
        im.prof_pending = true;
    }
    return ok;
    };

    // Each tail step count has a fixed shape for a lone slot with an i8p head (no host syncs in the tail), so capture
    // one graph per count on first use and replay; skip the graph on profiled passes (1, 16, every 64th) so log_prof()
    // records stage timings.
    const bool can_graph = !prof && im.graphs_ok && im.head->i8p() != nullptr && in.slots == 1;
    if (can_graph) {
        cudaGraphExec_t& gexec = im.graphs[steps - 1];
        if (gexec == nullptr) {
            cudaGraph_t g = nullptr;
            bool cok = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (cok) {
                (void) body();
                cok = cudaStreamEndCapture(s, &g) == cudaSuccess &&
                      cudaGraphInstantiateWithFlags(&gexec, g, 0) == cudaSuccess;
            }
            if (g != nullptr) cudaGraphDestroy(g);
            if (!cok) {
                (void) cudaGetLastError();
                if (gexec != nullptr) {
                    cudaGraphExecDestroy(gexec);
                    gexec = nullptr;
                }
                im.graphs_ok = false;
                basalt::log::warn("basalt dspine2",
                                  "the draft step's graph failed to capture; it launches its kernels one by one");
            }
        }
        if (gexec != nullptr && cudaGraphLaunch(gexec, s) == cudaSuccess) return true;
        (void) cudaGetLastError();
        im.graphs_ok = false;
    }
    if (!body()) {
        err = "dspine2: a draft GEMM failed on the device";
        return false;
    }
    return true;
}

void Dspine2Drafter::log_prof(double commit_ms, double sync_ms) {
    if (impl_ == nullptr || !impl_->prof_pending) return;
    Impl& im = *impl_;
    im.prof_pending = false;
    auto dt = [&](int a, int b) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, im.prof_ev[a], im.prof_ev[b]);
        return ms;
    };
    const float entry = dt(0, 1);
    const float layers = dt(1, 2) + dt(13, 4) + dt(15, 6) + dt(17, 8) + dt(19, 10);
    float qsa_ms = 0.0f, gdn_ms = 0.0f;
    for (int li = 0; li < 5; ++li)
        if (im.qsa_ev[li][0] != nullptr && im.qsa_ev[li][1] != nullptr) {
            float d = 0.0f;
            cudaEventElapsedTime(&d, im.qsa_ev[li][0], im.qsa_ev[li][1]);
            qsa_ms += d;
        }
    for (int gi = 0; gi < 3; ++gi)
        if (im.gdn_ev[gi][0] != nullptr && im.gdn_ev[gi][1] != nullptr) {
            float d = 0.0f;
            cudaEventElapsedTime(&d, im.gdn_ev[gi][0], im.gdn_ev[gi][1]);
            gdn_ms += d;
        }
    float qsp_head = 0.0f, qsp_emb = 0.0f, qsp_rest = 0.0f;
    for (int li = 0; li < 4; ++li) {
        qsp_head += dt(2 + li * 2, 3 + li * 2);
        qsp_emb += dt(3 + li * 2, 12 + li * 2);
        qsp_rest += dt(12 + li * 2, 13 + li * 2);
    }
    const float pass1 = dt(10, 20), topk = dt(20, 21), tail = dt(21, 22), total = dt(0, 22);
    basalt::log::info("basalt dspine2",
                      "prof w%d: commit=%.2f sync=%.2f entry=%.2f layers=%.2f(qsa=%.2f gdn=%.2f mm=%.2f) qsp_head=%.2f qsp_emb=%.2f qsp_rest=%.2f pass1=%.2f topk=%.2f tail=%.2f gpu=%.2f ms",
                      im.prof_n, commit_ms, sync_ms, entry, layers, qsa_ms, gdn_ms, layers - qsa_ms - gdn_ms,
                      qsp_head, qsp_emb, qsp_rest, pass1, topk, tail, total);
}

}  // namespace basalt::core
