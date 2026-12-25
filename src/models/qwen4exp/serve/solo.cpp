#include "basalt/models/qwen4exp/kernels/dspine2_ops.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
// src/models/qwen4exp/serve/solo.cpp - a start without slots (a KV format whose attention cannot run batch windows): the
// one conversation's windows run on the verifier's solo path, its kept rows commit at once, and the draft layer drafts from
// the window's rows, all behind the same session hooks as a slot.
#include "basalt/core/diag.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/platform/system.hpp"
#include "session.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

bool Engine::solo_enter(int b, int64_t pos) {
    (void) pos;
    if (!solo_allowed() || (adapter_of(b) >= 0 && peer.valid())) return false;   // (a peer's share of a solo window has no adapter)
    std::string e;
    if (solo_bound_ != nullptr && solo_b_ == b && solo_bound_->adapter == adapter_of(b)) return true;
    clear_solo_proposal();
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    // the slot's own state under the solo windows: a view carrying it, slot 0's too (bound to the solo session itself, a slot-0
    // window differs from the same window in a batch)
    if (solo_bound_ != nullptr) solo_leave(e);
    basalt::core::SessionState* view = &rview(b);
    make_view(*view, b);
    basalt::core::SessionState* tp_view = nullptr;
    if (tp.active) {
        make_tp_view(tp_rviews[(size_t) b], b);
        tp_view = &tp_rviews[(size_t) b];
    }
    // each slot that runs alone keeps its own set of solo graphs, up to kSoloSets of them (a slot past that takes the least
    // recently used slot's set, pointed at it); a set takes device memory out of the expert cache.  With the elastic KV the
    // cache's tail gives it, as for a batch window's graphs.  A cache that cannot shrink was sized to leave the first set's
    // room (cache_size), so that set only has to leave the driver's floor free; a further set is captured only on a card
    // with room to spare beyond the reserve and beyond what the plan left for the first requests' own allocations
    if (!ver.has_solo_set(view)) {
        constexpr int kSoloSets = 4;
        constexpr int64_t kSoloSpareBytes = 208ll << 20;
        const int sets = ver.solo_set_count(), alike = ver.solo_set_count(view);
        // Single-GPU DFlash reuses the first slot's graphs. Retarget every width
        // in warm_session so a width change during decode never has to update it.
        const bool reuse = df_on && !mtp_on && !multi_gpu && ver.zero_doorbell() && alike > 0;
        bool fresh = !reuse && alike < kSoloSets;
        if (fresh) {
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            const int64_t keep = sets == 0 ? (int64_t) vram_floor_mib() << 20
                                           : ((int64_t) o.vram_reserve_mib << 20) + o.first_request_bytes + kSoloSpareBytes;
            fresh = (kv_floor > 0 || (int64_t) fb >= keep + (int64_t) kSoloGraphBytes) && graph_room(kSoloGraphBytes, e);
            if (!fresh && sets == 0 && e.empty() && !solo_short_noted_) {   // (graph_room names its own refusal)
                solo_short_noted_ = true;
                e = "no room for their graphs (" + std::to_string(fb >> 20) + " MiB of VRAM free, they take " +
                    std::to_string(kSoloGraphBytes >> 20) + " MiB above the " + std::to_string(vram_floor_mib()) + " MiB floor)";
            }
        }
        if ((!fresh && alike == 0) || !ver.warm_session(view, e, fresh) ||
            (tp.active && !tp.ver.warm_session(tp_view, e, fresh))) {
            if (!e.empty()) basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
    }
    if (!ver.bind_session(view, e) || (tp.active && !tp.ver.bind_session(tp_view, e)) ||
        (mtp_on && batch_spec && !mtp.use_store(b, e))) return false;
    if (mtp_on) mtp.set_ple_session(view);
    if (solo_rule_slot_ != b) reset_solo_rule(b);
    solo_bound_ = view;
    tp_solo_bound_ = tp_view;
    solo_b_ = b;
    return true;
}

// The first slot's solo windows' graphs captured at the start, the first conversation's room for them made
// then, so no prompt's first window waits on them: the same graphs the first window would capture.
void Engine::warm_solo_graphs() {
    if (!solo_enter(0, 0)) return;
    std::string e;
    solo_leave(e);
}

// The block drafter's commit kernels' first launch is taken here, at the start and on an idle device.  The engine
// loads kernels lazily (CUDA_MODULE_LOADING=LAZY unless overridden, cli/startup.cpp) and the commit's kernels are
// the commit is this engine's first use of the window_gemm module on a turns/solo start — whose first prompt is read
// through the verify windows, skipping the prompt-path warm — that first launch runs inside the first window's
// begin (the taps hook) and loads the module, which synchronizes with the context behind the window just launched
// (the hazard startup.cpp works around with EAGER for the batch reader, and the reason the MTP drafter's graphs
// upload explicitly at capture, mtp/graphs.cpp) — while the window waits for this host to serve it.  The launch
// waits for the window, the window for the launch; the stall watchdog is the only way out.  One committed row
// (session 0, position 0, the taps zeroed at load) takes the module load before any window exists; the first
// window's commit of the same position overwrites the row before any draft reads it.  Lane 1's commit returns once
// its kernels ran, so the warm is over before serving starts.  A skip logs a warning and serving goes on as before.
void Engine::warm_dflash2_commit() {
    if (!df_on) return;
    std::string e;
    if (!df_rings(0, e) || !dflash2.commit(1, 0, 0, 1, 0, nullptr, e)) {
        df_early_off = true;   // the warm failed: leave the taps hook unset, so commits take the post-window
        basalt::log::warn("basalt serve", "the block drafter's commit warm skipped: %s", e.c_str());
    }
}

// the batch windows run again: the verifier on the stage's own session, the PLE window the solo commits advanced back in the slot
void Engine::solo_leave(std::string& e) {
    solo_dpos_ = -1;
    clear_solo_proposal();
    if (solo_bound_ == nullptr) {   // without slot sessions the windows ran on the main session: their commit lands now
        if (solo()) (void) ver.wait_commit(e);
        return;
    }
    (void) ver.wait_commit(e);
    if (solo_bound_ != &ss) {
        basalt::core::SessionState& t = slot_state(solo_b_);
        t.ple_prev[0] = solo_bound_->ple_prev[0];
        t.ple_prev[1] = solo_bound_->ple_prev[1];
        t.ple_token = solo_bound_->ple_token;
        if (tp.active && tp_solo_bound_ != nullptr && tp_solo_bound_ != &tp.ss) {
            basalt::core::SessionState& t1 = tp_slot_state(solo_b_);
            t1.ple_prev[0] = tp_solo_bound_->ple_prev[0];
            t1.ple_prev[1] = tp_solo_bound_->ple_prev[1];
            t1.ple_token = tp_solo_bound_->ple_token;
        }
    }
    (void) ver.bind_session(&ss, e);
    if (tp.active) (void) tp.ver.bind_session(&tp.ss, e);
    if (mtp_on) mtp.set_ple_session(&ss);
    solo_bound_ = nullptr;
    tp_solo_bound_ = nullptr;
    solo_b_ = -1;
}

Result Engine::solo_window(const Session& slot, const basalt::model::DecodeRequest& r) {
    const int b = slot.slot();
    constexpr int MR = basalt::kernels::kVerifySegMaxT;
    const int owner = solo_b_ >= 0 ? solo_b_ : b;
    const int drawn_n = std::exchange(solo_drawn_n_, 0);
    drive.d.row_adapter = nullptr;
    if (adapter_of(b) >= 0 && g.adapters->experts()) {
        row_adapter.assign((size_t) std::max(r.n_tokens, 0), adapter_of(b));
        drive.d.adapters = g.adapters;
        drive.d.row_adapter = row_adapter.data();
    }
    std::string e;
    if (r.n_tokens < 1 || r.n_tokens > MR) return {Status::Error, "a window of " + std::to_string(r.n_tokens) + " rows"};
    if (!df_rings(b, e)) return {kv_short ? Status::Refused : Status::Error, e};
    if (r.pos == 0) {
        if (!commit_settle(e) || !ver.wait_commit(e)) return {Status::Error, e};
        if (const Result zr = zero_slot(b, r.n_tokens); !zr.ok()) return zr;
    }
    // The ring holds the last committed positions ending at ds_last_pos (the prefill chunk before the first decode
    // window seeds it). Reset only on a gap, a rewind, or before anything was captured: the first decode window
    // re-verifies the last prompt token (r.pos == ds_last_pos) and must keep the prompt-seeded rows before it.
    if (ds_on && (ds_last_pos < 0 || r.pos > ds_last_pos + 1 || r.pos < ds_last_pos)) ds_ring_reset(ver.stream());
    if (r.pos > 0) { if (const Result pr = privatize_slot(b, r.pos); !pr.ok()) return pr; }
    if (const Result br = ensure_slot_backed(b, r.pos + r.n_tokens); !br.ok()) return br;
    if (r.pos == 0 && solo_bound_ != nullptr && solo_bound_ != &ss) {
        make_view(*solo_bound_, b);   // (zeroed: the view's PLE window too)
        if (tp.active && tp_solo_bound_ != nullptr && tp_solo_bound_ != &tp.ss) make_tp_view(*tp_solo_bound_, b);
    }
    if (df_on && r.sampling == nullptr) dflash2.note_prompt(r.tokens, r.n_tokens);   // folded prompt read: rare words for the draft list
    const bool rounded = std::exchange(round_ran_, false);
    if (bslot_ss.empty()) {   // a start without slots has no batch round to run these: a window no round came before runs its own
        if (mtp_on && !mtp.use_main(e)) return {Status::Error, e};
        if (!rounded && !round_begin(1, e)) return {Status::Error, e};
    } else if (solo_bound_ != &ss && solo_bound_ != &rview(b)) {
        return {Status::Error, "qwen4exp: a solo window of a slot that is not bound"};
    }
    if (!finish_loan_return(o.batch > 1 || !ver.loan_cpu_misses(), e)) return {Status::Error, e};
    basalt::kernels::SamplerParams sp = slot.sampling(r);
    solo_sp_ = sp;
    sp.n_drawn = 0;
    sp.drafts = nullptr;
    sp.q_ids = nullptr;
    sp.q_p = nullptr;
    sp.q_n = 0;
    const float draw_scale = (float) basalt::core::exp_flag(df_on ? "df2_draw_temp" : "ds_draw_temp", df_on ? 0.4 : 1.0);
    if ((df_on || ds_on) && draw_scale > 0.0f && sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f && r.drawn_drafts &&
        r.n_tokens > 1 && solo_drawn_slot_ == owner && solo_drawn_pos_ == r.pos && solo_drawn_anchor_ == r.tokens[0] &&
        r.n_tokens - 1 <= drawn_n) {
        bool match = true;
        for (int j = 0; j < r.n_tokens - 1; ++j)
            if (r.tokens[j + 1] != solo_draft_[j]) { match = false; break; }
        if (match) {
            sp.n_drawn = r.n_tokens - 1;
            if (df_on) {
                sp.drafts = dflash2.solo_ids_dev();
                sp.q_ids = dflash2.solo_q_ids_dev();
                sp.q_p = dflash2.solo_q_p_dev();
                sp.q_n = dflash2.config().top_k;
            } else {   // the drawn draft's proposal law q: the sampler accepts it by min(1, p/q), not an exact match
                sp.drafts = ds_out_dev;
                sp.q_ids = ds_q_ids_dev;
                sp.q_p = ds_q_p_dev;
                sp.q_n = basalt::kernels::kQn;
            }
        }
    }
    ver.set_sampling(sp);
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the window
    if (!sp.greedy && basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
        !ver.reserve_wide_sampler(e))
        return {Status::Error, e};
    // the penalty histories: one row of hist_n per window row, -1 in front
    const int hn = r.history != nullptr ? r.history_len : 0;
    if (hn > 0) {
        const int rows = r.n_tokens;
        for (int j = 0; j < rows; ++j) {
            int32_t* row = hist_stage.data() + (size_t) j * (size_t) hn;
            std::copy(r.history + (size_t) j * hn, r.history + (size_t) (j + 1) * hn, row);
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) rows * (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "the penalty histories could not be staged"};
    }
    ver.set_history(hn > 0 ? d_hist : nullptr, hn);
    {   // the slot's rows of the image position table, as its batch windows read them; a solo request drafts on the
        // main sequence, which takes the same rows
        const int32_t ro = vis_rope_offset(b);
        ver.set_solo_rope_offset(ro);
        if (tp.active) tp.ver.set_solo_rope_offset(ro);
        if (mtp_on) mtp.set_rope_offset(mtp.main_store(), ro);
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    // the block drafter's commit of the window's rows starts from the graph's taps event, beside the window's head
    solo_early_ = false;
    solo_early_err_.clear();
    // A rejected suffix longer than a draft block can wrap the drafter's context ring.
    // In that case wait for acceptance and commit only the kept rows.
    const bool early_df = df_on && !df_early_off && r.n_tokens <= dflash2.config().block;
    if ((early_df || dm_on) && ver.df_taps_event() != nullptr) {
        const int sess = solo_b_ >= 0 ? solo_b_ : 0, n = r.n_tokens;
        const int64_t pos = r.pos;
        ver.set_taps_hook([this, sess, n, pos] {
            solo_early_ = df_on ? dflash2.commit_after(ver.df_taps_event(), sess, n, pos, ver.stream(), solo_early_err_)
                                : dmtp.commit_after(ver.df_taps_event(), sess, n, pos, ver.stream(), solo_early_err_);
            if (!solo_early_ && solo_early_err_.empty())
                solo_early_err_ = df_on ? "dflash2: the early commit failed" : "dmtp: the early commit failed";
        });
    }
    tp_recover(false);
    // Usage decays by round. Keep a borrowed series at the weight of an ordinary full round
    // so it cannot drown out the next prompt. Peer promotion uses an absolute margin in routed
    // entries (kPromoteMargin), and a saved routing profile also counts every row.
    if (r.n_tokens == ver.series_rows() && !peer.valid() && heat.empty())
        drive.d.usage_weight = (float) ver.solo_max_t() / (float) r.n_tokens;
    const bool ran = ver.run(r.n_tokens, r.tokens, r.pos, win_pool_fn, win_pool_user, solo_out, e);
    drive.d.usage_weight = 1.0f;
    ver.set_taps_hook(nullptr);
    if (!ran || drive.d.failed) {
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return {Status::Error, e};
    }
    if (loan_return_.state.active()) ++loan_return_.windows;
    if (!solo_early_err_.empty()) return {Status::Error, solo_early_err_};
    solo_T_ = r.n_tokens;
    solo_pos_ = r.pos;
    solo_own_ = r.drawn_drafts;
    if (r.row_tokens != nullptr) std::copy(solo_out, solo_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = solo_out[r.n_tokens - 1];
    if (r.logits != nullptr && !ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// the rows the request keeps: the draft length rule learns from them, then they commit: the commit graph goes out once the
// drafts' kernels are launched (solo_draft), or before whatever needs it first, so the draft runs ahead of it
Result Engine::solo_kept(int keep) {
    std::string e;
    solo_kept_ = keep;
    if (ds_on) ds_capture_commit(keep);
    if (solo_T_ > 1 && solo_own_) solo_cum_.observe(solo_conf_, solo_T_ - 1, keep - 1);
    if (solo_rule_on_) solo_rule_.observe(solo_own_ ? solo_T_ - 1 : 0, solo_own_ ? keep - 1 : 0);
    if (solo_rule_on_ && solo_rule_.use_top1 && solo_T_ == 1) {   // a window without drafts: the target's confidence
        float lp[basalt::kernels::kLogprobStride];
        if (ver.row_logprobs(0, 1, solo_out, 1, lp, true)) solo_rule_.top1 = expf(lp[3]);
    }
    // the block drafter's context takes every window's kept rows, drafted after or not
    if (df_on && !solo_early_ && !dflash2.commit(0, solo_b_ >= 0 ? solo_b_ : 0, 0, keep, solo_pos_, ver.stream(), e,
                                                 multi_gpu ? df_tap_dev[0] : nullptr))
        return {Status::Error, e};
    if (dm_on && !solo_early_ && !dmtp.commit(0, solo_b_ >= 0 ? solo_b_ : 0, 0, keep, solo_pos_, ver.stream(), e)) return {Status::Error, e};
    if (!ver.commit_defer(keep, e)) return {Status::Error, e};
    return {};
}

// the draft layer takes the window's rows and drafts on from the last row kept
Result Engine::solo_draft(int32_t anchor, int64_t pos, int n) {
    (void) n;
    std::string e;
    solo_n_ = 0;
    if (dm_on) return solo_draft_dmtp(anchor, pos);
    if (df_on) return solo_draft_block(anchor, pos);
    if (ds_on) return solo_draft_dspine2(anchor, pos, n);
    if (!mtp_on) return {Status::NotImplemented, "this model has no drafter"};
    const int a = solo_kept_ - 1;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    solo_out[a] = anchor;
    mtp.set_cum_th(solo_cum_.th());
    mtp.set_host_th(solo_cum_.th());
    if (solo_rule_on_) {
        // a round runs from one draft's start to the next's: its chain and the window it drew, priced by that
        // window's rows (timed from window start to window start, a window's drafts would price the one before it)
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - solo_w0_).count();
        if (solo_dpos_ >= 0 && solo_pos_ == solo_dpos_ && solo_T_ > 0 && ms < 50.0)
            solo_rule_.observe_ms(solo_skipped_ ? 0 : solo_T_, ms);
        solo_w0_ = now;
        solo_dpos_ = pos;
        solo_rule_.fill(solo_rule_now_);
        if (solo_skip_on_ && mtp.can_defer() && basalt::core::DraftRuleAdapt::skip_drafts(solo_rule_now_, S_mtp)) {
            // no drafts: the kept rows wait in the main sequence's store for the next round that drafts (NInfer's
            // bypass), and the commit goes out now
            solo_skipped_ = true;
            if (!mtp.defer_rows(mtp.main_store(), ver.final_R_all(), solo_out, a + 1, solo_pos_, e) || !mtp.idle(e))
                return {Status::Error, e};
            std::string fe;
            const bool flushed = ver.commit_flush(fe);
            if (solo_hook_ != nullptr) (*solo_hook_)();
            if (!flushed) return {Status::Error, fe};
            return {};
        }
        solo_skipped_ = false;
        if (solo_skip_on_ && mtp.can_defer()) {   // the skipped rounds' rows, when they lead up to this window
            const int ms_id = mtp.main_store();
            if (mtp.kept_end(ms_id) != solo_pos_) mtp.drop_rows(ms_id);
            else if (!mtp.flush(ms_id, e)) return {Status::Error, e};
        }
        mtp.set_rule(&solo_rule_now_);
    }
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    std::string ce;
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
        rank_ahead();   // the host waits on the drafts from here
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e, solo_conf_, &solo_chain_);
    mtp.set_launch_hook(nullptr);
    mtp.set_rule(nullptr);   // (a batch window's chains keep the threshold)
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    solo_n_ = solo_chain_;
    return {};
}

// the block drafter: the window's kept rows join its context, then one block from the anchor
Result Engine::solo_draft_block(int32_t anchor, int64_t pos) {
    std::string e, ce;
    clear_solo_proposal();
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const cudaStream_t s = ver.stream();
    const float draw_scale = (float) basalt::core::exp_flag("df2_draw_temp", 0.4);
    basalt::kernels::CandidateDraw draw{};
    const basalt::kernels::CandidateDraw* draw_ptr = nullptr;
    if (draw_scale > 0.0f && solo_sp_.draw_drafts && !solo_sp_.greedy && solo_sp_.temperature > 0.0f) {
        draw.temperature = solo_sp_.temperature * draw_scale;
        draw.seed = solo_sp_.seed;
        draw.pos0 = pos;
        draw_ptr = &draw;
    }
    // A sampled solo window verifies against the dedicated solo proposal bank.
    // Only draft() writes that bank. The batch graph writes the session's proposal instead.
    // Restrict the default to native WDDM (StayAwake::supported() is false on Linux and WSL2).
    // A solo miss can still reuse the session-independent graphs between attention calls.
    const bool use_batch_graph = !draw_ptr && basalt::platform::StayAwake::supported() && dflash2.solo_batch_ready(sess, pos);
    uint64_t batch_gen = 0;
    if (use_batch_graph) {
        if (!dflash2.draft_batch(&sess, &anchor, &pos, 1, s, e, draw_ptr))
            return {Status::Error, e};
        batch_gen = dflash2.launch_gen();
    } else if (!dflash2.draft(sess, anchor, pos, s, e, draw_ptr)) {
        return {Status::Error, e};
    }
    using Host = basalt::core::DecodeHostTiming;
    Host::mark(Host::kDraftLaunch);
    const bool flushed = ver.commit_flush(ce);
    if (solo_hook_ != nullptr) (*solo_hook_)();
    if (!flushed) return {Status::Error, ce};
    // The commit has advanced the bound slot's history. Only the anchor is certain
    // before the draft completes; verify checks the keys and appends the chosen tail.
    auto* state = solo_bound_ ? solo_bound_ : &ss;
    if (state->ple.ready() && state->ple.table && state->ple.table->mode() == basalt::kernels::PleIo::Direct) {
        uint32_t rows[basalt::kernels::PLE_N_HEADS];
        basalt::kernels::ngram_rows(&anchor, state->ple_prev, 1, state->ple.consts, rows);
        state->ple.table->prefetch_batch(rows, 1);
    }
    const bool took = use_batch_graph
                          ? dflash2.take_batch(batch_gen, 0, s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax, solo_n_, e)
                          : dflash2.take(s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax, solo_n_, e);
    if (!took) {
        clear_solo_proposal();
        return {Status::Error, e};
    }
    Host::mark(Host::kDraftWait);
    if (draw_ptr != nullptr) {
        solo_drawn_slot_ = sess;
        solo_drawn_pos_ = pos;
        solo_drawn_anchor_ = anchor;
        solo_drawn_n_ = solo_n_;
    }
    return {};
}

// the DSpine2 drafter's capture of a window's kept rows: layers 34/38 GDN inputs to the rolling boundary ring
void Engine::ds_capture_commit(int keep) {
    if (keep <= 0) return;
    const cudaStream_t s = ver.stream();
    const int rows = ds_cap.rows;
    const int64_t w0 = solo_pos_, w1 = solo_pos_ + keep - 1;
    for (int t = 0; t < keep; ++t) {
        const int64_t p = w0 + t;
        const int ring = (int) (((p % 3) + 3) % 3);
        for (int l = 0; l < 2; ++l)
            cudaMemcpyAsync(ds_bnd_dev + ((size_t) l * 3 + ring) * 2048, ds_cap_gdn_dev + ((size_t) l * rows + t) * 2048,
                            2048 * 2, cudaMemcpyDeviceToDevice, s);
    }
    // the ring's valid tail: contiguous positions ending at ds_last_pos, at most 3. A window that re-verifies the
    // row the prefill already seeded keeps the rows before it valid; a gap or a rewind starts the tail over.
    const int64_t old_last = ds_last_pos;
    const int old_fill = ds_filled;
    if (old_fill > 0 && w0 >= old_last - 2 && w0 <= old_last + 1) {
        const int64_t start = old_last - old_fill + 1 < w0 ? old_last - old_fill + 1 : w0;
        const int64_t last = w1 > old_last ? w1 : old_last;
        ds_filled = (int) std::min<int64_t>(3, last - start + 1);
        ds_last_pos = last;
    } else {
        ds_filled = (int) std::min<int64_t>(3, keep);
        ds_last_pos = w1;
    }
    ds_keep_row = keep - 1;
}

void Engine::ds_ring_reset(cudaStream_t s) {
    ds_filled = 0;
    ds_last_pos = -2;
    ds_keep_row = -1;
    if (ds_bnd_dev == nullptr) return;
    if (s != nullptr) cudaMemsetAsync(ds_bnd_dev, 0, (size_t) 2 * 3 * 2048 * 2, s);
    else cudaMemset(ds_bnd_dev, 0, (size_t) 2 * 3 * 2048 * 2);
}

// The draft confidence calibration curve: cand_pick's value is the softmax mass of the pick among the 1024 pass-1
// candidates, while the window policy's Dflash2 bin table maps a chance to the acceptance it expects.  The table is
// over-confident between 0.85 and 0.99, so the raw value is mapped to the chance whose table bin is the acceptance the
// drafts actually showed.  The curve is a piecewise-linear fit of an isotonic regression over 639 tested drafts (309
// windows, the 12 GB laptop's Qwen4 pack, pooled greedy and sampled, each conditioned on its prefix accepted):
//   raw < 0.45 -> ~0.3;  0.5..0.78 -> ~0.5;  0.8..0.85 -> ~0.64;  0.88..0.977 -> ~0.75;  0.987..0.995 -> ~0.85;
//   0.9957..0.9974 -> ~0.93;  >= 0.998 -> ~0.99 (kept: those drafts are ~99% accepted).
// --exp ds_conf_cal=0 keeps the raw value (the pre-calibration behaviour).
static float ds_conf_calib(float p) {
    static constexpr int kN = 14;
    static constexpr float kX[kN] = {0.0f,   0.45f,  0.50f,  0.78f,  0.80f,   0.85f,  0.88f,
                                     0.977f, 0.987f, 0.995f, 0.9957f, 0.9974f, 0.998f, 1.0f};
    static constexpr float kY[kN] = {0.35f,  0.45f,  0.60f,  0.66f,  0.72f,   0.75f,  0.84f,
                                     0.84f,  0.92f,  0.92f,  0.955f, 0.975f,  0.994f, 0.994f};
    if (!(p > kX[0])) return kY[0];
    for (int i = 1; i < kN; ++i)
        if (p <= kX[i])
            return kY[i - 1] + (kY[i] - kY[i - 1]) * (p - kX[i - 1]) / (kX[i] - kX[i - 1]);
    return kY[kN - 1];
}

// the DSpine2 drafter: up to `n` proposals from the anchor (the tail steps the next window can carry), reading the
// target's captured state
Result Engine::solo_draft_dspine2(int32_t anchor, int64_t pos, int n) {
    std::string e;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    if (!dspine2.on()) return {Status::NotImplemented, "qwen4exp: the dspine2 drafter is not loaded"};
    if (ds_last_pos != pos - 1 || ds_keep_row < 0) return {};
    const int steps = std::clamp(n > 0 ? n : basalt::core::dspine2::kProposals, 1, basalt::core::dspine2::kProposals);
    if (ds_pending_) {
        if (const Result t = ds_take(); !t.ok()) return t;
    }
    const cudaStream_t s = ver.stream();
    const auto& st = solo_bound_ ? *solo_bound_ : ss;
    const int H = 2048;
    // Taps, the GDN boundary ring and the curated QSA selection are verify outputs: they can go out while the
    // commit graph writes GDN state and streamed KV. Resolve and the draft itself wait for that commit.
    int32_t tok = anchor, apos = (int32_t) pos, cnt = (int32_t) std::min<int64_t>(pos, 2048), zero = 0;
    uint8_t vp = 1;
    cudaMemcpyAsync(ds_anc_tok_dev, &tok, 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(ds_anc_pos_dev, &apos, 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(ds_cnt_dev, &cnt, 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(ds_slot_dev, &zero, 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(ds_zero_valid_dev, &vp, 1, cudaMemcpyHostToDevice, s);
    basalt::kernels::d2_to_bf16(ds_tap_dev + (size_t) ds_keep_row * 6 * H, ds_aux_dev, 6 * H, s);
    uint8_t bv[3];
    for (int j = 0; j < 3; ++j) {
        const int64_t p = pos - 3 + j;
        const bool ok = p >= 0 && ds_filled >= 3 - j;
        bv[j] = ok ? 1 : 0;
        const int ring = (int) (((p % 3) + 3) % 3);
        for (int l = 0; l < 2; ++l) {
            uint16_t* dst = ds_bnd_in_dev + ((size_t) l * 3 + j) * H;
            if (ok) cudaMemcpyAsync(dst, ds_bnd_dev + ((size_t) l * 3 + ring) * H, H * 2, cudaMemcpyDeviceToDevice, s);
            else cudaMemsetAsync(dst, 0, H * 2, s);
        }
    }
    cudaMemcpyAsync(ds_bndvalid_dev, bv, 3, cudaMemcpyHostToDevice, s);
    basalt::kernels::d2_qsa_curate(ds_cap_sel_dev + (size_t) ds_keep_row * 2048, (int64_t) ds_cap.rows * 2048,
                                   (int) pos, 512, 2048, ds_qsa_cur_dev, s);
    // solo_kept deferred the GPU commit graph; flush and order so st.gdn_state includes the kept window's tokens.
    // On single GPU, wait on the stream instead of stalling the host before launching the drafter.
    const auto t_c0 = std::chrono::steady_clock::now();
    if (!multi_gpu && !tp.active) {
        if (!ver.commit_flush(e)) return {Status::Error, e};
        ver.order_after_commit(false);
    } else if (!ver.wait_commit(e)) {
        return {Status::Error, e};
    }
    ds_commit_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
    basalt::core::Dspine2Inputs in{};
    in.slots = 1;
    in.anc_tok = ds_anc_tok_dev;
    in.anc_pos = ds_anc_pos_dev;
    in.valid_prev = ds_zero_valid_dev;
    in.h_prev = ds_aux_dev + (size_t) 5 * H;
    in.aux_prev = ds_aux_dev;
    // The tail walk's proposal draw, written to device memory so the captured graph reads it per draft: sampled
    // requests draw at the target's temperature (ds_draw_temp, default 1: the proposal q matches the target's own law
    // and the verifier's rejection sampling keeps it), greedy requests take the argmax. The step writes q (ids and
    // probabilities over its kept candidates) for the verifier to accept the drawn draft by min(1, p/q).
    basalt::kernels::Dspine2SampleParams sp{};
    const float draw_scale = (float) basalt::core::exp_flag("ds_draw_temp", 1.0);
    if (draw_scale > 0.0f && solo_sp_.draw_drafts && !solo_sp_.greedy && solo_sp_.temperature > 0.0f) {
        sp.drawn = 1;
        sp.temp = solo_sp_.temperature * draw_scale;
        sp.top_k = solo_sp_.top_k;
        sp.top_p = solo_sp_.top_p;
        sp.seed = (uint32_t) (solo_sp_.seed ^ ((uint64_t) pos * 2654435761u));
    }
    sp.q_ids = ds_q_ids_dev;
    sp.q_p = ds_q_p_dev;
    sp.q_n = basalt::kernels::kQn;
    sp.conf = ds_conf_dev;
    sp.out = ds_out_dev;   // the picked rows land here from the pick kernel (one slot: out_tok is this [7] buffer)
    cudaMemcpyAsync(ds_sample_dev, &sp, sizeof sp, cudaMemcpyHostToDevice, s);
    in.sample = ds_sample_dev;
    in.steps = steps;
    static const int kQsaLayers[5] = {23, 27, 31, 35, 39};
    for (int i = 0; i < 5; ++i) {
        const int l = kQsaLayers[i];
        int qi = 0;
        for (int m = 0; m < l; ++m) qi += basalt::core::is_qsa_layer(g, m) ? 1 : 0;
        const basalt::core::QsaState& qs = st.qsa_states[qi];
        if (qs.kv_mode > 1)
            return {Status::Error, "dspine2: the target's QSA cache is a ring (kv_mode 2)"};
        basalt::core::Dspine2QsaKvRef& qr = in.qsa[i];
        qr.page_table = qs.page_table;
        if (qs.kv_hybrid) {   // K int8 (exact scores), V rotated Q4_0 blocks
            qr.mode = 3;
            qr.rot = 2;
            qr.k_q = qs.k_q;
            qr.k_scale = qs.k_scale;
            qr.v_q4 = qs.v_q4;
        } else if (qs.kv_k8v5) {   // K Q8_0 + V Q5_1, both rotated
            qr.mode = 4;
            qr.rot = 1;
            qr.k_q80 = qs.k_q80;
            qr.v_q51 = qs.v_q51;
        } else if (qs.kv_q4) {   // 18-byte q4 blocks (NVFP4 when kv_fp4, else Q4_0)
            qr.mode = 2;
            qr.fp4 = qs.kv_fp4 ? 1 : 0;
            qr.rot = qs.kv_rot ? 1 : 0;
            qr.k_q4 = qs.k_q4;
            qr.v_q4 = qs.v_q4;
        } else if (qs.kv_int8) {   // int8 codes + fp16 scale per 64
            qr.mode = 1;
            qr.rot = qs.kv_rot ? 1 : 0;
            qr.k_q = qs.k_q;
            qr.v_q = qs.v_q;
            qr.k_scale = qs.k_scale;
            qr.v_scale = qs.v_scale;
        } else {   // plain fp16 pools
            qr.mode = 0;
            qr.rot = 0;
            qr.k_pool = (const uint8_t*) qs.k_pool;
            qr.v_pool = (const uint8_t*) qs.v_pool;
            if (qs.k_pool == nullptr || qs.v_pool == nullptr)
                return {Status::Error, "dspine2: the target's fp16 QSA pools are missing"};
        }
        in.qsa_sel[i] = ds_qsa_cur_dev + (size_t) i * 2048;
        // Streamed KV: the curated cells are not the last verify window's selection, so resolve them before the draft reads.
        if (qs.kv_mode == 1)
            basalt::core::qsa_kv_resolve(qs, g, in.qsa_sel[i], ds_qsa_step_dev, 1, 2048, s);
    }
    in.qsa_page_size = basalt::kernels::qsa_real_shapes().page_size;
    in.qsa_cnt = nullptr;   // the curated selection is -1 padded to 2048; the reader skips the padding
    const int64_t gdn_floats = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                               (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    if (st.gdn_state == nullptr) return {Status::Error, "dspine2: the target has no GDN state"};
    for (int i = 0; i < 3; ++i) {
        const int l = i < 2 ? 34 : 38;
        int gi = 0;
        for (int m = 0; m < l; ++m) gi += basalt::core::is_qsa_layer(g, m) ? 0 : 1;
        in.gdn_state[i] = st.gdn_state + (int64_t) (gi - st.gdn_ord0) * gdn_floats;
        in.gdn_bnd[i] = ds_bnd_in_dev + (size_t) (i < 2 ? 0 : 1) * 3 * H;
    }
    in.gdn_state_slot_stride = 0;
    in.gdn_state_head_stride = (int64_t) g.ssm_state_size * g.ssm_state_size;
    in.gdn_slot = ds_slot_dev;
    in.gdn_bnd_valid = ds_bndvalid_dev;
    ds_t_d0_ = std::chrono::steady_clock::now();
    if (!dspine2.draft_greedy(in, ds_out_dev, s, e)) return {Status::Error, e};
    if (solo_hook_ != nullptr) (*solo_hook_)();
    rank_ahead();   // rank the next adapt round while the GPU runs the draft step
    auto* state = solo_bound_ ? solo_bound_ : &ss;
    if (state->ple.ready() && state->ple.table && state->ple.table->mode() == basalt::kernels::PleIo::Direct) {
        uint32_t rows[basalt::kernels::PLE_N_HEADS];
        basalt::kernels::ngram_rows(&anchor, state->ple_prev, 1, state->ple.consts, rows);
        state->ple.table->prefetch_batch(rows, 1);
    }
    if (ds_out_host_ == nullptr || ds_conf_host_ == nullptr ||
        cudaMemcpyAsync(ds_out_host_, ds_out_dev, (size_t) steps * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaMemcpyAsync(ds_conf_host_, ds_conf_dev, (size_t) steps * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess)
        return {Status::Error, "dspine2: the draft copy failed"};
    ds_pending_ = true;
    ds_pending_steps_ = steps;
    solo_n_ = steps;
    if (sp.drawn && steps > 0) {   // the next window's sampler verifies these drafts against q (solo_window)
        solo_drawn_slot_ = solo_b_ >= 0 ? solo_b_ : 0;
        solo_drawn_pos_ = pos;
        solo_drawn_anchor_ = anchor;
        solo_drawn_n_ = steps;
    }
    return {};
}

Result Engine::ds_take() {
    if (!ds_pending_) return {};
    const cudaStream_t s = ver.stream();
    if (cudaStreamSynchronize(s) != cudaSuccess) return {Status::Error, "dspine2: the draft stream failed"};
    ds_pending_ = false;
    const double sync_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ds_t_d0_).count();
    dspine2.log_prof(ds_commit_ms_, sync_ms);
    const int steps = ds_pending_steps_;
    // The window policy's chance: each draft's own confidence from the tail's pick kernel (the softmax probability of
    // the pick among the pass-1 candidates; for a drawn draft the draw's expected probability), mapped through the
    // calibration curve so easy spans widen to T=5..8 and hard ones narrow, as MTP's per-token probabilities do.
    // --exp ds_conf>0 pins a flat chance instead; ds_conf_scale scales after calibration; ds_conf_cal=0 keeps raw.
    const float ds_conf_flat = (float) basalt::core::exp_flag("ds_conf", 0.0);
    const float ds_conf_scale = (float) basalt::core::exp_flag("ds_conf_scale", 1.0);
    static const bool ds_conf_cal = basalt::core::exp_flag("ds_conf_cal", 1.0) != 0.0;
    for (int j = 0; j < steps; ++j) {
        solo_draft_[j] = ds_out_host_[j];
        const float raw = ds_conf_host_[j] > 0.0f ? ds_conf_host_[j] : 0.75f;
        const float c = (ds_conf_cal ? ds_conf_calib(raw) : raw) * ds_conf_scale;
        solo_conf_[j] = ds_conf_flat > 0.0f ? ds_conf_flat : std::clamp(c, 0.0f, 1.0f);
    }
    solo_n_ = steps;
    return {};
}

// the DMTP drafter: the MTP round goes out fire-and-forget (the host no longer waits for T1), then the block's
// draft graph on the verifier's stream behind the MTP's event; the round's proposals [T1, d1..d6] and their chances
// arrive with the one read at its end
Result Engine::solo_draft_dmtp(int32_t anchor, int64_t pos) {
    std::string e, ce;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const int a = solo_kept_ - 1;
    solo_out[a] = anchor;
    mtp.set_cum_th(0.0f);   // the first draft always runs; its chance joins the window's
    auto* state = solo_bound_ ? solo_bound_ : &ss;
    // A prompt read may have restored the main session. Use the verifier's slot history for the anchor.
    const bool issue = state->ple.ready() && state->ple.table && state->ple.table->mode() == basalt::kernels::PleIo::Direct;
    if (issue) mtp.set_ple_session(state);
    mtp.set_async(true);
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e);
    mtp.set_launch_hook(nullptr);
    mtp.set_async(false);
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    const cudaStream_t s = ver.stream();
    cudaEvent_t done = mtp.done_event();
    if (done) cudaStreamWaitEvent(s, done, 0);   // the block reads the MTP's outputs
    if (!dmtp.draft(sess, anchor, pos, s, e)) return {Status::Error, e};
    // Queue the block first. While it runs, append T1 to the anchor prefix. Verify rechecks the row keys.
    if (issue && done && cudaEventSynchronize(done) == cudaSuccess) {
        int32_t ids[basalt::core::kMtpChainMax]{};
        if (mtp.draft_more(0, ids, nullptr) > 0) {
            int32_t prev[2] = {state->ple_prev[1], anchor};
            uint32_t rows[basalt::kernels::PLE_N_HEADS];
            basalt::kernels::ngram_rows(ids, prev, 1, state->ple.consts, rows);
            state->ple.table->prefetch_rows(rows);
        }
    }
    solo_n_ = dmtp.take(s, solo_draft_, solo_conf_, 1 + dmtp.drafts());
    return {};
}

Result Engine::solo_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    if (ds_pending_) {
        if (const Result t = ds_take(); !t.ok()) {
            n = 0;
            return t;
        }
    }
    n = std::min(solo_n_, max_n);
    std::copy(solo_draft_, solo_draft_ + n, ids);
    std::copy(solo_conf_, solo_conf_ + n, conf);
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
