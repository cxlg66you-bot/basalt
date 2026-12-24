"""--dspine2 DIR --into PACK.basalt: the DSpine2 block drafter joins a qwen4exp pack as the `dspine2` section.

DIR holds the drafter's model.safetensors (a Qwen4DSpine2DraftModel: five Qwen3 layers with the QSA reader, the CLSM
GDN reader, the QSP bridge and the causal tail corrector; BF16, F32, I32, I64 and BOOL tensors) and its config.json.
The file is stored whole; meta.dspine2 records where each tensor lies (offsets from the start of the section), its
dtype and shape, and the settings the engine runs it by (the DSpine2 config: block width, target and QSA target
layers, the CLSM GDN layer map, the QSP bridge widths and the tail corrector).  The embedding and the head are the
target's.  It sits beside the `dflash2` section, no other section moves, and --roll-back restores the pack bit for bit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from dfly_attach import read_header

SECTION = "dspine2"
HIDDEN = 2048
LAYERS = 5
HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
FF = 6144
ROTARY = 64
BLOCK = 8
PROPOSALS = 7
CONV_KERNEL = 2
CONV_GROUP = 16
MASK_TOKEN = 248077
TARGET_LAYERS = (19, 23, 27, 31, 35)
QSA_TARGET_LAYERS = (23, 27, 31, 35, 39)
QSA_HEAD_DIM = 256
QSA_ROTARY = 64
QSA_HEADS = 16
QSA_KV_HEADS = 2
AUX_RANK = 512
CTX_RANK = 512
QSP_CORE_K = 8192
QSP_CLUSTERS = 1024
QSP_CAP = 256
QSP_TOP = 2
QSP_TRANSLATOR = 384
QSP_SPINE = 512
QSP_HEADS = 8
TAIL_INTER = 2048
TAIL_HEADS = 16
K_SEL = 2048
W_LOC = 512
PASS1_TOPK = 1024
GDN_LAYER_MAP = (None, None, 34, 34, 38)
GDN_MODES = ("none", "none", "readonly", "inblock_wy", "inblock_wy")
GDN_LAYERS = tuple(i for i, m in enumerate(GDN_MODES) if m != "none")
WY_LAYERS = tuple(i for i, m in enumerate(GDN_MODES) if m == "inblock_wy")
QPROJ_ROWS = 8192
KV_PROJ_ROWS = 512
KERNEL_PROJ_ROWS = 512
DATA_SIZES = {"BF16": 2, "F32": 4, "I32": 4, "I64": 8, "BOOL": 1}
DSPINE2_CONFIG = {
    "version": 2, "block_size": BLOCK, "num_proposals": PROPOSALS, "target_layer_ids": list(TARGET_LAYERS),
    "qsa_target_layers": list(QSA_TARGET_LAYERS), "qsa_head_dim": QSA_HEAD_DIM, "qsa_rotary_dim": QSA_ROTARY,
    "qsa_num_heads": QSA_HEADS, "qsa_num_kv_heads": QSA_KV_HEADS, "qsa_use_qo_adapter": True, "lexval_layers": [],
    "use_sublayer_conv": True, "conv_kernel_size": CONV_KERNEL, "conv_group_size": CONV_GROUP,
    "aux_fusion_rank": AUX_RANK, "ctx_slot_rank": CTX_RANK, "enable_clsm_gdn": True,
    "gdn_layer_map": list(GDN_LAYER_MAP), "gdn_modes": list(GDN_MODES), "gdn_use_conv_silu": True,
    "clsm_use_sink_gate": True, "clsm_gate_base_init": 0.15, "enable_qsp_bridge": True, "qsp_core_k": QSP_CORE_K,
    "qsp_num_clusters": QSP_CLUSTERS, "qsp_cluster_cap": QSP_CAP, "qsp_top_clusters": QSP_TOP,
    "qsp_translator_rank": QSP_TRANSLATOR, "qsp_spine_dim": QSP_SPINE, "qsp_num_heads": QSP_HEADS,
    "qsp_enable_dynamic_clusters": True, "qsp_enable_query_steer": True, "qsp_enable_tail_innovation": True,
    "tail_mode": "causal_dual", "tail_intermediate_size": TAIL_INTER, "tail_num_heads": TAIL_HEADS,
    "k_sel": K_SEL, "w_loc": W_LOC, "pass1_topk_cand": PASS1_TOPK, "use_fp8_weights": True,
}


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def tensors_and_shapes(vocab: int) -> dict[str, tuple[list[int], str]]:
    """Every tensor the engine reads of a DSpine2 drafter: name -> (shape, dtype)."""
    H = HIDDEN
    t: dict[str, tuple[list[int], str]] = {
        "norm.weight": ([H], "BF16"),
        "context_norm.weight": ([H], "BF16"),
        "context_proj.weight": ([H, H * 6], "BF16"),
        "layer_fusion_weights": ([LAYERS, 6], "F32"),
        "aux_fusion.down.weight": ([AUX_RANK, H * len(TARGET_LAYERS)], "BF16"),
        "aux_fusion.up.weight": ([H, AUX_RANK], "BF16"),
        "slot_init.down.weight": ([6 * CTX_RANK, 2 * H], "BF16"),
        "slot_init.enorm.weight": ([H], "BF16"),
        "slot_init.hnorm.weight": ([H], "BF16"),
        "slot_init.slot_embed": ([6, H], "BF16"),
        "slot_init.up": ([6, CTX_RANK, H], "BF16"),
        "mtp_slot0.eh_proj.weight": ([H, 2 * H], "BF16"),
        "mtp_slot0.enorm.weight": ([H], "BF16"),
        "mtp_slot0.hnorm.weight": ([H], "BF16"),
        "mtp_slot0.gate": ([H], "BF16"),
        "tail_corrector.down_proj.weight": ([H, H], "BF16"),
        "tail_corrector.up_proj.weight": ([H, FF], "BF16"),
        "tail_corrector.gate_proj.weight": ([H, FF], "BF16"),
        "tail_corrector.embed_norm.weight": ([H], "BF16"),
        "tail_corrector.h_norm.weight": ([H], "BF16"),
        "tail_corrector.lm_norm.weight": ([H], "BF16"),
        "tail_corrector.pfx_k.weight": ([H, H], "BF16"),
        "tail_corrector.pfx_o.weight": ([H, H], "BF16"),
        "tail_corrector.pfx_q.weight": ([H, H], "BF16"),
        "tail_corrector.pfx_v.weight": ([H, H], "BF16"),
        "tail_corrector.pfx_norm.weight": ([H], "BF16"),
        "bridge.core_ids": ([QSP_CORE_K], "I64"),
        "bridge.cluster_token_ids": ([QSP_CLUSTERS, QSP_CAP], "I32"),
        "bridge.cluster_valid_mask": ([QSP_CLUSTERS, QSP_CAP], "BOOL"),
        "bridge.cluster_is_novel": ([QSP_CLUSTERS, QSP_CAP], "BOOL"),
        "bridge.centroids_unit": ([QSP_CLUSTERS, H], "BF16"),
        "bridge.centroids_raw": ([QSP_CLUSTERS, H], "BF16"),
        "bridge.gate_e.weight": ([QSP_SPINE, H], "BF16"),
        "bridge.gate_q.weight": ([QSP_SPINE, H], "BF16"),
        "bridge.gate_biases": ([4, QSP_SPINE], "F32"),
        "bridge.rec_gate_biases": ([3, QSP_SPINE], "F32"),
        "bridge.raw_inv_temp": ([4], "F32"),
        "bridge.read_res_scales": ([4], "F32"),
        "bridge.steer_scales": ([4], "F32"),
        "bridge.write_scales": ([4], "F32"),
        "bridge.adj_v.weight": ([QSP_SPINE, H], "BF16"),
        "bridge.innov_down.weight": ([QSP_TRANSLATOR, 5 * QSP_SPINE], "BF16"),
        "bridge.innov_norm.weight": ([H], "BF16"),
        "bridge.innov_up.weight": ([H, QSP_TRANSLATOR], "BF16"),
        "bridge.pfx_k.weight": ([QSP_SPINE, H], "BF16"),
        "bridge.pfx_q.weight": ([QSP_SPINE, H], "BF16"),
        "bridge.pfx_v.weight": ([QSP_SPINE, H], "BF16"),
        "bridge.spine_norm.weight": ([QSP_SPINE], "BF16"),
    }
    for i in range(len(TARGET_LAYERS)):
        t[f"aux_fusion.norms.{i}.weight"] = ([H], "BF16")
    for i in range(4):
        t[f"bridge.cluster_routers.{i}.weight"] = ([QSP_CLUSTERS, H], "BF16")
        t[f"bridge.ctx_mods.{i}.weight"] = ([QSP_SPINE, H], "BF16")
        t[f"bridge.emb_norms.{i}.weight"] = ([H], "BF16")
        t[f"bridge.read_norms.{i}.weight"] = ([H], "BF16")
        t[f"bridge.state_norms.{i}.weight"] = ([H], "BF16")
        t[f"bridge.read_down.{i}.weight"] = ([QSP_TRANSLATOR, H], "BF16")
        t[f"bridge.read_gate.{i}.weight"] = ([QSP_TRANSLATOR, H], "BF16")
        t[f"bridge.read_up.{i}.weight"] = ([H, QSP_TRANSLATOR], "BF16")
        t[f"bridge.steer_e_projs.{i}.weight"] = ([QSP_SPINE, H], "BF16")
        t[f"bridge.steer_out_projs.{i}.weight"] = ([H, 2 * QSP_SPINE], "BF16")
        t[f"bridge.write_projs.{i}.weight"] = ([H, QSP_SPINE], "BF16")
    for i in range(LAYERS):
        p = f"layers.{i}."
        t |= {
            f"{p}input_layernorm.weight": ([H], "BF16"),
            f"{p}post_attention_layernorm.weight": ([H], "BF16"),
            f"{p}mlp.gate_proj.weight": ([FF, H], "BF16"),
            f"{p}mlp.up_proj.weight": ([FF, H], "BF16"),
            f"{p}mlp.down_proj.weight": ([H, FF], "BF16"),
            f"{p}attn_conv.base_kernel": ([CONV_KERNEL, CONV_KERNEL, H], "BF16"),
            f"{p}attn_conv.kernel_projection.weight": ([KERNEL_PROJ_ROWS, H], "BF16"),
            f"{p}mlp_conv.base_kernel": ([CONV_KERNEL, CONV_KERNEL, H], "BF16"),
            f"{p}mlp_conv.kernel_projection.weight": ([KERNEL_PROJ_ROWS, H], "BF16"),
            f"{p}ctx_inject_gate": ([H], "BF16"),
            f"{p}ctx_inject_proj.weight": ([H, H], "BF16"),
            f"{p}qsa_reader.q_proj.weight": ([QPROJ_ROWS, H], "BF16"),
            f"{p}qsa_reader.k_proj.weight": ([KV_PROJ_ROWS, H], "BF16"),
            f"{p}qsa_reader.v_proj.weight": ([KV_PROJ_ROWS, H], "BF16"),
            f"{p}qsa_reader.o_proj.weight": ([H, HEADS * HEAD_DIM], "BF16"),
            f"{p}qsa_reader.q_norm.weight": ([HEAD_DIM], "BF16"),
            f"{p}qsa_reader.k_norm.weight": ([HEAD_DIM], "BF16"),
            f"{p}qsa_reader.o_adapt_down.weight": ([HEAD_DIM, H], "BF16"),
            f"{p}qsa_reader.o_adapt_up.weight": ([H, HEAD_DIM], "BF16"),
            f"{p}qsa_reader.q_scale": ([QSA_HEADS, QSA_HEAD_DIM], "BF16"),
            f"{p}qsa_reader.sink_logits": ([QSA_HEADS], "F32"),
        }
    for i in GDN_LAYERS:
        p = f"layers.{i}."
        t |= {
            f"{p}clsm_gate.base_scale": ([H], "F32"),
            f"{p}clsm_gate.gate_up.weight": ([H, 128], "BF16"),
            f"{p}clsm_gate.h_down.weight": ([128, H], "BF16"),
            f"{p}clsm_gate.s_down.bias": ([128], "F32"),
            f"{p}clsm_gate.s_down.weight": ([128, 32], "F32"),
            f"{p}gdn_reader.conv_q_weight": ([H, 4], "BF16"),
            f"{p}gdn_reader.in_proj_z.weight": ([2 * H, H], "BF16"),
            f"{p}gdn_reader.norm.weight": ([128], "BF16"),
            f"{p}gdn_reader.out_proj.weight": ([H, 2 * H], "BF16"),
            f"{p}gdn_reader.q_proj.weight": ([H, H], "BF16"),
        }
    for i in WY_LAYERS:
        p = f"layers.{i}."
        t |= {
            f"{p}gdn_reader.A_log": ([32], "F32"),
            f"{p}gdn_reader.conv_kv_weight": ([3 * H, 4], "BF16"),
            f"{p}gdn_reader.dt_bias": ([32], "F32"),
            f"{p}gdn_reader.in_proj_a.weight": ([32, H], "BF16"),
            f"{p}gdn_reader.in_proj_b.weight": ([32, H], "BF16"),
            f"{p}gdn_reader.kv_proj.weight": ([3 * H, H], "BF16"),
        }
    return t


def check_config(cfg: dict, hidden: int, vocab: int, n_layers: int, where: str) -> None:
    """The drafter's config.json must be the Qwen4-DSpine2 layout the engine runs."""
    if cfg.get("architectures") != ["Qwen4DSpine2DraftModel"]:
        die(f"{where}: config.json is not a Qwen4DSpine2DraftModel's")
    dc = cfg.get("dflash_config")
    d2 = cfg.get("dspine2_config")
    if not isinstance(dc, dict) or not isinstance(d2, dict):
        die(f"{where}: config.json has no dflash_config or dspine2_config")
    if int(cfg.get("hidden_size", 0)) != hidden or hidden != HIDDEN:
        die(f"the drafter is {cfg.get('hidden_size')} wide, the engine runs {HIDDEN} and the target {hidden}")
    if int(cfg.get("vocab_size", 0)) != vocab:
        die(f"the drafter's vocabulary is {cfg.get('vocab_size')} tokens, the target's {vocab}")
    for k, want in (("num_hidden_layers", LAYERS), ("num_attention_heads", HEADS), ("num_key_value_heads", KV_HEADS),
                    ("head_dim", HEAD_DIM), ("intermediate_size", FF), ("block_size", BLOCK),
                    ("num_proposals", PROPOSALS)):
        if int(cfg.get(k, 0)) != want:
            die(f"config.{k} is {cfg.get(k)}; the engine runs {want}")
    if float(cfg.get("partial_rotary_factor", 0.0)) != ROTARY / HEAD_DIM:
        die("config.partial_rotary_factor is not 0.25")
    rope = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        die("the engine runs plain partial RoPE")
    theta = cfg.get("rope_theta") or rope.get("rope_theta")
    if theta is None or float(theta) != 1e7:
        die("config.rope_theta is not 1e7")
    if float(cfg.get("rms_norm_eps", 0.0)) != 1e-6 or cfg.get("hidden_act", "silu") != "silu":
        die("the engine runs rms_norm_eps 1e-6 and SiLU")
    for k, want in (("block_size", BLOCK), ("mask_token_id", MASK_TOKEN)):
        if int(dc.get(k, 0)) != want:
            die(f"dflash_config.{k} is {dc.get(k)}; the engine runs {want}")
    if int(dc.get("num_target_layers", 0)) != n_layers:
        die(f"dflash_config.num_target_layers is {dc.get('num_target_layers')}, the target has {n_layers} layers")
    if tuple(int(x) for x in dc.get("target_layer_ids") or []) != TARGET_LAYERS:
        die(f"dflash_config.target_layer_ids is {dc.get('target_layer_ids')}; the engine runs {list(TARGET_LAYERS)}")
    if any(not 0 <= t < n_layers for t in TARGET_LAYERS + QSA_TARGET_LAYERS):
        die(f"the drafter's target layers do not fit the target's {n_layers} layers")
    if dc.get("attention_mode", "gqa") != "gqa" or dc.get("zero_draft_kv") is not True:
        die("the engine runs GQA attention with zero draft KV")
    if int(dc.get("conv_kernel_size", 0)) != CONV_KERNEL or int(dc.get("conv_group_size", 0)) != CONV_GROUP:
        die("the engine runs two-tap grouped convolutions of group 16")
    if int(d2.get("version", 0)) != 2:
        die(f"dspine2_config.version is {d2.get('version')}; the engine runs 2")
    if json.loads(json.dumps(d2, sort_keys=True)) != json.loads(json.dumps(DSPINE2_CONFIG, sort_keys=True)):
        diff = sorted(k for k in set(d2) | set(DSPINE2_CONFIG) if d2.get(k) != DSPINE2_CONFIG.get(k))
        die(f"dspine2_config differs from the engine's settings at: {', '.join(diff[:8])}")


def dspine2_record(path: Path, cfg: dict, hidden: int, vocab: int, n_layers: int, meta_extra: dict | None = None) -> dict:
    """meta.dspine2 for the drafter's file and config, checked against the target's widths."""
    check_config(cfg, hidden, vocab, n_layers, str(path.parent))
    head, base = read_header(path)
    want = tensors_and_shapes(vocab)
    tensors = {}
    for name, t in head.items():
        if name not in want:
            die(f"{path}: {name} is not a tensor the engine reads")
        shape, dtype = want[name]
        if t.get("dtype") != dtype:
            die(f"{path}: {name} is {t.get('dtype')}; the engine reads it as {dtype}")
        if t.get("shape") != shape:
            die(f"{path}: {name} is {t.get('shape')}, expected {shape}")
        lo, hi = t["data_offsets"]
        if not isinstance(lo, int) or not isinstance(hi, int) or hi - lo != math.prod(shape) * DATA_SIZES[dtype]:
            die(f"{path}: {name} has {hi - lo} bytes, expected {math.prod(shape) * DATA_SIZES[dtype]} for {dtype} {shape}")
        tensors[name] = {"shape": shape, "dtype": dtype, "offset": base + lo, "bytes": hi - lo}
    if missing := sorted(want.keys() - tensors.keys()):
        die(f"{path} lacks drafter tensors: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    rec = {
        "section": SECTION, "format": "safetensors", "bytes": path.stat().st_size, "layers": LAYERS,
        "block": BLOCK, "proposals": PROPOSALS, "mask_token_id": MASK_TOKEN, "target_layers": list(TARGET_LAYERS),
        "qsa_target_layers": list(QSA_TARGET_LAYERS), "hidden": HIDDEN, "vocab": vocab, "heads": HEADS,
        "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "rotary": ROTARY, "ff": FF, "rope_theta": 1e7, "eps": 1e-6,
        "conv_kernel": CONV_KERNEL, "conv_group": CONV_GROUP, "config": DSPINE2_CONFIG, "tensors": tensors,
    }
    if meta_extra:
        rec["config"].update(meta_extra)
    return rec


def add_dspine2(a, source_record=None) -> None:
    """--dspine2 with --into: the drafter joins a qwen4exp pack that exists, whose other sections stay where and as they are."""
    from model_file import ModelFile, append_section
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    d = Path(a.dspine2)
    src, cfg_path = d / "model.safetensors", d / "config.json"
    if not src.is_file() or not cfg_path.is_file():
        die(f"{d}: expected model.safetensors and config.json")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    if kv.get("general.architecture") != "qwen4exp":
        die(f"{pack} is no qwen4exp pack")
    if SECTION in m.names() or meta.get(SECTION):
        die(f"{pack} has a dspine2 drafter already")
    vocab = len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) else int(kv.get("qwen4exp.vocab_size", 0))
    meta[SECTION] = dspine2_record(src, json.loads(cfg_path.read_text()), int(kv["qwen4exp.embedding_length"]), vocab,
                                   int(kv["qwen4exp.block_count"]))
    if source_record is not None:
        meta.setdefault("sources", []).append(source_record(src))
    try:
        append_section(str(pack), SECTION, str(src), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
