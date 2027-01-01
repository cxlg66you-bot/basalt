#!/usr/bin/env python3
"""Build a Dory 2.0 .basalt pack straight from NVIDIA's BF16 GGUF.

    python3 tools/convert/convert_dory2_gguf.py --gguf FILE --out PACK.basalt [--name NAME] [--force]

The pack keeps every BF16 matrix's bytes and every F32 vector's bytes.  The one exception is
`blk.N.ssm_a`: llama.cpp converts the checkpoint's A_log to -exp(A_log), while Basalt's GDP
kernels expect A_log and apply -exp themselves, so the value is inverted with log(-x) exactly
enough for the F32 path.  This is the maximum-accuracy pack; quantize separately for speed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
import checkpoint_dory2 as D2  # noqa: E402
import tokenizer  # noqa: E402
from convert_job import Job, source_record  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

ARCH = "dory2"
TYPE_ID = {"F32": 0, "BF16": 30}
KIND = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}


def config_from_gguf(gg: GGUFFile, name: str) -> dict:
    md = gg.metadata
    pat = md["dory2.layer_pattern"]
    kinds = [KIND[c] for c in pat]
    hv = int(md["dory2.ssm.time_step_rank"])
    inner = int(md["dory2.ssm.inner_size"])
    if inner % hv:
        raise SystemExit("convert: dory2.ssm.inner_size is not a multiple of dory2.ssm.time_step_rank")
    vocab = len(md["tokenizer.ggml.tokens"])
    return {
        "architectures": ["Dory2ForCausalLM"],
        "model_type": ARCH,
        "vocab_size": vocab,
        "hidden_size": int(md["dory2.embedding_length"]),
        "intermediate_size": int(md["dory2.feed_forward_length"]),
        "num_hidden_layers": int(md["dory2.block_count"]),
        "num_attention_heads": int(md["dory2.attention.head_count"]),
        "num_key_value_heads": int(md["dory2.attention.head_count_kv"]),
        "head_dim": int(md["dory2.attention.key_length"]),
        "max_position_embeddings": int(md["dory2.context_length"]),
        "rms_norm_eps": float(md["dory2.attention.layer_norm_rms_epsilon"]),
        "hidden_act": "relu2",
        "tie_word_embeddings": False,
        "linear_num_key_heads": int(md["dory2.ssm.group_count"]),
        "linear_key_head_dim": int(md["dory2.ssm.state_size"]),
        "linear_num_value_heads": hv,
        "linear_value_head_dim": inner // hv,
        "linear_conv_kernel_dim": int(md["dory2.ssm.conv_kernel"]),
        "linear_num_householder": int(md["dory2.ssm.householder_count"]),
        "n_input_layers": int(md["dory2.input_layer_count"]),
        "n_recurrent_layers": int(md["dory2.recurrent_layer_count"]),
        "n_output_layers": int(md["dory2.output_layer_count"]),
        "n_recurrent_loops": int(md["dory2.num_loops"]),
        "loop_conditioning_hidden_size": int(md["dory2.loop_conditioning.hidden_size"]),
        "loop_conditioning_max_loops": int(md["dory2.loop_conditioning.max_loops"]),
        "loop_adapter_rank": int(md["dory2.loop_adapter_rank"]),
        "loop_input_mixing": bool(md["dory2.loop_input_mixing"]),
        "layer_types": kinds,
        "bos_token_id": int(md["tokenizer.ggml.bos_token_id"]),
        "eos_token_id": int(md["tokenizer.ggml.eos_token_id"]),
        "pad_token_id": int(md["tokenizer.ggml.padding_token_id"]),
        "dtype": "bfloat16",
    }


LAYER_BASE = {
    "norm": "attn_norm",
    "gdp_q": "attn_q", "gdp_k": "attn_k", "gdp_v": "attn_v", "gdp_z": "attn_gate",
    "gdp_a": "ssm_alpha", "gdp_b": "ssm_beta", "gdp_out": "ssm_out",
    "gdp_conv": "ssm_conv1d", "gdp_norm": "ssm_norm",
    "cond_gamma": "loop_gamma", "cond_beta": "loop_beta", "cond_gate": "loop_gate",
    "cond_adapter_gate": "loop_adapter_gate",
    "adapter_up": "loop_adapter_up", "adapter_down": "loop_adapter_down",
}
GLOBAL_BASE = {
    "cond_mlp_0": "loop_cond_up", "cond_mlp_2": "loop_cond_down",
}


def round_to_bf16_as_f32(a: np.ndarray) -> np.ndarray:
    """Round float32 to the nearest BF16 value (ties to even) and keep it as float32.

    The release's A_log is a BF16 tensor. llama.cpp stores -exp(A_log) as F32; recovering A_log with
    log(-x) leaves a few F32 ulps of rounding. Rounding recovers the release's exact BF16 value, so the
    pack's gdp_a_log is bit for bit the same as the official BF16 pack's.
    """
    u = np.ascontiguousarray(a, dtype="<f4").view(np.uint32)
    if (((u >> np.uint32(23)) & np.uint32(0xFF)) == np.uint32(0xFF)).any():
        raise SystemExit("convert: non-finite A_log while recovering ssm_a")
    rounded = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def source_name(pack: str) -> str:
    if pack.startswith("blk."):
        n = pack.split(".", 2)[1]
        rest = pack[len(f"blk.{n}."):]
        if rest == "gdp_a_log":
            return f"blk.{n}.ssm_a"
        if rest == "gdp_dt":
            return f"blk.{n}.ssm_dt.bias"
        base, leaf = rest.rsplit(".", 1)
        return f"blk.{n}.{LAYER_BASE.get(base, base)}.{leaf}"
    if pack == "state_alpha":
        return "state_alpha.weight"
    base, leaf = pack.rsplit(".", 1)
    return f"{GLOBAL_BASE.get(base, base)}.{leaf}"


def build(gguf: pathlib.Path, out: pathlib.Path, name: str, force: bool) -> None:
    if out.exists() and not force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    gg = GGUFFile(gguf)
    cfg = config_from_gguf(gg, name)
    try:
        D2.check_config(cfg)
    except (KeyError, TypeError, ValueError) as e:
        raise SystemExit(f"convert: geometry: {e}") from None
    schema = D2.schema(cfg)
    by_name = {t.name: t for t in gg.tensors}
    if len(by_name) != len(gg.tensors):
        raise SystemExit("convert: duplicate GGUF tensor names")
    expected = set()
    parts, meta_tensors = [], {}
    for hf, pack, dtype, hf_shape, pack_shape in schema:
        src = source_name(pack)
        expected.add(src)
        if src not in by_name:
            raise SystemExit(f"convert: missing GGUF tensor {src} for pack tensor {pack}")
        t = by_name[src]
        want_shape = tuple(reversed(pack_shape))
        if tuple(t.shape) != want_shape:
            raise SystemExit(f"convert: {src} shape {t.shape}, expected {list(want_shape)} for {pack}")
        if dtype == "F32":
            if t.type_name != "F32":
                raise SystemExit(f"convert: {src} is {t.type_name}, expected F32")
        elif t.type_name != "BF16":
            raise SystemExit(f"convert: {src} is {t.type_name}, expected BF16")
        at = gg.data_start + t.offset
        if pack.endswith("gdp_a_log"):
            a = np.fromfile(gguf, dtype="<f4", count=t.elements, offset=at)
            if not np.isfinite(a).all() or (a >= 0).any():
                raise SystemExit(f"convert: {src} must be finite and negative (ssm_a = -exp(A_log))")
            data = round_to_bf16_as_f32(np.log(-a)).tobytes()
            parts.append(data)
            nbytes = len(data)
        else:
            parts.append((str(gguf), at, t.expected_bytes()))
            nbytes = t.expected_bytes()
        meta_tensors[pack] = {"type": dtype, "type_id": TYPE_ID[dtype], "shape": list(want_shape),
                              "bytes": nbytes, "offset": 0}
    extra = sorted(set(by_name) - expected)
    if extra:
        raise SystemExit(f"convert: GGUF has tensors the Dory2 pack layout does not name: {extra[:8]}")
    kv = dict(gg.metadata)
    kv["general.architecture"] = ARCH
    kv["general.type"] = "model"
    kv["general.name"] = name
    kv["general.license"] = "OpenMDW-1.1"
    kv["tokenizer.ggml.pre"] = ARCH
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for pack, off in zip((x[1] for x in schema), offs):
                meta_tensors[pack]["offset"] = off
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert_dory2_gguf.py"},
                "sources": [source_record(gguf)],
                "gguf_kv": kv,
                "tensors": meta_tensors,
                "license": {"name": "OpenMDW-1.1"},
                "geometry": cfg,
                "checkpoint": {
                    "source": "BF16 GGUF",
                    "matrices": "BF16 bit for bit",
                    "vectors": "F32 bit for bit, except gdp_a_log is recovered from ssm_a = -exp(A_log) and rounded back to the release's BF16 A_log",
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, force)
    print(f"done: {out.stat().st_size / (1 << 30):.3f} GiB -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--name", default="Dory 2.0 4B (BF16 GGUF)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build(a.gguf, a.out, a.name, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
