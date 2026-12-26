#!/usr/bin/env python3
"""Build a native FITQ 2.0 Gemma 4 .basalt pack directly from 8xB200 FITQ2 safetensors (+ optional assistant drafter)."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import pathlib
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/convert"))

import checkpoint as C  # noqa: E402
import checkpoint_draft as cd  # noqa: E402
import checkpoint_gemma4 as cg  # noqa: E402
from checkpoint_gemma4_config import normalize_text_config as _normalize_text_config  # noqa: E402
import convert_job as cj  # noqa: E402
import exl3  # noqa: E402
import model_file as MF  # noqa: E402
import model_sections as S  # noqa: E402
import pack_fitq2_gemma4 as pfg  # noqa: E402
import tokenizer  # noqa: E402

_EMB_SIGNS = None


def _init_emb_worker(signs: np.ndarray) -> None:
    global _EMB_SIGNS
    _EMB_SIGNS = signs


def _emb_chunk_job(job: tuple[str, int, int, int]) -> bytes:
    path, byte_off, n_rows, n_cols = job
    rows = np.fromfile(path, dtype="<i2", count=n_rows * n_cols, offset=byte_off).reshape(n_rows, n_cols)
    dec = exl3.embedding_rows(rows, _EMB_SIGNS)
    if not np.isfinite(dec).all():
        raise S.ConvertError("token_embd.weight contains non-finite values after EXL3 decode")
    return cd._round_bf16(dec).tobytes()


def _f32_bytes(ck: C.Checkpoint, src: str, expected_ne: list[int]) -> bytes:
    if src not in ck.t:
        raise S.ConvertError(f"{ck.dir.name}: missing tensor {src}")
    arr = np.ascontiguousarray(ck.values(src), dtype=np.float32).reshape(-1)
    want = int(np.prod(expected_ne))
    if arr.size != want:
        raise S.ConvertError(f"{src}: {arr.size} floats, expected {want} ({expected_ne})")
    if not np.isfinite(arr).all():
        raise S.ConvertError(f"{src}: non-finite values")
    return arr.astype("<f4").tobytes()


def _emb_stream(ck: C.Checkpoint, E: int, V: int, pool: multiprocessing.pool.Pool, rows_per_job: int = 4096):
    p, off, dt, shape, _ = ck.t["model.language_model.embed_tokens.trellis"]
    if dt != "I16" or list(shape[:1]) != [V]:
        raise S.ConvertError(f"embed_tokens.trellis has dtype={dt} shape={shape}, expected I16 [{V}, ...]")
    n_cols = int(shape[1])
    jobs = []
    for r0 in range(0, V, rows_per_job):
        nr = min(rows_per_job, V - r0)
        jobs.append((str(p), off + r0 * n_cols * 2, nr, n_cols))
    return S.bounded_imap(pool, _emb_chunk_job, jobs, depth=32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq2-dir", required=True)
    ap.add_argument("--drafter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out = pathlib.Path(args.out)
    if out.exists() and not args.force:
        cj.die(f"{out} exists (use --force to overwrite)")

    ck = C.Checkpoint(args.fitq2_dir)
    dr = C.Checkpoint(args.drafter, single=True) if args.drafter else None
    tc = _normalize_text_config(ck.text)
    mt = ck.config.get("model_type")
    if mt not in cg.MODEL_TYPES or tc.get("model_type") != cg.MODEL_TYPES[mt]:
        raise S.ConvertError(f"unsupported model_type {mt}/{tc.get('model_type')}")
    if tc.get("enable_moe_block"):
        raise S.ConvertError("dense Gemma 4 only (MoE not handled here)")

    kv = cg.model_kv(ck, dr, args.name)
    E = int(tc["hidden_size"])
    V = int(tc["vocab_size"])
    n_layers = int(tc["num_hidden_layers"])
    kinds = list(tc["layer_types"])
    kev = bool(tc.get("attention_k_eq_v"))
    nq = int(tc["num_attention_heads"])

    sf = pfg.SafetensorsIndex(pathlib.Path(args.fitq2_dir))
    signs_raw = sf.get("model.language_model.embed_tokens.signs")
    if signs_raw.shape != (E // 256, 256):
        raise S.ConvertError(f"embed_tokens.signs shape {signs_raw.shape}, expected {(E // 256, 256)}")

    plan_dr = None
    if dr is not None:
        plan_dr = object.__new__(cg.Plan)
        plan_dr.ck = dr
        plan_dr.h = E
        plan_dr.n_vocab = V
        plan_dr.tensors = {}
        plan_dr._drafter(dr)

    partial, w = S.stage_pack(out)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(
            args.workers, initializer=_init_emb_worker, initargs=(signs_raw,)
        ) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                w.add_file(f"tokenizer/{p.name}", p)

            parts = []
            specs = []

            def add_fitq(t_name: str, hf_base: str, expect_kn: list[int]) -> None:
                tid, tname, shape, blob = pfg.pack_fitq2_blob(sf, hf_base)
                if shape != expect_kn:
                    raise S.ConvertError(f"{t_name} ({hf_base}): shape {shape} != {expect_kn}")
                parts.append(blob)
                specs.append((t_name, tname, tid, shape, len(blob)))

            def add_f32(t_name: str, hf_key: str, shape: list[int]) -> None:
                b = _f32_bytes(ck, hf_key, shape)
                parts.append(b)
                specs.append((t_name, "F32", cg.TYPE_ID["F32"], shape, len(b)))

            emb_bytes = V * E * 2
            parts.append(MF.Stream(emb_bytes, _emb_stream(ck, E, V, pool)))
            specs.append(("token_embd.weight", "BF16", cg.TYPE_ID["BF16"], [E, V], emb_bytes))

            add_fitq("output.weight", "lm_head", [E, V])
            add_f32("output_norm.weight", f"{cg.TEXT}norm.weight", [E])

            for l in range(n_layers):
                full = kinds[l] == "full_attention"
                hd = int(tc["global_head_dim"] if full else tc["head_dim"])
                nkv = int(tc["num_global_key_value_heads"] if full and kev else tc["num_key_value_heads"])
                ff = int(tc["intermediate_size"])
                if ff % 128 or E % 128:
                    raise S.ConvertError(f"Gemma 4 direct FITQ2 expects E={E}, ff={ff} multiples of 128")
                L = f"{cg.TEXT}layers.{l}."
                b = f"blk.{l}."
                add_f32(b + "attn_norm.weight", L + "input_layernorm.weight", [E])
                add_fitq(b + "attn_q.weight", L + "self_attn.q_proj", [E, nq * hd])
                add_fitq(b + "attn_k.weight", L + "self_attn.k_proj", [E, nkv * hd])
                if not (full and kev):
                    add_fitq(b + "attn_v.weight", L + "self_attn.v_proj", [E, nkv * hd])
                add_fitq(b + "attn_output.weight", L + "self_attn.o_proj", [nq * hd, E])
                add_f32(b + "attn_q_norm.weight", L + "self_attn.q_norm.weight", [hd])
                add_f32(b + "attn_k_norm.weight", L + "self_attn.k_norm.weight", [hd])
                add_f32(b + "post_attention_norm.weight", L + "post_attention_layernorm.weight", [E])
                add_f32(b + "ffn_norm.weight", L + "pre_feedforward_layernorm.weight", [E])
                add_fitq(b + "ffn_gate.weight", L + "mlp.gate_proj", [E, ff])
                add_fitq(b + "ffn_up.weight", L + "mlp.up_proj", [E, ff])
                add_fitq(b + "ffn_down.weight", L + "mlp.down_proj", [ff, E])
                add_f32(b + "post_ffw_norm.weight", L + "post_feedforward_layernorm.weight", [E])
                add_f32(b + "layer_scalar", L + "layer_scalar", [1])

            if plan_dr is not None:
                for name, t in plan_dr.tensors.items():
                    tid = cg.TYPE_ID[t.form]
                    nbytes = t.expected_bytes()
                    if t.form in ("F32", "BF16"):
                        b = plan_dr.float_bytes(name)
                        parts.append(b)
                        specs.append((name, t.form, tid, list(t.ne), len(b)))
                    else:
                        parts.append(MF.Stream(nbytes, plan_dr.chunks(name, pool)))
                        specs.append((name, t.form, tid, list(t.ne), nbytes))

            offs = w.add_parts("gguf", parts, MF.TENSOR_ALIGN)
            tens = {
                n: {"type": ty, "type_id": tid, "shape": [int(x) for x in sh], "bytes": int(nb), "offset": int(off)}
                for (n, ty, tid, sh, nb), off in zip(specs, offs)
            }
            lic = kv.get("general.license", "")
            meta = {
                "format": "basalt",
                "version": 2,
                "name": args.name,
                "arch": cg.ARCH,
                "converter": {"tool": "tools/convert/pack_fitq2_gemma4_direct.py"},
                "sources": [cj.source_record(p) for p in ck.files + (dr.files if dr else [])],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": cg.LICENSE.get(lic, lic)},
                "hf_config": ck.config,
                "assistant": {"source": dr.dir.name, "config": dr.config} if dr else None,
                "vision": None,
                "checkpoint": {
                    "dir": ck.dir.name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "pack_mode": "fitq2_direct",
                    "codebook": ck.config.get("quantization_config", {}).get("codebook", "fitq"),
                    "embeddings": "EXL3 mul1 embedding_rows decoded once and rounded to BF16",
                    "projections": "FITQ 2.0 native pack (trellis + suh + svh + fitq_srow)",
                    "head": "FITQ 2.0 native pack from lm_head",
                    "assistant": "F8_E4M3 to nearest (ties to even) when --drafter provided" if dr else None,
                },
            }
            w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        sf.close()
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, args.force)
    dt_s = time.perf_counter() - t0
    print(f"DONE {out} ({out.stat().st_size / 1e9:.3f} GB, {len(tens)} tensors) in {dt_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

