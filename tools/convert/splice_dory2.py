#!/usr/bin/env python3
"""Shrink a Dory 2.0 Basalt pack without re-rounding its already-quantized matrices.

    python3 tools/convert/splice_dory2.py --base NVFP4.basalt --bf16 BF16.basalt \
        --out MINI.basalt --embed-quant q6_k --extra-quant mlp

The base pack is copied tensor-for-tensor (all official NVFP4/MXFP8/BF16 values stay bit for bit).
The token embedding is replaced by a ggml K-quant (Q6_K or Q5_K) built from the BF16 pack; one row
is decoded per token, so this is smaller and cheaper over PCIe while avoiding dense 4-bit error.
`--extra-quant mlp` also rounds the large MXFP8 MLP projections to NVFP4 (with their matrix scales),
and `--extra-quant large` rounds every MXFP8 matrix of at least 8 MiB except the LM head and the
state-update projection.  The engine's pack loader accepts the K-quant embedding and the new scales.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
from checkpoint_experts import nvfp4_quantize, nvfp4_rows  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402
from model_file import ModelFile  # noqa: E402


def read_range(path: pathlib.Path, off: int, size: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(off)
        b = f.read(size)
    if len(b) != size:
        raise SystemExit(f"splice: short read {path} at {off} ({len(b)} of {size})")
    return b


def f32_from_bf16(raw: bytes) -> np.ndarray:
    return S._bf16_to_f32(np.frombuffer(raw, dtype="<u2"))


def quant_embedding(raw_bf16: bytes, shape: list[int], mode: str) -> tuple[bytes, int, str]:
    # shape is the pack (GGUF) order [in, out] = [D, V]; the logical matrix is [V, D].
    rows, cols = shape[1], shape[0]
    w = f32_from_bf16(raw_bf16).reshape(rows, cols)
    if mode == "q6_k":
        data, type_id, type_name = S.q6_k(w.ravel()), 14, "Q6_K"
    elif mode == "q5_k":
        data, type_id, type_name = S.q5_k(w.ravel()), 13, "Q5_K"
    elif mode == "iq4_nl":
        data, type_id, type_name = S.iq4_nl(w.ravel()), 20, "IQ4_NL"
    else:
        raise SystemExit(f"splice: unsupported embedding quant {mode}")
    return data, type_id, type_name


def quant_matrix_nvfp4(raw_bf16: bytes, shape: list[int]) -> tuple[bytes, bytes]:
    rows, cols = shape[1], shape[0]
    w = f32_from_bf16(raw_bf16).reshape(rows, cols)
    codes, scales, s2 = nvfp4_quantize(w)
    data = nvfp4_rows(codes, scales).tobytes()
    scale = np.asarray([s2], dtype="<f4").tobytes()
    return data, scale


def build(base_path: pathlib.Path, bf16_path: pathlib.Path, out: pathlib.Path, name: str,
          embed: str, extra: str, force: bool) -> None:
    if out.exists() and not force:
        raise SystemExit(f"splice: {out} exists (use --force to overwrite)")
    base, bf16 = ModelFile(str(base_path)), ModelFile(str(bf16_path))
    meta = json.loads(base.read("meta"))
    bmeta = json.loads(bf16.read("meta"))
    base_gguf = base.at("gguf")
    bf16_gguf = bf16.at("gguf")
    if not base_gguf or not bf16_gguf:
        raise SystemExit("splice: a source pack has no gguf section")
    base_tensors = meta["tensors"]
    bf16_tensors = bmeta["tensors"]
    for k in base_tensors:
        if k not in bf16_tensors and not k.endswith(".scale"):
            raise SystemExit(f"splice: {k} is missing from the BF16 pack")
    if meta.get("arch") != "dory2" or bmeta.get("arch") != "dory2":
        raise SystemExit("splice: not a dory2 pack")

    new_weights: dict[str, bytes] = {}
    new_scales: dict[str, bytes] = {}
    updates: dict[str, tuple[int, str, int]] = {}

    # The token embedding: BF16/Q6_K/Q5_K.  The official NVFP4 pack has BF16 here, but read the BF16 pack so the
    # splice also works from a pack that already changed it.
    e = base_tensors["token_embd.weight"]
    eraw = read_range(bf16_path, bf16_gguf[1] + bf16_tensors["token_embd.weight"]["offset"],
                      bf16_tensors["token_embd.weight"]["bytes"])
    if embed != "bf16":
        data, type_id, type_name = quant_embedding(eraw, e["shape"], embed)
        new_weights["token_embd.weight"] = data
        updates["token_embd.weight"] = (type_id, type_name, len(data))
    else:
        new_weights["token_embd.weight"] = eraw
        updates["token_embd.weight"] = (30, "BF16", len(eraw))

    selected = []
    if extra != "none":
        for k, t in base_tensors.items():
            if t.get("type_id") != 46 or not k.endswith(".weight") or len(t.get("shape", [])) != 2:
                continue
            if k == "output.weight":
                continue
            if extra == "mlp" and not (k.endswith(".ffn_up.weight") or k.endswith(".ffn_down.weight")):
                continue
            if extra == "large":
                # 8 MiB: the eight large MLP matrices and the 9.3 MiB GDP projections, not the small conditioning ones.
                if t["bytes"] < (8 << 20) or k == "state_update.weight":
                    continue
            selected.append(k)
    print(f"splice: embedding={embed}, extra={extra}, selected matrices={len(selected)}", flush=True)
    for k in selected:
        t = base_tensors[k]
        raw = read_range(bf16_path, bf16_gguf[1] + bf16_tensors[k]["offset"], bf16_tensors[k]["bytes"])
        t0 = time.time()
        data, scale = quant_matrix_nvfp4(raw, t["shape"])
        new_weights[k] = data
        updates[k] = (40, "NVFP4", len(data))
        sname = k[:-len(".weight")] + ".scale"
        new_scales[sname] = scale
        print(f"  {k}: {t['bytes']} -> {len(data)} bytes, {time.time() - t0:.1f}s", flush=True)

    order = list(base_tensors)
    new_order = order + [k for k in new_scales if k not in base_tensors]
    parts = []
    for k in order:
        if k in new_weights:
            parts.append(new_weights[k])
        else:
            t = base_tensors[k]
            parts.append((str(base_path), base_gguf[1] + t["offset"], t["bytes"]))
    for k in new_order[len(order):]:
        parts.append(new_scales[k])

    out.parent.mkdir(parents=True, exist_ok=True)
    partial, w = S.stage_pack(out)
    ok = False
    try:
        for sec in sorted(k for k in base.names() if k.startswith("tokenizer/")):
            off, size, _ = base.sections[sec]
            w.add_file(sec, str(base_path), off, size)
            print(f"  copied {sec} {size} bytes", flush=True)
        t0 = time.time()
        offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
        print(f"  gguf section {w.entries[-1][2] / (1 << 20):.1f} MiB in {time.time() - t0:.1f}s", flush=True)
        for k, off in zip(new_order, offs):
            if k in new_weights:
                type_id, type_name, nbytes = updates[k]
                base_tensors[k].update({"type": type_name, "type_id": type_id, "bytes": nbytes, "offset": off})
            elif k in new_scales:
                base_tensors[k] = {"type": "F32", "type_id": 0, "shape": [1], "bytes": 4, "offset": off}
            else:
                base_tensors[k]["offset"] = off
        ck = meta.setdefault("checkpoint", {})
        ck["derived"] = {"tool": "tools/convert/splice_dory2.py", "base": base_path.name, "bf16": bf16_path.name,
                         "embedding": embed, "extra": extra, "selected": selected}
        ck["embedding"] = f"token_embd.weight is {embed.upper() if embed != 'bf16' else 'BF16'}; the engine maps it to host RAM"
        meta["name"] = name
        meta["converter"] = {"tool": "tools/convert/splice_dory2.py"}
        meta["sources"] = list(meta.get("sources") or []) + list(bmeta.get("sources") or [])
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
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
    ap.add_argument("--base", required=True, type=pathlib.Path, help="official NVFP4 dory2 pack")
    ap.add_argument("--bf16", required=True, type=pathlib.Path, help="BF16 dory2 pack (same model)")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--name", default="Dory 2.0 4B Mini")
    ap.add_argument("--embed-quant", choices=["bf16", "q6_k", "q5_k", "iq4_nl"], default="q6_k")
    ap.add_argument("--extra-quant", choices=["none", "mlp", "large"], default="none")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build(a.base, a.bf16, a.out, a.name, a.embed_quant, a.extra_quant, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
