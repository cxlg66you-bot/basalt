#!/usr/bin/env python3
"""Repack a qwen35 .basalt pack to store native FITQ 2.0 weights directly from 8xB200 FITQ2 safetensors."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
from safetensors import safe_open

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/convert"))

import model_file as MF  # noqa: E402
import model_sections as S  # noqa: E402

FITQ2_BY_CODE_ID = {
    20050: (224, "FITQ2_0P5",    2,  4),
    20075: (225, "FITQ2_0P75",   3,  6),
    20100: (226, "FITQ2_1",      4,  8),
    20125: (227, "FITQ2_1P25",   5, 10),
    20150: (228, "FITQ2_1P5",    6, 12),
    20175: (229, "FITQ2_1P75",   7, 14),
    2020:  (230, "FITQ2_2",      8, 16),
    10325: (231, "FITQ2_2P5",   10, 20),
    2030:  (232, "FITQ2_3",     12, 24),
    10235: (233, "FITQ2_3P5",   14, 28),
    4:     (234, "FITQ2_4",     16, 32),
    10345: (235, "FITQ2_4P5",   18, 36),
    1035:  (236, "FITQ2_5",     20, 40),
    10355: (237, "FITQ2_5P5",   22, 44),
    1046:  (238, "FITQ2_6",     24, 48),
    8:     (239, "FITQ2_PLAIN8", 32, 64),
}

LAYER_MAP = {
    "attn_qkv.weight":    ("linear_attn.in_proj_qkv", "vrows"),
    "attn_gate.weight":   ("linear_attn.in_proj_z",   "zrows"),
    "ssm_out.weight":     ("linear_attn.out_proj",    "vcols"),
    "attn_q.weight":      ("self_attn.q_proj",        "id"),
    "attn_k.weight":      ("self_attn.k_proj",        "id"),
    "attn_v.weight":      ("self_attn.v_proj",        "id"),
    "attn_output.weight": ("self_attn.o_proj",        "id"),
    "ffn_gate.weight":    ("mlp.gate_proj",           "id"),
    "ffn_up.weight":      ("mlp.up_proj",             "id"),
    "ffn_down.weight":    ("mlp.down_proj",           "id"),
}


class SafetensorsIndex:
    def __init__(self, sf_dir: pathlib.Path):
        self.dir = sf_dir
        idx_path = sf_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.wmap = json.loads(idx_path.read_text())["weight_map"]
        else:
            self.wmap = {}
            for p in sorted(sf_dir.glob("*.safetensors")):
                with safe_open(str(p), framework="numpy") as f:
                    for k in f.keys():
                        self.wmap[k] = p.name
        self._handles = {}

    def has_fitq(self, base: str) -> bool:
        return f"{base}.fitq" in self.wmap and f"{base}.trellis" in self.wmap

    def get(self, key: str) -> np.ndarray:
        fname = self.wmap[key]
        h = self._handles.get(fname)
        if h is None:
            h = safe_open(str(self.dir / fname), framework="numpy")
            self._handles[fname] = h
        return h.get_tensor(key)

    def close(self):
        self._handles.clear()


def pack_fitq2_blob(sf: SafetensorsIndex, hf_base: str, how: str, v_heads: int, k_heads: int, head_dim: int):
    code_id = int(sf.get(f"{hf_base}.fitq").reshape(-1)[0])
    tid, tname, k_x4, words_u32 = FITQ2_BY_CODE_ID[code_id]
    trellis = sf.get(f"{hf_base}.trellis")
    suh = np.ascontiguousarray(sf.get(f"{hf_base}.suh").reshape(-1), dtype=np.float16)
    svh = np.ascontiguousarray(sf.get(f"{hf_base}.svh").reshape(-1), dtype=np.float16)
    srow = np.ascontiguousarray(sf.get(f"{hf_base}.fitq_srow").reshape(-1), dtype=np.float32)

    K = int(suh.size)
    N = int(svh.size)
    assert srow.size == N and K % 128 == 0 and N % 128 == 0

    if code_id == 8:
        assert trellis.shape == (N, K) and trellis.dtype == np.uint8
        if how in ("vrows", "zrows"):
            first = (2 * k_heads * head_dim) if how == "vrows" else 0
            idx = S.gdn_index(N, first, v_heads, k_heads, head_dim)
            trellis = np.ascontiguousarray(trellis[idx, :])
            svh = np.ascontiguousarray(svh[idx])
            srow = np.ascontiguousarray(srow[idx])
        elif how == "vcols":
            idx = S.gdn_index(K, 0, v_heads, k_heads, head_dim)
            trellis = np.ascontiguousarray(trellis[:, idx])
            suh = np.ascontiguousarray(suh[idx])
        t_bytes = np.ascontiguousarray(trellis, dtype=np.uint8).tobytes()
    else:
        assert trellis.shape == (K // 16, N // 16, words_u32 * 2), f"{hf_base}: trellis {trellis.shape}"
        assert head_dim == 128
        if how in ("vrows", "zrows"):
            first_blk = (2 * k_heads) if how == "vrows" else 0
            n_blk = N // 128
            perm = np.arange(n_blk, dtype=np.int64)
            perm[first_blk:] = first_blk + S.gdn_block_source(v_heads, k_heads)[: n_blk - first_blk]
            trellis = trellis.reshape(K // 16, n_blk, 8, words_u32 * 2)[:, perm, :, :].reshape(K // 16, N // 16, words_u32 * 2)
            svh = svh.reshape(n_blk, 128)[perm, :].reshape(-1)
            srow = srow.reshape(n_blk, 128)[perm, :].reshape(-1)
        elif how == "vcols":
            k_blk = K // 128
            perm = S.gdn_block_source(v_heads, k_heads)[:k_blk]
            trellis = trellis.reshape(k_blk, 8, N // 16, words_u32 * 2)[perm, :, :, :].reshape(K // 16, N // 16, words_u32 * 2)
            suh = suh.reshape(k_blk, 128)[perm, :].reshape(-1)
        t_bytes = np.ascontiguousarray(trellis, dtype="<i2").tobytes()

    expected_tb = (N * K * k_x4) // 32
    assert len(t_bytes) == expected_tb
    blob = (
        t_bytes
        + np.ascontiguousarray(suh, dtype="<f2").tobytes()
        + np.ascontiguousarray(svh, dtype="<f2").tobytes()
        + np.ascontiguousarray(srow, dtype="<f4").tobytes()
    )
    return tid, tname, [K, N], blob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-basalt", required=True)
    ap.add_argument("--fitq2-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--keep-head-format", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    mf = MF.ModelFile(args.base_basalt)
    sf = SafetensorsIndex(pathlib.Path(args.fitq2_dir))
    cfg = json.loads((pathlib.Path(args.fitq2_dir) / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    k_heads = int(tc["linear_num_key_heads"])
    v_heads = int(tc["linear_num_value_heads"])
    head_dim = int(tc["linear_key_head_dim"])

    meta = json.loads(mf.read("meta"))
    if args.name:
        meta["name"] = args.name
    old_tensors = meta["tensors"]
    gg_path, gg_off, gg_sz = mf.at("gguf")
    align = MF.TENSOR_ALIGN

    replaced_bases = set()
    for name in old_tensors:
        if name.startswith("blk.") and name.endswith(".weight"):
            parts = name.split(".", 2)
            if parts[2] in LAYER_MAP:
                hf_sub, _ = LAYER_MAP[parts[2]]
                if sf.has_fitq(f"model.language_model.layers.{int(parts[1])}.{hf_sub}"):
                    replaced_bases.add(name[:-7])
        elif name == "output.weight" and not args.keep_head_format and sf.has_fitq("lm_head"):
            replaced_bases.add("output")

    new_tensors = {}
    tmp_gguf = pathlib.Path(args.out + ".gguf.tmp")
    cur_off = 0
    fitq_count = 0
    fitq_bytes = 0
    kept_bytes = 0

    with open(gg_path, "rb") as src_f, open(tmp_gguf, "wb") as out_f:
        for name, info in old_tensors.items():
            if name.endswith(".scale") and name[:-6] in replaced_bases:
                continue
            if "section" in info and info["section"] != "gguf":
                new_tensors[name] = info
                continue
            # Align output offset
            pad = ((cur_off + align - 1) // align) * align - cur_off
            if pad:
                out_f.write(b"\x00" * pad)
                cur_off += pad
            if name.endswith(".weight") and name[:-7] in replaced_bases:
                if name == "output.weight":
                    hf_base, how = "lm_head", "id"
                else:
                    parts = name.split(".", 2)
                    hf_sub, how = LAYER_MAP[parts[2]]
                    hf_base = f"model.language_model.layers.{int(parts[1])}.{hf_sub}"
                tid, tname, shape, blob = pack_fitq2_blob(sf, hf_base, how, v_heads, k_heads, head_dim)
                out_f.write(blob)
                new_tensors[name] = {
                    "type": tname,
                    "type_id": tid,
                    "shape": shape,
                    "bytes": len(blob),
                    "offset": cur_off,
                }
                cur_off += len(blob)
                fitq_count += 1
                fitq_bytes += len(blob)
            else:
                sz = int(info["bytes"])
                src_f.seek(gg_off + int(info["offset"]))
                rem = sz
                while rem > 0:
                    chunk = src_f.read(min(rem, 16 << 20))
                    out_f.write(chunk)
                    rem -= len(chunk)
                entry = dict(info)
                entry["offset"] = cur_off
                new_tensors[name] = entry
                cur_off += sz
                kept_bytes += sz

    meta["tensors"] = new_tensors
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    print(f"Repacked {fitq_count} native FITQ2 tensors ({fitq_bytes/1e9:.2f} GB) + kept ({kept_bytes/1e9:.2f} GB) -> gguf {cur_off/1e9:.2f} GB", flush=True)

    w = MF.ModelWriter(args.out)
    for sec in mf.names():
        if sec == "gguf":
            w.add_file("gguf", str(tmp_gguf))
        elif sec == "meta":
            w.add_bytes("meta", meta_bytes)
        else:
            w.add_bytes(sec, mf.read(sec))
    w.close()
    tmp_gguf.unlink(missing_ok=True)
    sf.close()
    print(f"WROTE {args.out}: {os.path.getsize(args.out)/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
