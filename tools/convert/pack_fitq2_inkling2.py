#!/usr/bin/env python3
"""Repack an inkling2 .basalt pack to store native FITQ 2.0 routed experts directly from 8xB200 FITQ2 safetensors."""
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
import model_file as MF  # noqa: E402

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


class SafetensorsIndex:
    def __init__(self, sf_dir: pathlib.Path):
        self.dir = sf_dir
        self.wmap = json.loads((sf_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._handles = {}

    def get(self, key: str) -> np.ndarray:
        fn = self.wmap[key]
        h = self._handles.get(fn)
        if h is None:
            h = safe_open(str(self.dir / fn), framework="numpy")
            self._handles[fn] = h
        return h.get_tensor(key)

    def close(self):
        self._handles.clear()


def pack_mat_nmajor(sf: SafetensorsIndex, base: str, K: int, N: int):
    code_id = int(sf.get(f"{base}.fitq").reshape(-1)[0])
    tid, tname, k_x4, words_u32 = FITQ2_BY_CODE_ID[code_id]
    assert code_id != 8, f"plain8 not expected on Inkling2 expert {base}"
    trel = sf.get(f"{base}.trellis")
    assert trel.shape == (K // 16, N // 16, words_u32 * 2), f"{base}: trellis {trel.shape}"
    # Transpose K-major [K/16, N/16, W] -> N-major [N/16, K/16, W] for k_gated_imma!
    trel_nm = np.ascontiguousarray(np.transpose(trel, (1, 0, 2)), dtype="<i2").tobytes()
    suh = np.ascontiguousarray(sf.get(f"{base}.suh").reshape(-1), dtype="<f2").tobytes()
    svh = np.ascontiguousarray(sf.get(f"{base}.svh").reshape(-1), dtype="<f2").tobytes()
    srow = np.ascontiguousarray(sf.get(f"{base}.fitq_srow").reshape(-1), dtype="<f4").tobytes()
    assert len(suh) == 2 * K and len(svh) == 2 * N and len(srow) == 4 * N
    return tid, trel_nm, suh, svh, srow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-basalt", required=True)
    ap.add_argument("--fitq2-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    mf = MF.ModelFile(args.base_basalt)
    sf = SafetensorsIndex(pathlib.Path(args.fitq2_dir))
    meta = json.loads(mf.read("meta"))
    kv = meta["gguf_kv"]
    if args.name:
        meta["name"] = args.name
    n_layers = int(kv["inkling2.block_count"])
    n_expert = int(kv["inkling2.expert_count"])
    E = int(kv["inkling2.embedding_length"])
    F = int(kv["inkling2.expert_feed_forward_length"])
    print(f"Packing native FITQ2 Inkling2 experts: layers={n_layers} experts={n_expert} E={E} F={F}", flush=True)

    tmp_exp = pathlib.Path(args.out + ".experts.tmp")
    layout_lines = []
    cur_off = 0
    with open(tmp_exp, "wb") as ef:
        for l in range(n_layers):
            layer_off = cur_off
            layer_gu = None
            layer_d = None
            blob_sz = None
            for e in range(n_expert):
                p = f"model.llm.layers.{l}.mlp.experts.{e}"
                tg, trel_g, su_g, sv_g, sr_g = pack_mat_nmajor(sf, f"{p}.gate_proj", E, F)
                tu, trel_u, su_u, sv_u, sr_u = pack_mat_nmajor(sf, f"{p}.up_proj",   E, F)
                td, trel_d, su_d, sv_d, sr_d = pack_mat_nmajor(sf, f"{p}.down_proj", F, E)
                assert tg == tu, f"L{l} E{e}: gate {tg} != up {tu}"
                if layer_gu is None:
                    layer_gu, layer_d = tg, td
                else:
                    assert tg == layer_gu and td == layer_d, f"L{l} E{e}: mixed layer rate ({tg},{td}) != ({layer_gu},{layer_d})"
                blob = trel_g + trel_u + trel_d + su_g + sv_g + sr_g + su_u + sv_u + sr_u + su_d + sv_d + sr_d
                if blob_sz is None:
                    blob_sz = len(blob)
                else:
                    assert len(blob) == blob_sz
                ef.write(blob)
                cur_off += len(blob)
            layout_lines.append(f"{l} {layer_gu} {layer_d} {layer_off} {blob_sz}")
            print(f"  L{l:02d}: gu={layer_gu} d={layer_d} blob={blob_sz:,} B -> layer={(n_expert*blob_sz)/1e6:.1f} MB", flush=True)

    header = f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {cur_off}); FITQ2 gated\n"
    layout_bytes = (header + "\n".join(layout_lines) + "\n").encode("utf-8")
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    print(f"Total FITQ2 experts section: {cur_off/1e9:.3f} GB (was 15.670 GB -> {15.670/(cur_off/1e9):.2f}x smaller!)", flush=True)

    w = MF.ModelWriter(args.out)
    for sec in mf.names():
        if sec == "experts":
            w.add_file("experts", str(tmp_exp))
        elif sec == "experts.layout":
            w.add_bytes("experts.layout", layout_bytes)
        elif sec == "meta":
            w.add_bytes("meta", meta_bytes)
        else:
            # Copy large sections (like gguf) via file/bytes
            w.add_bytes(sec, mf.read(sec))
    w.close()
    tmp_exp.unlink(missing_ok=True)
    sf.close()
    print(f"WROTE {args.out}: {os.path.getsize(args.out)/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
