#!/usr/bin/env python3
"""Attach a Gemma-4 assistant drafter directory (assistant.* + meta.gguf_kv) into an existing gemma4 .basalt pack."""
from __future__ import annotations
import argparse, json, os, pathlib, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/convert"))
import model_file as MF
import checkpoint_gemma4 as cg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    mf = MF.ModelFile(args.inp)
    meta = json.loads(mf.read("meta"))
    kv = meta["gguf_kv"]
    old_tensors = meta["tensors"]
    gg_path, gg_off, gg_sz = mf.at("gguf")
    align = MF.TENSOR_ALIGN

    dr_dir = pathlib.Path(args.drafter)
    dr = cg.C.Checkpoint(dr_dir, single=True)
    dc, dt = dr.config, cg._normalize_text_config(dr.text)

    # Build a Plan shell that only populates assistant.* tensors
    plan = object.__new__(cg.Plan)
    plan.ck = dr
    plan.h = int(dc["backbone_hidden_size"])
    plan.n_vocab = int(kv["tokenizer.ggml.tokens"] if isinstance(kv.get("tokenizer.ggml.tokens"), int) else len(kv["tokenizer.ggml.tokens"]))
    plan.tensors = {}
    plan._drafter(dr)

    # Update gguf_kv with assistant metadata
    D = "gemma4.assistant."
    gen_d = dr_dir / "generation_config.json"
    n_draft = json.loads(gen_d.read_text(encoding="utf-8")).get("num_assistant_tokens", 0) if gen_d.is_file() else 0
    kv.update({
        D + "block_count": int(dt["num_hidden_layers"]),
        D + "embedding_length": int(dt["hidden_size"]),
        D + "feed_forward_length": int(dt["intermediate_size"]),
        D + "attention.head_count": int(dt["num_attention_heads"]),
        D + "attention.sliding_window_pattern": [k == "sliding_attention" for k in dt["layer_types"]],
        D + "draft_tokens": int(n_draft),
    })

    # Stream existing gguf (dropping any old assistant.* tensors) + append new assistant.* tensors
    new_tensors = {}
    tmp_gguf = pathlib.Path(args.out + ".gguf.tmp")
    cur_off = 0
    with open(gg_path, "rb") as src_f, open(tmp_gguf, "wb") as out_f:
        for name, info in old_tensors.items():
            if name.startswith("assistant."):
                continue
            if "section" in info and info["section"] != "gguf":
                new_tensors[name] = info
                continue
            pad = ((cur_off + align - 1) // align) * align - cur_off
            if pad:
                out_f.write(b"\x00" * pad)
                cur_off += pad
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

        # Now write assistant.* tensors
        TYPE_ID = {"F32": 0, "F16": 1, "BF16": 30, "F8_E4M3": 44}
        assist_bytes = 0
        with Pool(8) as pool:
            for name, t in plan.tensors.items():
                pad = ((cur_off + align - 1) // align) * align - cur_off
                if pad:
                    out_f.write(b"\x00" * pad)
                    cur_off += pad
                start_off = cur_off
                if t.form in ("F32", "BF16"):
                    b = plan.float_bytes(name)
                    out_f.write(b)
                    cur_off += len(b)
                else:
                    for b in plan.chunks(name, pool):
                        out_f.write(b)
                        cur_off += len(b)
                sz = cur_off - start_off
                assist_bytes += sz
                new_tensors[name] = {
                    "type": t.form,
                    "type_id": TYPE_ID[t.form],
                    "shape": list(t.ne),
                    "bytes": sz,
                    "offset": start_off,
                }

    meta["tensors"] = new_tensors
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    print(f"Attached {len(plan.tensors)} assistant tensors ({assist_bytes/1e6:.1f} MB) -> total gguf {cur_off/1e9:.2f} GB", flush=True)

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
    print(f"WROTE {args.out}: {os.path.getsize(args.out)/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
