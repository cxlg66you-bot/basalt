#!/usr/bin/env python3
"""Attach a DFlash2DraftModel (incoai/Qwen3.8-27B-DFlash2) onto an existing qwen35 .basalt pack (keeping MTP too)."""
from __future__ import annotations
import argparse, json, multiprocessing, os, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/convert"))
import model_file as MF
import checkpoint_qwen35 as cq

TYPE_MAP = {"F32": ("F32", 0), "BF16": ("BF16", 30), "Q8": ("Q8_0", 8), "Q8_0": ("Q8_0", 8)}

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

    from types import SimpleNamespace
    dummy_ck = SimpleNamespace(text={
        "hidden_size": int(kv["qwen35.embedding_length"]),
        "vocab_size": len(kv["tokenizer.ggml.tokens"]),
        "num_hidden_layers": int(kv["qwen35.block_count"]),
    })
    drafter = cq.Drafter(args.drafter, dummy_ck)
    kv.update(drafter.kv())

    new_tensors = {}
    tmp_gguf = pathlib.Path(args.out + ".gguf.tmp")
    cur_off = 0
    with open(gg_path, "rb") as src_f, open(tmp_gguf, "wb") as out_f:
        for name, info in old_tensors.items():
            if name.startswith("dflash."):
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

        df_bytes = 0
        with multiprocessing.Pool(8) as pool:
            for name, t in drafter.tensors.items():
                pad = ((cur_off + align - 1) // align) * align - cur_off
                if pad:
                    out_f.write(b"\x00" * pad)
                    cur_off += pad
                start_off = cur_off
                if t.type_name in ("F32", "BF16"):
                    b = drafter.float_bytes(name)
                    out_f.write(b)
                    cur_off += len(b)
                else:
                    for b in drafter.chunks(name, pool):
                        out_f.write(b)
                        cur_off += len(b)
                sz = cur_off - start_off
                df_bytes += sz
                tname, tid = TYPE_MAP[t.type_name]
                new_tensors[name] = {
                    "type": tname,
                    "type_id": tid,
                    "shape": list(t.ne),
                    "bytes": sz,
                    "offset": start_off,
                }

    meta["tensors"] = new_tensors
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    print(f"Attached {len(drafter.tensors)} dflash2 tensors ({df_bytes/1e9:.2f} GB) -> gguf {cur_off/1e9:.2f} GB", flush=True)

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
