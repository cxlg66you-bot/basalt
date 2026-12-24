"""--dspine2 --into: a synthetic DSpine2 checkpoint (header only, real shapes) joins a synthetic qwen4exp pack; the
record's settings and offsets, every refusal, and roll-back."""
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import dspine2_attach as D  # noqa: E402
from model_file import ModelFile, ModelWriter, undo_append  # noqa: E402

HIDDEN, VOCAB, N_LAYERS, LAYERS = 2048, 248320, 40, 5
CONFIG = {
    "architectures": ["Qwen4DSpine2DraftModel"], "model_type": "qwen3", "hidden_size": HIDDEN, "vocab_size": VOCAB,
    "num_hidden_layers": LAYERS, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
    "intermediate_size": 6144, "partial_rotary_factor": 0.25, "rope_theta": 1e7, "rms_norm_eps": 1e-6,
    "block_size": 8, "num_proposals": 7, "hidden_act": "silu",
    "rope_scaling": {"rope_theta": 1e7, "partial_rotary_factor": 0.25, "rope_type": "default"},
    "dflash_config": {
        "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "num_target_layers": N_LAYERS,
        "mask_token_id": 248077, "mask_token": "<|MASK|>", "attention_mode": "gqa", "conv_kernel_size": 2,
        "conv_group_size": 16, "zero_draft_kv": True,
    },
    "dspine2_config": copy.deepcopy(D.DSPINE2_CONFIG),
}
WANT = D.tensors_and_shapes(VOCAB)
TOTAL = sum(math.prod(shape) * D.DATA_SIZES[dtype] for shape, dtype in WANT.values())
BASE = 8 + 4096


def fake_header(shapes=None, dtype=None, drop=(), extra=()):
    """A safetensors header as read_header returns it: the given shapes laid out end to end."""
    head, off = {}, 0
    for name, (shape, kind) in (shapes or WANT).items():
        if name in drop:
            continue
        k = dtype.get(name, kind) if isinstance(dtype, dict) else (dtype or kind)
        n = math.prod(shape) * D.DATA_SIZES.get(k, 2)
        head[name] = {"dtype": k, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    for name in extra:
        head[name] = {"dtype": "BF16", "shape": [4], "data_offsets": [off, off + 8]}
        off += 8
    return head, BASE


class Dspine2AttachTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.dir = self.t / "dspine2"
        self.dir.mkdir()
        self.src = self.dir / "model.safetensors"
        self.src.write_bytes(b"\0" * 1000)
        self.cfg_path = self.dir / "config.json"
        self.cfg_path.write_text(json.dumps(CONFIG))
        self.pack = self.t / "p.basalt"
        self.make_pack()

    def make_pack(self):
        if self.pack.exists():
            self.pack.unlink()
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", b"d" * 100)
        w.add_bytes("dflash2", b"f" * 64)
        w.add_bytes("meta", json.dumps({
            "gguf_kv": {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B-Unbound",
                        "qwen4exp.embedding_length": HIDDEN, "qwen4exp.block_count": N_LAYERS,
                        "qwen4exp.vocab_size": VOCAB},
            "dflash2": {"section": "dflash2"}, "sources": [],
        }).encode())
        w.close()

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, cfg=None, head=None):
        with mock.patch.object(D, "read_header", return_value=head or fake_header()):
            return D.dspine2_record(self.src, copy.deepcopy(cfg or CONFIG), HIDDEN, VOCAB, N_LAYERS)

    def args(self, **kw):
        d = dict(into=str(self.pack), dspine2=str(self.dir), undo_dir=str(self.t / "undo"), roll_back=False)
        d.update(kw)
        return type("A", (), d)()

    def refuse(self, cfg=None, head=None):
        with mock.patch.object(D, "read_header", return_value=head or fake_header()):
            with self.assertRaises(SystemExit) as cm:
                D.dspine2_record(self.src, copy.deepcopy(cfg or CONFIG), HIDDEN, VOCAB, N_LAYERS)
        return str(cm.exception)

    def test_the_tensor_table_has_the_real_shapes(self):
        self.assertEqual(len(WANT), 244)
        self.assertEqual(WANT["layers.0.qsa_reader.q_proj.weight"], ([8192, 2048], "BF16"))
        self.assertEqual(WANT["layers.0.qsa_reader.o_proj.weight"], ([2048, 4096], "BF16"))
        self.assertEqual(WANT["layers.0.qsa_reader.o_adapt_down.weight"], ([256, 2048], "BF16"))
        self.assertEqual(WANT["layers.0.qsa_reader.sink_logits"], ([16], "F32"))
        self.assertEqual(WANT["aux_fusion.down.weight"], ([512, 10240], "BF16"))
        self.assertEqual(WANT["context_proj.weight"], ([2048, 12288], "BF16"))
        self.assertEqual(WANT["bridge.core_ids"], ([8192], "I64"))
        self.assertEqual(WANT["bridge.cluster_token_ids"], ([1024, 256], "I32"))
        self.assertEqual(WANT["bridge.cluster_valid_mask"], ([1024, 256], "BOOL"))
        self.assertEqual(WANT["tail_corrector.pfx_k.weight"], ([2048, 2048], "BF16"))
        self.assertEqual(WANT["layers.2.gdn_reader.conv_q_weight"], ([2048, 4], "BF16"))
        self.assertNotIn("layers.2.gdn_reader.A_log", WANT)
        self.assertIn("layers.3.gdn_reader.A_log", WANT)
        self.assertEqual(WANT["layers.3.gdn_reader.in_proj_z.weight"], ([4096, 2048], "BF16"))
        self.assertNotIn("layers.0.clsm_gate.base_scale", WANT)
        self.assertIn("layers.4.clsm_gate.base_scale", WANT)

    def test_the_record_of_a_valid_checkpoint(self):
        rec = self.record()
        self.assertEqual(rec["section"], "dspine2")
        self.assertEqual(rec["bytes"], 1000)
        self.assertEqual(rec["layers"], LAYERS)
        self.assertEqual(rec["block"], 8)
        self.assertEqual(rec["proposals"], 7)
        self.assertEqual(rec["mask_token_id"], 248077)
        self.assertEqual(rec["target_layers"], [19, 23, 27, 31, 35])
        self.assertEqual(rec["qsa_target_layers"], [23, 27, 31, 35, 39])
        self.assertEqual(rec["hidden"], HIDDEN)
        self.assertEqual(rec["vocab"], VOCAB)
        self.assertEqual(rec["heads"], 16)
        self.assertEqual(rec["kv_heads"], 2)
        self.assertEqual(rec["head_dim"], 256)
        self.assertEqual(rec["rotary"], 64)
        self.assertEqual(rec["ff"], 6144)
        self.assertEqual(rec["rope_theta"], 1e7)
        self.assertEqual(rec["eps"], 1e-6)
        self.assertEqual(rec["conv_kernel"], 2)
        self.assertEqual(rec["conv_group"], 16)
        self.assertEqual(rec["config"], D.DSPINE2_CONFIG)
        self.assertEqual(set(rec["tensors"]), set(WANT))
        self.assertEqual(rec["tensors"]["norm.weight"],
                         {"shape": [HIDDEN], "dtype": "BF16", "offset": BASE, "bytes": HIDDEN * 2})
        self.assertEqual(sum(t["bytes"] for t in rec["tensors"].values()), TOTAL)
        self.assertEqual(max(t["offset"] + t["bytes"] for t in rec["tensors"].values()), BASE + TOTAL)

    def test_config_refusals(self):
        def changed(*path, value):
            cfg = copy.deepcopy(CONFIG)
            c = cfg
            for k in path[:-1]:
                c = c[k]
            c[path[-1]] = value
            return cfg

        cases = [
            (changed("architectures", value=["DFlash2DraftModel"]), "Qwen4DSpine2DraftModel"),
            (changed("hidden_size", value=1536), "wide"),
            (changed("vocab_size", value=VOCAB - 1), "vocabulary"),
            (changed("num_hidden_layers", value=4), "num_hidden_layers"),
            (changed("num_attention_heads", value=8), "num_attention_heads"),
            (changed("num_key_value_heads", value=4), "num_key_value_heads"),
            (changed("head_dim", value=128), "head_dim"),
            (changed("intermediate_size", value=8192), "intermediate_size"),
            (changed("block_size", value=16), "block_size"),
            (changed("num_proposals", value=15), "num_proposals"),
            (changed("partial_rotary_factor", value=0.5), "partial_rotary_factor"),
            (changed("rope_theta", value=1e4), "rope_theta"),
            (changed("rms_norm_eps", value=1e-5), "rms_norm_eps"),
            (changed("hidden_act", value="gelu"), "SiLU"),
            (changed("dflash_config", "target_layer_ids", value=[19, 23, 27, 31, 40]), "target_layer_ids"),
            (changed("dflash_config", "num_target_layers", value=32), "num_target_layers"),
            (changed("dflash_config", "mask_token_id", value=248320), "mask_token_id"),
            (changed("dflash_config", "attention_mode", value="mla"), "GQA"),
            (changed("dflash_config", "conv_kernel_size", value=3), "two-tap"),
            (changed("dflash_config", "conv_group_size", value=8), "two-tap"),
            (changed("dflash_config", "zero_draft_kv", value=False), "zero draft KV"),
            (changed("dspine2_config", "version", value=1), "dspine2_config.version"),
            (changed("dspine2_config", "gdn_modes", value=["none"] * 5), "dspine2_config differs"),
            (changed("dspine2_config", "k_sel", value=1024), "dspine2_config differs"),
        ]
        for cfg, text in cases:
            with self.subTest(text=text):
                self.assertIn(text, self.refuse(cfg))
        for path in (("dflash_config",), ("dspine2_config",)):
            cfg = copy.deepcopy(CONFIG)
            del cfg[path[0]]
            self.assertIn("no dflash_config or dspine2_config", self.refuse(cfg))

    def test_tensor_refusals(self):
        self.assertIn("lacks drafter tensors: norm.weight",
                      self.refuse(head=fake_header(drop=("norm.weight",))))
        shapes = dict(WANT)
        shapes["layers.3.gdn_reader.A_log"] = ([48], "F32")
        self.assertIn("layers.3.gdn_reader.A_log is [48], expected [32]", self.refuse(head=fake_header(shapes)))
        self.assertIn("is F32; the engine reads it as BF16",
                      self.refuse(head=fake_header(dtype={"norm.weight": "F32"})))
        self.assertIn("is BF16; the engine reads it as I64",
                      self.refuse(head=fake_header(dtype={"bridge.core_ids": "BF16"})))
        self.assertIn("lm_head.weight is not a tensor the engine reads", self.refuse(head=fake_header(extra=("lm_head.weight",))))

    def test_bad_byte_count(self):
        head, base = fake_header()
        head["norm.weight"]["data_offsets"] = [0, 4098]
        self.assertIn("norm.weight has 4098 bytes, expected 4096", self.refuse(head=(head, base)))

    def test_attach_beside_dflash2_offsets_and_roll_back(self):
        before = ModelFile(str(self.pack))
        dense = before.read("dense")
        with mock.patch.object(D, "read_header", return_value=fake_header()):
            with redirect_stdout(io.StringIO()):
                D.add_dspine2(self.args(), convert.source_record)
        m = ModelFile(str(self.pack))
        self.assertTrue(m.verify("dspine2") and m.verify("meta") and m.verify("dflash2"))
        self.assertEqual(m.read("dense"), dense)
        self.assertEqual(m.read("dspine2"), b"\0" * 1000)
        meta = json.loads(m.read("meta"))
        self.assertEqual(sorted(m.names()), sorted(before.names() + ["dspine2"]))
        self.assertEqual(m.names()[-1], "meta")
        self.assertTrue(meta["dflash2"] and meta["sources"][0]["path"] == "model.safetensors")
        self.assertEqual(meta["dspine2"]["bytes"], m.section("dspine2")[1])
        self.assertEqual(max(t["offset"] + t["bytes"] for t in meta["dspine2"]["tensors"].values()), BASE + TOTAL)

    def test_a_second_dspine2_or_another_pack_is_refused_before_anything_changes(self):
        with mock.patch.object(D, "read_header", return_value=fake_header()):
            with redirect_stdout(io.StringIO()):
                D.add_dspine2(self.args())
                for undo in ("undo2",):
                    with self.assertRaises(SystemExit) as cm:
                        D.add_dspine2(self.args(undo_dir=str(self.t / undo)))
                    self.assertIn("has a dspine2 drafter already", str(cm.exception))
                    self.assertFalse((self.t / undo).exists())
        w = ModelWriter(str(self.t / "other.basalt"))
        w.add_bytes("meta", json.dumps({"gguf_kv": {"general.architecture": "qwen35"}}).encode())
        w.close()
        with self.assertRaises(SystemExit) as cm:
            D.add_dspine2(self.args(into=str(self.t / "other.basalt"), undo_dir=str(self.t / "undo3")))
        self.assertIn("qwen4exp", str(cm.exception))
        self.assertFalse((self.t / "undo3").exists())
        with self.assertRaises(SystemExit):
            D.add_dspine2(self.args(dspine2=str(self.t / "nowhere")))

    def test_rollback_restores_the_pack_bit_for_bit(self):
        before = self.pack.read_bytes()
        with mock.patch.object(D, "read_header", return_value=fake_header()):
            with redirect_stdout(io.StringIO()):
                D.add_dspine2(self.args())
        undo_append(str(self.pack), str(self.t / "undo"))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_cli_routes_dspine2(self):
        with mock.patch.object(D, "read_header", return_value=fake_header()), redirect_stdout(io.StringIO()):
            argv = ["convert.py", "--dspine2", str(self.dir), "--into", str(self.pack), "--undo-dir", str(self.t / "undo")]
            with mock.patch.object(sys, "argv", argv):
                convert.main()
            self.assertIn("dspine2", ModelFile(str(self.pack)).names())
            for argv in (["convert.py", "--dspine2", str(self.dir)],
                         ["convert.py", "--dspine2", str(self.dir), "--drafter", str(self.dir), "--into", str(self.pack),
                          "--undo-dir", str(self.t / "undo2")]):
                with mock.patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    convert.main()
            self.assertFalse((self.t / "undo2").exists())


if __name__ == "__main__":
    unittest.main()
