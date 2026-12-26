"""Group-wise int4 weights: packing, the native kernel against numpy, and the runtime.

The int4 path must give the same numbers whichever way it runs (native decode kernel,
native row-reuse prefill, numpy dequantization, fp32 load of the same file), and the
packed weights must stay packed in memory (half the bytes of int8 per weight).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import test_v11_pi as pi  # sets HGAI_KERNEL_DIR and builds the kernel


def int4_npz(path, vocab=300, d=64, layers=2, heads=4, ffn=128, block=128, seed=0):
    from hgai11.npmodel import _q8, quant_q4
    rng = np.random.default_rng(seed)
    arrays = {}
    arrays["embed.weight.q"], arrays["embed.weight.s"] = _q8(rng.standard_normal((vocab, d)).astype(np.float32) * 0.2)
    for i in range(layers):
        for name, sh in (("attn.qkv", (3 * d, d)), ("attn.proj", (d, d)), ("ff.gate", (ffn, d)), ("ff.up", (ffn, d)),
                         ("ff.down", (d, ffn))):
            arrays[f"blocks.{i}.{name}.weight.q4"], arrays[f"blocks.{i}.{name}.weight.g4"] = quant_q4(
                rng.standard_normal(sh).astype(np.float32) * 0.2)
        arrays[f"blocks.{i}.n1.weight"] = np.ones(d, np.float32)
        arrays[f"blocks.{i}.n2.weight"] = np.ones(d, np.float32)
    arrays["norm.weight"] = np.ones(d, np.float32)
    cfg = {"vocab_size": vocab, "block_size": block, "n_embd": d, "n_head": heads, "n_layer": layers, "ffn_hidden": ffn}
    arrays["config.json"] = np.frombuffer(json.dumps(cfg).encode(), np.uint8)
    arrays["meta.json"] = np.frombuffer(json.dumps({"step": 1, "quant": "int4"}).encode(), np.uint8)
    arrays["tokenizer"] = np.frombuffer(b"\0", np.uint8)
    with open(path, "wb") as f:
        np.savez(f, **arrays)
    return path


class Packing(unittest.TestCase):
    def test_roundtrip_and_layout(self):
        from hgai11.npmodel import dequant_q4, quant_q4
        rng = np.random.default_rng(0)
        w = rng.standard_normal((10, 64)).astype(np.float32)
        q4, g = quant_q4(w, 32)
        self.assertEqual(q4.shape, (10, 32))
        self.assertEqual(g.shape, (10, 2))
        d = dequant_q4(q4, g)
        # every weight within half a quantization step of the original
        step = np.repeat(g, 32, axis=1)
        self.assertTrue(np.all(np.abs(d - w) <= step / 2 + 1e-6))
        # nibble order: even index low, odd index high
        q = np.clip(np.rint(w[0, :2] / g[0, 0]), -7, 7).astype(int) + 8
        self.assertEqual(int(q4[0, 0]), int(q[0] | (q[1] << 4)))

    def test_zero_rows(self):
        from hgai11.npmodel import dequant_q4, quant_q4
        q4, g = quant_q4(np.zeros((3, 32), np.float32))
        self.assertTrue(np.all(dequant_q4(q4, g) == 0))


class Kernel(unittest.TestCase):
    def test_native_matches_numpy(self):
        from hgai11.npmodel import dequant_q4, quant_q4
        from hgai11.q8native import load
        k = load()
        if k is None or not k.has_q4:
            self.skipTest("native kernel not built")
        rng = np.random.default_rng(3)
        for O, I, T in ((7, 64, 1), (33, 96, 3), (64, 256, 17)):
            q4, g = quant_q4(rng.standard_normal((O, I)).astype(np.float32))
            x = rng.standard_normal((T, I)).astype(np.float32)
            ref = x @ dequant_q4(q4, g).T
            np.testing.assert_allclose(k.q4_matmul(q4, g, x), ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(k.q4_matmul(q4, g, x, rows4=True), ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(k.q4_dequant(q4, g, np.empty((O, I), np.float32)), dequant_q4(q4, g))


class Threads(unittest.TestCase):
    def test_multithreaded_decode_is_bit_identical(self):
        from hgai11.npmodel import quant_q4
        from hgai11.q8native import load
        one, many = load(), load()
        if one is None or not many.has_mt:
            self.skipTest("native kernel not built")
        many.set_threads(3)
        rng = np.random.default_rng(5)
        for O, I in ((300, 64), (1000, 384), (65, 96)):
            q = rng.integers(-127, 128, (O, I), dtype=np.int8)
            s = rng.random(O, dtype=np.float32)
            x = rng.standard_normal((1, I)).astype(np.float32)
            self.assertTrue(np.array_equal(one.matmul(q, s, x), many.matmul(q, s, x)))
            q4, g = quant_q4(rng.standard_normal((O, I)).astype(np.float32))
            self.assertTrue(np.array_equal(one.q4_matmul(q4, g, x), many.q4_matmul(q4, g, x)))


class IntegerDecode(unittest.TestCase):
    """HGAI_ACT_Q8: activations rounded to int8 per block of 32, integer dot products. Exact
    against the rounded activations; close to the float kernel; bit-identical across threads."""

    def test_matches_rounded_activations(self):
        from hgai11.npmodel import dequant_q4, quant_q4
        from hgai11.q8native import load
        k, kt = load(), load()
        if k is None or not k.has_act:
            self.skipTest("native kernel not built")
        k.set_act_q8(True)
        kt.set_act_q8(True)
        kt.set_threads(3)
        rng = np.random.default_rng(9)
        for O, I in ((7, 64), (300, 384), (70, 160)):
            x = rng.standard_normal((1, I)).astype(np.float32) * 3
            xq, xd = k._act(x)
            xr = xq.astype(np.float32) * np.repeat(xd, 32, axis=1)
            self.assertLessEqual(np.abs(xr - x).max(), np.abs(x).max() / 254 + 1e-6)
            q = rng.integers(-127, 128, (O, I), dtype=np.int8)
            s = rng.random(O, dtype=np.float32) / 50
            w8 = q.astype(np.float32) * s[:, None]
            np.testing.assert_allclose(k.matmul(q, s, x), xr @ w8.T, rtol=1e-4, atol=1e-3)
            q4, g = quant_q4(rng.standard_normal((O, I)).astype(np.float32))
            np.testing.assert_allclose(k.q4_matmul(q4, g, x), xr @ dequant_q4(q4, g).T, rtol=1e-4, atol=1e-3)
            self.assertTrue(np.array_equal(k.matmul(q, s, x), kt.matmul(q, s, x)))
            self.assertTrue(np.array_equal(k.q4_matmul(q4, g, x), kt.q4_matmul(q4, g, x)))
            # close to the float kernel: relative error of the whole output vector
            f = x @ w8.T
            self.assertLess(np.linalg.norm(k.matmul(q, s, x) - f) / np.linalg.norm(f), 0.02)

    def test_off_by_default_and_runtime_switch(self):
        import os
        from hgai11.npmodel import NumpyLM
        npz = int4_npz(Path(tempfile.mkdtemp(prefix="hgai-a8-")) / "tiny4.npz")
        a = NumpyLM(npz, weights="int8", threads=1, kernel="auto")
        if a.kernel is None or not a.kernel.has_act:
            self.skipTest("native kernel not built")
        self.assertFalse(a.kernel.act_q8)
        os.environ["HGAI_ACT_Q8"] = "1"
        try:
            b = NumpyLM(npz, weights="int8", threads=1, kernel="auto")
        finally:
            del os.environ["HGAI_ACT_Q8"]
        self.assertTrue(b.kernel.act_q8)
        out = b.generate(list(range(5, 25)), {1}, 8, temperature=0)
        self.assertEqual(len(out), 8)


class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.npz = int4_npz(Path(tempfile.mkdtemp(prefix="hgai-q4-")) / "tiny4.npz")

    def test_paths_agree(self):
        from hgai11.npmodel import NumpyLM
        prompt = list(np.random.default_rng(1).integers(5, 290, 20))
        outs = {}
        for name, kw in (("fp32", dict(weights="fp32")), ("int4-numpy", dict(weights="int8", kernel="numpy")),
                         ("int4-auto", dict(weights="int8", kernel="auto"))):
            m = NumpyLM(self.npz, threads=1, **kw)
            outs[name] = (np.asarray(m.forward(prompt, m.new_cache(), all_positions=True)), m)
        ref = outs["fp32"][0]
        for name in ("int4-numpy", "int4-auto"):
            np.testing.assert_allclose(outs[name][0], ref, rtol=1e-3, atol=1e-3, err_msg=name)
        m = outs["int4-auto"][1]
        lin = m.layers[0]["attn.qkv"]
        self.assertIsNotNone(lin.q4)
        self.assertEqual(lin.nbytes, lin.q4.nbytes + lin.g4.nbytes)
        self.assertEqual(lin.nbytes, 3 * 64 * 64 * 5 // 8)  # 0.5 byte per weight + fp32 scale per 32 weights

    def test_generation_identical_numpy_vs_native(self):
        from hgai11.npmodel import NumpyLM
        a = NumpyLM(self.npz, weights="int8", threads=1, kernel="numpy")
        b = NumpyLM(self.npz, weights="int8", threads=1, kernel="auto")
        prompt = list(np.random.default_rng(2).integers(5, 290, 24))
        self.assertEqual(a.generate(prompt, {1}, 12, temperature=0), b.generate(prompt, {1}, 12, temperature=0))

    def test_gqa_runtime_loads_int4(self):
        from hgai12.npmodel import NumpyLM12
        m = NumpyLM12(self.npz, weights="int8", threads=1)
        out = m.generate(list(range(5, 25)), {1}, 6, temperature=0)
        self.assertEqual(len(out), 6)


class RandomNpzWithoutTorch(unittest.TestCase):
    """scripts/make_random_npz.py: the Pi's 100M measurement files, made with numpy only."""

    def test_same_layout_as_export_and_loads(self):
        import importlib.util
        import sys
        sys.path.insert(0, str(Path(__file__).parent / "scripts"))
        from make_random_npz import make, shapes
        from hgai12.archcalc import Arch, params
        from hgai12.npmodel import NumpyLM12
        arch = Arch("tiny-gqa", 64, 2, 4, 2, 128, vocab_size=300, block_size=64)
        d = Path(tempfile.mkdtemp(prefix="hgai-rnd-"))
        for q in ("int8", "int4"):
            make(arch, q, b"tok", d / f"r.{q}.npz")
            m = NumpyLM12(d / f"r.{q}.npz", weights="int8", threads=1)
            self.assertEqual(m.num_params(), params(arch)["total"])
            self.assertEqual(len(m.forward([5, 6, 7], m.new_cache())), 300)
        if importlib.util.find_spec("torch") is None:
            return
        import torch
        from hgai11.npmodel import export_npz
        from hgai12.model import Config12, HGAI12LM
        lm = HGAI12LM(Config12(**arch.model_kwargs()))
        self.assertEqual({k: tuple(v.shape) for k, v in lm.state_dict().items() if k != "head.weight"}, dict(shapes(arch)))
        torch.save({"model": lm.state_dict(), "config": lm.cfg.to_dict(), "tokenizer": b"tok"}, d / "c.pt")
        for q in ("int8", "int4"):
            export_npz(d / "c.pt", d / f"t.{q}.npz", quant=q)
            with np.load(d / f"t.{q}.npz") as a, np.load(d / f"r.{q}.npz") as b:
                self.assertEqual({k: (a[k].shape, a[k].dtype) for k in a.files if k != "meta.json"},
                                 {k: (b[k].shape, b[k].dtype) for k in b.files if k != "meta.json"})
                self.assertEqual(json.loads(bytes(a["config.json"])), json.loads(bytes(b["config.json"])))


if __name__ == "__main__":
    unittest.main()
