"""Pi runtime optimizations after the Raspberry Pi 3B bench of 2026-12-31 (reports/nextgen105/PI_BENCH.md):
prompt processing on the decode thread pool, weights mapped from the npz, the 105M model's defaults
(3 decode threads, prefix KV cache). None of these may change a result."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from hgai11 import q8native  # noqa: E402
from hgai11.npmodel import NpzMap, quant_q4  # noqa: E402
from hgai12.archcalc import Arch  # noqa: E402

TINY = Arch(name="tiny-gqa", n_embd=128, n_layer=3, n_head=4, n_kv_head=2, ffn_hidden=256, vocab_size=512,
            block_size=256, tie_embeddings=True)


def _env(**kv):
    """Set (value) or remove (None) environment variables; returns the previous values."""
    old = {k: os.environ.get(k) for k in kv}
    for k, v in kv.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return old


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import make_random_npz
        cls.t = Path(tempfile.mkdtemp())
        cls.npz = {q: cls.t / f"tiny.{q}.npz" for q in ("int8", "int4")}
        for q, p in cls.npz.items():
            make_random_npz.make(TINY, q, b"not-a-tokenizer", p, seed=3)
        cls.kdir = cls.t / "kernel"
        cls.has_cc = bool(shutil.which("cc") or shutil.which("gcc"))
        cls.old = _env(HGAI_KERNEL_DIR=str(cls.kdir), HGAI_DECODE_THREADS=None, HGAI_WEIGHTS_MMAP=None,
                       HGAI_PREFIX_CACHE=None, HGAI_PREFILL_THREADS=None, HGAI_ACT_Q8=None)
        cls.built = q8native.build(cls.kdir)["ok"] if cls.has_cc else False

    @classmethod
    def tearDownClass(cls):
        _env(**cls.old)
        shutil.rmtree(cls.t, ignore_errors=True)


class NpzMapTest(_Base):
    def test_same_arrays_as_np_load(self):
        for p in self.npz.values():
            with np.load(p, allow_pickle=False) as a, NpzMap(p) as b:
                self.assertEqual(sorted(a.files), sorted(b.files))
                for k in a.files:
                    x, y = a[k], b[k]
                    self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), k)
                    self.assertTrue(np.array_equal(x, y), k)
                w = b["blocks.0.attn.qkv.weight.q"] if "blocks.0.attn.qkv.weight.q" in b.files else b["embed.weight.q"]
                self.assertIsInstance(w, np.memmap)
                self.assertFalse(w.flags.writeable)

    def test_compressed_members_still_read(self):
        p = self.t / "c.npz"
        np.savez_compressed(p, a=np.arange(10, dtype=np.int16), b=np.ones((3, 4), dtype=np.float32))
        with NpzMap(p) as z:
            self.assertTrue(np.array_equal(z["a"], np.arange(10)))
            self.assertEqual(z["b"].shape, (3, 4))


class MmapModelTest(_Base):
    def _gen(self, q, **env):
        from hgai12.npmodel import NumpyLM12
        old = _env(**env)
        try:
            m = NumpyLM12(self.npz[q], weights="int8", kernel="auto" if self.built else "numpy")
            out = m.generate(list(range(5, 70)), [], max_new_tokens=10, temperature=0.0, seed=0, return_logprob=True)
            return m, out
        finally:
            _env(**old)

    def test_mmap_gives_the_same_tokens(self):
        for q in ("int8", "int4"):
            m0, a = self._gen(q)
            m1, b = self._gen(q, HGAI_WEIGHTS_MMAP="1")
            self.assertFalse(m0.weights_mmap)
            self.assertTrue(m1.weights_mmap)
            self.assertEqual(a, b, q)

    def test_105m_defaults_and_prefix_cache(self):
        m, a = self._gen("int8")
        self.assertEqual(m.prefix_cache_tokens, 384)
        self.assertNotIn("HGAI_DECODE_THREADS", os.environ)     # the default does not leak to other models
        if self.built:
            self.assertEqual(m.kernel.threads, 3)
            self.assertFalse(m.kernel.act_q8)
        # a longer prompt that starts with the first: served from the prefix cache, same tokens as without it
        p2 = list(range(5, 70)) + list(range(200, 230))
        got = m.generate(p2, [], max_new_tokens=10, temperature=0.0, seed=0, return_logprob=True)
        self.assertEqual(m.last_perf["cached_tokens"], 65)
        ref = m.generate(p2, [], max_new_tokens=10, temperature=0.0, seed=0, use_prefix_cache=False, return_logprob=True)
        self.assertEqual(got[0], ref[0])
        np.testing.assert_allclose(got[1], ref[1], rtol=1e-4, atol=1e-4)
        m2, _ = self._gen("int8", HGAI_PREFIX_CACHE="0", HGAI_DECODE_THREADS="1")
        self.assertEqual(m2.prefix_cache_tokens, 0)
        if self.built:
            self.assertEqual(m2.kernel.threads, 1)


class PrefillThreadsTest(_Base):
    def test_threaded_prefill_is_bit_identical(self):
        if not self.built:
            self.skipTest("no C compiler")
        k = q8native.load(self.kdir)
        self.assertTrue(k.has_mt_prefill)
        rng = np.random.default_rng(0)
        cases = []
        for O, I, T in [(130, 96, 21), (37, 64, 2), (4, 32, 1), (2688 // 8, 896 // 4, 9)]:
            q = rng.integers(-127, 128, (O, I), dtype=np.int8)
            s = rng.random(O, dtype=np.float32) / 100
            x = rng.standard_normal((T, I)).astype(np.float32)
            q4, g = quant_q4(rng.standard_normal((O, I)).astype(np.float32))
            cases.append((q, s, x, q4, g))
        one = [(k.matmul_rows4(q, s, x), k.q4_matmul(q4, g, x, rows4=True)) for q, s, x, q4, g in cases]
        k.set_threads(3)
        self.assertEqual(k.threads, 3)
        for (q, s, x, q4, g), (a8, a4) in zip(cases, one):
            self.assertTrue(np.array_equal(k.matmul_rows4(q, s, x), a8))
            self.assertTrue(np.array_equal(k.q4_matmul(q4, g, x, rows4=True), a4))
            np.testing.assert_allclose(a8, x @ (q.astype(np.float32) * s[:, None]).T, rtol=1e-4, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
