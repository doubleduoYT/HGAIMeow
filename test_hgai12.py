"""Track B (hgai12): architecture, parameter counts, GQA cache and numpy parity."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hgai11.model import HGAILM, ModelConfig
from hgai11.npmodel import export_npz
from hgai12.archcalc import CANDIDATES, NEXTGEN, V11_PI, Arch, kv_cache_bytes, params, summary, weight_bytes
from hgai12.model import Config12, HGAI12LM
from hgai11.model import KVCache

SMALL = dict(vocab_size=300, block_size=64, n_embd=64, n_head=8, n_kv_head=2, n_layer=2, ffn_hidden=96)


def tiny(**kw):
    torch.manual_seed(0)
    return HGAI12LM(Config12(**{**SMALL, **kw})).eval()


class TestArch(unittest.TestCase):
    def test_counts_match_real_tensors(self):
        for kv in (8, 4, 2, 1):
            m = tiny(n_kv_head=kv)
            a = Arch("t", 64, 2, 8, kv, 96, vocab_size=300, block_size=64)
            self.assertEqual(m.num_params(), params(a)["total"])
        m = tiny(tie_embeddings=False)
        self.assertEqual(m.num_params(), params(Arch("t", 64, 2, 8, 2, 96, 300, 64, False))["total"])

    def test_v11_reference_count(self):
        self.assertEqual(params(V11_PI)["total"], 26_450_304)   # the deployed model
        self.assertAlmostEqual(weight_bytes(V11_PI, "int8") / 2**20, 25.5, delta=0.2)

    def test_candidates_near_100m(self):
        for a in CANDIDATES:
            s = summary(a)
            self.assertTrue(85e6 < s["params"] < 120e6, (a.name, s["params"]))
            self.assertEqual(a.n_head % a.n_kv_head, 0)

    def test_nextgen_24k_reallocation_keeps_the_budget(self):
        """24K vocabulary: the saved embedding goes to more layers, within 2% of the deployed size."""
        (a,) = [x for x in NEXTGEN if x.vocab_size == 24000]
        self.assertEqual((a.n_embd, a.n_head, a.block_size), (V11_PI.n_embd, V11_PI.n_head, V11_PI.block_size))
        self.assertLess(abs(params(a)["total"] / params(V11_PI)["total"] - 1), 0.02)
        self.assertGreater(params(a)["non_embedding"], params(V11_PI)["non_embedding"])

    def test_bits_per_byte(self):
        from hgai12.pilot import bpb
        import math
        self.assertAlmostEqual(bpb(math.log(2) * 3, 1.5), 2.0)
        self.assertIsNone(bpb(1.0, None))

    def test_gqa_cache_is_smaller(self):
        a = Arch("x", 768, 12, 12, 12, 2048)
        b = Arch("y", 768, 12, 12, 4, 2048)
        self.assertEqual(kv_cache_bytes(a, 1024), 3 * kv_cache_bytes(b, 1024))


class TestModel(unittest.TestCase):
    def test_mha_equals_hgai11(self):
        """n_kv_head == n_head is exactly the deployed architecture (same tensor names)."""
        torch.manual_seed(0)
        old = HGAILM(ModelConfig(vocab_size=300, block_size=64, n_embd=64, n_head=8, n_layer=2, ffn_hidden=96)).eval()
        new = HGAI12LM(Config12(**{**SMALL, "n_kv_head": 8})).eval()
        new.load_state_dict(old.state_dict())
        x = torch.randint(0, 300, (2, 20))
        torch.testing.assert_close(old(x, x)[0], new(x, x)[0])

    def test_kv_cache_matches_full_forward(self):
        m = tiny()
        x = torch.randint(0, 300, (1, 24))
        with torch.no_grad():
            full = m(x, x)[0][0, -1]
            cache = KVCache(2)
            m(x[:, :16], cache=cache)
            for t in range(16, 23):
                m(x[:, t:t + 1], cache=cache)
            step = m(x[:, 23:24], cache=cache)[0][0, -1]
            self.assertEqual(cache.k[0].shape[1], 2)          # cache holds KV heads only
        torch.testing.assert_close(full, step, atol=1e-4, rtol=1e-4)

    def test_backward(self):
        m = tiny().train()
        x = torch.randint(0, 300, (2, 32))
        _, loss = m(x, x)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in m.parameters()))


class TestNumpy(unittest.TestCase):
    def test_numpy_matches_torch(self):
        from hgai12.npmodel import NumpyLM12
        m = tiny()
        tok = b"placeholder: generate() takes token ids, no tokenizer needed"
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "c.pt"
            torch.save({"model": m.state_dict(), "config": m.cfg.to_dict(), "tokenizer": tok, "version": "hgai12"}, ck)
            ids = list(np.random.default_rng(1).integers(0, 300, 20))
            with torch.no_grad():
                ref = m(torch.tensor([ids]), torch.tensor([ids]))[0][0].numpy()
            for quant, weights, tol in (("fp32", "fp32", 1e-4), ("int8", "int8", 0.05)):
                out = Path(d) / f"m_{quant}.npz"
                export_npz(ck, out, quant=quant)
                lm = NumpyLM12(out, weights=weights, kernel="numpy")
                self.assertEqual(lm.num_params(), m.num_params())
                full = lm.forward(ids, lm.new_cache(), all_positions=True)
                np.testing.assert_allclose(full, ref, atol=tol, rtol=tol)
                # incremental decode through the GQA cache
                cache = lm.new_cache()
                lm.forward(ids[:12], cache)
                for t in range(12, 19):
                    lm.forward(ids[t:t + 1], cache)
                last = lm.forward(ids[19:20], cache)
                np.testing.assert_allclose(last, ref[-1], atol=tol, rtol=tol)
                self.assertEqual(cache.kb[0].shape[0], 2)
                out_ids = lm.generate(ids[:5], stop_ids=set(), max_new_tokens=6, seed=0)
                self.assertEqual(len(out_ids), 6)


if __name__ == "__main__":
    unittest.main()
