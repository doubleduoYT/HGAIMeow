"""105M pretraining (hgai12/pretrain.py): a resumed session continues exactly where the last one stopped,
and the epoch guard stops before the corpus repeats too often."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:   # the CI runner has torch; a numpy-only machine skips
    torch = None


def corpus(d: Path, n=40000):
    rng = np.random.default_rng(0)
    rng.integers(5, 32000, n).astype(np.uint16).tofile(d / "c.train.bin")
    rng.integers(5, 32000, 4000).astype(np.uint16).tofile(d / "c.val.bin")
    return str(d / "c")


@unittest.skipIf(torch is None, "torch not installed")
class Resume(unittest.TestCase):
    ARGS = ["--block", "32", "--batch", "2", "--eval-every", "2", "--eval-batches", "1", "--warmup", "2",
            "--target-tokens", "1e6", "--keep-every-tokens", "0", "--max-epochs", "100"]

    def test_two_sessions_equal_one(self):
        from hgai12.pretrain import main
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data = corpus(t)
            main(["--data", data, "--out", str(t / "a"), "--max-steps-this-session", "4", *self.ARGS])
            main(["--data", data, "--out", str(t / "b"), "--max-steps-this-session", "2", *self.ARGS])
            s = main(["--data", data, "--out", str(t / "b"), "--resume", str(t / "b/hgai12_pretrain.last.pt"),
                      "--max-steps-this-session", "2", *self.ARGS])
            self.assertEqual(s["step"], 4)
            a = torch.load(t / "a/hgai12_pretrain.last.pt", weights_only=False)["model"]
            b = torch.load(t / "b/hgai12_pretrain.last.pt", weights_only=False)["model"]
            for k in a:
                self.assertTrue(torch.allclose(a[k].float(), b[k].float(), atol=1e-5), k)
            la = [json.loads(l)["train_loss"] for l in open(t / "a/pretrain.log.jsonl")]
            lb = [json.loads(l)["train_loss"] for l in open(t / "b/pretrain.log.jsonl")]
            self.assertEqual(la, lb)

    def test_micro_batch_and_threads_keep_the_run(self):
        """Gradient accumulation (and another thread count) on resume: same plan, same data draws, same weights
        up to float rounding; the session records its machine."""
        from hgai12.pretrain import main
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data = corpus(t)
            fp32 = ["--amp", "fp32", *self.ARGS]   # bf16 rounding alone differs between thread counts
            main(["--data", data, "--out", str(t / "a"), "--max-steps-this-session", "4", *fp32])
            main(["--data", data, "--out", str(t / "b"), "--max-steps-this-session", "2", *fp32])
            s = main(["--data", data, "--out", str(t / "b"), "--resume", str(t / "b/hgai12_pretrain.last.pt"),
                      "--max-steps-this-session", "2", "--micro-batch", "1", "--threads", "1", *fp32])
            self.assertEqual((s["step"], s["micro_batch"], s["threads"]), (4, 1, 1))
            self.assertIn("logical_cpus", s["machine"])
            a = torch.load(t / "a/hgai12_pretrain.last.pt", weights_only=False)
            b = torch.load(t / "b/hgai12_pretrain.last.pt", weights_only=False)
            self.assertEqual(a["np_rng"], b["np_rng"])
            self.assertEqual(a["seen"], b["seen"])
            for k in a["model"]:
                self.assertTrue(torch.allclose(a["model"][k].float(), b["model"][k].float(), atol=1e-4), k)

    def test_micro_batch_must_divide(self):
        from hgai12.pretrain import main
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(SystemExit):
                main(["--data", corpus(Path(t)), "--out", t + "/x", "--micro-batch", "3", *self.ARGS])

    def test_epoch_cap(self):
        from hgai12.pretrain import main
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data = corpus(t, n=2000)
            args = [a if a != "100" else "0.1" for a in self.ARGS]
            s = main(["--data", data, "--out", str(t / "c"), *args])
            self.assertEqual(s["stop"], "epoch_cap")
            self.assertTrue(s["done"])
            self.assertLessEqual(s["tokens"], 0.1 * 2000 + 64)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(torch is None, "torch not installed")
class VerifyResume(unittest.TestCase):
    def test_checkpoint_passes_the_move_check(self):
        """hgai12.verify_resume (run before moving training to a GPU) passes on a real session checkpoint;
        on the CPU it compares the CPU with itself, so the loss difference is 0."""
        from hgai12.pretrain import main
        from hgai12.verify_resume import main as verify
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            data = corpus(t)
            main(["--data", data, "--out", str(t / "a"), "--max-steps-this-session", "2", "--amp", "fp32", *Resume.ARGS])
            rc = verify(["--resume", str(t / "a/hgai12_pretrain.last.pt"), "--data", data, "--device", "cpu",
                         "--batches", "1", "--out", str(t / "v.json")])
            r = json.loads((t / "v.json").read_text())
            self.assertEqual(rc, 0, r)
            self.assertTrue(r["checks"]["optimizer"]["ok"])
            self.assertEqual(r["checks"]["optimizer"]["adam_steps"], [2])
            self.assertEqual(r["checks"]["same_loss"]["abs_diff"], 0.0)
            self.assertTrue(r["checks"]["step"]["same_next_batch"])


@unittest.skipIf(torch is None, "torch not installed")
class Sft105(unittest.TestCase):
    """hgai12.sft: SFT of an hgai12 checkpoint on the 26M line's SFT format, resumable, exported to the numpy
    runtime, whose logits match PyTorch's (the comparison with the 26M models runs on that runtime)."""

    @unittest.skipUnless(__import__("os").environ.get("HGAI_TOKENIZER"), "needs the 32K tokenizer (HGAI_TOKENIZER)")
    def test_sft_resume_export_parity(self):
        import os
        from hgai12.model import Config12, HGAI12LM
        from hgai12.sft import main as sft
        cfg = Config12(vocab_size=32000, block_size=128, n_embd=64, n_head=4, n_kv_head=2, n_layer=2, ffn_hidden=128)
        rows = [{"messages": [{"role": "user", "content": f"고양이 이름은 모카{i}야. 기억해 줘."},
                              {"role": "assistant", "content": f"모카{i}, 기억했다냥!"}], "lang": "ko",
                 "system": "너는 HGAIM이야."} for i in range(20)]
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            torch.manual_seed(0)
            torch.save({"model": HGAI12LM(cfg).state_dict(), "config": cfg.to_dict(), "step": 7, "tokens": 1000,
                        "version": "hgai12-pretrain"}, t / "init.pt")
            (t / "sft").mkdir()
            for split, rr in (("train", rows[:16]), ("val", rows[16:])):
                (t / "sft" / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rr))
            args = ["--init", str(t / "init.pt"), "--tokenizer", os.environ["HGAI_TOKENIZER"], "--data", str(t / "sft"),
                    "--out", str(t / "o"), "--batch", "2", "--block", "128", "--eval-every", "2", "--eval-batches", "1",
                    "--keep-every", "0", "--amp", "fp32"]
            sft(args + ["--steps", "4"])
            one = torch.load(t / "o/hgai12_sft.last.pt", weights_only=False)
            self.assertEqual((one["step"], one["init"]["step"]), (4, 7))
            sft(args + ["--steps", "6"])      # resumes at step 4
            two = torch.load(t / "o/hgai12_sft.last.pt", weights_only=False)
            self.assertEqual(two["step"], 6)
            sft(["--export", str(t / "o/hgai12_sft.last.pt"), "--npz", str(t / "m.npz"), "--quant", "fp16"])
            from hgai11.engine import NumpyBackend
            be = NumpyBackend(str(t / "m.npz"), weights="fp32", kernel="off")
            self.assertEqual(type(be.model).__name__, "NumpyLM12")
            ids = be.tok.encode("고양이 이름은 모카3야.")
            m = HGAI12LM(Config12(**two["config"]))
            m.load_state_dict(two["model"])
            m.eval()
            with torch.no_grad():
                ref = m(torch.tensor([ids]))[0][0, -1].numpy()
            cache = be.model.new_cache()
            got = be.model.forward(ids, cache)
            got = got[-1] if got.ndim == 2 else got
            self.assertLess(float(abs(ref - got).max()), 2e-2)
