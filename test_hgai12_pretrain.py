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
