"""105M pretraining across a corpus expansion (V12 -> V13, hgai12/pretrain.py apply_data):
the switch keeps model, optimizer, step, tokens, schedule and RNG; the old and appended spans are sampled with
fixed weights that give equal passes at the target; a split resume after the switch equals one session."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None


def pack(d: Path, old_n=30000, add_n=20000):
    """An old corpus and an expansion of it, as scripts/pack_expansion.py writes them (ko = 0, en = 1)."""
    rng = np.random.default_rng(0)
    old = rng.integers(5, 32000, old_n).astype(np.uint16)
    add = rng.integers(5, 32000, add_n).astype(np.uint16)
    val = rng.integers(5, 32000, 4000).astype(np.uint16)
    for name, toks, langs in (("old", old, np.zeros(old_n, np.uint8)),
                              ("new", np.concatenate([old, add]),
                               np.concatenate([np.zeros(old_n, np.uint8), np.ones(add_n, np.uint8)]))):
        toks.tofile(d / f"{name}.train.bin")
        langs.tofile(d / f"{name}.train.lang.bin")
        val.tofile(d / f"{name}.val.bin")
        val[:2000].tofile(d / f"{name}.val.ko.bin")
        val[2000:].tofile(d / f"{name}.val.en.bin")
        meta = {"train_tokens": len(toks)}
        if name == "new":
            meta["expansion"] = {"base_train_tokens": old_n, "added_train_tokens": add_n}
        (d / f"{name}.meta.json").write_text(json.dumps(meta))
    return str(d / "old"), str(d / "new")


class Weights(unittest.TestCase):
    def test_equal_passes_at_the_target(self):
        from hgai12.pretrain import balance_weights
        old, new, target, trained = 220_814_530, 1_186_509_898, 2_000_000_000, 60_000_000
        w_old, w_new = balance_weights(old, new, target, trained, trained)
        rest = target - trained
        self.assertAlmostEqual((trained + w_old * rest) / old, w_new * rest / new, places=9)
        self.assertAlmostEqual(w_old + w_new, 1.0)
        self.assertLess(w_old, old / (old + new))   # the old part already had its share: less of it from now on

    def test_clipped_when_the_old_part_is_already_ahead(self):
        from hgai12.pretrain import balance_weights
        self.assertEqual(balance_weights(100, 100, 400, 350, 350), [0.0, 1.0])

    def test_spans_are_sampled_by_weight(self):
        from hgai11.train import TokenBinData
        with tempfile.TemporaryDirectory() as t:
            _, new = pack(Path(t))
            data = TokenBinData(new, 32)
            data.set_regions([[0, 30000], [30000, 50000]], [0.2, 0.8])
            rng = np.random.default_rng(1)
            for _ in range(500):
                data.batch("train", 8, rng)
            share = data.seen_region / data.seen_region.sum()
            self.assertAlmostEqual(share[1], 0.8, delta=0.03)
            # windows never cross the span boundary: the en share equals the appended span's share
            self.assertEqual(int(data.seen[1]), int(data.seen_region[1]))


@unittest.skipIf(torch is None, "torch not installed")
class Switch(unittest.TestCase):
    ARGS = ["--arch", "v11-pi-26M", "--block", "32", "--batch", "2", "--eval-every", "2", "--eval-batches", "1",
            "--warmup", "2", "--target-tokens", "2e5", "--keep-every-tokens", "0", "--max-epochs", "100",
            "--lang-eval-batches", "1"]

    def test_switch_keeps_the_run_and_a_split_resume_equals_one_session(self):
        from hgai12.pretrain import main
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            old, new = pack(t)
            main(["--data", old, "--out", str(t / "a"), "--max-steps-this-session", "4", *self.ARGS])
            ck_a = torch.load(t / "a/hgai12_pretrain.last.pt", weights_only=False)
            s = main(["--data", new, "--data-version", "v13", "--out", str(t / "b"), "--resume",
                      str(t / "a/hgai12_pretrain.last.pt"), "--max-steps-this-session", "2", *self.ARGS])
            ck_b = torch.load(t / "b/hgai12_pretrain.last.pt", weights_only=False)
            p = ck_b["plan"]
            self.assertEqual(s["step"], 6)
            self.assertEqual(ck_b["tokens"], ck_a["tokens"] + 2 * 2 * 32)
            for k in ("lr", "warmup", "total_steps", "target_tokens", "batch", "block"):
                self.assertEqual(p[k], ck_a["plan"][k], k)   # the schedule and the plan carry over
            self.assertEqual(p["data"]["switch_step"], 4)
            self.assertEqual(p["data"]["spans"], [[0, 30000], [30000, 50000]])
            self.assertEqual(p["data_history"][0]["version"], "v12")
            self.assertEqual(p["data_history"][0]["train_tokens"], 30000)
            events = [json.loads(l) for l in open(t / "b/milestones.jsonl")]
            self.assertEqual(events[0]["event"], "data_switch")
            self.assertEqual(set(events[0]["val_loss_by_lang"]), {"ko", "en"})
            # b continued for 2 more steps in a second session == c for 4 steps in one
            main(["--data", new, "--data-version", "v13", "--out", str(t / "b"), "--resume",
                  str(t / "b/hgai12_pretrain.last.pt"), "--max-steps-this-session", "2", *self.ARGS])
            main(["--data", new, "--data-version", "v13", "--out", str(t / "c"), "--resume",
                  str(t / "a/hgai12_pretrain.last.pt"), "--max-steps-this-session", "4", *self.ARGS])
            b = torch.load(t / "b/hgai12_pretrain.last.pt", weights_only=False)
            c = torch.load(t / "c/hgai12_pretrain.last.pt", weights_only=False)
            for k in b["model"]:
                self.assertTrue(torch.equal(b["model"][k], c["model"][k]), k)
            self.assertEqual(b["seen_region"], c["seen_region"])
            self.assertEqual(b["plan"]["data"], c["plan"]["data"])

    def test_refusals(self):
        from hgai12.pretrain import main
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            old, new = pack(t)
            main(["--data", old, "--out", str(t / "a"), "--max-steps-this-session", "2", *self.ARGS])
            ck = str(t / "a/hgai12_pretrain.last.pt")
            with self.assertRaises(SystemExit):   # a new corpus needs its own name
                main(["--data", new, "--out", str(t / "x"), "--resume", ck, "--max-steps-this-session", "1", *self.ARGS])
            meta = json.loads(Path(new + ".meta.json").read_text())
            meta["expansion"]["base_train_tokens"] = 29999
            Path(new + ".meta.json").write_text(json.dumps(meta))
            with self.assertRaises(SystemExit):   # not an extension of the checkpoint's corpus
                main(["--data", new, "--data-version", "v13", "--out", str(t / "y"), "--resume", ck,
                      "--max-steps-this-session", "1", *self.ARGS])


if __name__ == "__main__":
    unittest.main()
