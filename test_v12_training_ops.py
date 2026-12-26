"""Auto-continued pretraining workflow, runner telemetry and session records."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import gen_pretrain_auto  # noqa: E402
import pretrain_auto_config  # noqa: E402
import runner_telemetry  # noqa: E402

WF = ROOT / ".github" / "workflows"


def load(name):
    d = yaml.safe_load((WF / name).read_text())
    d["on"] = d.pop(True, d.get("on"))
    return d


class AutoWorkflow(unittest.TestCase):
    def test_generated_file_is_current(self):
        self.assertEqual((WF / "pretrain_auto_v12.yml").read_text(), gen_pretrain_auto.render())

    def test_chain_and_gates(self):
        d = load("pretrain_auto_v12.yml")
        n = gen_pretrain_auto.MAX_SESSIONS
        self.assertGreaterEqual(n, 40)
        self.assertEqual(d["on"]["push"]["branches"], ["ccr-f27b1a57-lk8ug6"])   # never fires on main
        self.assertEqual(d["on"]["push"]["paths"], ["PRETRAIN_AUTO.json"])
        cont = load("continue_pi_ml.yml")
        self.assertEqual(d["concurrency"]["group"], cont["concurrency"]["group"])  # waits for a running one
        self.assertFalse(d["concurrency"]["cancel-in-progress"])
        for k in range(2, n + 1):
            j = d["jobs"][f"s{k}"]
            self.assertEqual(j["needs"], ["config", f"s{k - 1}"])
            self.assertIn(f"needs.s{k - 1}.outputs.done == 'false'", j["if"])
            self.assertIn("!cancelled()", j["if"])
        ev = d["jobs"]["evaluate"]
        self.assertEqual(ev["needs"], ["config"] + [f"s{k}" for k in range(1, n + 1)])
        self.assertEqual(ev["with"]["require_step"], "${{ needs.config.outputs.target_step }}")
        ab = d["jobs"]["ablation"]
        self.assertEqual(ab["needs"], ev["needs"])
        self.assertEqual(ab["uses"], "./.github/workflows/sft_ablation_v12.yml")
        self.assertIn("latest:auto-pretrain", ab["with"]["pretrain_artifact"])

    def test_no_release_or_deploy(self):
        for f in ("pretrain_auto_v12.yml", "pi_ml_pretrain_session_auto.yml", "pi_ml_sft_eval.yml", "sft_ablation_v12.yml"):
            t = (WF / f).read_text()
            for bad in ("gh release create", "gh release upload", "gh release edit", "gh release delete",
                        "softprops/", "install_experimental", "contents: write", "git push"):
                self.assertNotIn(bad, t, f)

    def test_session_keeps_best_latest_and_optimizer(self):
        t = (WF / "pi_ml_pretrain_session_auto.yml").read_text()
        self.assertIn("hgai11_pretrain.best_before.pt", t)
        self.assertIn('assert "optimizer" in c', t)
        self.assertIn("work/checkpoints/hgai11_pretrain*.pt", t)    # best, last (+optimizer), best_before
        self.assertIn("retention-days: 90", t)
        self.assertIn("never fall back to an older one", t)

    def test_sft_init_is_explicit_and_target_required(self):
        t = (WF / "pi_ml_sft_eval.yml").read_text()
        self.assertIn("--init work/checkpoints/hgai11_sft_init.pt", t)
        self.assertIn("< required", t)


class Config(unittest.TestCase):
    BASE = {"mode": "pretrain+sft", "source_run_id": 1, "source_artifact": "latest:ml-continue-pretrain",
            "data_run_id": 2, "target_step": 100000}

    def test_defaults(self):
        o = pretrain_auto_config.outputs(dict(self.BASE), 40)
        self.assertEqual(o["pretrain"], "true")
        self.assertEqual(o["evaluate"], "true")
        self.assertEqual(o["sft_init"], "last")
        self.assertEqual(o["max_sessions"], "40")
        self.assertEqual(json.loads(o["variants"]), ["default"])

    def test_modes(self):
        self.assertEqual(pretrain_auto_config.outputs(dict(self.BASE, mode="sft-only"), 40)["pretrain"], "false")
        self.assertEqual(pretrain_auto_config.outputs(dict(self.BASE, mode="pretrain-only"), 40)["evaluate"], "false")

    def test_rejects(self):
        for bad in ({"mode": "release"}, {"target_step": 0}, {"sft_init": "random"}, {"max_sessions": 41},
                    {"source_artifact": "x; rm -rf /"}, {"sft_variants": ["other"]}, {"lr": 1.0}):
            with self.assertRaises(ValueError, msg=bad):
                pretrain_auto_config.outputs(dict(self.BASE, **bad), 40)

    def test_committed_config_is_valid(self):
        p = ROOT / "PRETRAIN_AUTO.json"
        if p.exists():
            pretrain_auto_config.outputs(json.loads(p.read_text()), gen_pretrain_auto.MAX_SESSIONS, str(ROOT))

    def test_ablation_config_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "abl.json").write_text(json.dumps({"sft_init": "best", "require_step": 100000}))
            c = dict(self.BASE, evaluation="ablation", ablation_config="abl.json")
            with self.assertRaises(ValueError):
                pretrain_auto_config.outputs(c, 40, d)
            Path(d, "abl.json").write_text(json.dumps({"sft_init": "last", "require_step": 100000}))
            o = pretrain_auto_config.outputs(c, 40, d)
            self.assertEqual((o["ablation"], o["evaluate"]), ("true", "false"))

    def test_100k_ablation_same_mixes_as_50k(self):
        a = json.loads((ROOT / "SFT_ABLATION.json").read_text())
        b = json.loads((ROOT / "SFT_ABLATION_100K.json").read_text())
        for k in ("variants", "sft_steps", "sft_lr", "sft_eval_batches", "data_run", "sft_data_run"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual(b["sft_init"], "last")
        self.assertGreaterEqual(b["require_step"], 100000)
        self.assertNotIn("sft_init", a)          # the 50k ablation keeps its original (best) start


class Telemetry(unittest.TestCase):
    LOG = "\n".join([
        "2026-12-18T06:37:30.0Z Model name:                              AMD EPYC 9V74 80-Core Processor",
        "2026-12-18T06:37:30.1Z CPU(s):                                  4",
        "2026-12-18T06:37:30.2Z no native bf16: fp32 training",
        "2026-12-18T06:38:00.0Z resume from work/checkpoints/hgai11_pretrain.last.pt step=70900",
        '2026-12-18T07:00:00.0Z {"step": 71000, "train_loss": 4.8, "val_loss": 4.4274, "best_val": 4.2863, '
        '"lr": 0.0002, "tokens_seen": 1, "minutes": 11.2}',
        '2026-12-18T11:00:00.0Z {"step": 73443, "train_loss": 5.0, "val_loss": 4.3961, "best_val": 4.2863, '
        '"lr": 0.00018, "tokens_seen": 2, "minutes": 285.2}',
        "2026-12-18T11:00:01.0Z time budget reached at step 73443; resume with --resume",
    ])

    def test_parse(self):
        r = runner_telemetry.parse_log(self.LOG)
        self.assertEqual(r["cpu_model"], "AMD EPYC 9V74 80-Core Processor")
        self.assertFalse(r["bf16_autocast"])
        self.assertEqual((r["start_step"], r["end_step"]), (70900, 73443))
        self.assertAlmostEqual(r["steps_per_min"], round(2543 / 285.2, 2))
        self.assertEqual(r["val_min"], 4.3961)
        self.assertTrue(r["time_budget_hit"])

    def test_parse_probe_lines(self):
        r = runner_telemetry.parse_log("Model name: X\ncpu_flags: avx2 fma avx512f\ntorch_version: 2.9.0\n"
                                       "cpu autocast bf16 on\n")
        self.assertTrue(r["flags"]["avx512f"])
        self.assertFalse(r["flags"]["amx_bf16"])
        self.assertTrue(r["bf16_autocast"])
        self.assertEqual(r["torch"], "2.9.0")


class SessionRecord(unittest.TestCase):
    def test_record_and_probe(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            probe = d / "probe.json"
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "runner_probe.py"), "--out", str(probe)],
                               capture_output=True, text=True, check=True)
            self.assertIn("cpu_flags:", r.stdout)
            p = json.loads(probe.read_text())
            for k in ("cpu_model", "vcpus", "threads_per_core", "flags", "native_bf16", "kernel"):
                self.assertIn(k, p)
            ck = d / "last.pt"
            torch.save({"step": 1500, "total_steps": 2000, "best_val": 4.2}, ck)
            log = d / "log.jsonl"
            log.write_text("\n".join(json.dumps({"step": s, "val_loss": v}) for s, v in
                                     ((900, 5.0), (1250, 4.5), (1500, 4.4))) + "\n")
            out = d / "sessions.jsonl"
            subprocess.run([sys.executable, str(ROOT / "scripts" / "session_record.py"), "--session", "2",
                            "--start-step", "1000", "--start-time", str(time.time() - 600), "--probe", str(probe),
                            "--checkpoint", str(ck), "--log", str(log), "--out", str(out)],
                           capture_output=True, text=True, check=True)
            rec = json.loads(out.read_text().splitlines()[-1])
            self.assertEqual((rec["start_step"], rec["end_step"], rec["steps"]), (1000, 1500, 500))
            self.assertEqual(rec["val_loss_end"], 4.4)
            self.assertAlmostEqual(rec["steps_per_min"], 50, delta=2)
            self.assertEqual(rec["target"], 2000)


if __name__ == "__main__":
    unittest.main()
