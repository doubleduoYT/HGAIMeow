"""Resumable HGAI v11 training pipeline for Colab (pi preset, ~20M parameters).

Every stage writes its outputs to a work directory (normally Google Drive) and
records itself in WORK/state.json, so after a disconnect you rerun the same
command and it continues where it stopped:

    python scripts/colab_train.py --work /content/drive/MyDrive/hgai11_pi
    python scripts/colab_train.py --work /content/drive/MyDrive/hgai11_pi_ml --profile pi-ml

Profiles (hgai11/profiles.py): `pi` is the existing Korean/English Pi 20M
model and is unchanged. `pi-ml` is the multilingual experiment (ko, en, ja,
zh-Hans, zh-Hant, ru, es, pt) with its own 32k tokenizer; use a separate
--work directory for it (the settings check refuses to mix them).

* Data stages (wiki, external, sft-data, corpus, tokenizer, pack) run once.
  They build in a fast local directory and are mirrored to WORK/build.
* pretrain / sft always pass --resume: the .last.pt (model + optimizer + step
  + RNG) is rewritten every --save-every-minutes and at every eval, so a lost
  session costs at most that many minutes. Weights-only .stepN.pt snapshots
  are kept every --keep-every steps.
* --session-minutes stops training cleanly before Colab's limit; rerun later.
* --release-tag uploads a NEW GitHub pre-release (never touches existing tags).
  Nothing is deployed anywhere: deployment needs approval (hgai11/status.py).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
WIKI_URL = "https://dumps.wikimedia.org/kowiki/latest/kowiki-latest-pages-articles.xml.bz2"
DATA_STAGES = ["wiki", "external", "sft-data", "corpus", "tokenizer", "pack"]
STAGES = DATA_STAGES + ["pretrain", "sft", "eval", "export", "status", "release"]
# Changing any of these invalidates the data/tokenizer/model built so far.
FINGERPRINT = ("profile", "preset", "vocab", "max_docs", "data_seed", "external", "block_size", "no_wiki", "scale")
EXTERNAL_DIRS = ("eval_ml", "external", "external_ml", "external_pretrain")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.work = Path(a.work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.build = Path(a.local_build) if a.local_build else self.work / "build"
        self.ck = self.work / "checkpoints"
        self.rep = self.work / "reports"
        for d in (self.build, self.ck, self.rep):
            d.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"done": {}, "history": []}
        self.config = {k: getattr(a, k) for k in FINGERPRINT}
        old = self.state.get("config")
        if old:  # runs from before profiles existed were pi runs at full scale
            old = {"profile": "pi", "scale": 1.0, **old}
        if old and old != self.config and not a.restart:
            changed = {k: (old.get(k), self.config[k]) for k in self.config if old.get(k) != self.config[k]}
            raise SystemExit(f"settings differ from the run in {self.work}: {changed}\n"
                             f"use the old settings, another --work, or --restart to rebuild everything")
        if a.restart:
            self.state = {"done": {}, "history": self.state.get("history", [])}
        self.state["config"] = self.config

    # ------------------------------------------------------------ helpers
    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2))
        tmp.replace(self.state_path)

    def done(self, stage):
        return stage in self.state["done"]

    def mark(self, stage, info=None):
        self.state["done"][stage] = {"at": now(), **(info or {})}
        self.state["history"].append({"stage": stage, "at": now()})
        self.save()

    def log(self, msg):
        print(f"[colab_train] {msg}", flush=True)
        with open(self.work / "pipeline.log", "a", encoding="utf-8") as f:
            f.write(f"{now()} {msg}\n")

    def run(self, *args, log_name=None):
        """Run a command, stream its output, return the last JSON object it printed."""
        cmd = [str(x) for x in args]
        self.log("$ " + " ".join(cmd))
        last = None
        logf = open(self.rep / log_name, "a", encoding="utf-8") if log_name else None
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        buf = []
        for line in proc.stdout:
            sys.stdout.write(line)
            if logf:
                logf.write(line)
            buf.append(line)
            if line.startswith("{") and line.rstrip().endswith("}"):
                try:
                    last = json.loads(line)
                except ValueError:
                    pass
        rc = proc.wait()
        if logf:
            logf.close()
        if rc != 0:
            raise SystemExit(f"command failed ({rc}): {' '.join(cmd)}")
        if last is None:  # multi-line JSON (indent=2)
            text = "".join(buf)
            i = text.rfind("\n{")
            try:
                last = json.loads(text[i + 1:] if i >= 0 else text)
            except ValueError:
                last = None
        return last

    def py(self, *args, **kw):
        return self.run(sys.executable, *args, **kw)

    def mirror(self):
        """Keep a copy of the local build directory on Drive."""
        if self.a.local_build:
            dst = self.work / "build"
            shutil.copytree(self.build, dst, dirs_exist_ok=True)

    def restore(self):
        if self.a.local_build and (self.work / "build").exists():
            shutil.copytree(self.work / "build", self.build, dirs_exist_ok=True)
        for name in EXTERNAL_DIRS:
            ext = self.work / name
            if ext.exists():
                shutil.copytree(ext, ROOT / "data" / name, dirs_exist_ok=True)

    @property
    def ml(self):
        return self.a.profile == "pi-ml"

    @staticmethod
    def finished(last_pt: Path):
        """(step, total) of a resumable checkpoint, or None."""
        if not last_pt.exists():
            return None
        import torch
        ck = torch.load(last_pt, map_location="cpu", weights_only=False, mmap=True)
        res = int(ck.get("step", 0)), int(ck.get("total_steps", 0))
        del ck  # keep this driver process small: child processes inherit its peak RSS figure
        return res

    # ------------------------------------------------------------ stages
    def st_wiki(self):
        if self.a.no_wiki:
            return {"skipped": "--no-wiki"}
        dump = self.work / "kowiki.xml.bz2"
        if not (dump.exists() and dump.stat().st_size > 500_000_000 and (self.work / "kowiki.ok").exists()):
            try:
                self.run("wget", "--tries=3", "--timeout=60", "-c", "-q", "--show-progress", "-O", dump, WIKI_URL)
            except (SystemExit, OSError) as exc:
                self.log(f"WARNING: wiki unavailable: {exc}")
                return {"skipped": str(exc)}
            (self.work / "kowiki.ok").write_text(now())
        return {"bytes": dump.stat().st_size}

    def st_external(self):
        if not self.a.external:
            return {"skipped": "--no-external"}
        report = self.rep / "external_report.json"
        try:
            self.py("scripts/fetch_open_datasets.py", "--seed", self.a.data_seed, "--profile", self.a.profile,
                    "--scale", self.a.scale, "--report", report, log_name="external.log")
        except SystemExit as e:  # the hand-written data is enough to continue
            self.log(f"WARNING: open datasets not fetched ({e}); continuing without them")
            return {"fetched": False, "error": str(e)}
        for name in EXTERNAL_DIRS:
            src = ROOT / "data" / name
            if src.exists():
                shutil.copytree(src, self.work / name, dirs_exist_ok=True)
        rep = json.loads(report.read_text()) if report.exists() else {}
        return {"fetched": True, "datasets": {k: {"status": v.get("status"), "examples": v.get("examples"),
                                                   "reason": v.get("reason")}
                                               for k, v in rep.get("datasets", {}).items()}}

    def st_sft_data(self):
        res = self.py("run_hgai11.py", "sft-data", "--out", self.build / "sft", "--seed", self.a.data_seed,
                      "--profile", self.a.profile)
        self.mirror()
        return res or {}

    def st_corpus(self):
        if self.ml:
            args = ["run_hgai11.py", "corpus-ml", "--out", self.build / "corpus.jsonl", "--profile", self.a.profile,
                    "--seed", self.a.data_seed]
            if not self.a.no_wiki and (self.work / "kowiki.ok").exists():
                args += ["--wiki", self.work / "kowiki.xml.bz2"]
            if self.a.max_docs:
                args += ["--max-docs", self.a.max_docs]
            res = self.py(*args)
            self.mirror()
            return res or {}
        args = ["run_hgai11.py", "corpus", "--out", self.build / "corpus.jsonl"]
        if not self.a.no_wiki and (self.work / "kowiki.ok").exists():
            args += ["--wiki", self.work / "kowiki.xml.bz2"]
        if self.a.max_docs:
            args += ["--max-docs", self.a.max_docs]
        res = self.py(*args)
        self.mirror()
        return res or {}

    def st_tokenizer(self):
        from hgai11.profiles import profile
        prof = profile(self.a.profile)
        extra = ["--balanced"] if prof["balanced_tokenizer"] else []
        res = self.py("run_hgai11.py", "tokenizer", "--corpus", self.build / "corpus.jsonl", "--sft-dir", self.build / "sft",
                      "--vocab-size", self.a.vocab, "--out", self.build / "hgai11_spm",
                      "--character-coverage", prof["character_coverage"], *extra)
        if self.ml and self.a.vocab == 32000 and (res or {}).get("vocab_size") != 32000:
            raise SystemExit("pi-ml tokenizer below 32K: add more corpus text and rebuild before training")
        shutil.copy2(self.build / "hgai11_spm.model", self.ck / "hgai11_spm.model")
        if self.ml:  # coverage / compression / byte fallback per language, on held-out multilingual text
            audit = self.py("run_hgai11.py", "tokaudit", "--tokenizer", self.build / "hgai11_spm.model",
                            "--samples", ROOT / "data" / "ml", "--out", self.rep / "tokaudit.json")
            res = (res or {}) | {"verdict": {t: r["verdict"] for t, r in (audit or {}).get("tokenizers", {}).items()}}
        self.mirror()
        return res or {}

    def st_pack(self):
        res = self.py("run_hgai11.py", "pack", "--corpus", self.build / "corpus.jsonl",
                      "--tokenizer", self.build / "hgai11_spm.model", "--out", self.build / "pretrain",
                      *(["--langs"] if self.ml else []))
        self.mirror()
        return res or {}

    def _train(self, mode, steps, extra):
        out = self.ck / f"hgai11_{mode}.pt"
        last = self.ck / f"hgai11_{mode}.last.pt"
        st = self.finished(last)
        if st and st[1] and st[0] >= st[1]:
            self.log(f"{mode}: {last.name} already at step {st[0]}/{st[1]}")
            return {"step": st[0], "total_steps": st[1], "checkpoint": str(out)}
        a = self.a
        args = ["run_hgai11.py", mode, "--resume", "--out", out, "--log", self.rep / f"{mode}_log.jsonl",
                "--steps", steps, "--batch-size", a.batch_size, "--seed", a.seed,
                "--save-every-minutes", a.save_every_minutes, "--eval-every", a.eval_every] + extra
        if a.session_minutes:
            args += ["--max-minutes", a.session_minutes]
        res = self.py(*args, log_name=f"{mode}.out")
        if not res or res.get("step", 0) < res.get("total_steps", 1):
            raise SystemExit(f"{mode} stopped at step {res and res.get('step')}; rerun the same command to resume")
        return res

    def st_pretrain(self):
        a = self.a
        extra = ["--data", self.build / "pretrain", "--tokenizer", self.build / "hgai11_spm.model",
                 "--preset", a.preset, "--grad-accum", a.grad_accum, "--lr", a.lr, "--warmup", a.warmup,
                 "--keep-every", a.keep_every]
        if a.block_size:
            extra += ["--block-size", a.block_size]
        if a.init_pretrain and not (self.ck / "hgai11_pretrain.last.pt").exists():
            extra += ["--init", a.init_pretrain]
        return self._train("pretrain", a.pre_steps, extra)

    def st_sft(self):
        from hgai11.profiles import profile
        cap = self.a.sft_max_epochs if self.a.sft_max_epochs is not None else profile(self.a.profile)["sft_max_epochs"]
        return self._train("sft", self.a.sft_steps,
                           ["--data", self.build / "sft", "--init", self.ck / "hgai11_pretrain.pt", "--grad-accum", 1,
                            "--max-epochs", cap])

    def st_eval(self):
        sft = self.ck / "hgai11_sft.pt"
        rep = self.py("run_hgai11.py", "eval", "--checkpoint", sft, "--sft-dir", self.build / "sft", "--out", self.rep)
        self.py("run_hgai11.py", "ask", "--checkpoint", sft, "--out", self.rep)
        res = {"heldout_loss": (rep or {}).get("heldout_loss")}
        if self.ml or self.a.eval_ml:
            args = ["run_hgai11.py", "eval-ml", "--checkpoint", sft, "--out", self.rep,
                    "--heldout", self.build / "pretrain.val.texts.jsonl", self.build / "sft" / "val.jsonl"]
            if self.a.baseline:
                args += ["--baseline", self.a.baseline]
            ml = self.py(*args, log_name="eval_ml.out") or {}
            res["eval_ml"] = {k: ml.get(k) for k in ("ko_en_regression", "regression_pass_rate")}
        return res

    def st_export(self):
        sft = self.ck / "hgai11_sft.pt"
        self.py("run_hgai11.py", "export", "--checkpoint", sft, "--out", self.ck / "hgai11_fp16.pt")
        self.py("run_hgai11.py", "export-npz", "--checkpoint", sft, "--out", self.ck / "hgai11_int8.npz")
        bench = self.py("run_hgai11.py", "bench", "--checkpoint", self.ck / "hgai11_int8.npz", "--threads", 4)
        (self.rep / "bench_npz.json").write_text(json.dumps(bench, indent=2))
        return {"npz_bytes": (self.ck / "hgai11_int8.npz").stat().st_size, "bench_x86_colab": bench}

    def st_status(self):
        st = self.py("run_hgai11.py", "status", "--checkpoint", self.ck / "hgai11_sft.pt", "--report", self.rep,
                     "--out", self.rep / "status.json")
        return {"training_succeeded": st["training"]["succeeded"], "approved": st["quality"]["approved"],
                "deploy_allowed": st["deploy_allowed"]}

    def notes(self):
        st = json.loads((self.rep / "status.json").read_text(encoding="utf-8"))
        q = st["quality"].get("measured", {})
        lines = [f"# {self.a.release_tag}", "",
                 "**Pre-release. Not approved for deployment.** "
                 f"training.succeeded={st['training']['succeeded']}, quality.approved={st['quality']['approved']}, "
                 f"deploy_allowed={st['deploy_allowed']}.", "",
                 f"- profile `{self.a.profile}`, preset `{self.a.preset}`, vocab {self.a.vocab}, model {st.get('model')}"
                 + (" (multilingual experiment: NOT compatible with pi checkpoints or tokenizer)" if self.ml else ""),
                 f"- SFT step {st['training']['step']}, tokens seen {st['training']['tokens_seen']}, "
                 f"best val {st['training']['best_val']}",
                 f"- measured: `{json.dumps(q, ensure_ascii=False)}`", "",
                 "Raspberry Pi: `hgai11_int8.npz` runs with numpy only (`deploy/pi/install_v11.sh --model ...`). "
                 "Do not switch the service before `run_hgai11.py approve` passes.", "",
                 "Data: Korean Wikipedia (CC BY-SA 4.0), project-written dialogues and knowledge cards, and the "
                 "open datasets listed in `external_manifest.json` (see `data/SOURCES.md`). "
                 "Weights are shared under CC BY-SA 4.0."]
        return "\n".join(lines) + "\n"

    def st_release(self):
        if not self.a.release_tag:
            return None
        rel = self.work / "release"
        rel.mkdir(exist_ok=True)
        files = [self.ck / "hgai11_int8.npz", self.ck / "hgai11_fp16.pt", self.ck / "hgai11_spm.model",
                 self.rep / "eval_report.json", self.rep / "questions.md", self.rep / "status.json",
                 self.rep / "eval_ml_report.json", self.rep / "tokaudit.json", self.rep / "external_report.json",
                 self.rep / "pretrain_log.jsonl", self.rep / "sft_log.jsonl", self.rep / "bench_npz.json"]
        if self.a.release_pretrain:
            files.append(self.ck / "hgai11_pretrain.pt")
        man = self.work / "external" / "MANIFEST.json"
        if man.exists():
            shutil.copy2(man, rel / "external_manifest.json")
            files.append(rel / "external_manifest.json")
        staged = []
        for f in files:
            if f.exists():
                if f.parent != rel:
                    shutil.copy2(f, rel / f.name)
                staged.append(rel / f.name)
        (rel / "NOTES.md").write_text(self.notes(), encoding="utf-8")
        args = ["scripts/github_release.py", "create", "--tag", self.a.release_tag, "--notes", rel / "NOTES.md"]
        if self.a.dry_run_release:
            args.append("--dry-run")
        return self.py(*args, *staged)

    # ------------------------------------------------------------ driver
    def go(self, stages):
        self.restore()
        for stage in stages:
            if stage == "release":
                res = self.st_release()  # never cached: a new tag each time
                if res:
                    self.state.setdefault("releases", []).append({"at": now(), **res})
                    self.save()
                continue
            if self.done(stage) and stage not in self.a.redo:
                self.log(f"{stage}: done at {self.state['done'][stage]['at']}, skipping")
                continue
            self.log(f"== {stage}")
            res = getattr(self, "st_" + stage.replace("-", "_"))()
            self.mark(stage, {"result": res})
        self.log("pipeline finished: " + ", ".join(stages))
        return self.state


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="persistent directory, e.g. /content/drive/MyDrive/hgai11_pi")
    ap.add_argument("--local-build", default=None,
                    help="fast local directory for data (mirrored to WORK/build), e.g. /content/hgai11_build")
    ap.add_argument("--stages", nargs="*", default=STAGES, choices=STAGES)
    ap.add_argument("--redo", nargs="*", default=[], choices=STAGES, help="run these stages again")
    ap.add_argument("--restart", action="store_true", help="forget all finished stages")
    # data
    ap.add_argument("--profile", default="pi", choices=["pi", "pi-ml"],
                    help="pi = existing Korean/English Pi 20M; pi-ml = multilingual experiment (new 32k tokenizer)")
    ap.add_argument("--preset", default="pi", choices=["tiny", "pi", "base"])
    ap.add_argument("--vocab", type=int, default=0, help="0 = the profile's (pi 16000, pi-ml 32000)")
    ap.add_argument("--scale", type=float, default=1.0, help="open dataset sizes x this (CI checks use 0.02)")
    ap.add_argument("--sft-max-epochs", type=float, default=None,
                    help="SFT repeat limit per example (default: pi off, pi-ml 6)")
    ap.add_argument("--max-docs", type=int, default=0, help="0 = whole Wikipedia dump")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--no-external", dest="external", action="store_false", help="skip the open datasets")
    ap.add_argument("--no-wiki", action="store_true", help="local text only (smoke tests)")
    # training
    ap.add_argument("--pre-steps", type=int, default=10000)
    ap.add_argument("--sft-steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--block-size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--save-every-minutes", type=float, default=10.0)
    ap.add_argument("--keep-every", type=int, default=2500)
    ap.add_argument("--session-minutes", type=float, default=0.0,
                    help="stop training cleanly after this long (each call); rerun to continue")
    ap.add_argument("--eval-ml", action="store_true", help="also run eval-ml for the pi profile")
    ap.add_argument("--baseline", default=None,
                    help="ko/en baseline checkpoint for eval-ml (e.g. the v11 run 2 hgai11_int8.npz)")
    ap.add_argument("--init-pretrain", default=None, help="continue pretraining from this checkpoint (same tokenizer)")
    # release
    ap.add_argument("--release-tag", default=None, help="new pre-release tag, e.g. v11.1.0-colab-pi-1")
    ap.add_argument("--release-pretrain", action="store_true", help="also upload the pretrain checkpoint")
    ap.add_argument("--dry-run-release", action="store_true")
    a = ap.parse_args(argv)
    if not a.vocab:
        from hgai11.profiles import profile
        a.vocab = profile(a.profile)["vocab"]
    if a.release_tag and "release" not in a.stages:
        a.stages = list(a.stages) + ["release"]
    return a


def main(argv=None):
    a = parse(argv)
    Pipeline(a).go([s for s in STAGES if s in a.stages])


if __name__ == "__main__":
    main()
