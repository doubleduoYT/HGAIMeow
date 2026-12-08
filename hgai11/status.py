"""Training result and quality approval are separate facts about a checkpoint.

  training.succeeded  the run finished and produced a finite held-out loss
                      (says nothing about how well the model talks)
  quality.approved    a person scored the human rubric and `run_hgai11.py approve`
                      accepted it (naturalness >= 3.5, abstention checks pass)
  deploy_allowed      both of the above, approval not forced; deployment scripts refuse otherwise

Works for .pt (needs PyTorch) and .npz (numpy only) files.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def _meta(path: Path) -> dict:
    if path.suffix == ".npz":
        import numpy as np
        z = np.load(path, allow_pickle=False)
        meta = json.loads(bytes(z["meta.json"]).decode())
        meta["config"] = json.loads(bytes(z["config.json"]).decode())
        return meta
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    keep = ("version", "step", "mode", "best_val", "last_val", "tokens_seen", "approved", "config", "total_steps")
    return {k: ck.get(k) for k in keep}


def model_status(checkpoint, report_dir=None, out=None) -> dict:
    path = Path(checkpoint)
    if not path.exists():
        return {"checkpoint": str(path), "exists": False, "deploy_allowed": False}
    m = _meta(path)
    best = m.get("best_val")
    trained = (m.get("mode") == "sft" and isinstance(best, (int, float)) and math.isfinite(best)
               and (m.get("step") or 0) > 0)
    appr = m.get("approved") or {}
    approved = bool(appr.get("neural"))
    st = {
        "checkpoint": str(path), "format": path.suffix.lstrip("."), "version": m.get("version"),
        "training": {"succeeded": trained, "mode": m.get("mode"), "step": m.get("step"),
                     "tokens_seen": m.get("tokens_seen"), "best_val": best,
                     "meaning": "run finished with a finite held-out loss; not a quality verdict"},
        "quality": {"approved": approved, "forced": bool(appr.get("forced")), "by": appr.get("by"),
                    "date": appr.get("date"), "human_rubric": appr.get("rubric"), "eval": appr.get("eval"),
                    "meaning": "human rubric scored and accepted by run_hgai11.py approve"},
        # A --force approval is for experiments only and never allows deployment.
        "deploy_allowed": trained and approved and not appr.get("forced"),
    }
    cfg = m.get("config") or {}
    if cfg:
        st["model"] = {k: cfg.get(k) for k in ("vocab_size", "block_size", "n_embd", "n_layer", "n_head")}
    if report_dir:
        rp = Path(report_dir) / "eval_report.json"
        if rp.exists():
            r = json.loads(rp.read_text(encoding="utf-8"))
            st["quality"]["measured"] = {k: ({kk: vv for kk, vv in v.items() if kk != "fails"} if isinstance(v, dict) else v)
                                         for k, v in r.items() if k in ("heldout_loss", "facts", "abstain", "regression", "free_chat")}
    if not approved:
        st["next_step"] = ("fill human_rubric.csv after `run_hgai11.py eval`, then `run_hgai11.py approve --by NAME`"
                           if trained else "training did not finish as an SFT checkpoint")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return st
