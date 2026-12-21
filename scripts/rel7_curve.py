"""Summarize a single REL-7 SFT trajectory, retaining the original sampled losses."""
import json
import sys
from pathlib import Path
from statistics import mean


def curve(root):
    progress = json.loads((root / "sft_progress.json").read_text())
    rows = [r for r in map(json.loads, (root / "sft_log.jsonl").read_text().splitlines()) if "val_loss" in r]
    last = progress["hgai11_sft.last.pt"]
    best = progress["hgai11_sft.pt"]
    if not rows or rows[-1]["step"] != last["step"] or any(
            a["step"] >= b["step"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Missing, unordered or inconsistent SFT history")
    if best["step"] not in {r["step"] for r in rows}:
        raise ValueError("Best checkpoint missing from history")
    window = min(5, max(1, len(rows) // 2))
    return {"last_step": last["step"], "target": last["total_steps"], "best_step": best["step"],
            "last_minus_best_val": round(rows[-1]["val_loss"] - best["best_val"], 4),
            "window": window, "first_vs_last_window": {
                key: [round(mean(r[key] for r in group), 5) for group in (rows[:window], rows[-window:])]
                for key in ("train_loss", "val_loss")}, "history": rows}


if __name__ == "__main__":
    result = curve(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}))
