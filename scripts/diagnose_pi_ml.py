"""Inspect actual first-token probabilities and SFT labels without routing/fallback."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from hgai11.chat_format import encode_dialogue, to_training_example
from hgai11.langs import system_prompt
from hgai11.train import load_checkpoint
from hgai11.generate import generate
from hgai11.skills_eval import QUESTIONS, LANGS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sft-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    model, tok, ck = load_checkpoint(a.checkpoint)
    model.eval()
    stop = {tok.end, tok.eos, tok.pad, *tok.special.values()}
    counts = Counter()
    for line in (Path(a.sft_dir) / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        system = r.get("system") or system_prompt(r.get("lang") or "ko", "pi-ml")
        ids, mask = encode_dialogue(tok, r["messages"], r.get("context"), system=system,
                                     block_size=model.cfg.block_size + 1)
        x, y = to_training_example(ids, mask)
        target = [t for t in y if t != -100]
        counts["examples"] += 1
        counts["target_tokens"] += len(target)
        counts["empty_targets"] += not bool(target)
        counts["end_only_targets"] += bool(target) and all(t in stop for t in target)
        counts["assistant_marker_targets"] += target.count(tok.token("<|assistant|>"))
    rows = []
    with torch.no_grad():
        for category, questions in QUESTIONS.items():
            for lang, q in zip(LANGS, questions.split("|")):
                prompt, _ = encode_dialogue(tok, [{"role": "user", "content": q}],
                                             system=system_prompt(lang, "pi-ml"),
                                             block_size=model.cfg.block_size - 32,
                                             add_generation_prompt=True)
                logits, _ = model(torch.tensor([prompt]))
                probs = torch.softmax(logits[0, -1].float(), dim=-1)
                values, indices = torch.topk(probs, 5)
                first = int(indices[0])
                raw = generate(model, prompt, stop, max_new_tokens=32, temperature=0)
                # Same, but a stop token may not come first: what the model would say
                # if it did not end the turn immediately (runtime uses this).
                forced = generate(model, prompt, stop, max_new_tokens=32, temperature=0, min_new_tokens=1)
                stop_p = float(probs[sorted(stop)].sum())
                rows.append({
                    "category": category, "lang": lang, "prompt": q,
                    "prompt_ends_in_assistant": prompt[-1] == tok.token("<|assistant|>"),
                    "first_is_stop": first in stop, "first_id": first,
                    "first_top5": [{"id": int(i), "piece": tok.sp.id_to_piece(int(i)), "p": float(v)}
                                   for i, v in zip(indices, values)],
                    "raw_ids": raw, "raw_decoded": tok.decode(raw),
                    "first_stop_prob": round(stop_p, 4),
                    "forced_ids": forced, "forced_decoded": tok.decode(forced),
                    "whitespace_only": bool(raw) and not tok.decode(raw).strip(),
                })
    result = {"checkpoint_step": ck.get("step"), "profile": ck.get("profile"),
              "sft_labels": dict(counts), "stop_ids": sorted(stop),
              "first_stop_count": sum(r["first_is_stop"] for r in rows),
              "empty_raw_count": sum(not r["raw_decoded"].strip() for r in rows),
              "empty_forced_count": sum(not r["forced_decoded"].strip() for r in rows),
              "mean_first_stop_prob": round(sum(r["first_stop_prob"] for r in rows) / max(1, len(rows)), 4),
              "first_top1_pieces": Counter(r["first_top5"][0]["piece"] for r in rows).most_common(5),
              "rows": rows}
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
