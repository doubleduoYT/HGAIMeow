"""Can the model copy a value from the conversation at all? Checks the data path, not the model.

For every context-copy example (a value said in an earlier user turn and repeated in the final reply) it
reports:
- tokenizer: does the value survive encode/decode unchanged (NFKC, byte fallback)? Does the reply spell it
  with the same token ids as the turn that introduced it (SentencePiece segments "▁Zorvak" and "Zorvak"
  differently, so the model must map between them)? How many pieces / byte tokens per value?
- truncation: in training (block 512) and at serving time (--max-prompt-tokens, 192 on the Pi), is the
  turn that holds the value still in the prompt after old turns are dropped?
- serialization and targets: the loss covers exactly the assistant replies (and their <|end|>), never
  the user turns, the system prompt or padding; the value tokens of the final reply are inside the targets.
- the prompt the runtime builds from a history matches the training serialization token for token.

    python scripts/audit_copy_pipeline.py --tokenizer hgai11_spm.model --data data/sft_v12/rel14_20261231.jsonl \
        --eval data/eval_release/rel14_v1.jsonl --out copy_audit.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hgai11.chat_format import encode_dialogue, to_training_example  # noqa: E402
from hgai11.langs import SYSTEM  # noqa: E402

VALUE = re.compile(r"[A-Za-z][A-Za-z0-9-]{2,}|\d{2,}|[가-힣]{2,}(?=(?:이|가|은|는|을|를|야|이야|라고|씨|님)?\b)")


FILLER = {"ko": "알겠어, 기억해 둘게냥!", "en": "Got it, I'll remember that, meow!", "ja": "わかったにゃ、覚えておくね！",
          "zh-Hans": "好的，我记住了喵！", "zh-Hant": "好的，我記住了喵！", "ru": "Понял, запомню, мяу!",
          "es": "¡Entendido, lo recordaré, miau!", "pt": "Entendi, vou lembrar, miau!"}


def find_value(msgs):
    """(turn index, value): a token of the final reply that also occurs in an earlier user turn (longest)."""
    final = msgs[-1]["content"]
    best = None
    for i, m in enumerate(msgs[:-2]):
        if m["role"] != "user":
            continue
        for v in set(VALUE.findall(m["content"])):
            if v in final and v not in msgs[-2]["content"] and (best is None or len(v) > len(best[1])):
                best = (i, v)
    return best


def sub_index(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def audit_row(tok, msgs, system, value_turn, value, block=513, serve=192, max_new=256):
    out = {}
    ids_alone = tok.encode(value)
    out["roundtrip_ok"] = tok.decode(ids_alone) == value
    out["nfkc_changes"] = unicodedata.normalize("NFKC", value) != value
    out["pieces"] = len(ids_alone)
    out["byte_tokens"] = sum(1 for p in tok.sp.id_to_piece(ids_alone) if re.fullmatch(r"<0x[0-9A-F]{2}>", p))
    u_ids = tok.encode(msgs[value_turn]["content"])
    r_ids = tok.encode(msgs[-1]["content"])
    # the pieces that spell the value in the user turn and in the reply
    def spell(ids, text):
        pieces = tok.sp.id_to_piece(ids)
        acc, start = "", None
        for k, p in enumerate(pieces):
            acc_k = acc + p.replace("▁", " ")
            if start is None and value in acc_k.lstrip() and value not in acc.lstrip():
                # walk back to the first piece that holds the start of the value
                j = k
                while j > 0 and value not in "".join(pieces[j:k + 1]).replace("▁", " ").strip():
                    j -= 1
                return ids[j:k + 1]
            acc = acc_k
        return None
    su, sr = spell(u_ids, msgs[value_turn]["content"]), spell(r_ids, msgs[-1]["content"])
    out["same_ids_in_reply"] = su is not None and su == sr
    # training: truncation and targets
    toks, mask = encode_dialogue(tok, msgs, None, system=system, block_size=block)
    x, y = to_training_example(toks, mask)
    out["train_tokens"] = len(toks)
    out["train_value_in_prompt"] = sub_index(toks, su or ids_alone) != -1 and \
        sub_index(toks, su or ids_alone) < len(toks) - len(r_ids) - 1
    tgt = [t for t in y if t != -100]
    out["value_in_targets"] = sub_index(tgt, sr or ids_alone) != -1
    U, A, E = (tok.token(n) for n in ("<|user|>", "<|assistant|>", "<|end|>"))
    # no target inside a user turn or the system head
    role, bad = None, 0
    for t, m in zip(toks, mask):
        if t in (U, A):
            role = t
            continue
        if m and role != A:
            bad += 1
    out["targets_outside_replies"] = bad
    # serving: the runtime prompt for the final question with the earlier turns as history
    limit = min(512 - max_new, serve) if serve else 512 - max_new
    p, _ = encode_dialogue(tok, msgs[:-1], None, system=system, block_size=limit, add_generation_prompt=True)
    out["serve_tokens"] = len(p)
    out["serve_value_in_prompt"] = sub_index(p, su or ids_alone) != -1
    full, _ = encode_dialogue(tok, msgs[:-1], None, system=system, block_size=None, add_generation_prompt=True)
    out["serve_untruncated_tokens"] = len(full)
    # runtime serialization == training serialization (same prefix)
    out["serve_matches_train_prefix"] = full == toks[:len(full)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--serve-max-prompt", type=int, default=192)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from hgai11.tokenizer import Tokenizer
    tok = Tokenizer(a.tokenizer)
    rep = {}
    for name, paths in (("train", a.data), ("eval", a.eval)):
        rows = []
        for p in paths:
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                msgs = r.get("messages")
                fv = None
                if not msgs and r.get("kind") == "context" and r.get("turns") and r.get("need"):
                    # an evaluation item: user turns only; earlier replies stand in as a typical short reply
                    msgs = []
                    for t in r["turns"][:-1]:
                        msgs += [{"role": "user", "content": t}, {"role": "assistant", "content": FILLER.get(r.get("lang"), FILLER["en"])}]
                    msgs += [{"role": "user", "content": r["turns"][-1]}, {"role": "assistant", "content": r["need"][0]}]
                    hit = [i for i, m in enumerate(msgs[:-2]) if m["role"] == "user" and r["need"][0] in m["content"]]
                    fv = (hit[0], r["need"][0]) if hit else None
                if not msgs or msgs[-1]["role"] != "assistant":
                    continue
                if not fv and r.get("value"):   # generated rows name their value (hgai11.gen.rel15)
                    hit = [i for i, m in enumerate(msgs[:-1]) if m["role"] == "user" and r["value"] in m["content"]]
                    fv = (hit[0], r["value"]) if hit else None
                fv = fv or find_value(msgs)
                if not fv:
                    continue
                system = r.get("system") or SYSTEM.get(r.get("lang"))
                res = audit_row(tok, msgs, system, fv[0], fv[1], serve=a.serve_max_prompt, max_new=a.max_new)
                res.update(value=fv[1], distance_turns=(len(msgs) - 1 - fv[0]) // 2, lang=r.get("lang"),
                           source=r.get("source") or r.get("set"))
                rows.append(res)
        if not rows:
            continue
        n = len(rows)
        frac = lambda k: round(sum(bool(r[k]) for r in rows) / n, 4)
        rep[name] = {
            "examples": n,
            "roundtrip_ok": frac("roundtrip_ok"), "nfkc_changes": frac("nfkc_changes"),
            "same_ids_in_reply": frac("same_ids_in_reply"),
            "mean_pieces": round(sum(r["pieces"] for r in rows) / n, 2),
            "with_byte_tokens": round(sum(r["byte_tokens"] > 0 for r in rows) / n, 4),
            "train_value_in_prompt": frac("train_value_in_prompt"), "value_in_targets": frac("value_in_targets"),
            "targets_outside_replies": sum(r["targets_outside_replies"] for r in rows),
            "serve_value_in_prompt": frac("serve_value_in_prompt"),
            "serve_tokens_max": max(r["serve_untruncated_tokens"] for r in rows),
            "serve_over_limit": round(sum(r["serve_untruncated_tokens"] > min(512 - a.max_new, a.serve_max_prompt)
                                          for r in rows) / n, 4),
            "serve_matches_train_prefix": frac("serve_matches_train_prefix"),
            "by_distance": {d: {"n": c, "serve_value_in_prompt": round(
                sum(r["serve_value_in_prompt"] for r in rows if r["distance_turns"] == d) / c, 4)}
                for d, c in sorted(Counter(r["distance_turns"] for r in rows).items())},
            "examples_lost_at_serving": [r["value"] for r in rows if not r["serve_value_in_prompt"]][:20],
            "examples_different_ids": [r["value"] for r in rows if not r["same_ids_in_reply"]][:20],
        }
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
