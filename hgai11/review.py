"""Human review queue for suggested training dialogues.

Input: JSONL from teacher_reference.py ({"question","suggestion","reviewed":false})
or chat records ({"messages":[...], "reviewed":false}).
Only items a person accepts (optionally edited) are appended to
data/review/accepted.jsonl, which build_sft() reads. Nothing is auto-merged.
"""
from __future__ import annotations

import json
from pathlib import Path

from .corpus import BASE_DIR

ACCEPTED = BASE_DIR / "data" / "review" / "accepted.jsonl"


def _as_messages(rec):
    if "messages" in rec:
        return rec["messages"]
    return [{"role": "user", "content": rec["question"]}, {"role": "assistant", "content": rec["suggestion"]}]


def review(queue: str | Path, accepted: str | Path = ACCEPTED, ask=input, show=print) -> dict:
    accepted = Path(accepted)
    accepted.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if accepted.exists():
        for line in accepted.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.dumps(json.loads(line)["messages"][0], ensure_ascii=False))
    stats = {"accepted": 0, "rejected": 0, "skipped": 0}
    recs = [json.loads(l) for l in Path(queue).read_text(encoding="utf-8").splitlines() if l.strip()]
    with accepted.open("a", encoding="utf-8") as out:
        for i, rec in enumerate(recs):
            msgs = _as_messages(rec)
            if json.dumps(msgs[0], ensure_ascii=False) in done:
                continue
            show(f"\n[{i + 1}/{len(recs)}] source={rec.get('teacher_model', 'manual')}")
            for m in msgs:
                show(f"  {m['role']}: {m['content']}")
            cmd = ask("a=승인 e=마지막 답 수정 후 승인 r=거절 s=건너뛰기 q=종료 > ").strip().lower()
            if cmd == "q":
                break
            if cmd == "e":
                new = ask("새 답변: ").strip()
                if not new:
                    stats["skipped"] += 1
                    continue
                msgs = msgs[:-1] + [{"role": "assistant", "content": new}]
                cmd = "a"
            if cmd == "a":
                out.write(json.dumps({"messages": msgs, "context": rec.get("context"), "reviewed": True,
                                      "origin": rec.get("teacher_model", "manual")}, ensure_ascii=False) + "\n")
                stats["accepted"] += 1
            elif cmd == "r":
                stats["rejected"] += 1
            else:
                stats["skipped"] += 1
    return stats
