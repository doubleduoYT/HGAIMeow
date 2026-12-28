"""REL-11 SFT data: the requests the web chat (Raw) got wrong after REL-10, in 8 languages.

    python -m hgai11.gen.rel11 --write    # data/sft_v12/rel11_20261228.jsonl (+ .stats.json)

The web chat answers with the model alone. On 2026-12-28 it answered "냥체로 답해" in Chinese and with
a formal tone, took "answer in Korean" for "talk plainly", introduced itself when asked what it can
do or about HGSoft's projects, called a game an AI model, and wrote unrelated code templates. REL-10
had one way of asking for the cat voice ("이제 냥체 써도 돼") and none of the rest. Here:

  cat_on     many ways to ask for the cat voice; the answer has it, in the user's language
  lang       "answer in X": the reply is in X, the cat voice stays (a language is not a tone)
  ability    what HGAIM can do
  projects   HGSoft's projects (data/identity/identity.json, hgai11/identity.py PROJECTS)
  game       Casualties: Unknown is a game; CUNeural is the HGSoft project about it
  story      short stories about HGAIM
  code_ask   a request that names no program: ask what to write
  code       programs the REL-10 bank does not have, each with its own request
  arith      word arithmetic on one-digit numbers, in the calculator's voice

The wording of data/eval_release/rel11_v1.jsonl is never used (EvalGuard, test_rel11.py). Rows reuse
the REL-10 voice and checks (hgai11/gen/rel10); the tone policy of the merge leaves them as written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from ..rel10 import LANGS, Dialogue, Gen, Reject, ask, reason, voice_stats
from . import bank as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "sft_v12" / "rel11_20261228.jsonl"
GENERATOR = "hgai11.gen.rel11 v1"
LICENSE = ("project-original (HGSoft / DoubDu): composed by rule-based code from hand-written banks in this "
           "repository (hgai11/gen/rel11); no external dataset text; AI-assisted source authoring")
PLAN = {"cat_on": 130, "lang": 130, "ability": 50, "projects": 70, "game": 25, "story": 45,
        "code_ask": 35, "code": 90, "arith": 70}
SOURCE = {"cat_on": "rel11-tone", "lang": "rel11-tone", "ability": "rel11-identity", "projects": "rel11-identity",
          "game": "rel11-identity", "story": "rel11-tone", "code_ask": "rel11-task", "code": "rel11-task", "arith": "rel11-arith"}


class D(Dialogue):
    """A Dialogue whose turns may be voiced in another language than the user's."""

    def add(self, q, a, tone, feeling="content", lang=None):
        lg = lang or self.lang
        v = self.g.voice
        if tone == "cat":
            a = v.cat(a, lg, feeling, self.avoid)
        elif tone == "light":
            a = v.light(a, lg, feeling, self.avoid)
        self.msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        self.tones.append((tone, lg))
        return self


class Gen11(Gen):
    def follow(self, d, lang, out, tone="cat"):
        """An everyday turn: the user writes in `lang`, HGAIM answers in `out`."""
        f, ls = self.rng.choice(self.b["chat"])
        if ls[0][lang] in (m["content"] for m in d.msgs):
            raise Reject("same_scene")
        return d.add(ls[0][lang], self.rng.choice(ls[1:3])[out], tone, f, lang=out)

    def make(self, kind, lang):
        rng, d = self.rng, D(self, lang)
        if kind == "cat_on":
            if rng.random() < 0.3:
                self.plain_on(d, lang)
                if rng.random() < 0.6:
                    self.follow(d, lang, lang, "none")
            d.add(rng.choice(B.CAT_ON[lang]), rng.choice(B.CAT_ACK[lang]), "cat", "joy")
            if rng.random() < 0.7:
                self.follow(d, lang, lang)
        elif kind == "lang":
            out = lang if rng.random() < 0.4 else rng.choice([x for x in LANGS if x != lang and not (x.startswith("zh") and lang.startswith("zh"))])
            plain = rng.random() < 0.15        # an earlier plain-tone request stays in force
            if plain:
                self.plain_on(d, lang)
            q = B.lang_request(lang, out, rng)
            d.add(q, rng.choice(B.LANG_ACK[out]), "none" if plain else "cat", "content", lang=out)
            d.reply_lang = out
            self.follow(d, lang if rng.random() < 0.5 else out, out, "none" if plain else "cat")
        elif kind == "ability":
            if rng.random() < 0.3:
                self.follow(d, lang, lang)
            d.add(rng.choice(B.ABILITY_Q[lang]), rng.choice(B.ABILITY_A[lang]), rng.choice(("cat", "cat", "light")), "content")
        elif kind == "projects":
            from ...identity import PROJECTS
            if rng.random() < 0.5:
                d.add(rng.choice(B.PROJECTS_Q[lang]), B.PROJECTS_A[lang], "light", "curious")
                if rng.random() < 0.5:
                    name = rng.choice(list(PROJECTS))
                    d.add(rng.choice(B.PROJECT_Q[lang]).replace("{p}", B.PROJECT_NAME[name]), PROJECTS[name][1][lang][0], "light", "curious")
            else:
                name = rng.choice(list(PROJECTS))
                d.add(rng.choice(B.PROJECT_Q[lang]).replace("{p}", B.PROJECT_NAME[name]), PROJECTS[name][1][lang][0], "light", "curious")
        elif kind == "game":
            d.add(rng.choice(B.GAME_Q[lang]), B.GAME_A[lang], "light", "curious")
        elif kind == "story":
            d.add(rng.choice(B.STORY_Q[lang]), rng.choice(B.STORY_A[lang]), "cat", rng.choice(("joy", "playful", "content")))
        elif kind == "code_ask":
            d.add(rng.choice(B.CODE_ASK_Q[lang]), rng.choice(B.CODE_ASK_A[lang]), "light", "curious")
            if rng.random() < 0.6:
                self.code(d, lang)
        elif kind == "code":
            if rng.random() < 0.3:
                self.follow(d, lang, lang)
            self.code(d, lang)
            if rng.random() < 0.2:
                d.add(self.pick("extra", "thanks", lang), self.pick("extra", "thanks_reply", lang), "cat", "content")
        elif kind == "arith":
            from ...engine import EN_CALC, ML_CALC
            from ...arith import calc_text
            a, b = rng.randrange(10), rng.randrange(10)
            op = rng.choice(("+", "+", "*", "-"))
            if op == "-" and b > a:
                a, b = b, a
            v = {"+": a + b, "*": a * b, "-": a - b}[op]
            q = rng.choice(B.ARITH_Q[lang]).format(a=a, b=b, op=B.OPS[lang][op])
            ans = calc_text(v) if lang == "ko" else (EN_CALC if lang == "en" else ML_CALC[lang]).format(v=v)
            d.add(q, ans, "keep")
        return d

    def code(self, d, lang):
        rng = self.rng
        task = rng.choice(B.CODE)
        q = rng.choice(task["q"][lang])
        lead = rng.choice(self.b["lead"])[lang]
        bridge = self.pick("extra", "bridge", lang) if d.msgs else "{q}"
        return d.add(ask(bridge, q, lang), f"{lead}\n```{task['fence']}\n{task['code']}\n```", "none")


def build(seed: int = 20261228, scale: float = 1.0, langs=LANGS) -> tuple[list, dict]:
    from ...evalguard import EvalGuard
    from ...langs import SYSTEM_ML
    guard = EvalGuard()
    g = Gen11(seed)
    g.rng = g.voice.rng = random.Random(seed)
    rows, seen, dropped = [], set(), Counter()
    for lang in langs:
        for kind, n in PLAN.items():
            want, got, tries = int(n * scale), 0, 0
            while got < want and tries < want * 15:
                tries += 1
                try:
                    d = g.make(kind, lang)
                except Reject as e:
                    dropped[f"{kind}:{e}"] += 1
                    continue
                key = json.dumps(d.msgs, ensure_ascii=False)
                if key in seen:
                    dropped["duplicate"] += 1
                    continue
                seen.add(key)
                tones = d.tones
                d.tones = [("none" if t == "keep" else t, lg) for t, lg in tones]   # the calculator's ":3" is its voice
                why = None if kind == "arith" else reason(d, guard)
                if kind == "arith":
                    r = guard.messages_reason(d.msgs)
                    why = "eval:" + r if r else None
                if why:
                    dropped[f"{kind}:{why}"] += 1
                    continue
                got += 1
                r = {"messages": d.msgs, "source": SOURCE[kind], "group": "r11-" + hashlib.sha1(key.encode()).hexdigest()[:20],
                     "lang": lang, "context": None, "category": "arithmetic" if kind == "arith" else "rel11_" + kind, "situation": kind,
                     "tones": [t for t, _ in tones], "origin": "generated", "generator": GENERATOR, "license": LICENSE,
                     "checked": "arith" if kind == "arith" else "rel11:tone+form+language+identity+eval", "system": SYSTEM_ML[lang]}
                if d.reply_lang and d.reply_lang != lang:
                    r["reply_lang"] = d.reply_lang
                rows.append(r)
            if got < want:
                dropped[f"short:{lang}:{kind}"] = want - got
    return rows, {"rows": len(rows), "by_kind": dict(Counter(r["situation"] for r in rows)), "by_source": dict(Counter(r["source"] for r in rows)),
                  "by_lang": dict(Counter(r["lang"] for r in rows)), "turn_tones": dict(Counter(t for r in rows for t in r["tones"])),
                  "dropped": dict(dropped.most_common()), **voice_stats(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--langs", default=",".join(LANGS))
    a = ap.parse_args(argv)
    rows, st = build(scale=a.scale, langs=a.langs.split(","))
    if a.write:
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data, encoding="utf-8")
        st["sha256"] = hashlib.sha256(data.encode()).hexdigest()
        p.with_suffix(".stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
