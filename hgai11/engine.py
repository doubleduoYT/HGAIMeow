"""HGAI v11 runtime: rules -> reference cards as context -> neural generation -> checks.

Unlike v10, retrieved facts are not returned verbatim by default. They are
given to the model as <|context|> and the model answers in its own words.
A verification step falls back to the (styled) card if the generation drops
the card's key facts or introduces new names/numbers.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import torch

from hgai_core import Retriever, calculator_reply, clean_text, load_pairs
from hgaim_v16_client import resolve_followup
from hgaim_v16_grounded import STYLE_UNKNOWN, grounded_answer, language_of
from nyang_style_v14 import nyangify

from .chat_format import encode_dialogue, is_english
from .corpus import BASE_DIR, _strip_nyang
from .generate import generate
from .sft_data import card_line
from .train import load_checkpoint

FALLBACK = {"ko": "음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥?",
            "en": "Hmm, I'm not sure about that yet, meow. Could you tell me a bit more?"}
UNSUPPORTED = re.compile(r"출시일|발매일|출시\s*연도|가격|비용|성우|나이|몇\s*살|판매량|"
                         r"\brelease\s+date\b|\bprice\b|\bcost\b|\bvoice\s+actor\b|\bhow\s+old\b|\bcopies\b", re.I)
_SALIENT = re.compile(r"[A-Za-z][A-Za-z0-9:'!.\-]{1,}|\d+(?:\.\d+)?")
_KO_STOP = {"다냥", "이다", "있다", "한다", "된다", "그리", "그런", "이런", "하는", "하고", "있는", "없다", "같은", "같다", "너무", "조금"}


def salient(text: str) -> set[str]:
    return {m.group(0).strip(".:!-'").lower() for m in _SALIENT.finditer(text)} - {"", "meow", "hgai"}


def ko_stems(text: str) -> set[str]:
    """Two-syllable stems of Korean words: robust to particles and endings."""
    return {w[:2] for w in re.findall(r"[가-힣]{2,}", text)} - _KO_STOP


def is_approved(ck: dict) -> bool:
    return bool((ck.get("approved") or {}).get("neural"))


class HGAIEngineV11:
    def __init__(self, checkpoint: str | Path | None = None, device: str = "cpu", int8: bool = False,
                 seed: int | None = None, threads: int = 0, min_logprob: float = -2.2,
                 neural: str = "auto"):
        """neural: "auto" uses generated replies only if the checkpoint was
        approved (`run_hgai11.py approve`); "on" always (evaluation/diagnosis);
        "off" never (retrieval and reference cards only, like v10)."""
        if threads:
            torch.set_num_threads(threads)
        self.device = device
        self.rng = random.Random(seed)
        self.seed = seed
        # Mean token log-prob below this means the model is guessing; the
        # reply is discarded. Calibrate with `run_hgai11.py eval` per checkpoint.
        self.min_logprob = min_logprob
        self.history: list[tuple[str, str]] = []
        self.user_name: str | None = None
        self.retriever = Retriever(load_pairs(BASE_DIR / "train.txt"))
        self.model = self.tok = None
        self.meta = {}
        self.neural_enabled = False
        if checkpoint and Path(checkpoint).exists():
            self.model, self.tok, ck = load_checkpoint(checkpoint, device)
            self.meta = {k: ck.get(k) for k in ("step", "mode", "best_val", "tokens_seen", "approved")}
            self.neural_enabled = neural == "on" or (neural == "auto" and is_approved(ck))
            if (ck.get("approved") or {}).get("min_logprob") is not None and neural == "auto":
                self.min_logprob = float(ck["approved"]["min_logprob"])
            if int8:
                from .quantize import quantize_int8
                self.model = quantize_int8(self.model)
            self.model.eval()
            self.stop = {self.tok.end, self.tok.eos, self.tok.pad} | set(self.tok.special.values())

    # ------------------------------------------------------------ rules
    def _rules(self, q: str) -> str | None:
        if re.search(r"내가 (방금|아까) 뭐라고|방금 내가 뭐라고", q):
            return f"방금 너는 '{self.history[-1][0]}'라고 말했다냥" if self.history else "아직 앞에서 한 말이 없다냥"
        m = re.search(r"(?:내 이름은|내이름은)\s*([가-힣A-Za-z0-9_\-]{1,24}?)(?:이야|야|이다|다|입니다|에요|예요)?$", q)
        if m:
            self.user_name = m.group(1)
            return f"기억했다냥 이제 {self.user_name}라고 부를게냥 :3"
        if re.search(r"내\s*이름.*(뭐|기억)", q):
            return f"네 이름은 {self.user_name}다냥" if self.user_name else "아직 이름을 못 들었다냥"
        return calculator_reply(q)

    # ------------------------------------------------------------ evidence
    def _evidence(self, q: str, resolved: str):
        """Return (cards, fallback_answer, kind)."""
        lang = language_of(q)
        src = grounded_answer(resolved, unknown_policy="neural")
        if src and src["route"] == "source":
            from hgaim_v16_grounded import load_facts
            item = load_facts()[(src["game"], src["fact_id"])]
            return [card_line(item["game"], item["a_" + lang])], src["answer"], "source"
        if UNSUPPORTED.search(resolved):
            ab = grounded_answer(resolved, unknown_policy="abstain")
            if ab and ab["route"] == "abstain":
                return [], STYLE_UNKNOWN[lang], "abstain"
        exact = self.retriever.exact_answers(q)
        if is_english(q):
            exact = [a for a in exact if not re.search(r"[가-힣]", a)] or exact
        if exact:
            pick = self.rng.choice(exact)
            return [card_line(None, _strip_nyang(pick))], pick, "exact"
        hits = self.retriever.search(q, k=3)
        if is_english(q):
            hits = [h for h in hits if not re.search(r"[가-힣]", h.answer)] or hits
        if hits and hits[0].score >= 0.62:
            cards = [card_line(None, _strip_nyang(h.answer)) for h in hits if h.score >= hits[0].score - 0.08]
            return cards[:3], hits[0].answer, "retrieval"
        return [], None, "free"

    # ------------------------------------------------------------ checks
    @staticmethod
    def quality_ok(text: str, q: str) -> bool:
        if not text or len(text) < 2 or len(text) > 700:
            return False
        if re.search(r"(.{3,20}?)\1\1", text):
            return False
        if is_english(q) and re.search(r"[가-힣]", text):
            return False
        if not is_english(q) and not re.search(r"[가-힣]", text):
            return False
        return True

    @staticmethod
    def grounded_ok(text: str, cards: list[str], q: str, history_text: str, min_ko_overlap: float = 0.4) -> bool:
        card_text = " ".join(cards)
        need_ko = ko_stems(card_text) - ko_stems(q)
        if len(need_ko) >= 3 and len(need_ko & ko_stems(text)) < min_ko_overlap * len(need_ko):
            return False
        need = salient(card_text) - salient(q)
        got = salient(text)
        if need and len(need & got) < max(1, len(need) // 2):
            return False
        invented = got - salient(card_text) - salient(q) - salient(history_text)
        return not invented

    # ------------------------------------------------------------ main
    def _generate(self, q, cards, temperature, max_new_tokens):
        msgs = []
        for u, a in self.history[-4:]:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": q})
        ctx = "\n".join(cards) if cards else None
        toks, _ = encode_dialogue(self.tok, msgs, ctx, block_size=self.model.cfg.block_size - max_new_tokens,
                                  add_generation_prompt=True)
        seed = None if self.seed is None else self.rng.randrange(1 << 30)
        ids, logp = generate(self.model, toks, self.stop, max_new_tokens=max_new_tokens, temperature=temperature,
                             seed=seed, device=self.device, return_logprob=True)
        return clean_text(self.tok.decode(ids)), logp

    def reply(self, user: str, temperature: float = 0.7, max_new_tokens: int = 120, trace: dict | None = None) -> str:
        q = clean_text(user)
        lang = "en" if is_english(q) else "ko"
        if not q:
            return "냥? 뭔가 말해줘라냥 :3"
        route, answer = "rule", self._rules(q)
        if answer is None:
            turns = [{"role": "user", "content": u} for u, _ in self.history[-4:]]
            resolved = resolve_followup(q, turns)
            cards, fallback, kind = self._evidence(q, resolved)
            route = kind
            if kind == "abstain":
                answer = fallback
            elif self.model is not None and self.neural_enabled:
                hist = " ".join(u + " " + a for u, a in self.history[-4:])
                for attempt in range(2):
                    g, logp = self._generate(q, cards, temperature if attempt == 0 else 0.3, max_new_tokens)
                    ok = (logp >= self.min_logprob and self.quality_ok(g, q)
                          and (not cards or self.grounded_ok(g, cards, q, hist, 0.25 if kind == "retrieval" else 0.4)))
                    if ok:
                        answer, route = g, f"neural+{kind}"
                        break
            if answer is None:
                answer = fallback or FALLBACK[lang]
                route = f"fallback-{kind}"
        if trace is not None:
            trace["route"] = route
        styled = nyangify(answer, lang)
        self.history = (self.history + [(q, styled)])[-8:]
        return styled

    def info(self):
        return {"version": "hgai-v11", "model_loaded": self.model is not None, "neural_enabled": self.neural_enabled,
                "params": self.model.num_params() if self.model is not None and hasattr(self.model, "num_params") else 0,
                "checkpoint": self.meta, "device": self.device, "external_model_required": False}
