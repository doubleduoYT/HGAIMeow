"""HGAI v11 runtime: rules -> reference cards -> neural generation -> checks -> v10 fallback.

Evidence order: reviewed game cards (v16 source registry) -> abstain on
unverifiable details -> reviewed knowledge cards (data/knowledge) -> v10
exact/fuzzy retrieval -> none ("free").

Retrieved facts are given to the model as <|context|> and the model answers
in its own words. Every generated reply goes through `checks.check_reply`
(confidence, relevance, repetition, abnormal sentences, unsupported
names/numbers, card coverage). If the reply fails twice, or the checkpoint
is not approved for users, the unchanged v10 engine (`hgai_core.HGAIEngine`)
answers instead, so users never get a worse answer than v10 would give.

Backends:
  .pt   PyTorch checkpoint (training machines, desktop)
  .npz  numpy runtime file from `run_hgai11.py export-npz` (Raspberry Pi: no PyTorch needed)
"""
from __future__ import annotations

import random
import re
import time
from pathlib import Path

from hgai_core import HGAIEngine, calculator_reply, clean_text
from hgaim_v16_client import resolve_followup
from hgaim_v16_grounded import STYLE_UNKNOWN, grounded_answer, language_of
from nyang_style_v14 import nyangify

from .chat_format import encode_dialogue, is_english
from .checks import check_reply, ko_stems, salient  # noqa: F401  (re-exported for older imports)
from .corpus import BASE_DIR, _strip_nyang
from .knowledge import KnowledgeIndex
from .langs import INTENT_REPLIES, LIMITED, SYSTEM, cat_style, intent_of, route_lang
from .sft_data import card_line, light_nyang
from .tokenizer import Tokenizer

_TAIL_EMOTICON = re.compile(r"(?:\s*(?:[:;]-?[3DPpwW]|[-^>;][wWoO][-^<;]|OwO|UwU|ㅠㅠ|ㅜㅜ|고로롱|[~!.?]))+\s*$")

_EMOTICON_NYANG = re.compile(r"((?:[:;]-?[3DPpwW]|[-^>;][wWoO][-^<;]|OwO|UwU))냥(?=\s*$)")


def style(text: str, lang: str) -> str:
    """nyangify, but never glue 냥 onto a trailing emoticon (":3냥", "-w-냥")."""
    text = _EMOTICON_NYANG.sub(r"\1", text or "")  # v10 fallback replies arrive as ":3냥"
    m = _TAIL_EMOTICON.search(text or "")
    if not m or not m.group(0).strip(" .!?~"):
        return nyangify(text, lang)
    body, tail = text[:m.start()], m.group(0)
    return (nyangify(body, lang) if body.strip() else body) + tail

FALLBACK = {"ko": "음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥?",
            "en": "Hmm, I'm not sure about that yet, meow. Could you tell me a bit more?"}
UNSUPPORTED = re.compile(r"출시일|발매일|출시\s*연도|가격|비용|성우|나이|몇\s*살|판매량|"
                         r"\brelease\s+date\b|\bprice\b|\bcost\b|\bvoice\s+actor\b|\bhow\s+old\b|\bcopies\b", re.I)


ML_CALC = {"ja": "答えは{v}です。", "zh-Hans": "答案是{v}。", "zh-Hant": "答案是{v}。", "ru": "Ответ: {v}.",
           "es": "El resultado es {v}.", "pt": "O resultado é {v}."}


class MLDialogues:
    """Hand-written multilingual replies (data/ml/dialogues_ml.jsonl): the
    non-neural answer for ja/zh/ru/es/pt, in the asker's language. The v10
    engine only speaks Korean/English, so it is never used for these."""

    def __init__(self, path=None):
        import json
        self.items = []
        p = Path(path or BASE_DIR / "data" / "ml" / "dialogues_ml.jsonl")
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    m = r["messages"]
                    if r.get("category") != "switch" and len(m) >= 2:
                        self.items.append((r["lang"], m[0]["content"], m[1]["content"]))

    def best(self, q, lang, threshold=0.5):
        from .dataprep import similar_prompt
        best, score = None, 0.0
        for l, u, a in self.items:
            if l != lang:
                continue
            s = similar_prompt(q, u)
            if s > score:
                best, score = a, s
        return (best, score) if best and score >= threshold else (None, score)


def is_approved(ck: dict) -> bool:
    return bool((ck.get("approved") or {}).get("neural"))


# ---------------------------------------------------------------- backends

class TorchBackend:
    name = "torch"

    def __init__(self, path, device="cpu", int8=False, threads=0):
        import torch

        from .train import load_checkpoint
        if threads:
            torch.set_num_threads(threads)
        self.model, self.tok, ck = load_checkpoint(path, device)
        self.meta = {k: ck.get(k) for k in ("step", "mode", "best_val", "tokens_seen", "approved")}
        self.device = device
        self.weights = "int8" if int8 else "fp32"
        if int8:
            from .quantize import quantize_int8
            self.model = quantize_int8(self.model)
        self.model.eval()
        self.block_size = self.model.cfg.block_size

    def generate(self, prompt, stop, max_new_tokens, temperature, seed, deadline=None):
        from .generate import generate
        return generate(self.model, prompt, stop, max_new_tokens=max_new_tokens, temperature=temperature,
                        seed=seed, device=self.device, return_logprob=True, deadline=deadline)

    def num_params(self):
        return sum(p.numel() for p in self.model.parameters()) if hasattr(self.model, "parameters") else 0


class NumpyBackend:
    name = "numpy"

    def __init__(self, path, weights="fp32", threads=0):
        from .npmodel import NumpyLM
        self.model = NumpyLM(path, weights=weights, threads=threads)
        self.tok = Tokenizer(model_proto=self.model.tokenizer_proto)
        self.meta = {k: self.model.meta.get(k) for k in ("step", "mode", "best_val", "tokens_seen", "approved")}
        self.weights = weights
        self.block_size = self.model.cfg.block_size

    def generate(self, prompt, stop, max_new_tokens, temperature, seed, deadline=None):
        return self.model.generate(prompt, stop, max_new_tokens=max_new_tokens, temperature=temperature,
                                   seed=seed, return_logprob=True, deadline=deadline)

    def num_params(self):
        return self.model.num_params()


def load_backend(path, backend="auto", device="cpu", int8=False, threads=0):
    path = Path(path)
    if backend == "numpy" or (backend == "auto" and path.suffix == ".npz"):
        if path.suffix != ".npz":
            raise ValueError("numpy backend needs an .npz file: run_hgai11.py export-npz --checkpoint X.pt")
        return NumpyBackend(path, weights="int8" if int8 else "fp32", threads=threads)
    return TorchBackend(path, device=device, int8=int8, threads=threads)


# ---------------------------------------------------------------- engine

class HGAIEngineV11:
    def __init__(self, checkpoint: str | Path | None = None, device: str = "cpu", int8: bool = False,
                 seed: int | None = None, threads: int = 0, min_logprob: float = -2.2,
                 neural: str = "auto", backend: str = "auto", v10_model: str | Path | None = None,
                 v10_load_model: bool | None = None, max_seconds: float = 0.0, max_new_tokens: int = 120):
        """neural: "auto" uses generated replies only if the checkpoint was
        approved (`run_hgai11.py approve`); "on" always (evaluation/diagnosis);
        "off" never (the v10 engine answers everything except rules).

        v10_model: v10 checkpoint for the fallback engine. It is loaded only
        if it exists and PyTorch is installed; otherwise v10 runs in its
        retrieval/source mode, exactly as it does without a model."""
        self.rng = random.Random(seed)
        self.seed = seed
        # Mean token log-prob below this means the model is guessing; the
        # reply is discarded. Calibrate with `run_hgai11.py eval` per checkpoint.
        self.min_logprob = min_logprob
        # Slow hardware (Pi 3B): neural generation gets this many seconds per reply in total;
        # a reply cut off by the budget counts as failed and the v10 engine answers instead.
        self.max_seconds = float(max_seconds or 0)
        self.max_new_tokens = int(max_new_tokens)
        self.history: list[tuple[str, str]] = []
        self.user_name: str | None = None
        v10_model = Path(v10_model) if v10_model else BASE_DIR / "hgai_model_v10.pth"
        load_v10 = v10_model.exists() if v10_load_model is None else v10_load_model
        self.v10 = HGAIEngine(BASE_DIR / "train.txt", v10_model, "main", "cpu", seed, load_model=load_v10)
        self.retriever = self.v10.retriever
        self.knowledge = KnowledgeIndex()
        self.ml_dialogues = MLDialogues()
        self.backend = None
        self.model = self.tok = None
        self.meta = {}
        self.neural_enabled = False
        if checkpoint and Path(checkpoint).exists():
            self.backend = load_backend(checkpoint, backend, device, int8, threads)
            self.model, self.tok, self.meta = self.backend.model, self.backend.tok, self.backend.meta
            self.neural_enabled = neural == "on" or (neural == "auto" and is_approved(self.meta))
            if (self.meta.get("approved") or {}).get("min_logprob") is not None and neural == "auto":
                self.min_logprob = float(self.meta["approved"]["min_logprob"])
            self.stop = {self.tok.end, self.tok.eos, self.tok.pad} | set(self.tok.special.values())

    # ------------------------------------------------------------ rules
    def _rules(self, q: str) -> str | None:
        if re.search(r"내가 (방금|아까) 뭐라고|방금 내가 뭐라고", q):
            return f"방금 너는 '{self.history[-1][0]}'라고 말했다냥" if self.history else "아직 앞에서 한 말이 없다냥"
        m = re.search(r"(?:내 이름은|내이름은)\s*([가-힣A-Za-z0-9_\-]{1,24}?)(?:이야|야|이다|다|입니다|에요|예요)?$", q)
        if m:
            self.user_name = m.group(1)
            self.v10.user_name = self.user_name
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
        hit = self.knowledge.best(resolved, lang)
        if hit:
            return [card_line(None, hit.card.answer)], light_nyang(hit.card.answer, lang), "knowledge"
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

    # ------------------------------------------------------------ checks (kept for callers of v11.0)
    @staticmethod
    def quality_ok(text: str, q: str) -> bool:
        from .checks import language_reasons, repetition_reasons
        return not language_reasons(text, q) and "repeated_chars" not in repetition_reasons(text)

    @staticmethod
    def grounded_ok(text: str, cards: list[str], q: str, history_text: str, min_ko_overlap: float = 0.4) -> bool:
        from .checks import card_coverage_reasons, claim_reasons
        return not card_coverage_reasons(text, cards, q, min_ko_overlap) and not claim_reasons(text, q, cards, history_text)

    # ------------------------------------------------------------ main
    def _generate(self, q, cards, temperature, max_new_tokens, deadline=None, system=None):
        msgs = []
        for u, a in self.history[-4:]:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": q})
        ctx = "\n".join(cards) if cards else None
        toks, _ = encode_dialogue(self.tok, msgs, ctx, system=system,
                                  block_size=self.backend.block_size - max_new_tokens, add_generation_prompt=True)
        seed = None if self.seed is None else self.rng.randrange(1 << 30)
        ids, logp = self.backend.generate(toks, self.stop, max_new_tokens, temperature, seed, deadline=deadline)
        return clean_text(self.tok.decode(ids)), logp

    def _record(self, q: str, styled: str):
        self.history = (self.history + [(q, styled)])[-8:]

    def reply(self, user: str, temperature: float = 0.7, max_new_tokens: int | None = None,
              trace: dict | None = None) -> str:
        max_new_tokens = max_new_tokens or self.max_new_tokens
        q = clean_text(user)
        lang = "en" if is_english(q) else "ko"
        trace = trace if trace is not None else {}
        if not q:
            trace["route"] = "rule"
            return "냥? 뭔가 말해줘라냥 :3"
        ml = route_lang(q)
        if ml is not None:
            trace["lang"] = ml
            return self._reply_ml(q, ml, temperature, max_new_tokens, trace)
        answer = self._rules(q)
        if answer is not None:
            trace["route"] = "rule"
            return self._finish(q, answer, lang)
        turns = [{"role": "user", "content": u} for u, _ in self.history[-4:]]
        resolved = resolve_followup(q, turns)
        cards, card_answer, kind = self._evidence(q, resolved)
        if kind == "abstain":
            trace["route"] = "abstain"
            return self._finish(q, STYLE_UNKNOWN[lang], lang)
        if self.backend is not None and self.neural_enabled:
            hist = " ".join(u + " " + a for u, a in self.history[-4:])
            attempts = []
            deadline = time.monotonic() + self.max_seconds if self.max_seconds > 0 else None
            for attempt in range(2):
                if deadline is not None and time.monotonic() >= deadline:
                    attempts.append({"text": "", "logprob": None, "reasons": ["time_budget"]})
                    break
                g, logp = self._generate(q, cards, temperature if attempt == 0 else 0.3, max_new_tokens, deadline)
                if deadline is not None and time.monotonic() >= deadline:
                    # Generation was cut off mid-reply: never send half a sentence.
                    attempts.append({"text": g, "logprob": round(logp, 3), "reasons": ["time_budget"]})
                    break
                res = check_reply(q, g, cards=cards, history_text=hist, kind=kind, logprob=logp,
                                  min_logprob=self.min_logprob,
                                  min_ko_overlap=0.25 if kind == "retrieval" else 0.4)
                attempts.append({"text": g, "logprob": round(logp, 3), "reasons": res.reasons})
                if res:
                    trace.update(route=f"neural+{kind}", attempts=attempts)
                    return self._finish(q, g, lang)
            trace["attempts"] = attempts
        trace["route"] = f"fallback-{kind}"
        if kind == "knowledge":
            # v10 has no general-knowledge cards; answer with the reviewed card itself,
            # the same way v10 answers with its reviewed game cards.
            trace["fallback"] = "card"
            return self._finish(q, card_answer, lang)
        # Unapproved model, neural off or failed checks: the v10 engine answers.
        trace["fallback"] = "v10"
        styled = _EMOTICON_NYANG.sub(r"\1", self.v10.reply(user))
        self._record(q, styled)
        return styled

    def _reply_ml(self, q, lang, temperature, max_new_tokens, trace):
        """ja / zh-Hans / zh-Hant / ru / es / pt: calculator -> neural (checked) ->
        hand-written reply in that language -> a short honest reply in that language."""
        calc = calculator_reply(q)
        if calc is not None:
            m = re.search(r"계산하면\s*(.+?)다냥", calc)
            trace["route"] = "rule"
            return self._finish_ml(q, ML_CALC[lang].format(v=m.group(1) if m else calc), lang)
        if self.backend is not None and self.neural_enabled:
            hist = " ".join(u + " " + a for u, a in self.history[-4:])
            attempts = []
            deadline = time.monotonic() + self.max_seconds if self.max_seconds > 0 else None
            for attempt in range(2):
                if deadline is not None and time.monotonic() >= deadline:
                    attempts.append({"text": "", "logprob": None, "reasons": ["time_budget"]})
                    break
                g, logp = self._generate(q, [], temperature if attempt == 0 else 0.3, max_new_tokens, deadline,
                                         system=SYSTEM[lang])
                if deadline is not None and time.monotonic() >= deadline:
                    attempts.append({"text": g, "logprob": round(logp, 3), "reasons": ["time_budget"]})
                    break
                res = check_reply(q, g, history_text=hist, kind="free", logprob=logp, min_logprob=self.min_logprob)
                attempts.append({"text": g, "logprob": round(logp, 3), "reasons": res.reasons})
                if res:
                    trace.update(route="neural+free", attempts=attempts)
                    return self._finish_ml(q, g, lang)
            trace["attempts"] = attempts
        trace["route"] = "fallback-free"
        intent = intent_of(q, lang)
        if intent:
            trace["fallback"] = "ml-intent"
            return self._finish_ml(q, INTENT_REPLIES[intent][lang], lang)
        hit, score = self.ml_dialogues.best(q, lang)
        if hit:
            trace["fallback"] = "ml-dialogue"
            return self._finish_ml(q, hit, lang)
        trace["fallback"] = "ml-limited"
        return self._finish_ml(q, LIMITED[lang], lang)

    def _finish_ml(self, q, answer, lang):
        styled = cat_style(answer, lang)
        self._record(q, styled)
        return styled

    def _finish(self, q, answer, lang):
        styled = style(answer, lang)
        self._record(q, styled)
        self.v10._save(q, styled)  # keep v10's follow-up context in step
        return styled

    def reset(self):
        self.history.clear()
        self.v10.history.clear()
        self.user_name = None
        if hasattr(self.v10, "user_name"):
            del self.v10.user_name

    def info(self):
        return {"version": "hgai-v11", "model_loaded": self.backend is not None, "neural_enabled": self.neural_enabled,
                "backend": self.backend.name if self.backend else None,
                "weights": self.backend.weights if self.backend else None,
                "params": self.backend.num_params() if self.backend else 0,
                "checkpoint": self.meta, "fallback": "v10", "v10_model_loaded": self.v10.model is not None,
                "external_model_required": False}
