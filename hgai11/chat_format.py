"""Chat template shared by SFT training and inference.

    <|system|>persona<|end|>
    <|context|>reference cards<|end|>        (optional)
    <|user|>...<|end|>
    <|assistant|>...<|end|>

Only assistant content and its <|end|> are trained (loss mask). Segments are
encoded separately so training and inference tokenize identically.
"""
from __future__ import annotations

import re

SYSTEM_KO = ("너는 HGAI다. HG Company의 덥듀가 만든 고양이 AI다. 한국어로 자연스럽고 다정하게 말하고 "
             "문장 끝에 '냥'을 자연스럽게 붙인다. 참고 자료가 있으면 그 내용에 근거해 답하고, "
             "모르는 사실은 지어내지 않고 모른다고 말한다.")
SYSTEM_EN = ("You are HGAI, a cat AI made by DoubDu at HG Company. Reply in natural, friendly English "
             "with a light 'meow'. Use the reference cards when given, and say so honestly when you don't know.")


def is_english(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text)) and not re.search(r"[가-힣]", text)


def system_for(text: str) -> str:
    return SYSTEM_EN if is_english(text) else SYSTEM_KO


def _seg(tok, text: str) -> list[int]:
    return tok.encode(text) if text else []


def encode_dialogue(tok, messages: list[dict], context: str | None = None, system: str | None = None,
                    block_size: int | None = None, add_generation_prompt: bool = False, trim_replies: int = 0):
    """Return (tokens, train_mask). messages alternate user/assistant.

    When add_generation_prompt is set, the sequence ends with <|assistant|>
    for the model to continue (last message must be a user turn).
    """
    S, C, U, A, E = (tok.token(n) for n in ("<|system|>", "<|context|>", "<|user|>", "<|assistant|>", "<|end|>"))
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    head = [S] + _seg(tok, system or system_for(first_user)) + [E]
    ctx = ([C] + _seg(tok, context) + [E]) if context else []

    turns = []  # list of (tokens, mask)
    for m in messages:
        if m["role"] == "user":
            ids = [U] + _seg(tok, m["content"]) + [E]
            turns.append((ids, [False] * len(ids)))
        elif m["role"] == "assistant":
            body = _seg(tok, m["content"]) + [E]
            turns.append(([A] + body, [False] + [True] * len(body)))
    if add_generation_prompt:
        turns.append(([A], [False]))

    def assemble(ts, cx):
        toks, mask = list(head), [False] * len(head)
        toks += cx
        mask += [False] * len(cx)
        for ids, mk in ts:
            toks += ids
            mask += mk
        return toks, mask

    toks, mask = assemble(turns, ctx)
    if block_size is None or len(toks) <= block_size:
        return toks, mask
    keep = list(turns)
    if trim_replies > 0:
        # Serving only (training never passes it): earlier assistant replies are shortened to their
        # first `trim_replies` tokens, oldest first, before any turn is dropped. The user's turns,
        # where names, numbers and requests are stated, are kept longer; the question is never cut.
        for i, (ids, mk) in enumerate(keep[:-1]):
            if len(assemble(keep, ctx)[0]) <= block_size:
                break
            if ids[0] == A and len(ids) > trim_replies + 2:
                keep[i] = (ids[:trim_replies + 1] + [E], mk[:trim_replies + 1] + [True])
    # Drop the oldest whole turns first (keep at least the final exchange).
    while len(keep) > 2 and len(assemble(keep, ctx)[0]) > block_size:
        keep = keep[2:] if keep[0][0][0] == U else keep[1:]
    toks, mask = assemble(keep, ctx)
    if len(toks) > block_size and ctx:
        over = len(toks) - block_size
        cut = ctx[:1] + ctx[1:-1][:max(0, len(ctx) - 2 - over)] + ctx[-1:]
        toks, mask = assemble(keep, cut)
    if len(toks) > block_size:
        # One message longer than the window: keep the system head and the most recent
        # part of the conversation (the end of the user's message and the reply marker).
        h = len(head)
        if block_size > h + 8:
            tail = block_size - h
            toks, mask = toks[:h] + toks[-tail:], mask[:h] + mask[-tail:]
        else:
            toks, mask = toks[-block_size:], mask[-block_size:]
    return toks, mask


def to_training_example(toks: list[int], mask: list[bool]):
    """Shift for next-token prediction. Returns (inputs, targets)."""
    x = toks[:-1]
    y = [t if m else -100 for t, m in zip(toks[1:], mask[1:])]
    return x, y
