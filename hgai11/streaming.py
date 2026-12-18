"""Streaming helpers: incremental UTF-8-safe detokenizing, sentence segmentation for
validated (Hybrid) emission, and message splitting for chat platforms (Discord)."""
from __future__ import annotations

import re

_SENT = re.compile(r".+?(?:[.!?。！？…]+[)\]」』\"']*(?=\s|$)|[。！？]|\n|$)", re.S)


class StreamDecoder:
    """Turn generated token ids into text deltas. SentencePiece pieces may split one
    character (byte-fallback), and decoding a prefix can differ from the final text
    (leading space handling), so the full sequence is decoded each step and only a
    stable, complete-character extension of what was already sent is emitted."""

    def __init__(self, tok):
        self.tok = tok
        self.ids: list[int] = []
        self.sent = ""

    def push(self, token_id: int) -> str:
        self.ids.append(int(token_id))
        text = self.tok.decode(self.ids)
        if "�" in text[len(self.sent):] and text.endswith("�"):
            return ""  # an incomplete multi-byte character: wait for the next piece
        text = text.lstrip() if not self.sent else text
        if not text.startswith(self.sent):
            return ""  # decoding of the prefix changed; resync at flush
        delta = text[len(self.sent):]
        self.sent = text
        return delta

    def flush(self, final: str) -> str:
        """The remainder of `final` not sent yet ("" if the stream diverged: the done
        message carries the authoritative reply)."""
        if final.startswith(self.sent):
            rest = final[len(self.sent):]
            self.sent = final
            return rest
        return ""


def split_sentences(text: str) -> list[str]:
    """Segments that concatenate back to `text` exactly."""
    parts = [m.group(0) for m in _SENT.finditer(text) if m.group(0)]
    joined = "".join(parts)
    if joined != text:  # never lose or duplicate characters
        return [text] if text else []
    return parts


def split_message(text: str, limit: int = 2000) -> list[str]:
    """Split a long reply for a platform message limit (Discord: 2000) without cutting
    a word, a sentence or a code block when it can be avoided, and never dropping text.
    Joining the parts gives back the text, except whitespace at the split points."""
    text = text or ""
    if limit < 16:
        raise ValueError("limit too small")
    out: list[str] = []
    rest = text
    fence_open = False
    while len(rest) > limit:
        budget = limit - (4 if fence_open else 0) - 4  # room to close/reopen a ``` block
        cut = -1
        for pat in ("\n\n", "\n", ". ", "。", "! ", "? ", "！", "？", " "):
            i = rest.rfind(pat, int(budget * 0.5), budget)
            if i >= 0:
                cut = i + len(pat)
                break
        if cut <= 0:
            cut = budget
            # do not cut a surrogate pair or a combining mark run in the middle
            while cut > 1 and (0xDC00 <= ord(rest[cut]) <= 0xDFFF or _combining(rest[cut])):
                cut -= 1
        part = rest[:cut]
        rest = rest[cut:]
        prefix = "```\n" if fence_open else ""
        fences = part.count("```")
        now_open = fence_open ^ (fences % 2 == 1)
        part = prefix + part.rstrip()
        if now_open:
            part += "\n```"
        out.append(part)
        fence_open = now_open
        rest = rest.lstrip(" ") if not fence_open else rest
    if rest.strip() or not out:
        out.append(("```\n" if fence_open else "") + rest)
    return out


def _combining(ch: str) -> bool:
    import unicodedata
    return unicodedata.combining(ch) != 0
