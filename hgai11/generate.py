"""Incremental sampling with KV cache (O(n) per reply instead of O(n^2))."""
from __future__ import annotations

import time

import torch

from .model import HGAILM, KVCache


@torch.no_grad()
def generate(model: HGAILM, prompt: list[int], stop_ids: set[int], max_new_tokens: int = 128,
             temperature: float = 0.7, top_k: int = 40, top_p: float = 0.9,
             repetition_penalty: float = 1.1, seed: int | None = None,
             device: str = "cpu", return_logprob: bool = False, deadline: float | None = None,
             min_new_tokens: int = 0):
    """Sample up to max_new_tokens. With return_logprob, also return the mean
    log-probability (temperature 1, before penalties) of the chosen tokens,
    a cheap confidence signal used by the runtime quality gate.

    min_new_tokens: stop tokens are not allowed before this many tokens. An
    undertrained chat model often puts most probability on <|end|> right after
    <|assistant|>, which turns into an empty reply; with min_new_tokens=1 the
    model has to say something, and the reply checks judge whether it is any good.
    The confidence logprob still counts the real (unmasked) probabilities."""
    model.eval()
    limit = model.cfg.block_size
    max_new_tokens = min(max_new_tokens, limit - 1)
    prompt = prompt[-(limit - max_new_tokens):]
    gen_rng = None
    if seed is not None:
        gen_rng = torch.Generator(device=device)
        gen_rng.manual_seed(int(seed))
    cache = KVCache(model.cfg.n_layer)
    logits, _ = model(torch.tensor([prompt], device=device), cache=cache)
    out: list[int] = []
    logps: list[float] = []
    for _ in range(max_new_tokens):
        if deadline is not None and time.monotonic() > deadline:
            break
        z = logits[0, -1].float()
        base_logp = torch.log_softmax(z, -1)
        if len(out) < min_new_tokens and stop_ids:
            z[torch.tensor(sorted(stop_ids), device=z.device)] = -float("inf")
        if repetition_penalty and repetition_penalty != 1.0 and out:
            seen = torch.tensor(sorted(set(out[-64:])), device=z.device)
            vals = z[seen]
            z[seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
        if temperature <= 0:
            nxt = int(torch.argmax(z))
        else:
            z = z / temperature
            if top_k:
                kth = torch.topk(z, min(top_k, z.numel())).values[-1]
                z[z < kth] = -float("inf")
            probs = torch.softmax(z, -1)
            if 0 < top_p < 1:
                sp, si = torch.sort(probs, descending=True)
                cum = torch.cumsum(sp, -1)
                cut = cum - sp > top_p
                sp[cut] = 0
                nxt = int(si[torch.multinomial(sp / sp.sum(), 1, generator=gen_rng)])
            else:
                nxt = int(torch.multinomial(probs, 1, generator=gen_rng))
        logps.append(float(base_logp[nxt]))
        if nxt in stop_ids:
            break
        out.append(nxt)
        if len(out) >= max_new_tokens or cache.length >= limit:
            break
        logits, _ = model(torch.tensor([[nxt]], device=device), cache=cache)
    if return_logprob:
        return out, (sum(logps) / len(logps) if logps else float("-inf"))
    return out
