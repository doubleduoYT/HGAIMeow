#!/usr/bin/env python3
"""HGAI v11 command line.

  corpus     build the pretraining corpus (Korean Wikipedia dump + local text)
  tokenizer  train the SentencePiece tokenizer
  pack       tokenize the corpus into uint16 train/val bins
  sft-data   build chat SFT train/val JSONL
  pretrain   causal LM pretraining
  sft        chat fine-tuning from a pretrained checkpoint
  eval       evaluation report + human rubric CSV
  approve    allow generated replies for users after human review
  ask        answer a fixed diverse question set -> questions.md
  export     fp16 compact checkpoint for deployment
  bench      CPU speed benchmark (optionally int8)
  review     human review queue -> data/review/accepted.jsonl
  chat       talk to the model (--once for a single reply)

The v10 CLI (run_hgai.py) and its checkpoints are unchanged.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))


def cmd_corpus(a):
    from hgai11.corpus import dedupe, iter_wiki_dump, local_documents, text_files, write_corpus
    sources = []
    if a.wiki:
        wiki = iter_wiki_dump(a.wiki, max_docs=a.max_docs)
        if a.max_minutes:
            import time
            deadline = time.time() + a.max_minutes * 60
            wiki = itertools.takewhile(lambda _: time.time() < deadline, wiki)
        sources.append(dedupe(wiki))
    if a.text_dir:
        sources.append(dedupe(text_files(a.text_dir)))
    if not a.no_local:
        # Local reviewed text is small; repeat it so persona/facts are not drowned out.
        sources.extend(local_documents() for _ in range(a.local_repeat))
    print(json.dumps(write_corpus(itertools.chain(*sources), a.out), ensure_ascii=False))


def cmd_tokenizer(a):
    from hgai11.corpus import read_corpus
    from hgai11.sft_data import read_jsonl
    from hgai11.tokenizer import train_tokenizer

    def texts():
        yield from read_corpus(a.corpus)
        if a.sft_dir:
            for r in read_jsonl(Path(a.sft_dir) / "train.jsonl"):
                yield "\n".join(m["content"] for m in r["messages"]) + ("\n" + r["context"] if r.get("context") else "")
    path = train_tokenizer(texts(), a.out, vocab_size=a.vocab_size, max_sentences=a.max_sentences)
    from hgai11.tokenizer import Tokenizer
    print(json.dumps({"tokenizer": str(path), "vocab_size": Tokenizer(path).vocab_size}))


def cmd_pack(a):
    from hgai11.corpus import pack_tokens, read_corpus
    from hgai11.tokenizer import Tokenizer
    print(json.dumps(pack_tokens(Tokenizer(a.tokenizer), read_corpus(a.corpus), a.out, a.val_every)))


def cmd_sft_data(a):
    from hgai11.sft_data import build_sft, write_jsonl
    train, val, stats = build_sft(seed=a.seed)
    write_jsonl(train, Path(a.out) / "train.jsonl")
    write_jsonl(val, Path(a.out) / "val.jsonl")
    print(json.dumps({"train": len(train), "val": len(val), "sources": stats}, ensure_ascii=False))


def _train_args(a, mode):
    from hgai11.train import TrainArgs
    keys = TrainArgs.__dataclass_fields__
    return TrainArgs(mode=mode, **{k: v for k, v in vars(a).items() if k in keys and k != "mode"})


def cmd_pretrain(a):
    from hgai11.train import train
    print(json.dumps(train(_train_args(a, "pretrain"))))


def cmd_sft(a):
    from hgai11.train import train
    print(json.dumps(train(_train_args(a, "sft"))))


def cmd_eval(a):
    from hgai11.evaluate import run_eval
    rep = run_eval(a.checkpoint, a.sft_dir, a.out, int8=a.int8, seed=a.seed, neural=a.neural)
    print(json.dumps({k: v for k, v in rep.items() if k != "facts"} | {"facts": {k: v for k, v in rep["facts"].items() if k != "fails"}},
                     ensure_ascii=False, indent=2))


def cmd_approve(a):
    from hgai11.evaluate import approve
    print(json.dumps(approve(a.checkpoint, Path(a.report) / "eval_report.json", Path(a.report) / "human_rubric.csv",
                             by=a.by, min_naturalness=a.min_naturalness, min_logprob=a.min_logprob, force=a.force),
                     ensure_ascii=False, indent=2))


def cmd_ask(a):
    from hgai11.ask import run_questions
    print(json.dumps(run_questions(a.checkpoint, a.out, seed=a.seed), ensure_ascii=False))


def cmd_export(a):
    from hgai11.quantize import export_fp16
    print(json.dumps(export_fp16(a.checkpoint, a.out)))


def cmd_bench(a):
    from hgai11.quantize import benchmark, quantize_int8
    from hgai11.train import load_checkpoint
    model, tok, _ = load_checkpoint(a.checkpoint)
    res = {"fp32": benchmark(model, tok, threads=a.threads)}
    if a.int8:
        res["int8"] = benchmark(quantize_int8(model), tok, threads=a.threads)
    print(json.dumps(res, indent=2))


def cmd_review(a):
    from hgai11.review import review
    print(json.dumps(review(a.queue)))


def cmd_chat(a):
    from hgai11.engine import HGAIEngineV11
    eng = HGAIEngineV11(a.checkpoint, int8=a.int8, seed=a.seed, threads=a.threads, neural=a.neural)
    if a.once is not None:
        tr = {}
        print(eng.reply(a.once, temperature=a.temperature, trace=tr))
        if a.trace:
            print(json.dumps(tr), file=sys.stderr)
        return
    print("HGAI v11 대화 시작! 종료: exit")
    print(json.dumps(eng.info(), ensure_ascii=False))
    while True:
        try:
            q = input("너: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit", "종료"}:
            break
        tr = {}
        print("HGAI:", eng.reply(q, temperature=a.temperature, trace=tr), f"[{tr['route']}]" if a.trace else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("corpus")
    p.add_argument("--wiki", help="kowiki-*-pages-articles.xml.bz2")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=0.0, help="stop reading the dump after this long")
    p.add_argument("--text-dir")
    p.add_argument("--no-local", action="store_true")
    p.add_argument("--local-repeat", type=int, default=3)
    p.add_argument("--out", default="data/build/corpus.jsonl")
    p.set_defaults(fn=cmd_corpus)

    p = sub.add_parser("tokenizer")
    p.add_argument("--corpus", default="data/build/corpus.jsonl")
    p.add_argument("--sft-dir", default="data/build/sft")
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--max-sentences", type=int, default=2_000_000)
    p.add_argument("--out", default="data/build/hgai11_spm")
    p.set_defaults(fn=cmd_tokenizer)

    p = sub.add_parser("pack")
    p.add_argument("--corpus", default="data/build/corpus.jsonl")
    p.add_argument("--tokenizer", default="data/build/hgai11_spm.model")
    p.add_argument("--out", default="data/build/pretrain")
    p.add_argument("--val-every", type=int, default=200)
    p.set_defaults(fn=cmd_pack)

    p = sub.add_parser("sft-data")
    p.add_argument("--out", default="data/build/sft")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_sft_data)

    for name, fn, defaults in (("pretrain", cmd_pretrain, dict(data="data/build/pretrain", out="checkpoints/hgai11_pretrain.pt", lr=6e-4, batch_size=16)),
                               ("sft", cmd_sft, dict(data="data/build/sft", out="checkpoints/hgai11_sft.pt", lr=2e-4, batch_size=16))):
        p = sub.add_parser(name)
        p.add_argument("--data", default=defaults["data"])
        p.add_argument("--out", default=defaults["out"])
        p.add_argument("--tokenizer", default="data/build/hgai11_spm.model")
        p.add_argument("--preset", default="pi", choices=["tiny", "pi", "base"])
        p.add_argument("--init", default=None)
        p.add_argument("--resume", action="store_true")
        p.add_argument("--steps", type=int, default=2000)
        p.add_argument("--batch-size", type=int, default=defaults["batch_size"])
        p.add_argument("--grad-accum", type=int, default=1)
        p.add_argument("--block-size", type=int, default=None)
        p.add_argument("--lr", type=float, default=defaults["lr"])
        p.add_argument("--warmup", type=int, default=100)
        p.add_argument("--dropout", type=float, default=0.0 if name == "pretrain" else 0.1)
        p.add_argument("--eval-every", type=int, default=200)
        p.add_argument("--eval-batches", type=int, default=20)
        p.add_argument("--seed", type=int, default=1337)
        p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
        p.add_argument("--threads", type=int, default=0)
        p.add_argument("--max-minutes", type=float, default=0.0)
        p.add_argument("--time-schedule", action="store_true",
                       help="run for --max-minutes with the cosine LR plan spread over that time")
        p.add_argument("--log", default=None)
        p.set_defaults(fn=fn)

    p = sub.add_parser("eval")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--sft-dir", default="data/build/sft")
    p.add_argument("--out", default="reports/v11")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--neural", default="on", choices=["on", "auto", "off"],
                   help="on: measure the model itself; auto: measure what users get")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("approve")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--report", default="reports/v11", help="directory with eval_report.json and scored human_rubric.csv")
    p.add_argument("--by", required=True, help="reviewer name")
    p.add_argument("--min-naturalness", type=float, default=3.5)
    p.add_argument("--min-logprob", type=float, default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_approve)

    p = sub.add_parser("ask")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--out", default="reports/v11")
    p.add_argument("--seed", type=int, default=11)
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("export")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--out", default="checkpoints/hgai11_fp16.pt")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("bench")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("review")
    p.add_argument("queue")
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("chat")
    p.add_argument("--checkpoint", default="checkpoints/hgai11_sft.pt")
    p.add_argument("--once")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--neural", default="auto", choices=["auto", "on", "off"],
                   help="auto: generated replies only for approved checkpoints")
    p.set_defaults(fn=cmd_chat)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
