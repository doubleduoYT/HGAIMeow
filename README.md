# HGAIMeow

**A small, multilingual cat AI by HGSoft.**

HGAIM is an experimental language model and conversational AI engine developed by DoubDu. It powers HGAI, a chat service designed to bring a playful cat personality to everyday conversations.

[Try HGAI online](https://hgsoft.tailfbbc9a.ts.net:8443/hgai.html) · [Download](https://github.com/doubleduoYT/HGAIMeow/releases) · [Technical documentation](V11_ENGINE.md)

## Features

- **Cat personality** — a playful, cat-inspired conversational style.
- **Multilingual** — supports eight languages.
- **Lightweight** — designed for CPU-only devices, including the Raspberry Pi 3B.
- **Local inference** — no external AI API, cloud model or dedicated GPU required.
- **Hybrid engine** — combines its own neural language model with local knowledge, calculations and response checks.
- **Two modes** — *Hybrid* (default: only checked text is sent) and *Raw Neural* (experimental: the model's own, unchecked tokens).
- **Streaming** — JSON-lines streaming over the local socket; Hybrid streams checked sentences, Raw streams tokens as they are generated.
- **Bounded requests** — every request has a deadline (prompt processing included) and stops when the client disconnects; replies report why they ended (`finish_reason`).
- **Separate conversations** — history is kept per session id in memory only; requests without a session id are answered without any history.

## Supported languages

Korean, English, Japanese, Simplified Chinese, Traditional Chinese, Russian, Spanish and Portuguese.

## Latest model

**HGAIM V11 · pi-ml Extended**

| Specification | Details |
| --- | --- |
| Parameters | 26.45 million |
| Pretraining | 102.4 million tokens |
| Vocabulary | 32,000 tokens |
| Context length | 512 tokens |
| Quantization | INT8 |
| Model size | Approximately 26 MB |
| Runtime | Python / NumPy |

## Getting started

You can visit [HGAI online](https://hgsoft.tailfbbc9a.ts.net:8443/hgai.html) or try the experimental model locally.

1. Download `hgaim-experimental.tar.gz` and `SHA256SUMS` from the [latest experimental runtime release](https://github.com/doubleduoYT/HGAIMeow/releases/tag/v11-pi-ml-25k-experimental-49477336808-rt3) (same model file as the original 25k release; newer runtime).
2. On Linux, verify and extract the archive.
3. Install the dependencies and start chatting.

```bash
sha256sum --ignore-missing -c SHA256SUMS
mkdir hgaim
tar -xzf hgaim-experimental.tar.gz -C hgaim
cd hgaim
sha256sum --quiet -c SHA256SUMS
python -m pip install numpy sentencepiece protobuf
python run_hgai11.py chat --checkpoint hgai11_int8.npz --backend numpy --int8 --neural on
```

To serve it on a local socket and stream a reply:

```bash
python run_hgai11.py serve --checkpoint hgai11_int8.npz --backend numpy --int8 --neural on --socket /tmp/hgaim.sock \
  --max-new-tokens 256 --request-timeout 90 --max-prompt-tokens 192 &
python - <<'PY'
import json, socket
s = socket.socket(socket.AF_UNIX); s.connect("/tmp/hgaim.sock")
s.sendall(json.dumps({"prompt": "Hello", "mode": "hybrid", "stream": True, "session_id": "demo"}).encode() + b"\n")
print(s.makefile().read())  # {"delta": ...} lines, then {"done": true, "reply": ..., "finish_reason": ...}
PY
```

Python 3 and NumPy are sufficient for the model's CPU inference backend; no PyTorch installation is required. For advanced configuration, see the [engine documentation](V11_ENGINE.md).

## Development status

HGAIM is an independent AI project under active development. The current model is an experimental preview, not a production-approved assistant. It can produce inaccurate, repetitive or incomplete answers, and translation quality is limited. Performance varies across languages. Raspberry Pi performance of the current runtime has not yet been measured on the target device; the numbers in the release notes come from x86 CI runners.

[Releases](https://github.com/doubleduoYT/HGAIMeow/releases) · [Report an issue](https://github.com/doubleduoYT/HGAIMeow/issues) · [Training and evaluation](https://github.com/doubleduoYT/HGAIMeow/actions/runs/49477336808)

---

Developed by **DoubDu** · **HGSoft**
