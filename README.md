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

1. Download the archive and its checksum file from the [latest experimental release](https://github.com/doubleduoYT/HGAIMeow/releases/tag/v11-pi-ml-25k-experimental-49477336808).
2. On Linux, verify and extract the archive.
3. Install the dependencies and start chatting.

```bash
sha256sum -c SHA256SUMS
mkdir hgaim
tar -xzf hgaim-25k-experimental.tar.gz -C hgaim
cd hgaim
sha256sum -c MODEL_SHA256SUMS
python -m pip install numpy sentencepiece protobuf
python run_hgai11.py chat --checkpoint hgai11_int8.npz --backend numpy --int8 --neural on
```

Python 3 and NumPy are sufficient for the model's CPU inference backend; no PyTorch installation is required. For advanced configuration, see the [engine documentation](V11_ENGINE.md).

## Development status

HGAIM is an independent AI project under active development. The current model is an experimental preview, not a production-approved assistant. It can produce inaccurate, repetitive or incomplete answers, and translation quality is limited. Performance varies across languages. Raspberry Pi performance has not yet been verified on the target device.

[Releases](https://github.com/doubleduoYT/HGAIMeow/releases) · [Report an issue](https://github.com/doubleduoYT/HGAIMeow/issues) · [Training and evaluation](https://github.com/doubleduoYT/HGAIMeow/actions/runs/49477336808)

---

Developed by **DoubDu** · **HGSoft**
