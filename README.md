# HGAIMeow · HGAI

**HGSoft의 자체 다국어 고양이 AI.** HGAIM은 모델과 추론 엔진, HGAI는 사용자에게 제공하는 채팅 서비스다. 개발자: DoubDu (덥듀).

An experimental, locally runnable multilingual cat-language model and hybrid assistant by HGSoft. No external LLM API is required at inference time.

[HGAI 웹 서비스](https://hgsoft.tailfbbc9a.ts.net:8443/hgai.html) · [Releases](https://github.com/doubleduoYT/HGAIMeow/releases) · [Actions](https://github.com/doubleduoYT/HGAIMeow/actions) · [V11 엔진 설계](V11_ENGINE.md)

## 최신 모델 — V11 pi-ml Extended

**2026-12-16 기준: 학습 완료, 실험용 프리릴리즈 공개. 정식 품질 승인 및 실제 Pi 설치 여부는 별개다.**

| 항목 | 사양 |
|---|---|
| 프로필 | `pi-ml` |
| 파라미터 | 26,450,304 |
| Transformer | 8 layers, hidden 384 |
| 토크나이저 | SentencePiece, 32,000 vocabulary |
| 문맥 | 512 tokens |
| 지원 언어 | 한국어, 영어, 일본어, 중국어 간체/번체, 러시아어, 스페인어, 포르투갈어 |
| 사전학습 | 25,000 steps / 102,400,000 tokens |
| SFT | 3,000 steps / 1,601,605 supervised target tokens |
| 배포 가중치 | INT8 NumPy NPZ, 약 26.2 MB (평가 로그 표기) |
| 목표 기기 | Raspberry Pi 3B, CPU-only |

학습 데이터에는 한국어 위키백과, FineWeb 계열, 공개 텍스트 및 자체 대화 데이터가 포함된다. FLORES-200은 평가용으로 분리한다. 1억 토큰은 누적 처리량이지 고유 토큰 수가 아니다.

### 실제 평가 결과

| 지표 | 10k + SFT | 25k + SFT |
|---|---:|---:|
| SFT 최적 검증 손실 | 3.5259 | 3.3937 |
| 순수 신경망 빈 답변 | 0/48 | 0/48 |
| 한국어 BPC ↓ | 4.7257 | 4.7384 |
| 영어 BPC ↓ | 2.4940 | 2.4407 |
| FLORES 평균 chrF / 100 | 2.09 | 2.32 |
| INT8 Top-1 일치율 | 97.98% | 97.49% |
| 회귀 테스트 | 83.33% | 66.67% |

25k 후보의 순수 신경망 키워드 적중률은 8/48 (16.67%), 보조 엔진 포함 18/48 (37.5%)이며 영어 최종 답변 언어 일치율은 94.4%다. **자동 품질 검사는 미통과했다.** 학습 손실 개선이나 양자화 일치율은 대화 정확성을 보장하지 않는다. 특히 번역 및 독립 신경망 답변은 아직 제한적이다.

[10k 평가](https://github.com/doubleduoYT/HGAIMeow/actions/runs/49466908923) · [25k 학습/평가](https://github.com/doubleduoYT/HGAIMeow/actions/runs/49477336808) · [실험용 승인 기록](reports/v11/experimental/49477336808-owner-authorization.json)

## 다운로드 및 실행

[**V11 pi-ml 25k Experimental**](https://github.com/doubleduoYT/HGAIMeow/releases/tag/v11-pi-ml-25k-experimental-49477336808)

프리릴리즈는 개발자가 이번 후보에 한해 허용한 실험용 배포다. 정식 승인으로 간주하지 않으며 모델 원본의 미승인 메타데이터를 유지한다.

Linux에서 패키지를 내려받은 후:

```bash
sha256sum -c SHA256SUMS
mkdir hgaim-25k
tar -xzf hgaim-25k-experimental.tar.gz -C hgaim-25k
cd hgaim-25k
sha256sum -c MODEL_SHA256SUMS
python -m pip install numpy sentencepiece protobuf
python run_hgai11.py chat --checkpoint hgai11_int8.npz --backend numpy --int8 --neural on --trace
```

`--neural on`은 실험/진단용 명시적 활성화다. 기본 `auto` 모드는 승인된 모델만 신경망 생성에 사용한다. 외부 LLM이나 PyTorch는 NumPy 추론에 필요하지 않다.

### Raspberry Pi

- 기존 `hgaim.service`와 Unix 소켓을 유지하는 [실험용 설치 스크립트](deploy/pi/install_experimental_25k.sh)가 포함되어 있다. 서비스 사용자, 경로 및 의존성 확인 후 교체하고 시작 검사 실패 시 이전 서비스 설정을 복구한다.
- [실험용 자동 업데이트 설정](deploy/pi/enable_experimental_autoupdate.sh)은 이 릴리즈 하나만 대상으로 한다. 기존 업데이트 서비스가 있다면 중복 설치하지 말고 호환성을 먼저 확인한다.
- [패키징/격리 실행 테스트](https://github.com/doubleduoYT/HGAIMeow/actions/runs/49584002598)는 성공했다. 실제 Raspberry Pi 설치 성공, 현장 메모리와 생성 속도, 기존 업데이트 서비스 연동은 아직 확인되지 않았다.
- 후속 모델의 범용 AI 자동 승인 및 자동 배포는 개발 과제이며, 이번 예외 승인은 다른 후보에 적용되지 않는다.

## 엔진 구조 및 개발

입력 → 언어/문맥 분석 → 계산·검증된 지식·자체 Transformer → 답변 검사 및 fallback → 고양이 말투 응답. 각 생성 경로를 구분해 평가한다.

```bash
pip install -r requirements-v11.txt
python run_hgai11.py --help
python run_hgai11.py status --checkpoint checkpoints/hgai11_int8.npz
```

자세한 학습 및 평가 방법은 [V11_ENGINE.md](V11_ENGINE.md)를 참고한다. 기존 v10 CLI 및 체크포인트는 유지한다.

---

## 이전 엔진 문서 (Legacy)

## HGAI v10 Practical Standalone Engine

HGAI v10은 외부 LLM을 런타임 의존성으로 사용하지 않는 자체 한국어 고양이 AI 엔진이다.

## 핵심 변경점

- `phone` 프리셋 완전 제거. 기본은 `main`, 더 큰 실험용은 `large`.
- 최종 실행 시 Qwen/SmolLM/ChatGPT 같은 외부 모델이 필요하지 않음.
- 외부 모델은 `teacher_reference.py`로 **검토용 제안 데이터**를 만들 때만 선택적으로 참고 가능하며 자동 병합되지 않음.
- 기존 12,568개 데이터 + v10 추가 데이터 + 의미 보존형 질문 변형을 학습 시 확장.
- 현재 effective dataset은 약 10만 쌍이며 `build_dataset.py`로 재생성 가능.
- `Casualties: Unknown` 요청 문답과 한글/영문 표현 변형 추가.
- 동일 질문의 첫 답만 고정 반환하던 동작 제거.
- 한국어/영문 동의어 정규화 + 문자 n-gram/어휘 기반 자체 검색기.
- 검증된 지식 → 검색 → 충분히 학습된 자체 Transformer → fallback 순서.
- 자체 Transformer: RMSNorm + RoPE + SDPA causal attention + SwiGLU + weight tying.
- 답변 영역 SFT와 올바른 causal next-token shift 적용.
- random seed 기본 고정 제거. `--seed`를 지정할 때만 재현 생성.
- checkpoint 품질 gate: 충분히 학습되기 전에는 기본 hybrid가 신경망의 무근거 출력을 채택하지 않음.
- 최근 대화 history와 간단한 기억/계산 기능 포함.

## 모델 프리셋

| preset | context | hidden | heads | layers | 용도 |
|---|---:|---:|---:|---:|---|
| `main` | 256 | 224 | 7 | 5 | 기본 실사용/학습 |
| `large` | 512 | 320 | 8 | 8 | 더 큰 실험/충분한 연산 자원 |

vocab 크기는 데이터에 따라 달라진다. 현재 데이터에서 `main`은 약 4.5M parameters다.

## 바로 실행

```bash
pip install -r requirements.txt
python run_hgai.py --preset main
```

한 번만 질문:

```bash
python run_hgai.py --once "Casualties: Unknown 게임이 뭐야?"
```

실사용 기본은 `hybrid`다.

```bash
python run_hgai.py --mode hybrid
```

`raw-neural`은 검색/지식 안전망을 끄는 모델 진단용이다. 품질 평가 외에는 기본 사용을 권장하지 않는다.

## 데이터 생성

```bash
python build_dataset.py --max-variants 12
```

`train.txt`, `train_v10_extra.txt`, curated facts를 합치고 의미를 유지하는 자연어 변형을 만든다.

## 학습

새로 학습:

```bash
python run_hgai.py --retrain --preset main --steps 3000 --threads 2
```

이어 학습:

```bash
python run_hgai.py --resume --preset main --steps 1000 --threads 2
```

`main` 체크포인트는 기본 hybrid에서 다음 두 조건을 모두 만족해야 신경망 생성이 자동 활성화된다.

- 누적 step >= 1500
- best validation loss <= 2.8

그 전에도 검색/지식/계산 엔진은 정상 사용 가능하며 모델이 헛소리하면 사용자에게 노출되지 않는다.

## 평가

```bash
python evaluate_v10.py --mode search
python evaluate_v10.py --mode hybrid --model-file hgai_model_v10.pth
```

포함된 30문항 실사용 회귀 테스트는 search/hybrid 경로에서 30/30을 통과하도록 검증했다.

## GitHub Actions

`Train HGAI v10 Practical`은 `main` 또는 `large`만 학습한다. 기본 `main`은 2500 step을 학습하고 neural-ready gate를 통과하지 못하면 1500 step을 자동으로 이어 학습한 뒤 다시 검사한다. gate를 통과한 체크포인트만 artifact 단계까지 진행한다.

## 외부 모델을 참고만 하기

선택 사항이다.

```bash
pip install transformers torch accelerate
python teacher_reference.py --model Qwen/Qwen3-0.6B --prompts prompts.txt --output teacher_suggestions.jsonl
```

이 파일은 `reviewed:false`인 검토 큐다. HGAI가 이 모델을 실행 엔진으로 사용하지 않고 생성된 제안도 자동으로 학습 데이터에 섞지 않는다. 사람이 확인한 데이터만 별도로 옮겨야 한다.


## v10.1 bilingual training

- `train_en.txt`: 123 hand-written English question/answer examples.
- `build_dataset.py`: independently augments English questions without mixing Korean question prefixes.
- `hgai_core.py`: English questions use an English system instruction in neural training and inference.
- `train_v10_quality.py`: includes English pairs in the core curriculum.
- `evaluate_bilingual_v10.py`: tests 15 English prompts; search, hybrid, and raw-neural have separate scores.
- `.github/workflows/release_preview.yml`: trains 6,000 steps and publishes the new bilingual preview with language-specific evaluation reports.

Generate the bilingual augmented dataset:

```bash
python build_dataset.py --max-variants 12
```

Run English-language regression tests after installing `torch`:

```bash
python evaluate_bilingual_v10.py --mode search
python evaluate_bilingual_v10.py --mode hybrid --model-file hgai_model_v10_preview.pth
python evaluate_bilingual_v10.py --mode raw-neural --model-file hgai_model_v10_preview.pth
```

The search/hybrid tests do not establish that the neural model can reason independently. Check the raw-neural Korean and English test reports separately. Preview checkpoints are marked `semantic_ready: false` unless their independent neural checks pass; hybrid mode then prioritizes retrieval by design.

If you download the preview file from Releases, pass `--model-file hgai_model_v10_preview.pth` explicitly (the CLI's default checkpoint path is named `hgai_model_v10.pth`).


## v16.1 stable game factuality backport (v10 engine compatible)

**This release updates the runtime, not the neural weights.** The original small
`hgai_model_v10.pth` checkpoint and `run_hgai.py` CLI are unchanged. The
existing `hybrid` and `search` modes now check an offline reviewed source
registry for supported game facts before using approximate retrieval or an
unreliable neural guess.

- Offline factual cards: `game_facts_v13.json` covering C:U research records,
  Gunsaw, Roblox, Minecraft, ADOFAI, Changed and other reviewed games.
- Game title detection handles Korean particles (e.g. `C:U의`, `Gunsaw라는`).
- Unambiguous game follow-ups, such as `그 게임 개발자는?`, use the recent
  local conversation history. Ambiguous multi-game context is not guessed.
- Unsupported precise dates/prices/developer ages are not invented.
- User-facing responses apply `nyang_style_v14.nyangify()`. The
  `raw-neural` diagnostic remains **unchanged** to allow fair generation tests.
- Extra local-only tools `hgaim_v16_client.py` / `hgaim_v15_client.py` are
  optional research clients. They are **not** used for ordinary v10 inference.
  The engine requires no Qwen model or llama.cpp server.

Try it without a trained checkpoint:

```bash
python run_hgai.py --once "C:U의 OSPREY는 뭘 옮겨?"
python run_hgai.py --once "Gunsaw 개발자는 누구야?"
python run_hgai.py --once "Who developed Gunsaw?"
python -m unittest -v test_v14_style test_v16_grounded test_v16_1_routing test_v16_stable_integration
```

For deployment on Raspberry Pi, do **not** overwrite the customized
`run_hgai.py --serve` file or either Discord bot service. First verify the
module files, game JSON and `hgai_core.py` are available in a backed-up test
copy, run these tests, and only then decide whether to switch the service.
No automated SSH deployment is included. Known v15 LoRA factual errors remain
outside this v10 runtime upgrade; a source hit does not establish neural
memorization or fluency.

See `V16_STABLE_RELEASE.md` for the safety and compatibility checklist.
