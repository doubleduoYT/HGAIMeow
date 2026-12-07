# HGAI v11 — 자연스럽게 말하는 자체 언어모델 엔진

v10까지의 HGAI는 사실상 **검색 엔진 + 규칙**이었다. 신경망은 품질 기준을 거의 통과하지 못했고,
통과해도 검색 결과를 살짝 바꿔 쓰는 정도였다. v11은 구조를 다시 짜서 **모델이 직접 말하도록** 만든다.
실행할 때 외부 LLM이나 인터넷은 전혀 필요 없다.

## 왜 v10은 자연스럽게 말하지 못했나

| 원인 | v10 | v11 |
|---|---|---|
| 데이터 | 12,568쌍인데 서로 다른 답은 1,635개. "궁금한데 ~" 같은 접두사로 10만 쌍처럼 부풀림 | 일반 한국어 텍스트로 **사전학습**한 뒤 대화로 SFT. 같은 답은 최대 2번, 계산 문답 제외 |
| 학습량 | 2,500 step × 배치 4 ≈ 60만 토큰 (0.1 epoch) | 사전학습 수억 토큰 (GPU 권장), 배치·gradient 누적 |
| 토크나이저 | 정규식으로 한글 덩어리 전체를 한 토큰으로 처리 (조사가 붙을 때마다 다른 토큰) | SentencePiece Unigram + 바이트 대체 (`<unk>` 없음) |
| 검증 | 질문 변형이 train/val 양쪽에 섞임 → 암기 성능 측정 | 답(또는 대화) 묶음 기준 분리 → 처음 보는 답으로 측정 |
| 근거 사용 | context에 **정답 문장 자체**를 넣어 학습 → 복사만 배움 | 정답 카드 + 관련 없는 카드 2개, 카드는 평서문, 정답은 냥체 → 고르고 바꿔 말하기를 배움 |
| 모름 | 정규식 버그로 "출시 연도/몇 살/release date"가 걸리지 않음 | 버그 수정 + "자료에 없으면 모른다"는 학습 예시 |
| 추론 속도 | 토큰마다 전체 시퀀스 재계산 | KV 캐시, RoPE 미리 계산, int8 양자화 |

## 구조

```
hgai11/
  tokenizer.py    SentencePiece 학습/로드, 채팅 특수 토큰
  model.py        RMSNorm + RoPE + SwiGLU + tied embedding + KV 캐시 (tiny/pi/base 프리셋)
  chat_format.py  <|system|> <|context|> <|user|> <|assistant|> <|end|> 템플릿, 답변 토큰만 학습
  corpus.py       위키백과 덤프 스트리밍 파서, 로컬 텍스트, uint16 토큰 패킹
  sft_data.py     대화 SFT 데이터 생성 (근거 카드, 모름, 멀티턴, 검토된 데이터만)
  train.py        사전학습/SFT 공용 학습기 (누적, AMP, 이어 학습, 시간 제한)
  generate.py     KV 캐시 샘플링 + 평균 로그확률(확신도)
  engine.py       실행 엔진: 규칙 → 근거 카드 → 신경망 생성 → 검사 → 대체 답
  quantize.py     int8 양자화, fp16 내보내기, 속도 측정
  evaluate.py     분리된 평가 지표 + 사람 평가용 CSV
  review.py       교사/사람 제안 데이터 검토 큐
run_hgai11.py     CLI
scripts/pipeline.sh  전체 파이프라인
notebooks/hgai11_colab.ipynb  GPU 학습
```

### 모델 프리셋 (어휘 16k 기준)

| preset | 문맥 | hidden | 층 | 파라미터 | 용도 |
|---|---:|---:|---:|---:|---|
| `tiny` | 256 | 256 | 4 | 약 5M | CI, 빠른 CPU 확인 |
| `pi` | 512 | 384 | 8 | 약 20M | **라즈베리파이 3B 목표** (int8 약 20MB) |
| `base` | 1024 | 512 | 10 | 약 42M | GPU 학습, Pi 4/5·PC |

### 답변 경로 (`engine.py`)

1. 규칙: 이름 기억, "내가 방금 뭐라고 했지", 계산기
2. 근거 찾기: 검토된 게임 사실 카드 → 확인 불가 질문(출시일·가격·나이·성우)은 바로 "모른다" → 정확히 같은 질문 → 유사 검색
3. 신경망 생성: 근거 카드를 `<|context|>`로 넣고 최근 4턴 대화와 함께 생성
4. 검사
   - 확신도: 생성 토큰의 평균 로그확률이 `min_logprob`(기본 -2.2)보다 낮으면 버림
   - 언어 일치, 반복, 길이
   - 근거 일치: 카드의 핵심어(영문 고유명사·숫자) 절반 이상 포함, 카드·질문·대화에 없는 고유명사·숫자를 만들어내면 버림
   - 한국어 카드: 카드 단어의 앞 두 글자(조사·어미에 강함) 40% 이상이 답에 있어야 함 (유사 검색 카드는 25%)
5. 두 번 실패하면 카드 원문(냥체)이나 기본 답으로 대체

### 승인 게이트 (사용자에게 신경망 답을 내보내기 전)

자동 지표만으로는 부족하다. 로컬 실험에서 과적합된 작은 모델은 엉터리 문장에도 높은 확신도를 보였다.
그래서 체크포인트는 **사람이 검토하고 승인해야** 신경망 답이 사용자에게 나간다 (`--neural auto`, 기본값).
승인 전에는 v10처럼 검색 결과와 카드 원문으로 답한다.

```bash
python run_hgai11.py eval --checkpoint checkpoints/hgai11_sft.pt      # 모델 자체 평가 (--neural on)
# reports/v11/human_rubric.csv 의 naturalness/correctness/persona 칸을 1~5점으로 채운다
python run_hgai11.py approve --checkpoint checkpoints/hgai11_sft.pt --by 덥듀
python run_hgai11.py export  --checkpoint checkpoints/hgai11_sft.pt --out checkpoints/hgai11_fp16.pt  # 승인 정보 유지
```

`approve`는 자연스러움 평균 3.5 이상, 절반 이상 채점, 확인 불가 질문 전부 통과일 때만 승인한다.
승인 정보(채점 결과, 평가 요약, 날짜, 검토자)는 체크포인트 안에 저장된다.
`--neural on`은 진단용으로 항상 신경망을 쓰고, `--neural off`는 항상 끈다.

`--trace`로 어느 경로가 답했는지 볼 수 있다 (`neural+free`, `neural+source`, `fallback-source`, `abstain` 등).

## 실행 방법

```bash
pip install -r requirements-v11.txt        # torch, sentencepiece, numpy

# 전체 파이프라인 (위키 덤프 권장)
wget https://dumps.wikimedia.org/kowiki/latest/kowiki-latest-pages-articles.xml.bz2
WIKI=kowiki-latest-pages-articles.xml.bz2 PRESET=pi PRE_STEPS=10000 SFT_STEPS=3000 \
  BATCH=32 ACCUM=2 scripts/pipeline.sh

# 대화
python run_hgai11.py chat --checkpoint checkpoints/hgai11_sft.pt --trace
python run_hgai11.py chat --checkpoint checkpoints/hgai11_fp16.pt --int8 --once "안녕!"

# 평가 (reports/v11/eval_report.json, human_rubric.csv)
python run_hgai11.py eval --checkpoint checkpoints/hgai11_sft.pt
```

단계별 명령은 `python run_hgai11.py -h` 참고.

### 어디서 학습하나

- **GPU (권장)**: `notebooks/hgai11_colab.ipynb`. Colab/Kaggle 무료 T4로 `pi` 프리셋 약 3억 토큰을 몇 시간 안에 학습할 수 있다 (추정치).
- **GitHub Actions 한 번에 (추천: 바로 결과 확인)**: `TRAIN_V11_TRIGGER.json`의 `"run"` 숫자를 올려 푸시하면
  `HGAI v11 one-job training` 워크플로가 6시간 작업 하나 안에서 위키 다운로드 → 토크나이저 → 남은 시간에 맞춘
  사전학습 → SFT → 평가 → 질문 49개 답변까지 끝낸다. 결과는 `reports/v11/github/`(`questions.md`, `eval_report.json`,
  `human_rubric.csv`, 학습 로그)로 브랜치에 자동 커밋되고, 모델은 `hgai11-github-model` artifact로 올라간다.
  CPU 4코어 기준으로 `tiny`(약 6M 파라미터)가 이 시간 안에서 가장 많이 학습된다(첫 실행: 약 4,600만 토큰).
  이어서 학습하려면 `"resume_run"`에 이전 실행 ID를 넣고 `"report_dir"`을 새 폴더로 바꿔 푸시한다.
  그 실행의 토크나이저와 사전학습 가중치를 받아 새 warmup + cosine 일정으로 사전학습을 더 하고, SFT와 평가를 다시 한다.
- **GitHub Actions 이어 학습**: `Train HGAI v11` 워크플로. 러너가 위키 덤프를 직접 받는다. CPU라 느리고 작업 하나가 6시간으로 제한되므로, 끝나면 `resume_run_id`에 이전 실행 ID를 넣어 다시 실행하는 식으로 이어간다. `pi` 프리셋을 제대로 학습하려면 여러 번 이어야 한다.
- **라즈베리파이**: 학습하지 말고 실행만 한다. `hgai11_fp16.pt`를 복사하고 `--int8`로 실행.

## 데이터 정책

- 사전학습: 한국어 위키백과 (CC BY-SA 4.0). 모델을 배포할 때 출처를 표기한다. 나무위키 같은 비상업 라이선스 자료는 기본으로 넣지 않는다. `--text-dir`로 직접 넣는 텍스트는 사용자가 라이선스를 책임진다.
- SFT: 레포의 기존 문답, `knowledge.json`, `game_facts_v13.json`, 직접 쓴 대화 `data/dialogues/*.jsonl`.
- 교사 모델: `teacher_reference.py`가 만든 제안은 **검토 큐일 뿐**이다. `python run_hgai11.py review teacher_suggestions.jsonl`로 사람이 승인하거나 고친 것만 `data/review/accepted.jsonl`에 들어가고 SFT에 반영된다. 실행할 때 교사 모델은 쓰지 않는다.
- 대화 추가: `scripts/seed_dialogues_src.py`를 고치고 실행하면 `data/dialogues/seed_v11.jsonl`이 다시 만들어진다.

## 평가 지표 (`reports/v11/eval_report.json`)

| 항목 | 의미 |
|---|---|
| `heldout_loss` | 학습에 없던 답에 대한 SFT loss |
| `facts` | 게임 카드 질문 230개(한/영)에서 핵심어 포함 여부, `neural_share`는 신경망이 직접 답한 비율 |
| `abstain` | 확인 불가 질문에서 숫자를 지어내지 않았는지 |
| `regression` | `eval_tests.json` 포함/금지어 검사 |
| `free_chat` | 자유 대화 30개: distinct-1/2, 언어 일치, 말투, 중복 답, 신경망 답 비율 |
| `human_rubric.csv` | 사람이 자연스러움·정확성·말투를 1~5점으로 매기는 시트 |

"자연스럽다"는 결국 사람이 판단해야 한다. 체크포인트마다 `human_rubric.csv`를 채워 비교하는 것을 권장한다.

## v10과의 호환

- `run_hgai.py`, `hgai_core.py`, v10 체크포인트는 그대로 동작한다. 라즈베리파이의 `--serve` 커스텀 파일과 서비스는 건드리지 않는다.
- v10에도 Phase 0 수정이 들어갔다: 정규식 버그 수정, "How old is the Gunsaw developer?"가 개발자 카드로 답하던 문제, 질문 변형 기준 train/val 분리.

## 현재 한계 (정직하게)

- 이 레포에는 학습된 v11 가중치가 들어 있지 않다. 개발 환경에서는 위키 덤프를 받을 수 없어서, 레포 데이터만으로(사전학습 약 10만 토큰) tiny 모델을 학습해 **파이프라인이 끝까지 동작하는지만** 확인했다. 결과는 [`reports/v11/local_tiny/`](reports/v11/local_tiny/README.md)에 있다. 그 모델의 자유 대화는 단어를 이어 붙인 수준이라 승인하지 않았다. 자연스러운 대화는 위키 사전학습(수억 토큰)을 거친 `pi` 이상 모델에서 기대할 수 있고, 그것도 평가와 사람 검토로 확인해야 한다.
- 2천만 파라미터 모델은 상식·추론에 한계가 있다. 사실 질문은 근거 카드에 의존하고, 카드가 없는 사실은 틀릴 수 있다.
- `min_logprob` 기준값은 체크포인트마다 eval로 조정해야 한다.
