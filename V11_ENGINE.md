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
4. 검사 (`checks.py`, 모델 없이 정규식과 단어 비교만 하는 경량 검사기). 실패하면 이유 코드를 남긴다.
   - 확신도: 생성 토큰의 평균 로그확률이 `min_logprob`(기본 -2.2)보다 낮으면 `low_confidence`
   - 언어: `language_mismatch`
   - 반복: 같은 문장(`repeated_sentence`), 같은 구절(`repeated_phrase`), 같은 글자 묶음(`repeated_chars`), 같은 단어 연속(`stutter`)
   - 비정상 문장: 조사 겹침(`broken_particles`, "잠이은"), 낱자모(`stray_jamo`), 잘못된 영어 축약, 단어 중간의 냥(`misplaced_nyang`), 냥 과다, 문장부호 연속
   - 관련성: 질문과 상관없는 위로(`unrelated_comfort`), 질문 의도(인사·위로·코딩·게임·지식)와 다른 답(`intent_mismatch`, `unrelated_topic`), 질문을 되풀이하거나(`echo`) 답하지 않는 답(`non_answer`), 질문 핵심어와 겹치지 않는 답(`off_topic`)
   - 근거: 정보 질문인데 근거 카드가 없으면 "모른다" 계열만 허용(`ungrounded_info`), 카드·질문·대화에 없는 고유명사·숫자(`invented_names_or_numbers`), 카드 핵심어 누락(`drops_card_content`, `drops_card_names`)
5. 두 번 실패하거나 승인되지 않은 모델이면 **v10 엔진(`HGAIEngine.reply`)이 답한다.** 일반 상식 카드(`data/knowledge/`)에 걸린 질문은 v10에 그 카드가 없으므로 검토된 카드 원문으로 답한다. `--trace`의 `fallback`이 `v10` 또는 `card`로 남는다.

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

- **GPU (권장)**: `notebooks/hgai11_colab.ipynb` → `scripts/colab_train.py`. `pi` 프리셋(약 20M) 기준.
  모든 결과를 Google Drive(`--work`)에 남기고, 끝난 단계는 `state.json`에 기록해 다시 실행하면 건너뛴다.
  재개용 `.last.pt`(모델+옵티마이저+step+RNG)를 10분마다와 평가마다 쓰고, 2,500 step마다 가중치 스냅샷을 남긴다.
  SIGTERM/Ctrl-C에도 저장하고 멈춘다. 세션이 끊기면 같은 셀을 다시 실행하면 이어진다.
  `--release-tag`로 **새** GitHub pre-release를 만든다(`scripts/github_release.py`, 기존 태그는 절대 수정하지 않음).
  T4 예상: 사전학습 10,000 step(약 3.3억 토큰) 2~3시간 (추정치).
- **GitHub Actions 한 번에 (추천: 바로 결과 확인)**: `TRAIN_V11_TRIGGER.json`의 `"run"` 숫자를 올려 푸시하면
  `HGAI v11 one-job training` 워크플로가 6시간 작업 하나 안에서 위키 다운로드 → 토크나이저 → 남은 시간에 맞춘
  사전학습 → SFT → 평가 → 질문 49개 답변까지 끝낸다. 결과는 `reports/v11/github/`(`questions.md`, `eval_report.json`,
  `human_rubric.csv`, 학습 로그)로 브랜치에 자동 커밋되고, 모델은 `hgai11-github-model` artifact로 올라간다.
  CPU 4코어 기준으로 `tiny`(약 6M 파라미터)가 이 시간 안에서 가장 많이 학습된다(첫 실행: 약 4,600만 토큰).
  이어서 학습하려면 `"resume_run"`에 이전 실행 ID를 넣고 `"report_dir"`을 새 폴더로 바꿔 푸시한다.
  그 실행의 토크나이저와 사전학습 가중치를 받아 새 warmup + cosine 일정으로 사전학습을 더 하고, SFT와 평가를 다시 한다.
- **GitHub Actions 이어 학습**: `Train HGAI v11` 워크플로. 러너가 위키 덤프를 직접 받는다. CPU라 느리고 작업 하나가 6시간으로 제한되므로, 끝나면 `resume_run_id`에 이전 실행 ID를 넣어 다시 실행하는 식으로 이어간다. `pi` 프리셋을 제대로 학습하려면 여러 번 이어야 한다.
- **tiny 이어 학습은 중단했다** (3차에서 사전학습 val loss 3.729 → 3.730, 정체). `TRAIN_V11_TRIGGER.json`을 더 올리지 않는다.
- **라즈베리파이**: 학습하지 말고 실행만 한다. `hgai11_int8.npz`를 복사해 numpy 백엔드로 실행(위 절 참고).

## 라즈베리파이 실행: PyTorch 없이 (`npmodel.py`, `server.py`, `deploy/pi/`)

Pi 3B(1GB, ARM64, Debian 13)에서 PyTorch 설치는 메모리 부족으로 시스템이 멈출 수 있다. 그래서 실행 전용으로
**numpy 백엔드**를 만들었다. 필요한 것은 apt 패키지 `python3-numpy`, `python3-sentencepiece`뿐이다 (pip 없음).

```bash
# 학습한 PC/Colab에서: int8 .npz로 내보내기 (행별 대칭 int8 + fp32 scale, 토크나이저·승인 정보 포함)
python run_hgai11.py export-npz --checkpoint checkpoints/hgai11_sft.pt --out checkpoints/hgai11_int8.npz
# Pi에서: 설치만 한다 (서비스는 시작하지 않는다)
sudo deploy/pi/install_v11.sh --model hgai11_int8.npz --sums SHA256SUMS
deploy/pi/detect_v10.sh                              # 지금 v10이 쓰는 소켓 경로·서비스 확인
sudo deploy/pi/test_v11.sh                           # 임시 소켓에서 v11을 띄워 v10과 응답 형식 비교
sudo deploy/pi/switch_to_v11.sh                      # 승인(deploy_allowed)된 모델만 교체, 실패하면 자동 롤백
sudo deploy/pi/rollback.sh                           # 수동으로 v10 복귀
```

- **INT8 추론**: `.npz`에 `--int8`을 주면 int8 가중치를 그대로 메모리에 두고 곱할 때 scale을 적용한다(가중치 메모리 1/4).
  기본은 로드할 때 한 번 fp32로 푸는 방식(빠름). PyTorch가 있으면 `--backend torch --int8`(동적 양자화)도 된다.
- **소켓 서버** `run_hgai11.py serve --socket /tmp/hgaim.sock`: v10 서버 코드가 Pi에만 있어 프로토콜을 직접 볼 수 없었으므로,
  요청 형식을 자동 판별한다. 평문, 줄 단위, JSON(`message`/`text`/`content`/`prompt`/`question` 키), 줄 단위 JSON,
  4바이트 길이 접두 모두 받고 **받은 형식 그대로** 답한다(JSON이면 `reply`/`response`/`answer`/`text` 키를 모두 넣음).
  `user_id`/`session`/`channel_id` 키별로 대화 기억을 따로 둔다. `ping`/`info`/`reset` 제어 명령, systemd notify·watchdog 지원.
  **교체 전에 Pi에서 `scripts/hgaim_socket_probe.py compare`로 v10과 응답 형식이 같은지 반드시 확인한다.**
- **메모리 제한**: `hgaim-v11.service`는 `MemoryHigh=260M`, `MemoryMax=320M`, `OOMScoreAdjust`, `CPUQuota`,
  시작 시 남은 메모리 검사(`--min-free-mb`), RSS가 높으면 저장된 대화를 비우는 `--soft-memory-mb`를 쓴다.
- **자동 롤백**: v11 서비스가 실패하면 `OnFailure=hgaim-v11-rollback.service`가 v10 서비스를 다시 켠다.
  `hgaim-v11-watchdog.timer`가 주기적으로 healthcheck(소켓 응답, RSS)를 하고 실패가 이어지면 롤백한다.
  v11 유닛은 `Conflicts=hgaim.service`라서 둘이 동시에 소켓을 잡지 않는다. 기존 `hgaim.service`, `bot.service`,
  `botpro.service`와 v10 `--serve` 파일은 수정하지 않는다.
- **시간 제한**: 답 하나의 신경망 생성은 `HGAIM_MAX_SECONDS`(기본 12초, 최대 80토큰) 안에서만 한다. 넘으면 잘린 답을
  보내지 않고 v10 엔진이 답한다(`--max-seconds`, trace 이유 `time_budget`).
- **자동 배포 없음**: `switch_to_v11.sh`는 `run_hgai11.py status`의 `deploy_allowed`가 true일 때만 진행한다(아니면 종료 코드 3).

### ONNX Runtime 검토 결과: 쓰지 않음

| | ONNX Runtime | numpy 백엔드 (채택) |
|---|---|---|
| Pi 설치 | Debian 13에 apt 패키지 없음. pip 휠은 PEP 668 때문에 venv 필요, 휠 약 15MB + 의존성 | `apt install python3-numpy python3-sentencepiece` |
| 내보내기 | KV 캐시를 입력/출력으로 풀어 쓴 그래프 두 개(prefill, decode)가 필요, RoPE 위치 처리 복잡 | 가중치만 저장, 코드는 PyTorch 모델과 1:1 |
| INT8 | 동적 양자화 지원(빠를 수 있음) | 행별 int8, 정확도 테스트로 PyTorch와 일치 확인 |
| 위험 | 버전 조합 문제 시 Pi에서 디버깅 어려움 | 순수 Python, 디버깅 쉬움 |

20M 모델은 numpy로도 대화 한 번에 1초 안팎이 예상되어(ARM 실측은 아직 없음) 설치 위험이 큰 ONNX를 택하지 않았다.
Pi에서 너무 느리면 그때 ONNX를 다시 검토한다.

## 학습 성공과 품질 승인의 구분 (`status.py`)

`python run_hgai11.py status --checkpoint X --report DIR`는 세 가지를 따로 기록한다.

- `training.succeeded`: 학습이 끝나고 held-out loss가 유한한 값이다. **품질 판정이 아니다.**
- `quality.approved`: 사람이 `human_rubric.csv`를 채점했고 `approve`가 통과시켰다. `--force` 승인은 `forced`로 남는다.
- `deploy_allowed`: 위 둘이 참이고 강제 승인이 아닐 때만 true. Pi 교체 스크립트가 이 값을 확인한다.

지금까지의 기록: [`reports/v11/MODEL_STATUS_V11.json`](reports/v11/MODEL_STATUS_V11.json),
검증 수치: [`reports/v11/validation/README.md`](reports/v11/validation/README.md).

## 데이터 정책

- 사전학습: 한국어 위키백과 (CC BY-SA 4.0). 모델을 배포할 때 출처를 표기한다. 나무위키 같은 비상업 라이선스 자료는 기본으로 넣지 않는다. `--text-dir`로 직접 넣는 텍스트는 사용자가 라이선스를 책임진다.
- SFT: 레포의 기존 문답, `knowledge.json`, `game_facts_v13.json`, 직접 쓴 대화 `data/dialogues/*.jsonl`.
- 교사 모델: `teacher_reference.py`가 만든 제안은 **검토 큐일 뿐**이다. `python run_hgai11.py review teacher_suggestions.jsonl`로 사람이 승인하거나 고친 것만 `data/review/accepted.jsonl`에 들어가고 SFT에 반영된다. 실행할 때 교사 모델은 쓰지 않는다.
- 대화 추가: `scripts/seed_dialogues_src.py`를 고치고 실행하면 `data/dialogues/seed_v11.jsonl`이 다시 만들어진다.
- 보강 데이터(v12 빌더): 자연스러운 일상 대화, 문맥 이해 대화, 영어 대화, 일반 상식·프로그래밍 지식 카드(`scripts/knowledge_src.py`),
  선택적 공개 데이터셋(Dolly 15k 한/영, OASST2, MBPP — `scripts/fetch_open_datasets.py`가 받을 때 라이선스 확인).
  **출처와 라이선스는 [`data/SOURCES.md`](data/SOURCES.md)에 기록한다.**
- 반복 억제: SFT는 출처 묶음별 비율(`mix.json`)로 뽑는다. 같은 최종 답은 3번, 같은 문장은 6번까지만 남기고,
  이모티콘은 85% 확률로 지우며 냥은 문장 끝에만 가볍게 붙인다. "모른다" 답 문장도 여러 형태로 바꿨다.
  같은 seed에서 문장 최대 반복 46회 → 6회, 이모티콘 비율 13% → 1.5%, 한 턴당 냥 1.44 → 1.11.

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

- GitHub Actions로 tiny(6.3M) 모델을 세 번 학습했다. 셋 다 학습은 성공했지만 **품질 승인은 없다**.
  Run 2를 검사기에 통과시키면 신경망 답 36개 중 15개만 통과하고 나머지는 v10으로 넘어간다(`reports/v11/validation/`).
- 라즈베리파이(ARM) 실측 성능은 아직 없다. 기록된 속도·메모리는 x86 개발 환경 값이다.
- v10 소켓 프로토콜은 Pi의 서버 코드를 보지 못한 채 형식을 추정해 맞췄다. 교체 전 Pi에서 비교 검사가 필요하다.
- 이 레포에는 학습된 v11 가중치가 들어 있지 않다. 개발 환경에서는 위키 덤프를 받을 수 없어서, 레포 데이터만으로(사전학습 약 10만 토큰) tiny 모델을 학습해 **파이프라인이 끝까지 동작하는지만** 확인했다. 결과는 [`reports/v11/local_tiny/`](reports/v11/local_tiny/README.md)에 있다. 그 모델의 자유 대화는 단어를 이어 붙인 수준이라 승인하지 않았다. 자연스러운 대화는 위키 사전학습(수억 토큰)을 거친 `pi` 이상 모델에서 기대할 수 있고, 그것도 평가와 사람 검토로 확인해야 한다.
- 2천만 파라미터 모델은 상식·추론에 한계가 있다. 사실 질문은 근거 카드에 의존하고, 카드가 없는 사실은 틀릴 수 있다.
- `min_logprob` 기준값은 체크포인트마다 eval로 조정해야 한다.
