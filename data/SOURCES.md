# HGAIM 학습 데이터 출처와 라이선스

학습에 쓰는 모든 데이터의 출처, 라이선스, 쓰임새를 기록한다. 새 데이터를 넣을 때는 이 표부터 고친다.
레포에는 외부 원본 데이터를 커밋하지 않는다. 외부 데이터는 학습할 때(Colab/GitHub Actions) 받아서 쓴다.

## 1. 사전학습 말뭉치

| 데이터 | 라이선스 | 쓰임 | 받는 방법 |
|---|---|---|---|
| 한국어 위키백과 덤프 (`kowiki-latest-pages-articles.xml.bz2`) | CC BY-SA 4.0 | 사전학습 | `dumps.wikimedia.org`, `run_hgai11.py corpus --wiki` |

- 출처 표기: "Wikipedia contributors, 한국어 위키백과 (ko.wikipedia.org), CC BY-SA 4.0".
- 모델 가중치를 공개할 때 릴리즈 노트에 위 출처를 적는다. 학습된 가중치에 Share-Alike 조건이 어떻게 적용되는지는 법적으로 정리되지 않은 부분이 있으므로, 가중치는 같은 조건(CC BY-SA 4.0)으로 공개하는 것을 권장한다.

## 2. 레포 안의 데이터 (프로젝트 자체 데이터)

| 파일 | 내용 | 출처 |
|---|---|---|
| `train.txt`, `train_v10_extra.txt`, `train_en.txt` | v10 문답 | 프로젝트 작성 |
| `knowledge.json`, `personality.json` | 정체성·말투 | 프로젝트 작성 |
| `game_facts_v13.json` | 게임 사실 카드 (C:U 연구 기록, Gunsaw 등) | 프로젝트 작성 및 검토 (`V16_STABLE_RELEASE.md`) |
| `data/dialogues/seed_v11.jsonl` (66개) | 직접 쓴 대화 | 프로젝트 작성 (`scripts/seed_dialogues_src.py`) |
| `data/dialogues/natural_v12.jsonl` (25개) | 자연스러운 한국어 일상 대화 | 프로젝트 작성 (`scripts/knowledge_src.py`) |
| `data/dialogues/context_v12.jsonl` (15개) | 앞 대화를 기억해야 답할 수 있는 문맥 이해 대화 | 프로젝트 작성 |
| `data/dialogues/english_v12.jsonl` (20개) | 영어 대화 | 프로젝트 작성 |
| `data/knowledge/general_ko.jsonl` (100개) | 일반 상식 카드 (지리, 과학, 동물, 한국사, 세계사, 수학, 생활) | 프로젝트 작성 |
| `data/knowledge/programming_ko.jsonl` (46개) | 프로그래밍 카드 | 프로젝트 작성 |
| `data/knowledge/general_en.jsonl` (28개) | 영어 상식·프로그래밍 카드 | 프로젝트 작성 |

- 레포에 LICENSE 파일이 없다. 프로젝트 작성 데이터를 어떤 조건으로 공개할지는 소유자가 정해야 한다. 외부 데이터와 섞어 배포하기 쉬운 CC BY 4.0이나 CC0를 권장한다.
- 지식 카드는 널리 확인된 사실만 짧게 적었다. 자료마다 값이 조금씩 다른 숫자(산 높이, 강 길이, 인구 등)는 반올림하거나 "약"을 붙였고, 논쟁이 있는 내용(가장 긴 강)은 그렇다고 적었다.
- 지식 카드는 학습(근거 카드가 있는 예시와 없는 예시)과 실행(`hgai11/knowledge.py`의 근거 검색)에 같이 쓴다.

## 3. 공개 데이터셋 (선택, 학습할 때 내려받음)

`scripts/fetch_open_datasets.py`가 `data/sources/registry.json`의 목록을 받는다. 받을 때 Hugging Face Hub에
적힌 라이선스를 읽어 기대한 라이선스와 다르면 **쓰지 않고** `data/external/MANIFEST.json`에 이유를 남긴다.

| 이름 | 데이터셋 | 기대 라이선스 | 쓰임 | 최대 개수 |
|---|---|---|---|---:|
| `dolly_ko` | nlpai-lab/databricks-dolly-15k-ko | CC BY-SA 3.0 | 한국어 상식·설명·근거 문답 | 6,000 |
| `dolly_en` | databricks/databricks-dolly-15k | CC BY-SA 3.0 | 영어 상식·지시 따르기 | 3,000 |
| `oasst2` | OpenAssistant/oasst2 (ko, en) | Apache-2.0 | 자연스러운 여러 턴 대화 (순위 1위 답만) | 4,000 |
| `mbpp` | google-research-datasets/mbpp | CC BY 4.0 | 짧은 파이썬 문제 | 600 |

출처 표기:
- Databricks Dolly 15k, Databricks, Inc. (CC BY-SA 3.0). 한국어 번역: 고려대학교 NLP&AI 연구실.
- OpenAssistant Conversations (oasst2), LAION / OpenAssistant contributors (Apache-2.0).
- MBPP, Google Research (CC BY 4.0).

`dolly_ko`는 Hub에서 이용 동의가 필요한(gated) 데이터셋이다. 동의한 계정의 `HF_TOKEN`이 없으면 받지 못하고
건너뛴다(2026-12-13 GitHub Actions 확인). 받지 못한 데이터셋은 `MANIFEST.json`에 `skipped`와 이유로 남는다.

이 데이터의 실제 라이선스는 받을 때 다시 확인한다. 위 표는 계획이고, 실제로 쓴 데이터와 라이선스는
학습 실행마다 `MANIFEST.json`과 릴리즈 노트에 남는다.

## 4. 쓰지 않는 데이터

| 데이터 | 이유 |
|---|---|
| AI Hub 대화 말뭉치 | 회원 가입과 승인이 필요하고 재배포·모델 공개 조건이 제한적 |
| KorQuAD | CC BY-ND (변경 금지) |
| 나무위키 덤프 | CC BY-NC-SA (비상업). 기본으로 넣지 않음 |
| 상용 LLM 출력을 번역·수집한 데이터셋 (Alpaca/ShareGPT 계열) | 경쟁 모델 학습을 제한하는 약관이 있거나 라이선스가 불분명 |
| 교사 모델 제안 (`teacher_reference.py`) | 사람이 검토해 `data/review/accepted.jsonl`에 넣은 것만 사용 |
