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

## 3-1. 다국어 실험 프로필(`pi-ml`) 데이터셋 (2026-12-14 추가)

`python scripts/fetch_open_datasets.py --profile pi-ml`로 받는다. 기존 `pi` 프로필은 위 표(3장) 그대로이고,
`pi-ml`은 그 데이터에 아래를 더한다. SFT 데이터는 `data/external_ml/`, 사전학습 웹 문서는
`data/external_pretrain/`에 저장되며 기존 `data/external/`(pi 프로필)에는 섞이지 않는다.

| 이름 | 데이터셋 | Hub 라이선스 | 원본 출처 | 상업적 이용 | 쓰임 |
|---|---|---|---|---|---|
| `aya` | CohereLabs/aya_dataset | Apache-2.0 | Aya 프로젝트 자원봉사자가 직접 쓰거나 다시 주석한 문답 (Cohere For AI) | 가능 (Apache-2.0) | SFT, 8개 언어, 언어당 최대 2,000 |
| `kullm_v2_dolly` | nlpai-lab/kullm-v2 | Apache-2.0 (카드 표기) | Vicuna(ShareGPT)·Alpaca·Dolly 등을 한국어로 번역한 데이터 (카드에 DeepL 번역 언급) | **Dolly 행만** 사용, 실효 라이선스 CC BY-SA 3.0 | SFT, 한국어 최대 6,000 |
| `oasst2_ml` | OpenAssistant/oasst2 (ja, zh, ru, es, pt) | Apache-2.0 | OpenAssistant 자원봉사자 대화 | 가능 | SFT 여러 턴 대화 |
| `fineweb2` | HuggingFaceFW/fineweb-2 (kor_Hang, jpn_Jpan, cmn_Hani, rus_Cyrl, spa_Latn, por_Latn) | ODC-By 1.0 | CommonCrawl 웹 문서를 Hugging Face가 정제 | 데이터베이스는 가능(ODC-By), 본문 저작권은 원저자·CommonCrawl 이용약관 적용 | **사전학습 전용**, 언어당 최대 40,000 문서 |
| `fineweb2_hq` | epfml/FineWeb2-HQ | ODC-By 1.0 | FineWeb-2에서 EPFL 분류기로 고른 상위 품질 문서 | fineweb2와 같음 | 사전학습 전용. 한국어 구성이 없으면 기록하고 fineweb2만 사용 |
| `fineweb_en` | HuggingFaceFW/fineweb (sample-10BT) | ODC-By 1.0 | CommonCrawl 영어 웹 문서 | fineweb2와 같음 | 사전학습 전용 (FineWeb-2에 영어가 없어서 추가) |

판단 근거:
- **KULLM-v2**: 카드는 Apache-2.0이지만 원본 중 Vicuna(ShareGPT 수집)와 Alpaca(OpenAI text-davinci-003 생성)는
  OpenAI 모델의 출력이라 이용 조건이 불분명하다. 2026-12-14 Actions 실측 `id` 접두어: vicuna 85,619 / alpaca 52,002 /
  dolly 15,009행. 카드의 라이선스가 원본 약관보다 넓은 권리를 줄 수 없으므로 이 부분은 **제외**한다.
  Dolly 부분은 원본(Databricks Dolly 15k)이 CC BY-SA 3.0이므로 그 조건(출처 표기, 동일조건 변경허락)을 따른다.
  행의 `id` 접두어(`dolly_...`)로 Dolly 행만 고르고, 실제로 본 접두어 분포를 `MANIFEST.json`의
  `id_prefixes_seen`에 남긴다. 접두어로 구분할 수 없으면 이 데이터셋 전체를 건너뛴다.
  카드에 번역 도구나 원본 모델 언급(DeepL, GPT, ShareGPT 등)이 있는지도 `card_mentions`로 기록한다.
- **FineWeb-2 / FineWeb2-HQ / FineWeb**: ODC-By는 데이터베이스 이용을 상업 목적까지 허용하지만, 개별 웹 문서의
  저작권은 원저자에게 있고 CommonCrawl 이용약관이 적용된다. 그래서 사전학습에만 쓰고 원문을 재배포하지 않는다
  (레포에도, 릴리즈에도 넣지 않음). 개인정보(이메일·전화번호·주민번호·카드번호·IP)는 마스킹한다.
- **Aya**: Apache-2.0, 사람이 쓴 데이터. 상업적 이용 가능.
- **한국어 Dolly (`dolly_ko`)**: gated라 `HF_TOKEN`이 있을 때만 받는다(선택). 토큰이 없으면 시도하지 않고
  `optional dataset skipped: HF_TOKEN is not set`으로 기록하며, 학습은 나머지 데이터로 그대로 진행된다.

받을 때 거치는 검사 (`scripts/fetch_open_datasets.py`, `hgai11/dataprep.py`):
1. Hub 조회: 접근 가능 여부, gated, 라이선스, 구성(config) 존재, 카드 키워드. `--probe`는 이것만 하고 받지 않는다.
2. 라이선스가 기대값과 다르면 건너뜀.
3. 필터: 개인정보, 링크가 있는 답, 너무 짧거나 긴 글, 글자 비율이 낮은 글, 깨진 인코딩, 반복, 상투 문구(쿠키·로그인 등),
   잘린 글(닫히지 않은 코드 블록·괄호, "..."로 끝남, 문장 중간에서 끝남), 앞 글을 가리키는데 글이 없는 문제,
   언어가 다른 글(언어 자동 판별), 완전 중복과 MinHash 유사 중복(데이터셋 사이까지), 평가 질문과 겹치는 글,
   사전학습 문서가 SFT 답을 포함하는 경우(사전학습·SFT 분리).
4. 언어별 상한까지 샘플링하고, 남긴 개수와 버린 이유를 언어별로 `MANIFEST.json`에 기록.

출처 표기 (pi-ml 결과물을 공개할 때 릴리즈 노트에 넣는다):
- Aya Dataset, Cohere For AI / Cohere Labs and Aya contributors (Apache-2.0).
- KULLM-v2, NLP&AI Lab, Korea University (Dolly-derived rows; Databricks Dolly 15k, CC BY-SA 3.0).
- FineWeb-2 and FineWeb, Hugging Face (ODC-By 1.0); FineWeb2-HQ, EPFL (ODC-By 1.0); built from CommonCrawl.

### 레포 안의 다국어 데이터 (프로젝트 작성)

| 파일 | 내용 |
|---|---|
| `data/ml/dialogues_ml.jsonl` (148개) | 8개 언어 직접 쓴 대화: 자기소개·정체성, 일상 대화, 여러 턴 문맥, 언어 전환·번역, 기초 수학·프로그래밍, 모르는 질문 대응, 프로젝트 정보. `scripts/multilingual_src.py`로 생성 |
| `data/ml/eval_ml.jsonl` (51개) | 학습에 쓰지 않는 다국어 평가 질문 (학습 데이터에서 자동으로 제외됨) |

프로젝트 정보는 레포에 있는 사실만 썼다(HG Company, 개발자 Doubleduo(덥듀), Raspberry Pi에서 돌아가는 작은 모델,
외부 AI 서비스를 쓰지 않음). **"HGSoft"라는 이름은 레포 어디에도 없어서** 지어내지 않았다. HGSoft 관련 지식을
넣으려면 소유자가 확인한 사실을 `data/knowledge/`의 카드 형식으로 추가해야 한다.

## 4. 쓰지 않는 데이터

| 데이터 | 이유 |
|---|---|
| AI Hub 대화 말뭉치 | 회원 가입과 승인이 필요하고 재배포·모델 공개 조건이 제한적 |
| KorQuAD | CC BY-ND (변경 금지) |
| 나무위키 덤프 | CC BY-NC-SA (비상업). 기본으로 넣지 않음 |
| 상용 LLM 출력을 번역·수집한 데이터셋 (Alpaca/ShareGPT 계열) | 경쟁 모델 학습을 제한하는 약관이 있거나 라이선스가 불분명 |
| KULLM-v2의 Vicuna·Alpaca 행 (dolly 외 전부) | OpenAI 모델 출력(ShareGPT 수집). 카드는 Apache-2.0이지만 원본 약관이 불분명해 기본 제외 |
| 교사 모델 제안 (`teacher_reference.py`) | 사람이 검토해 `data/review/accepted.jsonl`에 넣은 것만 사용 |
