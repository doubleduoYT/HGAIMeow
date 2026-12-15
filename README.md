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
