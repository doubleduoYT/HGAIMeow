# 105M: 무료 GPU(Kaggle / Colab)에서 실행하기

노트북은 `notebooks/nextgen105_gpu_resume.ipynb`이고, 무료 등급만 사용해. 유료 GPU(Colab Pro, Kaggle 유료, GitHub GPU 러너 등)는 연결하지 마.

이 노트북은 **시험용**이야.
- GitHub의 CPU 사전학습(run 52868673463)은 그대로 계속 돌아.
- 노트북에서 학습한 결과는 그 실행에 자동으로 들어가지 않아.
- 학습을 GPU로 옮기는 건 아래 순서를 모두 통과한 다음에, 별도로 결정해.
  1. `verify_resume.json`이 **PASS**
  2. GPU 처리량 측정
  3. 300스텝 실제 이어 학습 성공

## 노트북이 하는 일

| 단계 | 내용 | 결과 파일 |
|---|---|---|
| 1 | GPU 종류, bf16 지원 여부 | 화면 출력 |
| 2 | 코드(dev 브랜치)와 사전학습 말뭉치(공개 릴리스 약 0.9 GB, SHA256 확인) 받기 | `work/build/pretrain.*` |
| 3 | 체크포인트 받기 | `ck/.../hgai12_pretrain.last.pt` |
| 4 | **복원 검증** (`hgai12.verify_resume`): 아래 항목 확인 | `verify_resume.json` |
| 5 | 처리량 벤치마크 (임시 모델, 체크포인트 안 씀) | `gpu_bench.json` |
| 6 | 체크포인트에서 300스텝 실제 이어 학습 (같은 계획·스케줄·데이터 위치) | `out/status.json`, `out/pretrain.log.jsonl` |
| 7 | 측정 속도로 남은 GPU 시간 계산 | 화면 출력 |

4단계 복원 검증에서 확인하는 것:
- CPU(fp32)와 GPU에서 같은 손실이 나오는지 (차이 0.03 이하)
- AdamW 상태와 스텝이 맞는지
- 다음 데이터 배치가 같은지
- 한 스텝 학습 후 값이 유한한지
- GPU에서 저장한 체크포인트가 CPU에서 다시 열리는지

4단계가 FAIL이면 노트북이 거기서 멈춰. 그 GPU 결과는 쓰지 마.

## 체크포인트 받는 방법

| 방법 | 토큰 | 설정 |
|---|---|---|
| **릴리스 (기본)** | 필요 없음 | `SOURCE = "release"`, `TAG = "ckpt-archive-nextgen105-session-1-52868673463"` (세션 1, 949스텝) |
| Actions 아티팩트 (최신 세션) | 필요 | `SOURCE = "artifact"`, 노트북 비밀값 `GH_TOKEN` |
| PC에서 직접 | gh 로그인 | `gh run download 52868673463 -R doubleduoYT/HGAIMeow -n nextgen105-session-2` |

**릴리스 방식:** 세션 체크포인트를 `archive_checkpoints.yml`이 공개 릴리스로 복사해 둔 거야. 파일은 1.9 GB 조각으로 나뉘어 있고, 노트북이 합친 뒤 SHA256을 확인해. 더 최신 세션이 필요하면 `ARCHIVE_CHECKPOINTS.json`에 항목만 추가하면 돼.

**Actions 아티팩트 방식:** GitHub는 공개 저장소라도 아티팩트를 받을 때 토큰을 요구해. 토큰은 이렇게 만들어:
1. GitHub → Settings → Developer settings → Fine-grained personal access tokens → Generate new token
2. Repository access: Only select repositories → `HGAIMeow`
3. Permissions: **Actions: Read-only** (다른 권한은 필요 없어)
4. 만료는 7일 정도로 짧게

## Kaggle

1. kaggle.com 로그인 → Settings에서 **휴대폰 인증** (GPU와 인터넷 사용에 필요해).
2. Create → New Notebook → File → Import Notebook에서 둘 중 하나로 가져와:
   - GitHub 탭: `doubleduoYT/HGAIMeow`, 브랜치 `ccr-f27b1a57-lk8ug6`, 파일 `notebooks/nextgen105_gpu_resume.ipynb`
   - 저장소에서 받은 `.ipynb` 파일을 업로드
3. 오른쪽 Settings:
   - Accelerator: **GPU T4 x2** 또는 **GPU P100**
   - Internet: **On**
4. (아티팩트 방식일 때만) Add-ons → Secrets → `GH_TOKEN` 추가하고 이 노트북에 연결.
5. 실행 방법:
   - 화면을 보면서 돌리려면 Run All.
   - 브라우저를 닫아도 계속 돌리려면 **Save Version → Save & Run All (Commit)**. 백그라운드에서 최대 12시간까지 돌아.
6. 끝나면 Output 탭에서 이 파일들을 받아서 보내 줘: `verify_resume.json`, `gpu_bench.json`, `out/status.json`, `out/pretrain.log.jsonl`.
   - Kaggle의 무료 GPU는 주간 할당량이 있어(보통 주 30시간 안팎). 이 노트북은 1시간 안쪽으로 끝나.

## Google Colab (무료)

1. colab.research.google.com → File → Open notebook → GitHub 탭
   - `doubleduoYT/HGAIMeow` 입력, 브랜치 `ccr-f27b1a57-lk8ug6` 선택
   - `notebooks/nextgen105_gpu_resume.ipynb` 열기
2. Runtime → Change runtime type → **T4 GPU**. 유료 GPU(A100, L4)는 고르지 마.
3. (아티팩트 방식일 때만) 왼쪽 열쇠 아이콘 → `GH_TOKEN` 추가 → Notebook access 켜기.
4. Runtime → Run all.
   - 무료 Colab은 창을 닫거나 오래 비우면 세션이 끊겨. 300스텝 시험은 짧아서 보통 끝까지 가.
5. 왼쪽 Files 패널에서 Kaggle과 같은 결과 파일을 내려받아.

## 결과를 받은 뒤

1. `verify_resume.json`이 PASS인지 확인해. FAIL이면 거기서 끝.
2. `gpu_bench.json`과 `out/status.json`의 tokens/s로 남은 기간을 다시 계산해서 ENVIRONMENT.md에 기록해.
3. 실제로 옮길지는 별도로 승인받아. 옮긴다면 순서는 이래:
   1. 진행 중인 CPU 세션이 끝나기를 기다림
   2. 연결된 CPU 실행을 세션 사이에서 취소
   3. 그 세션 체크포인트로 GPU에서 학습
   4. GPU 결과로 CPU 실행을 다시 이어 감

   같은 체크포인트에서 두 곳이 동시에 학습하면 실행이 갈라져.
