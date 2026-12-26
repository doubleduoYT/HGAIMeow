# 별도 장비에서의 확인

## Raspberry Pi 3B

C-gqa5-640x16 무작위 가중치 파일 크기는 INT8 100,546,043바이트(95.89 MiB), INT4 70,653,755바이트(67.38 MiB)다. INT4에서도 공유 임베딩은 INT8이고 선형층에는 그룹별 스케일이 붙는다. x86에서 두 파일을 로드하고 활성값 양자화와 3스레드 커널이 실제 선택되는지 검사했다. 모델 품질, Pi 처리량, 메모리 상주량을 추정하는 데 이 결과를 사용하지 않는다.

Pi에서 다른 벤치마크가 없는 유휴 시간에 사용자 권한(sudo 없이)으로 실행한다. 배포 번들(`/home/doubleduo/bot/hgaim-experimental-<TAG>/`)에는 `hgai12`와 벤치 스크립트가 없으므로, 서비스와 분리된 임시 체크아웃에서 실행한다. 배포 파일과 서비스는 수정하지 않는다.

```bash
# 1) 분리된 소스 (서비스 디렉터리와 별개, /tmp 아래)
git clone --depth 1 --branch ccr-f27b1a57-lk8ug6 https://github.com/doubleduoYT/HGAIMeow.git /tmp/hgaim-bench-src
cd /tmp/hgaim-bench-src && git log -1 --oneline
# 2) 사전 점검: 다른 측정 프로세스 없음, 여유 RAM >= 450 MiB, 서비스 상태
pgrep -af 'pi_soak_100m|pi_bench_100m|arch_study_v12|make_random_npz' || true
free -m; df -h /tmp; systemctl is-active hgaim.service
systemctl show -p ExecStart --value hgaim.service | tr ' ;' '\n\n' | grep -A1 -x -- --checkpoint
```

모델 경로는 `hgaim.service`의 `--checkpoint`(설치기 기준 `/home/doubleduo/bot/hgaim-experimental-<TAG>/hgai11_int8.npz`)에서 자동으로 찾는다. 이 파일은 토크나이저를 복사하려고 읽기 전용으로만 연다. 측정은 무작위 가중치이며 RSS·속도만 의미가 있고 품질은 측정하지 않는다.

```bash
ARCHS=C-gqa5-640x16 QUANTS="int8 int4" THREADS=1,2,3,4 ACT=0,1 \
  python3 deploy/pi/pi_soak_100m.py --minutes 60
```

안전 장치: 측정은 `taskset -c 1-3`(코어 0은 서비스용), `nice 10`, idle I/O로 실행한다. 감시기는 2초마다 온도 78°C 이상, 현재 스로틀링·저전압 플래그, 가용 RAM 180 MiB 미만(시작 시 450 MiB), 시간 한도, `hgaim.service`가 활성에서 비활성으로 바뀜 중 하나라도 발생하면 측정 프로세스 그룹만 즉시 종료한다. 각 측정은 프로세스당 60분 한도가 있다.

완료 후 출력 디렉터리의 0/results.jsonl에서 16개 조합이 모두 있는지 확인한다. kernel, neon_compiled, kernel_threads, kernel_act_q8로 실제 경로를 확인한다. rss_after_load_mb, rss_peak_mb, rss_end_mb와 prefill_tokens_per_s, decode_tokens_per_s를 기록한다. 기준: RSS 150MB 권장/200MB 필수, 8 tok/s 이상. 아래는 INT4 1스레드 장시간 예시다.

```bash
ARCHS=C-gqa5-640x16 QUANTS=int4 THREADS=1 ACT=0 \
  python3 deploy/pi/pi_soak_100m.py --sweeps 30 --minutes 120
```

실제 학습된 모델의 품질 평가는 이 벤치와 별개다. 100M 학습 체크포인트가 생기면 같은 장비에서 `scripts/quant_study.py`(INT8/INT4 top-1 일치)와 평가 세트로 따로 측정한다.

각 회차는 별도 프로세스여서 단일 서버 프로세스의 장기 메모리 누수는 검사하지 않는다. health.jsonl에 온도, 여유 RAM, 가능하면 vcgencmd 플래그가 기록된다. 78°C, 현재 스로틀링·저전압 플래그, 가용 RAM 180 MiB 미만, 시간 한도 중 하나를 만나면 측정 프로세스 그룹만 중단한다. 중단된 회차를 통과로 세지 않는다. 프로세스를 재시작하거나 서비스를 변경할 필요가 없다.

## Grow

운영 호스트 연결은 확인되지 않았다. 승인 건수, 실제 경로와 최신 철회 여부는 미확인이다. 현재 SFT 설정에는 Grow 입력이 없다. 아래 명령은 서버에서 경로를 찾고 상태를 검증한다.

```bash
# 서버에서, 읽기 전용(데이터 변경 없음, 제출 본문·비밀값 출력 없음)
git clone --depth 1 --branch ccr-f27b1a57-lk8ug6 https://github.com/doubleduoYT/HGAIMeow.git /tmp/hgaim-grow-src
cd /tmp/hgaim-grow-src && sudo bash scripts/grow_server_probe.sh
```

실제 경로가 문서의 기본값과 일치할 때 아래 명령으로 검증한다.

```bash
python3 scripts/grow_handover_check.py /var/lib/hgai-grow/exports --db /var/lib/hgai-grow/grow.sqlite
```

서버 검증 결과의 server_verified와 ok가 모두 참이어야 한다. 원본 DB와 내보내기는 비공개로 관리한다. 버전 누락, DB의 승인·철회 정보 불일치, 해시 오류, 구버전 동의, 별도 검토가 필요한 라이선스, 평가 중복, 개인정보 패턴이 발견되면 사용을 보류한다. 개인정보 의심 항목은 운영 측에서 제거하고 다시 검토한다. 자동 패턴 검사는 익명성을 보장하지 않는다. 학습 직전에 최신 DB와 재대조한다. 후속 데이터 병합에서는 --grow와 --grow-db를 함께 사용하고 --protect-arith를 켠다. 기존 REL-7에는 추가하지 않는다.
