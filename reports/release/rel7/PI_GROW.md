# 별도 장비에서의 확인

## Raspberry Pi 3B

C-gqa5-640x16 무작위 가중치 파일 크기는 INT8 100,546,043바이트(95.89 MiB), INT4 70,653,755바이트(67.38 MiB)다. INT4에서도 공유 임베딩은 INT8이고 선형층에는 그룹별 스케일이 붙는다. x86에서 두 파일을 로드하고 활성값 양자화와 3스레드 커널이 실제 선택되는지 검사했다. 모델 품질, Pi 처리량, 메모리 상주량을 추정하는 데 이 결과를 사용하지 않는다.

Pi에서 다른 벤치마크가 없는 유휴 시간에 사용자 권한으로 실행한다. 저장소 루트에서 실행하고 첫 인자로 읽기 가능한 기존 NPZ를 사용한다. 해당 파일에서는 토크나이저만 읽는다.

```bash
pgrep -af 'pi_soak_100m|pi_bench_100m|arch_study_v12|make_random_npz' || true
free -m
df -h /tmp
```

위에 나열한 측정 프로세스가 없고 메모리 여유가 450 MiB 이상일 때 한 번 비교한다.

```bash
ARCHS=C-gqa5-640x16 QUANTS="int8 int4" THREADS=1,2,3,4 ACT=0,1 \
  python3 deploy/pi/pi_soak_100m.py /opt/hgaim-v11/models/current.npz --minutes 60
```

완료 후 출력 디렉터리의 0/results.jsonl에서 16개 조합이 모두 있는지 확인한다. kernel, neon_compiled, kernel_threads, kernel_act_q8로 실제 경로를 확인한다. rss_after_load_mb, rss_peak_mb, rss_end_mb와 prefill_tokens_per_s, decode_tokens_per_s를 기록한다. CPU 점유율과 온도에 따라 장시간 테스트 조합을 선택한다. 아래는 INT4 1스레드 예시다.

```bash
ARCHS=C-gqa5-640x16 QUANTS=int4 THREADS=1 ACT=0 \
  python3 deploy/pi/pi_soak_100m.py /opt/hgaim-v11/models/current.npz --sweeps 30 --minutes 120
```

각 회차는 별도 프로세스여서 단일 서버 프로세스의 장기 메모리 누수는 검사하지 않는다. health.jsonl에 온도, 여유 RAM, 가능하면 vcgencmd 플래그가 기록된다. 78°C, 현재 스로틀링·저전압 플래그, 가용 RAM 180 MiB 미만, 시간 한도 중 하나를 만나면 측정 프로세스 그룹만 중단한다. 중단된 회차를 통과로 세지 않는다. 프로세스를 재시작하거나 서비스를 변경할 필요가 없다.

## Grow

운영 호스트 연결은 확인되지 않았다. 승인 건수, 실제 경로와 최신 철회 여부는 미확인이다. 현재 SFT 설정에는 Grow 입력이 없다. 아래 명령은 서버에서 경로를 찾고 상태를 검증한다.

```bash
bash scripts/grow_server_probe.sh
```

실제 경로가 문서의 기본값과 일치할 때 아래 명령으로 검증한다.

```bash
python3 scripts/grow_handover_check.py /var/lib/hgai-grow/exports --db /var/lib/hgai-grow/grow.sqlite
```

서버 검증 결과의 server_verified와 ok가 모두 참이어야 한다. 원본 DB와 내보내기는 비공개로 관리한다. 버전 누락, DB의 승인·철회 정보 불일치, 해시 오류, 구버전 동의, 별도 검토가 필요한 라이선스, 평가 중복, 개인정보 패턴이 발견되면 사용을 보류한다. 개인정보 의심 항목은 운영 측에서 제거하고 다시 검토한다. 자동 패턴 검사는 익명성을 보장하지 않는다. 학습 직전에 최신 DB와 재대조한다. 후속 데이터 병합에서는 --grow와 --grow-db를 함께 사용하고 --protect-arith를 켠다. 기존 REL-7에는 추가하지 않는다.
