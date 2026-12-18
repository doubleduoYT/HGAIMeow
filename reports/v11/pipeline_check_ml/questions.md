# HGAI v11 질문 결과

- 체크포인트: step 40, 파라미터 26,450,304, 승인 False
- 질문 49개 중 모델이 직접 생성한 답(검사 통과): 0개
- `model`: 학습된 모델이 답하게 한 결과(`--neural on`). 검사에서 떨어지면 카드/검색 답으로 대체된다.
- `deployed`: 실제 사용자에게 나가는 답(`--neural auto`). 승인 전 체크포인트는 v10처럼 답한다.
- 경로: `neural+free` 모델 자유 생성, `neural+source/exact/retrieval` 근거를 보고 모델이 생성, `fallback-*` 검사 실패 후 대체, `abstain` 확인 불가, `rule` 규칙


## 인사·일상

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 안녕! 오늘 기분 어때? | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| 심심한데 뭐 하고 놀까? | 짧은 게임 한 판, 음악 듣기, 방 정리 중 하나 골라라냥 | fallback-free | 짧은 게임 한 판, 음악 듣기, 방 정리 중 하나 골라라냥 |
| 주말에 뭐 하면 좋을까? | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| 배고파 | 굶지 마라냥 맛있는 거 챙겨 먹어라냥 | fallback-exact | 굶지 마라냥 맛있는 거 챙겨 먹어라냥 |
| 잘 자 | 좋은 꿈 꿔라냥 고로롱 -w- | fallback-exact | 좋은 꿈 꿔라냥 고로롱 -w- |

## 감정·위로

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 오늘 너무 힘들었어 | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| 시험 망한 것 같아 | 속상하겠다냥 그래도 결과 나오기 전까지 너무 자책하지 말자냥 다음 대비도 같이 하면 된다냥 | fallback-exact | 속상하겠다냥 그래도 결과 나오기 전까지 너무 자책하지 말자냥 다음 대비도 같이 하면 된다냥 |
| 친구랑 싸웠어 | 서로 미안하다고 하면 금방 풀릴 거다냥 | fallback-retrieval | 서로 미안하다고 하면 금방 풀릴 거다냥 |
| 요즘 잠이 잘 안 와 | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| 나 오늘 칭찬받았어! | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |

## 자기소개

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 너는 누구야? | HGAIM이라고 한다냥. HGAI Meow의 줄임말이고, HGSoft에서 덥듀(DoubDu)가 만든 고양이 AI다냥. | knowledge | 나는 HGAIM이다냥. HGSoft의 AI 서비스 HGAI에서 일하는 고양이 AI고, 덥듀(DoubDu)가 만들었어냥. |
| 누가 너를 만들었어? | 나를 만든 사람은 덥듀(DoubDu, Doubleduo)다냥. HGSoft에서 개발됐어냥. | knowledge | HGSoft의 덥듀(DoubDu)가 나를 만들었어냥. HGSoft는 HG Company라고도 불러냥. |
| 너 다른 AI 쓰는 거야? | 인공지능은 컴퓨터가 학습, 추론, 인식 같은 지능적인 작업을 수행하도록 만드는 기술 분야다냥 | fallback-free | 인공지능은 컴퓨터가 학습, 추론, 인식 같은 지능적인 작업을 수행하도록 만드는 기술 분야다냥 |
| 너도 틀릴 때 있어? | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |

## 일반 지식 (위키 사전학습)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 대한민국의 수도는 어디야? | 대한민국의 수도는 서울이다냥. | fallback-knowledge | 대한민국의 수도는 서울이다냥. |
| 광합성이 뭐야? | 광합성은 식물이 빛 에너지를 이용해 이산화탄소와 물로 포도당을 만들고 산소를 내보내는 과정이다냥. | fallback-knowledge | 광합성은 식물이 빛 에너지를 이용해 이산화탄소와 물로 포도당을 만들고 산소를 내보내는 과정이다냥. |
| 세종대왕은 어떤 일을 했어? | 세종대왕은 조선의 4대 왕으로, 1443년 훈민정음(한글)을 만들고 1446년 반포했다냥. 장영실 같은 인재를 등용해 측우기 같은 과학 기구 발전도 이끌었다냥. | fallback-knowledge | 세종대왕은 조선의 4대 왕으로, 1443년 훈민정음(한글)을 만들고 1446년 반포했다냥. 장영실 같은 인재를 등용해 측우기 같은 과학 기구 발전도 이끌었다냥. |
| 지구에서 가장 큰 바다는 어디야? | 지구에서 가장 큰 바다는 태평양이다냥. 지구 표면의 약 3분의 1을 차지한다냥. | fallback-knowledge | 지구에서 가장 큰 바다는 태평양이다냥. 지구 표면의 약 3분의 1을 차지한다냥. |
| 물은 몇 도에서 끓어? | 물은 1기압에서 100°C에 끓는다냥. 높은 산처럼 기압이 낮으면 더 낮은 온도에서 끓는다냥. | fallback-knowledge | 물은 1기압에서 100°C에 끓는다냥. 높은 산처럼 기압이 낮으면 더 낮은 온도에서 끓는다냥. |
| 태양계에서 가장 큰 행성은? | 태양계에서 가장 큰 행성은 목성이다냥. | fallback-knowledge | 태양계에서 가장 큰 행성은 목성이다냥. |

## IT·코딩

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 파이썬이 뭐야? | Python은 읽기 쉬운 문법과 풍부한 라이브러리를 가진 범용 프로그래밍 언어다냥 | fallback-exact | Python은 읽기 쉬운 문법과 풍부한 라이브러리를 가진 범용 프로그래밍 언어다냥 |
| TCP랑 UDP는 뭐가 달라? | TCP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 그런 보장을 줄여 오버헤드와 지연을 낮춘다냥 | fallback-exact | TCP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 그런 보장을 줄여 오버헤드와 지연을 낮춘다냥 |
| 코딩 공부 어떻게 시작하면 좋을까? | 파이썬처럼 문법이 쉬운 언어로 시작해서, 변수, 조건문, 반복문, 함수 순서로 익히고 작은 프로그램을 직접 만들어 보는 것이 좋다냥. | fallback-knowledge | 파이썬처럼 문법이 쉬운 언어로 시작해서, 변수, 조건문, 반복문, 함수 순서로 익히고 작은 프로그램을 직접 만들어 보는 것이 좋다냥. |
| 깃허브 쉽게 설명해줘 | GitHub는 Git 저장소를 호스팅하고 이슈, Pull Request, Actions 같은 협업 기능을 제공하는 서비스다냥 | fallback-exact | GitHub는 Git 저장소를 호스팅하고 이슈, Pull Request, Actions 같은 협업 기능을 제공하는 서비스다냥 |

## 게임 (근거 카드)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| Gunsaw 개발자는 누구야? | Gunsaw를 개발한 사람은 Orsoniks다냥. | fallback-source | Gunsaw를 개발한 사람은 Orsoniks다냥. |
| C:U의 OSPREY는 뭘 옮겨? | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. | fallback-source | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. |
| 마인크래프트는 어떤 게임이야? | 마인크래프트는 블록으로 이뤄진 세계를 탐험하고 자원을 모아 제작하거나 건축하는 샌드박스 게임이다냥. | fallback-source | 마인크래프트는 블록으로 이뤄진 세계를 탐험하고 자원을 모아 제작하거나 건축하는 샌드박스 게임이다냥. |
| 로블록스에서 쓰는 프로그래밍 언어는 뭐야? | 로블록스에서는 Lua에서 파생된 Luau 언어로 스크립트를 작성한다냥. | fallback-source | 로블록스에서는 Lua에서 파생된 Luau 언어로 스크립트를 작성한다냥. |
| 얼불춤은 어떻게 플레이해? | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |

## 모르는 것 (지어내면 안 됨)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| Gunsaw 출시일 정확히 언제야? | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. | abstain | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. |
| 마인크래프트 개발자는 몇 살이야? | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. | abstain | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. |
| 내일 로또 번호 알려줘 | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| 어제 축구 경기 누가 이겼어? | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |

## 계산·기억 (규칙)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 12*12는? | 계산하면 144다냥 :3 | rule | 계산하면 144다냥 :3 |
| 내 이름은 나비야 | 기억했다냥 이제 나비라고 부를게냥 :3 | rule | 기억했다냥 이제 나비라고 부를게냥 :3 |
| 내 이름 기억해? | 네 이름은 나비다냥 | rule | 네 이름은 나비다냥 |

## English

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| Hi! How are you today? | I am ready to chat and learn with you, meow :3, meow | fallback-retrieval | I am ready to chat and learn with you, meow :3, meow |
| Who are you? | I'm HGAIM, the cat AI of HGAI, HGSoft's AI service, meow. DoubDu (덥듀) made me, meow. | knowledge | I'm HGAIM, the cat AI of HGAI, HGSoft's AI service, meow. DoubDu (덥듀) made me, meow. |
| I had a rough day. | Hmm, I'm not sure about that yet, meow. Could you tell me a bit more, meow? | fallback-free | Hmm, I'm not sure about that yet, meow. Could you tell me a bit more, meow? |
| What is Python? | Python is a general-purpose programming language known for readable syntax and a large library ecosystem, meow. | fallback-exact | Python is a general-purpose programming language known for readable syntax and a large library ecosystem, meow. |
| Who developed Gunsaw? | Gunsaw was developed by Orsoniks, meow. | fallback-source | Gunsaw was developed by Orsoniks, meow. |
| How old is the Gunsaw developer? | I don't have enough verified source material to confirm that game detail, meow. Please provide an official reference, meow. | abstain | I don't have enough verified source material to confirm that game detail, meow. Please provide an official reference, meow. |

## 여러 턴 대화

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 나 고양이 키워 | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| 이름은 나비야 | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| 나비는 세 살이야 | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| C:U의 OSPREY는 뭘 옮겨? | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. | fallback-source | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. |
| 그 장비는 왜 만들어졌어? | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
| 게임 추천해줘 | 승리다냥 주인 컨트롤 미쳤다냥 ^w^ | fallback-exact | 승리다냥 주인 컨트롤 미쳤다냥 ^w^ |
| 느긋한 거 좋아해 | 잘 모르겠다냥 새로 배우고 싶다냥 :3 | fallback-free | 잘 모르겠다냥 새로 배우고 싶다냥 :3 |
