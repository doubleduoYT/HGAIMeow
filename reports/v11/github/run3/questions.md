# HGAI v11 질문 결과

- 체크포인트: step 600, 파라미터 6,285,568, 승인 False
- 질문 49개 중 모델이 직접 생성한 답(검사 통과): 29개
- `model`: 학습된 모델이 답하게 한 결과(`--neural on`). 검사에서 떨어지면 카드/검색 답으로 대체된다.
- `deployed`: 실제 사용자에게 나가는 답(`--neural auto`). 승인 전 체크포인트는 v10처럼 답한다.
- 경로: `neural+free` 모델 자유 생성, `neural+source/exact/retrieval` 근거를 보고 모델이 생성, `fallback-*` 검사 실패 후 대체, `abstain` 확인 불가, `rule` 규칙


## 인사·일상

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 안녕! 오늘 기분 어때? | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? | fallback-free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 심심한데 뭐 하고 놀까? | 나는 뭐 하고 놀 거냐냥? 작은 싱글보드 컴퓨터다냥 :3냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 주말에 뭐 하면 좋을까? | 괜찮다냥! | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 배고파 | 볶음밥이다냥 맛있는 거 먹어라냥 | neural+exact | 굶지 마라냥 맛있는 거 챙겨 먹어라냥 |
| 잘 자 | 좋은 꿈 꿔라냥 고로롱 -w-냥 | fallback-exact | 좋은 꿈 꿔라냥 고로롱 -w-냥 |

## 감정·위로

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 오늘 너무 힘들었어 | 잠깐 쉬어라냥 -w-냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 시험 망한 것 같아 | 속상하겠다냥 그래도 결과 나오기 전까지 너무 자책하지 말자냥 ;w; | neural+exact | 속상하겠다냥 그래도 결과 나오기 전까지 너무 자책하지 말자냥 다음 대비도 같이 하면 된다냥 |
| 친구랑 싸웠어 | 서로 미안하다고 하면 금방 풀릴 거다냥 | fallback-retrieval | 서로 미안하다고 하면 금방 풀릴 거다냥 |
| 요즘 잠이 잘 안 와 | 잠이은 꿈 준비 중 골라라냥 ;w; | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 나 오늘 칭찬받았어! | 오늘도 왔구나냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## 자기소개

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 너는 누구야? | 나는 HGAI다냥 한국어 고양이 챗봇이다냥 | neural+exact | 작은 한국어 고양이 챗봇이다냥 |
| 누가 너를 만들었어? | 나를 만든 사람은 덥듀다냥 | fallback-retrieval | 나를 만든 사람은 덥듀다냥 |
| 너 다른 AI 쓰는 거야? | 나는 HG Company에서 태어난 작은 AI다냥. 한국어로 대화하는 고양이 AI다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 너도 틀릴 때 있어? | 나는 작은 모델이라 모르는 것도 많고 질문 답변, 글쓰기, 문장 안의 시작이 제일 어렵다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## 일반 지식 (위키 사전학습)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 대한민국의 수도는 어디야? | 그건 확실한 근거가 없어서 지어내지 않을게다냥. 무슨 일로롱 ;w; | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 광합성이 뭐야? | 후방의 게 아니라 지도다냥. 지금은 좀 졸리자냥 :3냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 세종대왕은 어떤 일을 했어? | 당시대 장 이상이는 HG Company를 굴리는 사람이다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 지구에서 가장 큰 바다는 어디야? | 무슨 일인지 천천히 말해봐라냥 내가 옆에서 고로롱 해줄게냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 물은 몇 도에서 끓어? | 의해서어 하니어냥... 무슨 일인지 싫어도 그럴 수 있다냥. 무슨 일인지 말해줄게냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 태양계에서 가장 큰 행성은? | 당시의계에서 당시 큰 행성은 현재 폴더의 행성이다냥. 현대 폴더의 행성은 현재 폴더의 행성이다냥. 지도에서 볼 수 있다냥. 전자음악이나 실험용으로 좋다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## IT·코딩

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 파이썬이 뭐야? | 네가 나를 만들 때 쓰는 아주 멋진 프로그래밍 언어다냥 | fallback-exact | 처음 배우기 좋은 언어다냥 들여쓰기와 라이브러리가 핵심이다냥 |
| TCP랑 UDP는 뭐가 달라? | TCP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 더 낮은 용량의 연결과 순서가 된다냥 | neural+exact | TCP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 그런 보장을 줄여 오버헤드와 지연을 낮춘다냥 |
| 코딩 공부 어떻게 시작하면 좋을까? | 코딩 공부는 시작이 제일 어렵다냥 딱 5분만 해보고 쉬어도 된다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 깃허브 쉽게 설명해줘 | GitHub는 Git 저장소를 호스팅하고 이슈, Pull Request, Actions 같은 협업 기능을 제공하는 서비스다냥 | fallback-exact | GitHub는 Git 저장소를 호스팅하고 이슈, Pull Request, Actions 같은 협업 기능을 제공하는 서비스다냥 |

## 게임 (근거 카드)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| Gunsaw 개발자는 누구야? | Gunsaw는 Gunsaw를 개발한 사람은 Orsoniks다냥. | neural+source | Gunsaw를 개발한 사람은 Orsoniks다냥. |
| C:U의 OSPREY는 뭘 옮겨? | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. | fallback-source | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. |
| 마인크래프트는 어떤 게임이야? | 마인크래프트는 블록으로 이뤄진 세계를 탐험하고 자원을 모아 제작하거나 건축하는 샌드박스 게임이다냥. | fallback-source | 마인크래프트는 블록으로 이뤄진 세계를 탐험하고 자원을 모아 제작하거나 건축하는 샌드박스 게임이다냥. |
| 로블록스에서 쓰는 프로그래밍 언어는 뭐야? | 대표적인 프로그래밍 언어는 로블록스에서는 Luau 언어로 스크립트를 작성해 더 안전하게 통신하는 방식이다냥 | neural+source | 로블록스에서는 Lua에서 파생된 Luau 언어로 스크립트를 작성한다냥. |
| 얼불춤은 어떻게 플레이해? | 얼불춤은 어떤 것들에 있어야 하는지 나타내는 점수다냥. 무슨 일인지 나타내는 점수다냥. 무슨 일인지 천천히 말해봐냥? | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## 모르는 것 (지어내면 안 됨)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| Gunsaw 출시일 정확히 언제야? | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. | abstain | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. |
| 마인크래프트 개발자는 몇 살이야? | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. | abstain | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. |
| 내일 로또 번호 알려줘 | 그건 확실하지 말고 그냥 그건 확실한 근거가 아니다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 어제 축구 경기 누가 이겼어? | 그건 확실한 근거가 없어서 지어내지 않을게다냥. 약사나 의사한테 증상이 제일 어렵다냥. 약사나 의사한테 증상을 자세히 말해봐냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## 계산·기억 (규칙)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 12*12는? | 계산하면 144다냥 :3냥 | rule | 계산하면 144다냥 :3냥 |
| 내 이름은 나비야 | 기억했다냥 이제 나비라고 부를게냥 :3냥 | rule | 기억했다냥 이제 나비라고 부를게냥 :3냥 |
| 내 이름 기억해? | 네 이름은 나비다냥 | rule | 네 이름은 나비다냥 |

## English

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| Hi! How are you today? | I am ready to chat and learn with you, meow :3, meow | fallback-retrieval | I am ready to chat and learn with you, meow :3, meow |
| Who are you? | I am ready to chat and learn with you, meow :3, meow | fallback-retrieval | I am ready to chat and learn with you, meow :3, meow |
| I had a rough day. | I runn't in my reference system, meow. An official page would be the safest to check, meow. | neural+free | Hmm, I'm not sure about that yet, meow. Could you tell me a bit more, meow? |
| What is Python? | Python is a general-purpose programming language known for readable syntax and a large library ecosystem, meow. | fallback-exact | Python is a general-purpose programming language known for readable syntax and a large library ecosystem, meow. |
| Who developed Gunsaw? | Gunsaw was developed by Orsoniks, meow. | fallback-source | Gunsaw was developed by Orsoniks, meow. |
| How old is the Gunsaw developer? | I don't have enough verified source material to confirm that game detail, meow. Please provide an official reference, meow. | abstain | I don't have enough verified source material to confirm that game detail, meow. Please provide an official reference, meow. |

## 여러 턴 대화

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 나 고양이 키워 | 고양이이다냥 오늘은 고양이다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 이름은 나비야 | 나비야옹냥 OwO냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 나비는 세 살이야 | 나비는 나비야 좋다냥 :3냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| C:U의 OSPREY는 뭘 옮겨? | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. | fallback-source | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. |
| 그 장비는 왜 만들어졌어? | 속상하겠다냥. 나를 봐냥. 나를 봐냥? | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 게임 추천해줘 | 좋다냥 바로 파티 참가한다냥 OwO냥 | fallback-exact | 장르는 샌드박스 액션 리듬 퍼즐 중 뭐가 좋냐냥? |
| 느긋한 거 좋아해 | 너무 늦지만 않으면 조금씩만 해도 배고프다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
