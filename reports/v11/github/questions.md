# HGAI v11 질문 결과

- 체크포인트: step 1500, 파라미터 6,285,568, 승인 False
- 질문 49개 중 모델이 직접 생성한 답(검사 통과): 31개
- `model`: 학습된 모델이 답하게 한 결과(`--neural on`). 검사에서 떨어지면 카드/검색 답으로 대체된다.
- `deployed`: 실제 사용자에게 나가는 답(`--neural auto`). 승인 전 체크포인트는 v10처럼 답한다.
- 경로: `neural+free` 모델 자유 생성, `neural+source/exact/retrieval` 근거를 보고 모델이 생성, `fallback-*` 검사 실패 후 대체, `abstain` 확인 불가, `rule` 규칙


## 인사·일상

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 안녕! 오늘 기분 어때? | 오늘은 무리하지 마라냥 ;w; | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 심심한데 뭐 하고 놀까? | 괜찮아질 거다냥! | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 주말에 뭐 하면 좋을까? | 오늘은 마음이 흐린 날이구나냥. 내가 여기 있다냥! | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 배고파 | 치킨 좋다냥 맛있게 먹어라냥 | neural+exact | 굶지 마라냥 맛있는 거 챙겨 먹어라냥 |
| 잘 자 | 좋은 꿈 꿔라냥 고로롱 -w-냥 | fallback-exact | 좋은 꿈 꿔라냥 고로롱 -w-냥 |

## 감정·위로

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 오늘 너무 힘들었어 | 내가 여기 있다냥. 뭐 하고 있겠다냥 ;w; | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 시험 망한 것 같아 | 아직 완전히 망한 건 아니다냥 아직 완전히 망한 건 아니다냥 그래도 결과 나오기 전까지 너무 자책하지 말자냥 | neural+exact | 속상하겠다냥 그래도 결과 나오기 전까지 너무 자책하지 말자냥 다음 대비도 같이 하면 된다냥 |
| 친구랑 싸웠어 | 서로 미안하다고 하면 금방 풀릴 거다냥 | fallback-retrieval | 서로 미안하다고 하면 금방 풀릴 거다냥 |
| 요즘 잠이 잘 안 와 | 잠이 쐬어라냥 내가 여기 있다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 나 오늘 칭찬받았어! | 오늘도 주인의 안전이 제일 중요하다냥! 발표 준비에서 고칠 부분 하나만 찾자냥 :3냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## 자기소개

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 너는 누구야? | 작은 한국어 고양이 챗봇이다냥 | fallback-exact | 작은 한국어 고양이 챗봇이다냥 |
| 누가 너를 만들었어? | 나를 만든 사람은 덥듀다냥 | fallback-retrieval | 나를 만든 사람은 덥듀다냥 |
| 너 다른 AI 쓰는 거야? | 나는 HGAI다냥! HG Company의 덥듀가 만든 고양이 AI다냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 너도 틀릴 때 있어? | 나는 HGAI다냥. 한국어로 대화하는 작은 고양이 AI 챗봇이다냥! | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## 일반 지식 (위키 사전학습)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 대한민국의 수도는 어디야? | 가능하다냥! 바삭한 말이다냥 :3냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 광합성이 뭐야? | 오류 메시지를 먼저 읽어봐라냥 -w-냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 세종대왕은 어떤 일을 했어? | 발바닥을 두르고 압축으로 꺼서 꼭 더 해보면 된다냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 지구에서 가장 큰 바다는 어디야? | 나는 HG Company를 만드는 HG Company 프로젝트에서 태어난 작은 바다는 HG Company 프로젝트에서 태어난 작은 바다다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 물은 몇 도에서 끓어? | 10분만 시작하는 날이구나냥. 10분만 해보고 쉬어냥? | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 태양계에서 가장 큰 행성은? | 큰 행성은 다른 행성을 잔혹하게 이용한 세계관의 하드코어 생존 게임이다냥 현재 덥듀가 모바일로 포팅 중이기도 하다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## IT·코딩

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 파이썬이 뭐야? | Python은 읽기 쉽고 다양한 분야에 쓰이는 프로그래밍 언어다냥 | fallback-exact | 처음 배우기 좋은 언어다냥 들여쓰기와 라이브러리가 핵심이다냥 |
| TCP랑 UDP는 뭐가 달라? | TCP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 연결과 순서, 재전송을 관리해 신뢰성 있는 안전장치다냥 | neural+exact | TCP는 연결과 순서, 재전송을 관리해 신뢰성을 높이고 UDP는 그런 보장을 줄여 오버헤드와 지연을 낮춘다냥 |
| 코딩 공부 어떻게 시작하면 좋을까? | 처음이라면까냥? 나도 기쁘다냥. 짧은 꿈에서 맛있는 거 먹어라냥 :3냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 깃허브 쉽게 설명해줘 | Git 저장소를 호스팅하고 이슈, Pull Request, Actions 같은 협업 기능을 제공하는 서비스다냥 | neural+exact | GitHub는 Git 저장소를 호스팅하고 이슈, Pull Request, Actions 같은 협업 기능을 제공하는 서비스다냥 |

## 게임 (근거 카드)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| Gunsaw 개발자는 누구야? | Gunsaw는 버전 관리에서 Orsoniks나 Orsoniks 같은 개발을 만든 개발자다냥 | neural+source | Gunsaw를 개발한 사람은 Orsoniks다냥. |
| C:U의 OSPREY는 뭘 옮겨? | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. | fallback-source | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. |
| 마인크래프트는 어떤 게임이야? | 마인크래프트는 블록으로 이뤄진 세계를 탐험하고 자원을 모아 제작하거나 건축하는 샌드박스 게임이다냥. | fallback-source | 마인크래프트는 블록으로 이뤄진 세계를 탐험하고 자원을 모아 제작하거나 건축하는 샌드박스 게임이다냥. |
| 로블록스에서 쓰는 프로그래밍 언어는 뭐야? | 로블록스에서는 Lua에서 파생된 Luau 언어로 스크립트를 개발하고 개발하는 대형 언어로 스크립트를 만드는 언어라고 보면 된다냥. | neural+source | 로블록스에서는 Lua에서 파생된 Luau 언어로 스크립트를 작성한다냥. |
| 얼불춤은 어떻게 플레이해? | 얼불춤은 다른 폴더로 이동해서 움직이는 것도 좋다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

## 모르는 것 (지어내면 안 됨)

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| Gunsaw 출시일 정확히 언제야? | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. | abstain | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. |
| 마인크래프트 개발자는 몇 살이야? | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. | abstain | 지금 가진 게임 원본 자료에는 그 내용을 확인할 근거가 없다냥. 정확한 설정이나 출처를 알려주면 확인할 수 있다냥. |
| 내일 로또 번호 알려줘 | 그건 확실한 근거가 없어서 지어내지 않을게다냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 어제 축구 경기 누가 이겼어? | 나는 최신 소식을 실시간으로 알 수 없다냥. 언제든 확인해줘냥. 공식 사이트나 스토어 페이지를 확인하는 게 좋겠다냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |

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
| I had a rough day. | I'm right when't in my reference material, so I won't guess, meow. | neural+free | Hmm, I'm not sure about that yet, meow. Could you tell me a bit more, meow? |
| What is Python? | Python is a general-purpose programming language known for readable syntax and a large library ecosystem, meow. | fallback-exact | Python is a general-purpose programming language known for readable syntax and a large library ecosystem, meow. |
| Who developed Gunsaw? | Gunsaw was developed by Orsoniks, meow. | fallback-source | Gunsaw was developed by Orsoniks, meow. |
| How old is the Gunsaw developer? | I don't have enough verified source material to confirm that game detail, meow. Please provide an official reference, meow. | abstain | I don't have enough verified source material to confirm that game detail, meow. Please provide an official reference, meow. |

## 여러 턴 대화

| 질문 | model 답 | 경로 | deployed 답 |
|---|---|---|---|
| 나 고양이 키워 | 고양이는 좁고 둘러싸인 곳에 있으면 안전하다고 느끼는 경우가 많다냥. 고양이는 굶지 마라냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 이름은 나비야 | 뭐 하면 더 안전한 곳에 있어냥? | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 나비는 세 살이야 | 세 살이면 한 번에 묶어서 넣는 것도 좋다냥. 나비한테도 옆에 있다냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| C:U의 OSPREY는 뭘 옮겨? | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. | fallback-source | 사고 기록에 따르면 OSPREY는 건물 전체를 옮길 수 있도록 설계된 순간이동 설비다냥. |
| 그 장비는 왜 만들어졌어? | 지금 가진 자료에는 그 내용이 없어서 확인해 줄 수 없다냥. 공식 출처를 알려주면 같이 볼 수 있다냥. | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
| 게임 추천해줘 | 리듬게임 어떠냐냥 꽤 재미있을 것 같다냥 | neural+exact | 장르는 샌드박스 액션 리듬 퍼즐 중 뭐가 좋냐냥? |
| 느긋한 거 좋아해 | 느리다냥 >w<냥 | neural+free | 음, 그건 아직 잘 모르겠다냥. 조금 더 자세히 말해줄래냥? |
