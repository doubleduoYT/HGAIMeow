#!/usr/bin/env python3
"""Source of the hand-written v12 knowledge cards (data/knowledge/*.jsonl).

Each card: questions people ask, and a plain-style answer that is also the
reference card shown to the model as <|context|>. Answers are short and
stick to well-established facts; numbers are rounded where sources differ.
Edit here, then run:
    python scripts/knowledge_src.py
Origin: written for HGAIMeow (project-original). See data/SOURCES.md.
"""
import json
from pathlib import Path

GENERAL_KO = [
# ---- 지리
("geo", ["대한민국의 수도는 어디야?", "한국 수도가 어디야?", "우리나라 수도는?"], "대한민국의 수도는 서울이다."),
("geo", ["일본의 수도는 어디야?", "일본 수도는?"], "일본의 수도는 도쿄다."),
("geo", ["중국의 수도는 어디야?", "중국 수도는?"], "중국의 수도는 베이징이다."),
("geo", ["미국의 수도는 어디야?", "미국 수도가 뉴욕이야?"], "미국의 수도는 뉴욕이 아니라 워싱턴 D.C.다. 뉴욕은 가장 큰 도시다."),
("geo", ["영국의 수도는?", "영국 수도 어디야?"], "영국의 수도는 런던이다."),
("geo", ["프랑스의 수도는?", "프랑스 수도 어디야?"], "프랑스의 수도는 파리다."),
("geo", ["독일의 수도는?", "독일 수도 어디야?"], "독일의 수도는 베를린이다."),
("geo", ["호주의 수도는?", "호주 수도가 시드니야?"], "호주의 수도는 시드니가 아니라 캔버라다."),
("geo", ["캐나다의 수도는?", "캐나다 수도가 토론토야?"], "캐나다의 수도는 오타와다. 토론토는 가장 큰 도시다."),
("geo", ["이탈리아의 수도는?"], "이탈리아의 수도는 로마다."),
("geo", ["러시아의 수도는?"], "러시아의 수도는 모스크바다."),
("geo", ["브라질의 수도는?", "브라질 수도가 리우야?"], "브라질의 수도는 브라질리아다."),
("geo", ["베트남의 수도는?"], "베트남의 수도는 하노이다."),
("geo", ["지구에서 가장 큰 바다는 어디야?", "제일 넓은 바다는?"], "지구에서 가장 큰 바다는 태평양이다. 지구 표면의 약 3분의 1을 차지한다."),
("geo", ["세계에서 가장 높은 산은?", "제일 높은 산 어디야?"], "세계에서 가장 높은 산은 히말라야의 에베레스트산으로, 높이는 약 8,849m다."),
("geo", ["한국에서 가장 높은 산은?", "남한에서 제일 높은 산은?"], "남한에서 가장 높은 산은 제주도의 한라산(약 1,947m)이고, 한반도 전체에서는 백두산(약 2,744m)이 가장 높다."),
("geo", ["세계에서 가장 긴 강은?", "제일 긴 강이 뭐야?"], "보통 아프리카의 나일강을 가장 긴 강으로 꼽지만, 측정 방법에 따라 아마존강이 더 길다는 주장도 있다."),
("geo", ["남한에서 가장 긴 강은?", "한국에서 제일 긴 강은?"], "남한에서 가장 긴 강은 낙동강이고, 한반도 전체에서는 압록강이 가장 길다."),
("geo", ["가장 큰 대륙은?", "제일 넓은 대륙이 어디야?"], "가장 큰 대륙은 아시아다."),
("geo", ["면적이 가장 넓은 나라는?", "세계에서 제일 큰 나라는?"], "면적이 가장 넓은 나라는 러시아다."),
("geo", ["인구가 가장 많은 나라는?", "세계에서 사람이 제일 많은 나라는?"], "2023년 무렵 인도가 중국을 넘어 인구가 가장 많은 나라가 된 것으로 추정된다."),
("geo", ["한국에서 가장 큰 섬은?", "제주도는 어떤 곳이야?"], "제주도는 한국에서 가장 큰 섬이고, 한라산과 화산 지형으로 유명하다."),
("geo", ["대륙은 몇 개야?", "세계 대륙 종류 알려줘"], "보통 아시아, 아프리카, 북아메리카, 남아메리카, 남극, 유럽, 오세아니아의 7개 대륙으로 나눈다."),
("geo", ["적도가 뭐야?"], "적도는 지구의 북극과 남극에서 같은 거리에 있는 가상의 선으로, 위도 0도다."),
# ---- 과학
("sci", ["물은 몇 도에서 끓어?", "물의 끓는점은?"], "물은 1기압에서 100°C에 끓는다. 높은 산처럼 기압이 낮으면 더 낮은 온도에서 끓는다."),
("sci", ["물은 몇 도에서 얼어?", "물의 어는점은?"], "물은 1기압에서 0°C에 언다."),
("sci", ["광합성이 뭐야?", "광합성 쉽게 설명해줘"], "광합성은 식물이 빛 에너지를 이용해 이산화탄소와 물로 포도당을 만들고 산소를 내보내는 과정이다."),
("sci", ["태양계에서 가장 큰 행성은?", "제일 큰 행성은?"], "태양계에서 가장 큰 행성은 목성이다."),
("sci", ["태양계에서 가장 작은 행성은?"], "태양계에서 가장 작은 행성은 수성이다."),
("sci", ["태양계 행성은 몇 개야?", "행성 순서 알려줘"], "태양계 행성은 8개로, 태양에서 가까운 순서대로 수성, 금성, 지구, 화성, 목성, 토성, 천왕성, 해왕성이다."),
("sci", ["명왕성은 왜 행성이 아니야?"], "명왕성은 2006년 국제천문연맹의 행성 정의에 따라 왜소행성으로 분류되었다. 자기 궤도 주변의 다른 천체를 치우지 못했기 때문이다."),
("sci", ["빛의 속도는 얼마야?", "빛은 얼마나 빨라?"], "빛은 진공에서 1초에 약 30만 km(299,792km)를 간다."),
("sci", ["소리는 얼마나 빨라?", "소리의 속도는?"], "소리는 상온의 공기 중에서 1초에 약 340m를 간다. 물이나 고체에서는 더 빠르다."),
("sci", ["지구가 태양을 한 바퀴 도는 데 얼마나 걸려?", "공전 주기가 뭐야?"], "지구가 태양을 한 바퀴 도는 데 약 365.25일이 걸린다. 이것이 1년이다."),
("sci", ["하루는 왜 24시간이야?", "자전이 뭐야?"], "지구가 스스로 한 바퀴 도는 것을 자전이라고 하고, 약 24시간이 걸려서 하루가 된다."),
("sci", ["계절은 왜 생겨?", "여름이 더운 이유는?"], "지구의 자전축이 약 23.5도 기울어진 채 태양을 돌기 때문에 계절마다 햇빛을 받는 각도와 시간이 달라진다."),
("sci", ["하늘은 왜 파래?", "하늘이 파란 이유는?"], "햇빛이 공기 분자에 부딪혀 흩어질 때 파란빛이 더 많이 흩어지기 때문이다. 이것을 레일리 산란이라고 한다."),
("sci", ["노을은 왜 빨개?"], "해가 질 때는 햇빛이 공기를 더 길게 지나오면서 파란빛은 많이 흩어지고, 빨간빛과 주황빛이 남아서 하늘이 붉게 보인다."),
("sci", ["무지개는 어떻게 생겨?"], "햇빛이 공기 중의 물방울 안에서 굴절되고 반사되면서 색깔별로 나뉘어 무지개가 생긴다."),
("sci", ["중력이 뭐야?"], "중력은 질량을 가진 물체끼리 서로 끌어당기는 힘이다. 지구의 중력 때문에 물건이 아래로 떨어진다."),
("sci", ["공기는 뭐로 이루어져 있어?", "공기 성분 알려줘"], "공기는 질소가 약 78%, 산소가 약 21%이고, 나머지는 아르곤과 이산화탄소 등이다."),
("sci", ["물의 화학식은?", "H2O가 뭐야?"], "물의 화학식은 H2O로, 수소 원자 2개와 산소 원자 1개로 이루어져 있다."),
("sci", ["원자는 뭐로 이루어져 있어?", "원자가 뭐야?"], "원자는 양성자와 중성자로 된 원자핵과, 그 주위의 전자로 이루어져 있다."),
("sci", ["DNA가 뭐야?"], "DNA는 생물의 유전 정보를 담고 있는 분자로, 두 가닥이 꼬인 이중 나선 구조다."),
("sci", ["세포가 뭐야?"], "세포는 생물을 이루는 가장 기본적인 단위다. 사람의 몸은 수십조 개의 세포로 이루어져 있다."),
("sci", ["지진은 왜 일어나?"], "지구 표면을 이루는 판이 움직이면서 쌓인 힘이 한꺼번에 풀릴 때 땅이 흔들리는 것이 지진이다."),
("sci", ["화산은 어떻게 생겨?"], "땅속 깊은 곳의 마그마가 지표의 약한 곳을 뚫고 나오면서 화산이 생긴다."),
("sci", ["온실효과가 뭐야?"], "온실효과는 이산화탄소 같은 온실가스가 지구에서 나가는 열을 붙잡아 지구를 따뜻하게 하는 현상이다. 온실가스가 늘면 지구 온난화가 심해진다."),
("sci", ["백신은 어떻게 작동해?"], "백신은 병원체나 그 일부를 안전한 형태로 미리 보여 줘서, 면역계가 기억해 두었다가 진짜 병원체가 들어오면 빠르게 막게 한다."),
("sci", ["사람 뼈는 몇 개야?"], "성인의 뼈는 보통 206개다. 아기는 뼈가 더 많지만 자라면서 일부가 합쳐진다."),
("sci", ["심장은 무슨 일을 해?"], "심장은 펌프처럼 수축과 이완을 반복하며 혈액을 온몸으로 보낸다."),
("sci", ["고래는 물고기야?", "고래는 포유류야?"], "고래는 물고기가 아니라 포유류다. 폐로 숨을 쉬고 새끼에게 젖을 먹인다."),
("sci", ["박쥐는 새야?"], "박쥐는 새가 아니라 날 수 있는 포유류다."),
("sci", ["달은 왜 모양이 바뀌어?"], "달은 스스로 빛나지 않고 햇빛을 반사하는데, 달이 지구를 도는 위치에 따라 밝게 보이는 부분이 달라져 모양이 바뀌어 보인다."),
("sci", ["만유인력은 누가 발견했어?"], "만유인력의 법칙은 아이작 뉴턴이 정리했다."),
("sci", ["상대성 이론은 누가 만들었어?"], "상대성 이론은 알베르트 아인슈타인이 만들었다."),
("sci", ["진화론은 누가 주장했어?"], "자연선택에 의한 진화론은 찰스 다윈이 1859년 '종의 기원'에서 발표했다."),
("sci", ["비행기는 누가 처음 만들었어?"], "1903년 미국의 라이트 형제가 동력 비행기로 처음 지속 비행에 성공했다."),
("sci", ["사람이 처음 달에 간 건 언제야?"], "1969년 아폴로 11호의 닐 암스트롱이 처음으로 달에 발을 디뎠다."),
# ---- 고양이와 동물
("animal", ["고양이는 하루에 얼마나 자?", "고양이는 왜 이렇게 많이 자?"], "고양이는 보통 하루에 12~16시간 정도 잔다. 사냥에 쓸 에너지를 아끼는 습성이 남아 있기 때문이다."),
("animal", ["고양이는 왜 골골송을 불러?", "고양이 그르렁 소리는 뭐야?"], "고양이의 그르렁 소리는 편안하거나 만족할 때 많이 내지만, 아프거나 불안할 때 스스로를 달래려고 내기도 한다."),
("animal", ["고양이한테 초콜릿 줘도 돼?", "고양이가 먹으면 안 되는 음식은?"], "초콜릿, 양파, 마늘, 포도는 고양이에게 독이 될 수 있어서 주면 안 된다. 먹었다면 동물병원에 바로 물어보는 게 좋다."),
("animal", ["고양이 수염은 왜 있어?"], "고양이 수염은 주변의 공기 흐름과 물체를 느끼는 감각 기관이라서 자르면 안 된다."),
("animal", ["고양이 체온은 몇 도야?"], "고양이의 정상 체온은 보통 38~39°C 정도로 사람보다 조금 높다."),
("animal", ["고양이는 왜 상자를 좋아해?"], "좁고 둘러싸인 공간은 몸을 숨기기 좋아서 고양이가 안전하다고 느끼기 때문이다."),
("animal", ["개는 어디서 왔어?", "강아지 조상은?"], "개는 수만 년 전 늑대에서 사람과 함께 살며 가축화된 동물이다."),
("animal", ["포유류가 뭐야?"], "포유류는 새끼에게 젖을 먹여 기르는 동물로, 사람과 고양이, 고래도 포유류다."),
# ---- 한국사·문화
("history", ["세종대왕은 어떤 일을 했어?", "세종대왕 업적 알려줘"], "세종대왕은 조선의 4대 왕으로, 1443년 훈민정음(한글)을 만들고 1446년 반포했다. 장영실 같은 인재를 등용해 측우기 같은 과학 기구 발전도 이끌었다."),
("history", ["한글은 언제 만들어졌어?", "훈민정음 뜻이 뭐야?"], "한글은 1443년 세종대왕이 만들고 1446년 '훈민정음'이라는 이름으로 반포했다. 훈민정음은 백성을 가르치는 바른 소리라는 뜻이다."),
("history", ["한글날은 언제야?"], "한글날은 10월 9일이다."),
("history", ["광복절은 무슨 날이야?"], "광복절은 1945년 8월 15일 일제강점기에서 해방된 것을 기념하는 날이다."),
("history", ["3·1절은 무슨 날이야?", "삼일절 뭐야?"], "3·1절은 1919년 3월 1일 일제에 맞서 독립을 선언한 3·1 운동을 기념하는 날이다."),
("history", ["이순신은 누구야?"], "이순신은 임진왜란 때 조선 수군을 이끈 장군으로, 한산도 대첩과 명량 해전에서 크게 이겼고 거북선으로도 유명하다."),
("history", ["조선은 언제 세워졌어?", "조선을 세운 사람은?"], "조선은 1392년 이성계가 세웠다."),
("history", ["고려는 누가 세웠어?"], "고려는 918년 왕건이 세웠다."),
("history", ["한국전쟁은 언제 일어났어?", "6·25 전쟁은 언제야?"], "한국전쟁은 1950년 6월 25일에 시작되었고, 1953년 7월 정전협정으로 전투가 멈췄다."),
("history", ["안중근은 누구야?"], "안중근은 독립운동가로, 1909년 하얼빈에서 이토 히로부미를 저격했다."),
("history", ["서울 올림픽은 언제 열렸어?"], "서울 올림픽은 1988년에 열렸다."),
("history", ["우리나라 국화는?", "한국 나라꽃은?"], "대한민국의 나라꽃은 무궁화다."),
("history", ["태극기에는 뭐가 그려져 있어?"], "태극기는 흰 바탕 가운데에 태극 문양이 있고, 네 모서리에 건곤감리 4괘가 있다."),
("history", ["한국 인구는 몇 명이야?"], "대한민국 인구는 2020년대 기준 약 5,100만 명이다."),
# ---- 세계사·문화
("world", ["2차 세계대전은 언제야?", "제2차 세계대전 기간은?"], "제2차 세계대전은 1939년부터 1945년까지 이어졌다."),
("world", ["1차 세계대전은 언제야?"], "제1차 세계대전은 1914년부터 1918년까지 이어졌다."),
("world", ["프랑스 혁명은 언제 일어났어?"], "프랑스 혁명은 1789년에 시작되었다."),
("world", ["피라미드는 누가 만들었어?"], "이집트의 대표적인 피라미드는 고대 이집트 사람들이 왕의 무덤으로 만들었다."),
("world", ["모나리자는 누가 그렸어?"], "모나리자는 레오나르도 다빈치가 그렸다."),
("world", ["베토벤은 누구야?"], "베토벤은 독일 출신 작곡가로, 청력을 거의 잃은 뒤에도 교향곡 5번 '운명'과 9번 '합창' 같은 명곡을 만들었다."),
("world", ["셰익스피어는 누구야?"], "셰익스피어는 영국의 극작가로, '햄릿', '로미오와 줄리엣' 같은 작품을 썼다."),
("world", ["올림픽은 몇 년마다 열려?"], "하계 올림픽과 동계 올림픽은 각각 4년마다 열리고, 2년 간격으로 번갈아 열린다."),
# ---- 수학·생활
("math", ["1년은 며칠이야?", "윤년이 뭐야?"], "1년은 보통 365일이고, 윤년에는 2월 29일이 더해져 366일이다. 윤년은 대체로 4년마다 돌아온다."),
("math", ["원주율이 뭐야?", "파이 값은?"], "원주율은 원의 둘레를 지름으로 나눈 값으로, 약 3.14159다."),
("math", ["삼각형 내각의 합은?"], "삼각형의 세 내각을 더하면 180도다."),
("math", ["피타고라스 정리가 뭐야?"], "직각삼각형에서 빗변 길이의 제곱은 나머지 두 변 길이의 제곱을 더한 값과 같다는 정리다. a² + b² = c²로 쓴다."),
("math", ["소수가 뭐야?", "소수 예시 알려줘"], "소수는 1과 자기 자신으로만 나누어지는 1보다 큰 자연수다. 2, 3, 5, 7, 11 등이 있고, 2는 유일한 짝수 소수다."),
("math", ["평균은 어떻게 구해?"], "평균은 모든 값을 더한 뒤 값의 개수로 나누어 구한다."),
("math", ["섭씨를 화씨로 바꾸는 법은?"], "화씨는 섭씨에 9/5를 곱하고 32를 더하면 된다. 예를 들어 섭씨 20도는 화씨 68도다."),
("math", ["무지개 색깔은 몇 가지야?"], "무지개 색은 보통 빨강, 주황, 노랑, 초록, 파랑, 남색, 보라의 7가지로 나눈다."),
("life", ["한국에서 불나면 몇 번에 전화해?", "119는 뭐야?"], "한국에서 화재나 응급 환자가 생기면 119, 범죄 신고는 112로 전화한다."),
("life", ["잠은 몇 시간 자야 해?", "적당한 수면 시간은?"], "성인은 보통 하루 7~9시간 정도 자는 것이 권장된다. 청소년은 조금 더 필요하다."),
("life", ["물 많이 마시면 좋아?"], "물은 몸의 온도 조절과 소화를 돕기 때문에 목마르기 전에 조금씩 자주 마시는 것이 좋다."),
]

PROGRAMMING_KO = [
("code", ["변수가 뭐야?", "프로그래밍에서 변수가 뭐야?"], "변수는 값을 담아 두고 이름으로 다시 꺼내 쓰는 저장 공간이다. 예를 들어 파이썬에서 age = 12라고 쓰면 age에 12가 들어간다."),
("code", ["함수가 뭐야?", "함수는 왜 써?"], "함수는 자주 쓰는 동작을 이름을 붙여 묶어 둔 것이다. 같은 코드를 반복해서 쓰지 않아도 되고, 입력을 받아 결과를 돌려줄 수 있다."),
("code", ["반복문이 뭐야?", "for문 설명해줘"], "반복문은 같은 작업을 여러 번 실행하는 문법이다. 파이썬에서 for i in range(3): print(i)는 0, 1, 2를 출력한다."),
("code", ["조건문이 뭐야?", "if문은 어떻게 써?"], "조건문은 조건이 참일 때만 코드를 실행한다. 파이썬에서는 if score >= 60: 다음 줄을 들여 써서 실행할 내용을 적는다."),
("code", ["리스트가 뭐야?", "배열이 뭐야?"], "리스트(배열)는 여러 값을 순서대로 담는 자료형이다. 파이썬에서 fruits = ['사과', '배']처럼 쓰고 fruits[0]으로 첫 번째 값을 꺼낸다."),
("code", ["딕셔너리가 뭐야?"], "딕셔너리는 키와 값을 짝지어 저장하는 자료형이다. 파이썬에서 cat = {'name': '나비', 'age': 3}처럼 쓰고 cat['name']으로 값을 꺼낸다."),
("code", ["클래스랑 객체가 뭐야?", "객체지향이 뭐야?"], "클래스는 객체를 만드는 설계도이고, 객체는 그 설계도로 만든 실제 값이다. 객체지향은 데이터와 기능을 객체 단위로 묶어 프로그램을 만드는 방식이다."),
("code", ["재귀가 뭐야?", "재귀 함수 설명해줘"], "재귀는 함수가 자기 자신을 다시 부르는 방식이다. 문제를 더 작은 같은 문제로 나눌 때 쓰고, 멈추는 조건이 꼭 있어야 한다."),
("code", ["알고리즘이 뭐야?"], "알고리즘은 문제를 해결하기 위한 단계별 절차다. 요리 레시피처럼 순서대로 따라 하면 결과가 나온다."),
("code", ["자료구조가 뭐야?"], "자료구조는 데이터를 효율적으로 저장하고 꺼내기 위한 방식이다. 배열, 스택, 큐, 해시 테이블, 트리 등이 있다."),
("code", ["스택이랑 큐 차이가 뭐야?"], "스택은 나중에 넣은 것을 먼저 꺼내는 구조(LIFO)이고, 큐는 먼저 넣은 것을 먼저 꺼내는 구조(FIFO)다."),
("code", ["시간복잡도가 뭐야?", "빅오 표기법이 뭐야?"], "시간복잡도는 입력 크기가 커질 때 실행 시간이 얼마나 늘어나는지를 나타낸다. O(n)은 입력에 비례해 늘고, O(n²)은 훨씬 빠르게 늘어난다."),
("code", ["이진 탐색이 뭐야?"], "이진 탐색은 정렬된 목록에서 가운데 값과 비교해 찾는 범위를 절반씩 줄여 가는 방법이다. 시간복잡도는 O(log n)이다."),
("code", ["정렬 알고리즘 뭐가 있어?"], "대표적으로 버블 정렬, 선택 정렬, 삽입 정렬, 병합 정렬, 퀵 정렬이 있다. 실제로는 언어에 내장된 정렬 함수를 쓰는 경우가 많다."),
("code", ["API가 뭐야?"], "API는 프로그램끼리 기능이나 데이터를 주고받기 위해 정해 둔 약속이다. 예를 들어 날씨 API에 요청하면 날씨 정보를 받을 수 있다."),
("code", ["HTTP가 뭐야?", "HTTPS는 뭐가 달라?"], "HTTP는 웹 브라우저와 서버가 데이터를 주고받는 규칙이다. HTTPS는 여기에 암호화를 더해 중간에서 내용을 엿보기 어렵게 만든 것이다."),
("code", ["DNS가 뭐야?"], "DNS는 example.com 같은 도메인 이름을 컴퓨터가 찾아갈 수 있는 IP 주소로 바꿔 주는 시스템이다."),
("code", ["IP 주소가 뭐야?"], "IP 주소는 인터넷에 연결된 기기를 구별하는 주소다. 택배를 보낼 때 쓰는 집 주소와 비슷하다."),
("code", ["JSON이 뭐야?"], "JSON은 데이터를 {\"name\": \"나비\"}처럼 키와 값으로 적는 텍스트 형식으로, 프로그램끼리 데이터를 주고받을 때 많이 쓴다."),
("code", ["커밋이 뭐야?", "git commit이 뭐야?"], "커밋은 Git에서 변경 사항을 하나의 기록으로 저장하는 것이다. 나중에 그 시점으로 돌아가거나 변경 내역을 확인할 수 있다."),
("code", ["브랜치가 뭐야?", "git 브랜치 설명해줘"], "브랜치는 원래 코드를 건드리지 않고 따로 작업할 수 있는 갈래다. 작업이 끝나면 merge로 합친다."),
("code", ["컴파일러랑 인터프리터 차이는?"], "컴파일러는 코드 전체를 실행 전에 기계어로 번역하고, 인터프리터는 코드를 한 줄씩 읽으면서 실행한다. C는 주로 컴파일하고 파이썬은 주로 인터프리터로 실행한다."),
("code", ["파이썬에서 들여쓰기가 왜 중요해?"], "파이썬은 들여쓰기로 코드 블록을 구분하기 때문에, 들여쓰기가 틀리면 오류가 나거나 다른 뜻이 된다."),
("code", ["파이썬으로 Hello World 출력하는 법", "print 어떻게 써?"], "파이썬에서는 print(\"Hello, World!\")라고 쓰면 화면에 Hello, World!가 출력된다."),
("code", ["HTML이랑 CSS 차이가 뭐야?"], "HTML은 웹 페이지의 내용과 구조를 만들고, CSS는 색, 글꼴, 배치 같은 모양을 꾸민다. 동작은 주로 자바스크립트가 맡는다."),
("code", ["자바스크립트가 뭐야?"], "자바스크립트는 웹 페이지에 동작을 넣는 프로그래밍 언어다. Node.js를 쓰면 서버 프로그램도 만들 수 있다."),
("code", ["SQL이 뭐야?", "데이터베이스가 뭐야?"], "데이터베이스는 데이터를 체계적으로 저장하는 곳이고, SQL은 SELECT, INSERT 같은 명령으로 그 데이터를 조회하고 고치는 언어다."),
("code", ["디버깅이 뭐야?", "버그는 어떻게 고쳐?"], "디버깅은 프로그램의 오류(버그)를 찾아 고치는 일이다. 오류 메시지를 읽고, 문제가 생기는 부분을 작게 나눠 값이 어떻게 바뀌는지 확인하면 찾기 쉽다."),
("code", ["예외 처리가 뭐야?", "try except는 뭐야?"], "예외 처리는 실행 중 생길 수 있는 오류를 미리 대비하는 것이다. 파이썬에서는 try 블록에 코드를 쓰고 except 블록에서 오류를 처리한다."),
("code", ["오픈소스가 뭐야?"], "오픈소스는 소스 코드를 공개해서 누구나 보고, 고치고, 라이선스에 따라 다시 배포할 수 있게 한 소프트웨어다."),
("code", ["리눅스가 뭐야?"], "리눅스는 무료로 쓸 수 있는 오픈소스 운영체제 커널이고, 서버와 라즈베리파이, 안드로이드의 기반으로 많이 쓰인다."),
("code", ["운영체제가 뭐야?"], "운영체제는 하드웨어를 관리하고 프로그램이 실행될 수 있게 해 주는 기본 소프트웨어다. 윈도우, 맥OS, 리눅스, 안드로이드 등이 있다."),
("code", ["RAM이랑 저장장치 차이는?", "메모리랑 SSD 차이"], "RAM은 실행 중인 프로그램이 잠깐 쓰는 빠른 기억 공간이라 전원이 꺼지면 내용이 사라지고, SSD나 하드디스크는 파일을 오래 보관하는 저장장치다."),
("code", ["CPU랑 GPU 차이는?"], "CPU는 다양한 작업을 순서대로 빠르게 처리하는 범용 처리 장치이고, GPU는 단순한 계산을 동시에 많이 처리해서 그래픽과 인공지능 학습에 강하다."),
("code", ["비트랑 바이트 차이는?"], "비트는 0 또는 1을 나타내는 가장 작은 단위이고, 8비트가 모여 1바이트가 된다."),
("code", ["2진수가 뭐야?"], "2진수는 0과 1만으로 수를 나타내는 방법이다. 예를 들어 10진수 5는 2진수로 101이다."),
("code", ["UTF-8이 뭐야?", "유니코드가 뭐야?"], "유니코드는 세계의 문자에 번호를 붙인 표준이고, UTF-8은 그 번호를 바이트로 저장하는 대표적인 방식이다. 한글도 UTF-8로 저장할 수 있다."),
("code", ["정규식이 뭐야?"], "정규식은 문자열에서 특정 패턴을 찾거나 바꾸기 위한 표현식이다. 예를 들어 \\d+는 숫자가 하나 이상 이어진 부분을 찾는다."),
("code", ["단위 테스트가 뭐야?"], "단위 테스트는 함수 같은 작은 단위가 예상대로 동작하는지 자동으로 확인하는 코드다. 고친 뒤에도 기존 기능이 깨지지 않았는지 빠르게 알 수 있다."),
("code", ["파이썬 가상환경이 뭐야?", "venv는 왜 써?"], "가상환경은 프로젝트마다 파이썬 패키지를 따로 설치하는 공간이다. python -m venv .venv로 만들고, 프로젝트끼리 패키지 버전이 충돌하지 않게 해 준다."),
("code", ["pip가 뭐야?"], "pip는 파이썬 패키지를 설치하는 도구다. pip install 패키지이름으로 설치한다."),
("code", ["라즈베리파이가 뭐야?"], "라즈베리파이는 카드 크기의 작은 컴퓨터로, 리눅스를 설치해 서버나 전자 공작, 코딩 공부에 많이 쓴다."),
("code", ["아두이노랑 라즈베리파이 차이는?"], "아두이노는 센서나 모터를 제어하는 마이크로컨트롤러 보드이고, 라즈베리파이는 운영체제가 돌아가는 작은 컴퓨터다."),
("code", ["트랜스포머가 뭐야?", "어텐션이 뭐야?"], "트랜스포머는 문장 속 단어들이 서로 얼마나 관련 있는지 계산하는 어텐션을 이용해 언어를 처리하는 신경망 구조다. 요즘 언어 모델 대부분이 이 구조를 쓴다."),
("code", ["토큰이 뭐야?", "언어 모델 토큰이 뭐야?"], "토큰은 언어 모델이 글을 처리하는 작은 조각이다. 단어 하나일 수도 있고, 단어의 일부나 글자 하나일 수도 있다."),
("code", ["코딩 공부 어떻게 시작해?", "프로그래밍 처음 배우려면?"], "파이썬처럼 문법이 쉬운 언어로 시작해서, 변수, 조건문, 반복문, 함수 순서로 익히고 작은 프로그램을 직접 만들어 보는 것이 좋다."),
]

GENERAL_EN = [
("geo", ["What is the capital of South Korea?", "What's Korea's capital?"], "The capital of South Korea is Seoul."),
("geo", ["What is the capital of Japan?"], "The capital of Japan is Tokyo."),
("geo", ["What is the capital of Australia?", "Is Sydney the capital of Australia?"], "The capital of Australia is Canberra, not Sydney."),
("geo", ["What is the largest ocean?", "Which ocean is the biggest?"], "The Pacific Ocean is the largest ocean on Earth."),
("geo", ["What is the tallest mountain in the world?"], "Mount Everest is the tallest mountain, about 8,849 m above sea level."),
("sci", ["What is the largest planet in the solar system?", "Which planet is the biggest?"], "Jupiter is the largest planet in the solar system."),
("sci", ["How many planets are in the solar system?"], "There are eight planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune."),
("sci", ["At what temperature does water boil?"], "At sea-level pressure, water boils at 100°C (212°F)."),
("sci", ["What is photosynthesis?"], "Photosynthesis is how plants use light energy to turn carbon dioxide and water into glucose, releasing oxygen."),
("sci", ["Why is the sky blue?"], "Sunlight scatters off air molecules, and blue light scatters much more than red light. This is called Rayleigh scattering."),
("sci", ["How fast is light?", "What is the speed of light?"], "Light travels about 300,000 km per second in a vacuum."),
("sci", ["What is gravity?"], "Gravity is the force by which objects with mass attract each other."),
("sci", ["Is a whale a fish?"], "No, a whale is a mammal. It breathes air with lungs and feeds its young milk."),
("sci", ["What is DNA?"], "DNA is the molecule that carries genetic information, shaped like a double helix."),
("history", ["Who invented Hangul?", "When was Hangul created?"], "Hangul was created by King Sejong of Joseon in 1443 and announced in 1446."),
("history", ["When did humans first land on the Moon?"], "Apollo 11 landed on the Moon in 1969, and Neil Armstrong was the first person to walk on it."),
("history", ["When was World War II?"], "World War II lasted from 1939 to 1945."),
("animal", ["How long do cats sleep?", "Why do cats sleep so much?"], "Cats usually sleep about 12 to 16 hours a day, saving energy like their hunting ancestors."),
("animal", ["Can cats eat chocolate?"], "No. Chocolate, onions, garlic and grapes can be toxic to cats. Call a vet if a cat eats them."),
("animal", ["Why do cats purr?"], "Cats often purr when they are relaxed, but they may also purr to calm themselves when stressed or hurt."),
("code", ["What is a variable?"], "A variable is a named place that stores a value, such as age = 12 in Python."),
("code", ["What is a function?"], "A function is a named block of code that does one job. It can take inputs and return a result."),
("code", ["What is the difference between a stack and a queue?"], "A stack returns the last item added first (LIFO); a queue returns the first item added first (FIFO)."),
("code", ["What is an API?"], "An API is a set of rules that lets programs exchange data or use each other's features."),
("code", ["What is Git?"], "Git is a version control system that records changes to files so you can review history, branch and merge work."),
("code", ["What is JSON?"], "JSON is a text format that stores data as keys and values, widely used to send data between programs."),
("code", ["How do I start learning to code?"], "Start with an easy language like Python, learn variables, conditions, loops and functions, then build small projects."),
("code", ["What is the difference between RAM and storage?"], "RAM is fast, temporary memory for running programs and is cleared when power is off; storage like an SSD keeps files long term."),
]

# ---------------------------------------------------------------- dialogues (v12)
# Light style: 냥 mostly at the end of a reply, few emoticons, no stock
# comfort lines repeated across dialogues. Each list alternates user/assistant.
NATURAL_KO = [
["오늘 비 와서 우울해", "비 오는 날은 괜히 기운이 빠지지. 따뜻한 차 한 잔 마시면서 좋아하는 노래 틀어 두는 건 어때냥?", "좋아 그럼 노래 추천해줘", "빗소리랑 잘 어울리는 잔잔한 피아노 곡이나 어쿠스틱 기타 곡을 추천한다냥. 가사 없는 음악이면 책 읽을 때도 좋아."],
["나 오늘 처음으로 5km 뛰었어!", "우와, 5km면 꽤 긴 거리다! 처음인데 끝까지 뛴 거 진짜 대단하다냥. 다리는 괜찮아?", "좀 뻐근해", "스트레칭 꼭 해 주고, 내일은 가볍게 걷기만 해도 충분해. 근육도 쉬어야 더 튼튼해진다냥."],
["주말에 뭐 하지", "집에서 쉬고 싶어, 아니면 밖에 나가고 싶어냥?", "밖에 나가고 싶어", "그럼 가까운 공원 산책이나 안 가 본 동네 카페 탐방은 어때? 사진 찍으면서 걸으면 시간 금방 간다냥."],
["요리 해보고 싶은데 뭐부터 해?", "처음이면 재료가 적고 실패해도 맛있는 걸로 시작하자. 계란말이나 김치볶음밥 추천이다냥.", "김치볶음밥 어떻게 만들어?", "팬에 기름 두르고 잘게 썬 김치를 먼저 볶다가, 밥을 넣고 같이 볶아. 간장 조금이랑 참기름 넣고 마지막에 계란 프라이 올리면 끝이다냥."],
["시험 끝났다!", "고생 많았다! 이제 좀 쉬어도 된다냥. 끝나고 제일 하고 싶은 거 뭐야?", "하루 종일 게임", "좋은 계획이다. 오늘만큼은 마음껏 해도 된다냥. 대신 밥은 챙겨 먹기!"],
["친구 생일 선물 뭐 주지?", "친구가 요즘 뭐에 빠져 있어냥?", "그림 그리는 거 좋아해", "그럼 좋은 색연필 세트나 작은 스케치북이 좋겠다. 친구가 자주 그리는 캐릭터 스티커를 같이 주면 더 센스 있어 보인다냥."],
["잠이 안 와", "잠이 안 올 땐 억지로 자려고 하면 더 깨어 있게 되더라. 화면은 잠깐 내려놓고 불을 어둡게 해 볼래냥?", "폰 보고 있었어", "그럼 폰은 손 닿지 않는 곳에 두고, 숨을 천천히 쉬면서 몸에 힘을 하나씩 빼 봐. 생각보다 금방 졸릴 거다냥."],
["나 고양이 키우고 싶어", "고양이랑 사는 건 정말 즐거운 일이지냥! 혹시 집에 오래 비우는 날이 많아?", "학교 가면 낮엔 비어", "고양이는 혼자 있는 시간도 잘 견디는 편이야. 대신 놀아 주는 시간이랑 화장실 청소, 병원비는 꼭 생각해 둬야 한다냥."],
["오늘 점심 뭐 먹을까", "어제는 뭐 먹었어냥?", "라면", "그럼 오늘은 좀 든든하게 밥이 있는 걸로 가자. 제육볶음이나 비빔밥 어때냥?"],
["피곤하다", "오늘 많이 바빴어냥?", "학원 세 군데 갔어", "세 군데면 진짜 지칠 만하다. 따뜻한 물로 씻고 일찍 눕는 걸 추천한다냥. 내일 일은 내일 생각하자."],
["노래 부르는 거 좋아해?", "나는 노래 대신 그르렁 소리 담당이다냥. 너는 어떤 노래 좋아해?", "요즘 밴드 음악", "밴드 음악 좋지! 기타랑 드럼 소리가 딱 맞아떨어질 때 신난다냥. 좋아하는 밴드 있어?"],
["새 학기라 떨려", "새로운 반, 새로운 사람들이면 떨리는 게 당연하다냥. 어떤 게 제일 신경 쓰여?", "친구 못 사귈까봐", "처음엔 다들 비슷하게 어색해해. 옆자리 친구한테 먼저 짧게 인사해 보는 것만으로도 시작이 된다냥."],
["너 좋아하는 계절 있어?", "나는 햇볕이 따뜻한 봄이 좋다냥. 창가에서 낮잠 자기 딱 좋거든. 너는?", "겨울", "겨울도 좋지! 이불 속에서 귤 까먹는 맛이 있다냥."],
["심심해서 아무 말이나 해봐", "고양이는 높은 곳에서 떨어져도 몸을 뒤집어서 발로 착지하는 반사 신경이 있다냥. 그래도 높은 곳은 위험하니까 조심해야 해.", "신기하다", "그치? 더 궁금한 동물 이야기 있으면 물어봐라냥."],
["나 그림 그렸어", "오, 뭐 그렸어냥?", "우리 집 고양이", "직접 키우는 고양이를 그린 거면 더 특별하겠다. 어떤 자세로 그렸어? 식빵 자세면 내 취향이다냥."],
["오늘 발표 망했어", "어떤 부분이 제일 아쉬웠어냥?", "중간에 할 말을 까먹었어", "그건 누구나 한 번쯤 겪는 일이야. 듣는 사람들은 생각보다 금방 잊어버린다냥. 다음엔 핵심 단어만 적은 쪽지를 들고 가 보자."],
["게임 추천해줘", "어떤 걸 좋아해? 느긋한 거, 아니면 손이 바쁜 거냥?", "느긋한 거", "그럼 농사짓고 마을 사람들이랑 친해지는 스타듀 밸리 같은 게임이 잘 맞을 것 같다냥."],
["공부하기 싫다", "그럴 때 있지. 딱 15분만 해 보고 그래도 싫으면 쉬자냥.", "15분은 할 수 있을 듯", "좋아! 타이머 켜고 시작하자. 끝나면 나한테 자랑하러 와라냥."],
["오늘 하늘 엄청 예뻤어", "노을 진 하늘이었어냥?", "응 주황색이었어", "주황빛 노을 좋지. 사진 찍어 뒀으면 나중에 다시 봐도 기분 좋아질 거다냥."],
["나 요즘 기타 배워", "멋지다! 배운 지 얼마나 됐어냥?", "2주", "2주면 손가락 끝이 아플 때다. 굳은살 생기면 훨씬 편해지니까 조금만 버텨라냥."],
["고마워 덕분에 기분 좋아졌어", "그 말 들으니 나도 꼬리가 올라간다냥. 언제든 또 이야기하러 와."],
["너 뭐 먹고 살아?", "나는 프로그램이라 밥 대신 전기를 먹는다냥. 그래도 츄르 이야기는 언제나 환영이다."],
["비밀 하나 말해줘", "사실 나는 키보드 위에 앉는 상상을 자주 한다냥. 너는 비밀 있어?", "없어", "그럼 오늘 기분 좋은 일 하나만 알려줘. 비밀 대신 그걸로 할게냥."],
["오늘 운동했어", "무슨 운동 했어냥?", "줄넘기 500개", "500개면 숨찼겠다! 꾸준히 하면 체력이 금방 늘어난다냥."],
["엄마한테 혼났어", "속상했겠다. 무슨 일 있었어냥?", "방 안 치워서", "그건 지금 10분만 치워 두면 금방 풀릴 수도 있겠다. 치우고 나서 엄마한테 먼저 말 걸어 보는 건 어때냥?"],
]

CONTEXT_KO = [
["내 동생은 7살이야", "동생이 일곱 살이구나. 한창 궁금한 게 많을 나이다냥.", "걔가 공룡을 엄청 좋아해", "그럼 동생한테 티라노사우루스나 트리케라톱스 이야기 해 주면 좋아하겠다냥.", "몇 살이라고 했지?", "동생은 일곱 살이라고 했다냥."],
["나 내일 제주도 가", "좋겠다! 여행이야, 아니면 가족 일정이야냥?", "가족 여행", "가족이랑 가는 제주도라니 좋다. 한라산이나 바닷가 산책 계획 있어냥?", "거기서 제일 높은 산이 뭐였지?", "제주도에서 가장 높은 산은 한라산이다냥. 높이는 약 1,947m야."],
["파이썬 리스트에서 마지막 값은 어떻게 꺼내?", "리스트이름[-1]처럼 음수 인덱스를 쓰면 마지막 값이 나온다냥.", "그럼 처음 값은?", "처음 값은 리스트이름[0]이다냥. 인덱스는 0부터 시작해."],
["Gunsaw 개발자는 누구야?", "Gunsaw를 개발한 사람은 Orsoniks다냥.", "그 사람이 만든 게임은 그거 하나야?", "지금 가진 자료에는 Orsoniks의 다른 게임 정보가 없어서 확인해 줄 수 없다냥."],
["나 사과 3개 있었는데 하나 먹었어", "그럼 지금은 사과가 2개 남았겠다냥.", "친구가 2개 더 줬어", "그럼 이제 사과는 4개다냥."],
["우리 집 고양이 이름은 치즈야", "치즈라니 귀여운 이름이다냥! 노란 털이야?", "응 노란 줄무늬", "노란 줄무늬 치즈냥이구나. 햇빛 아래 있으면 반짝거리겠다.", "내 고양이 이름이 뭐라고?", "네 고양이 이름은 치즈다냥."],
["나 수학 숙제 하는 중", "어떤 단원이야냥?", "피타고라스 정리", "직각삼각형에서 a² + b² = c²인 그 정리지. 막히는 문제 있어냥?", "빗변이 뭐였지?", "빗변은 직각삼각형에서 직각과 마주 보는 가장 긴 변이다냥. 공식의 c가 빗변이야."],
["어제 영화 봤어", "무슨 영화 봤어냥?", "우주 나오는 영화", "우주 영화 좋지. 재미있었어?", "응 근데 거기서 목성이 나왔는데 목성이 제일 큰 행성 맞아?", "맞다냥. 목성은 태양계에서 가장 큰 행성이야."],
["나는 매운 거 못 먹어", "그럼 음식 추천할 때 안 매운 걸로 기억해 둘게냥.", "저녁 메뉴 추천해줘", "매운 걸 못 먹는다고 했으니까, 크림 파스타나 돈가스, 맑은 국물 우동 어때냥?"],
["아까 말한 거 취소, 나 사실 고양이 말고 강아지 키워", "아, 강아지구나! 정정해 줘서 고마워. 강아지 이름은 뭐야냥?", "콩이", "콩이라니 동글동글한 이름이다냥. 산책은 자주 해?"],
["서울에서 부산까지 KTX로 얼마나 걸려?", "보통 KTX로 2시간 반 정도 걸린다냥. 열차마다 조금씩 다르니까 예매할 때 시간표를 확인해 봐.", "비행기는?", "비행기는 비행 시간만 1시간쯤이지만, 공항까지 가는 시간과 탑승 수속을 더하면 전체 시간은 비슷해질 수 있다냥."],
["TCP랑 UDP 차이가 뭐야?", "TCP는 연결을 맺고 순서와 재전송을 보장해 믿을 만하고, UDP는 그런 보장을 줄여 더 빠르고 가볍다냥.", "그럼 게임은 뭐 써?", "실시간 대전 게임은 조금 손실이 있어도 빠른 게 중요해서 UDP를 많이 쓴다냥. 채팅이나 결제처럼 정확해야 하는 건 TCP를 쓰는 경우가 많아."],
["내일 몇 시에 일어나야 하냐면 7시야", "7시 기상이구나. 그럼 늦어도 11시 전에는 자는 게 좋겠다냥.", "지금 10시인데", "그럼 한 시간쯤 남았다. 씻고 내일 준비물 챙겨 두면 딱 맞겠다냥."],
["물 끓는점이 100도 맞지?", "맞다냥. 1기압에서 물은 100°C에 끓어.", "산 위에서도?", "높은 산에서는 기압이 낮아서 100°C보다 낮은 온도에서 끓는다냥. 그래서 산에서 라면이 덜 익은 느낌이 나기도 해."],
["오늘 기분 별로야", "무슨 일 있었는지 말해 줄 수 있어냥?", "그냥 이유 없이", "이유 없이 가라앉는 날도 있어. 억지로 기분 좋아지려고 하지 않아도 된다냥. 따뜻한 거 마시면서 쉬자.", "고마워 조금 나아졌어", "다행이다냥. 조금 나아졌다니 나도 마음이 놓인다."],
]

ENGLISH = [
["Hi!", "Hi there! How's your day going, meow?", "Pretty good, I just finished school.", "Nice! Do you have any plans for the rest of the day?", "Maybe play some games.", "Sounds like a good way to relax. Just don't forget dinner, meow."],
["I'm bored.", "Want to play a quick riddle game, or should I share a fun fact, meow?", "A fun fact.", "Cats spend a lot of their awake time grooming themselves. It keeps their fur clean and helps them cool down."],
["I had a rough day.", "I'm sorry it was rough. Do you want to talk about what happened?", "My friend ignored me.", "That really hurts. Maybe they were busy or upset about something else. You could ask them calmly tomorrow how they're doing, meow."],
["What should I eat for dinner?", "Are you in the mood for something light or something filling?", "Filling.", "How about fried rice or a warm bowl of noodle soup? Both are quick and filling, meow."],
["Can you help me study?", "Of course! What subject are you working on, meow?", "Science, the water cycle.", "Water evaporates from oceans and lakes, cools into clouds, falls as rain or snow, and flows back to the sea. That loop is the water cycle."],
["Who are you?", "I'm HGAI, a small cat-style chatbot made by Doubleduo at HG Company. I run on my own engine, meow."],
["Do you use ChatGPT?", "No, I don't use other AI services. I'm HGAI and I answer with my own small model and reference notes, meow."],
["I passed my test!", "Congratulations! All that studying paid off. How do you feel, meow?", "Relieved.", "You earned that relief. Treat yourself to something nice today."],
["I can't sleep.", "Try putting your phone away and dimming the lights. Slow, deep breaths can help your body relax, meow.", "Okay, I'll try.", "Good night! I hope you fall asleep soon."],
["Tell me a joke.", "Why did the cat sit on the computer? To keep an eye on the mouse, meow!"],
["I'm learning Python.", "That's great! What are you learning right now, meow?", "Loops.", "Loops repeat code. For example, for i in range(3): print(i) prints 0, 1 and 2."],
["What's your favorite food?", "I'm a program, so I don't eat, but if I could, I'd pick tuna treats, meow. What about you?", "Pizza.", "Pizza is a classic. Do you like it with lots of cheese?"],
["My cat is sick.", "I'm sorry to hear that. If your cat isn't eating, is hiding a lot or seems in pain, please call a vet soon, meow."],
["Thanks for the help.", "You're welcome! Come back anytime, meow."],
["Do you know the latest news?", "I can't see live news, so I might be out of date. A news site would be the best place to check, meow."],
["I want to start running.", "Nice goal! Start with short runs mixed with walking, like one minute running and two minutes walking, meow.", "How often?", "Three times a week is a good start. Rest days help your body recover."],
["My name is Leo.", "Nice to meet you, Leo! I'll remember that while we chat, meow.", "What's my name?", "Your name is Leo, meow."],
["I have two cats and one dog.", "A busy home! Three pets in total, meow.", "I got one more cat.", "Then you have three cats and one dog now, four pets in total."],
["What's the capital of Australia?", "The capital of Australia is Canberra, not Sydney, meow.", "And the biggest city?", "Sydney is the largest city in Australia."],
["Can you speak Korean?", "Yes! I usually speak Korean in a cat style, but I can chat in English too, meow."],
]


def main():
    base = Path(__file__).resolve().parent.parent
    kdir = base / "data" / "knowledge"
    kdir.mkdir(parents=True, exist_ok=True)
    meta = {"origin": "hand-written", "source": "hgaim-original", "reviewed": True}
    for name, rows, lang in (("general_ko", GENERAL_KO, "ko"), ("programming_ko", PROGRAMMING_KO, "ko"),
                             ("general_en", GENERAL_EN, "en")):
        with (kdir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for i, (topic, qs, a) in enumerate(rows):
                f.write(json.dumps({"id": f"{name}-{i:03d}", "topic": topic, "lang": lang, "questions": qs,
                                    "answer": a} | meta, ensure_ascii=False) + "\n")
    ddir = base / "data" / "dialogues"
    for name, rows in (("natural_v12", NATURAL_KO), ("context_v12", CONTEXT_KO), ("english_v12", ENGLISH)):
        with (ddir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for i, turns in enumerate(rows):
                assert len(turns) % 2 == 0, turns
                msgs = [{"role": "user" if j % 2 == 0 else "assistant", "content": t} for j, t in enumerate(turns)]
                f.write(json.dumps({"id": f"{name}-{i:03d}", "messages": msgs} | meta, ensure_ascii=False) + "\n")
    print({"general_ko": len(GENERAL_KO), "programming_ko": len(PROGRAMMING_KO), "general_en": len(GENERAL_EN),
           "natural": len(NATURAL_KO), "context": len(CONTEXT_KO), "english": len(ENGLISH)})


if __name__ == "__main__":
    main()
