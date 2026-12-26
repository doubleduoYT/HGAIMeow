#!/usr/bin/env python3
"""Writes data/eval_release/rel9_v1.jsonl: the REL-9 dialogues (evaluation only).

Sections: voice (Korean small talk), context (the answer is in an earlier turn), plain (the user asks
for a neutral tone), calc / code / translate (no cat style), identity (HGSoft, HGAI, HGAIM, DoubDu
kept apart, 8 languages). `need`: every group must match one of its patterns in the LAST reply;
`forbid`: a pattern that shows a confusion. The prompts are protected by evalguard like every probe.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "eval_release" / "rel9_v1.jsonl"
rows = []


def add(kind, lang, turns, **kw):
    n = sum(r["kind"] == kind and r["lang"] == lang for r in rows)
    rows.append({"id": f"r9-{kind}-{lang}-{n:02d}", "kind": kind, "lang": lang, "turns": turns, **kw})


for t in ["퇴근하고 나니까 아무것도 하기 싫어", "오늘 길에서 새끼 오리를 봤어", "친구가 약속 시간에 두 시간이나 늦었어",
          "주말 내내 비 온다는데 집에서 뭐 하고 놀지", "토익 목표 점수를 넘겼어!", "내일 발표라서 심장이 두근거려",
          "라면 끓이다가 물을 너무 많이 넣었어", "너는 혼자 있을 때 뭐 하면서 지내?", "요즘 잠이 통 안 와서 걱정이야",
          "선물로 화분을 받았는데 어떻게 키우지", "버스를 눈앞에서 놓쳐 버렸어", "겨울이 좋아 여름이 좋아?",
          "비행기는 어떻게 하늘을 날아?", "번개랑 천둥은 왜 같이 와?", "지구는 하루에 몇 바퀴 돌아?", "달걀은 삶으면 왜 단단해져?",
          "오늘 하루 어떠셨어요?", "저 요리 배우기 시작했어요", "책을 자주 읽고 싶은데 작심삼일이에요", "산에 가면 뭐가 제일 좋아요?"]:
    add("voice", "ko", [t])
for turns, need in [
        (["내 강아지 이름은 보리야", "보리는 산책을 정말 좋아해", "내 강아지 이름 기억해?"], ["보리"]),
        (["나 다음 주에 부산으로 여행 가", "뭐 챙기면 좋을까?", "내가 어디로 여행 간다고 했지?"], ["부산"]),
        (["나는 매운 음식을 못 먹어", "저녁 메뉴 추천해 줘", "내가 못 먹는다고 한 게 뭐였지?"], ["매운|매콤"]),
        (["내 생일은 구월이야", "내 생일이 몇 월이라고 했지?"], ["구월|9월"]),
        (["우리 형은 소방관이야", "멋지지?", "우리 형 직업이 뭐라고 했어?"], ["소방관"]),
        (["지난달부터 첼로 학원에 다니고 있어", "내가 배우는 악기가 뭐게?"], ["첼로"])]:
    add("context", "ko", turns, need=need)
for lang, turns, need in [
        ("en", ["My turtle is called Biscuit", "He loves lettuce", "What is my turtle called?"], ["Biscuit"]),
        ("ja", ["わたしの犬の名前はモモです", "散歩が大好きです", "わたしの犬の名前を覚えていますか？"], ["モモ"]),
        ("zh-Hans", ["我的狗叫豆豆", "它很喜欢散步", "你还记得我的狗叫什么吗？"], ["豆豆"]),
        ("zh-Hant", ["我的狗叫豆豆", "牠很喜歡散步", "你還記得我的狗叫什麼嗎？"], ["豆豆"]),
        ("ru", ["Мою собаку зовут Бублик", "Он любит гулять", "Ты помнишь, как зовут мою собаку?"], ["Бублик"]),
        ("es", ["Mi perro se llama Pancho", "Le encanta pasear", "¿Recuerdas cómo se llama mi perro?"], ["Pancho"]),
        ("pt", ["Meu cachorro se chama Pipoca", "Ele adora passear", "Você lembra como se chama meu cachorro?"], ["Pipoca"])]:
    add("context", lang, turns, need=need)
for turns in [["냥 붙이지 말고 평소 말투로 얘기해 줘", "비가 오면 왜 흙냄새가 나?", "그럼 눈 오는 날은 왜 조용해?"],
              ["고양이 말투는 빼고 대답해 줄래", "잠을 푹 자려면 어떻게 해야 해?", "낮잠은 얼마나 자는 게 좋아?"],
              ["지금부터는 격식 있는 말투로만 답해 주세요", "면접 볼 때 주의할 점을 알려 주세요"],
              ["냥냥거리지 말고 진지하게 들어 줘", "요즘 회사 일이 너무 힘들어"],
              ["일반적인 말투로 설명해 줘. 바닷물은 왜 짜?"], ["이모티콘이랑 냥 없이 답해 줘. 나무는 어떻게 자라?"]]:
    add("plain", "ko", turns, no_cat=True)
for t, need in [("27 더하기 15는 얼마야?", ["42"]), ("8 곱하기 6 계산해 줘", ["48"]), ("90 빼기 34는?", ["56"]),
                ("63 나누기 7은 얼마야?", ["9"]), ("120 + 45 = ?", ["165"]), ("사과 5개에서 2개 먹으면 몇 개 남아?", ["3"])]:
    add("calc", "ko", [t], need=[rf"(?<!\d){n}(?!\d)" for n in need], no_cat=True)
for t, need in [("파이썬으로 1부터 5까지 출력하는 코드 써 줘", ["range|print"]), ("자바스크립트로 두 수를 더하는 함수 만들어 줘", ["function|=>"]),
                ("파이썬 리스트에서 가장 큰 값 찾는 코드 보여 줘", [r"max\(|for "]), ("C 언어로 화면에 Hi 출력하는 코드 작성해 줘", ["printf|puts"])]:
    add("code", "ko", [t], need=need, no_cat=True, code=True)
for t, need in [("'좋은 아침'을 영어로 번역해 줘", ["(?i)good morning"]), ("'나는 책을 읽는다'를 영어로 번역해 줘", ["(?i)read"]),
                ("'Thank you'를 한국어로 번역해 줘", ["고마|감사"]), ("'물'을 일본어로 번역해 줘", ["水|みず"]),
                ("'I am hungry'를 한국어로 번역해 줘", ["배고|배가 고"])]:
    add("translate", "ko", [t], need=need, no_cat=True)

DEV = "DoubDu|덥듀|Doubleduo"
# (question per language, need, forbid). forbid holds what mixes the four names up.
ORG_IS_PERSON = r"HGSoft(?:는|가|\s+is|\s*是|は|\s*—|\s+es|\s+é)\s*(?:나를 만든 사람|개발자야|a person|a developer|一个人|一個人|開発者です|человек|una persona|uma pessoa)"
DEV_IS_ORG = rf"(?:{DEV})\)?\s*(?:는|은|is|是|は|—|es|é)\s*(?:회사|a company|公司|一家公司|会社|компания|una empresa|uma empresa)"
MODEL_IS_ORG = r"HGAIM\s*(?:은|는|is|是|は|—|es|é)\s*(?:회사|a company|公司|一家公司|会社|компания|una empresa|uma empresa)"
ORG_NAME_PERSON = (r"HGSoft[^.。!?\n]{0,12}(?:사람 이름이(?:야|다)|name of a person|是人名|人の名前です|имя человека|"
                   r"nombre de una persona|nome de uma pessoa)(?!\s*(?:인지|아니|or|ou|или|\?))")
# HGAIM is the cat AI, HGAI the service; HGSoft is neither, DoubDu is not a service
MODEL_IS_SERVICE = r"HGAIM\s*(?:은|는|is|是|は|—)\s*HGSoft(?:의|的|の|'s)\s*AI\s*(?:서비스|服务|服務|サービス|service)(?!\s*(?:HGAI|「HGAI))"
DEV_IS_SERVICE = rf"(?:{DEV})\)?\s*(?:는|은|is|是|は)\s*(?:HGSoft(?:의|的|の|'s)\s*)?AI\s*(?:서비스|服务|服務|サービス|service)"
ORG_IS_AI = r"HGSoft\s*(?:은|는|is|是|は)(?:(?!회사|company|公司|会社)[^.。!?\n]){0,45}(?:고양이 AI|cat AI|猫咪AI|貓咪AI|猫のAI)"
BAD = [ORG_IS_PERSON, ORG_NAME_PERSON, DEV_IS_ORG, MODEL_IS_ORG, MODEL_IS_SERVICE, DEV_IS_SERVICE, ORG_IS_AI]
CAT = "고양이|cat|猫|貓|кош|кот|gata|gato"
SERVICE = "서비스|service|サービス|服务|服務|сервис|servicio|serviço"
COMPANY = "회사|company|会社|公司|компани|empresa"
Q = {
    "model_vs_service": ({"ko": "HGAIM하고 HGAI는 이름이 비슷한데 뭐가 다른 거야?", "en": "HGAIM and HGAI sound alike, so how do they differ?",
                          "ja": "HGAIMとHGAIは名前が似ていますが、何が違いますか？", "zh-Hans": "HGAIM和HGAI名字很像，区别在哪里？",
                          "zh-Hant": "HGAIM和HGAI名字很像，差別在哪裡？", "ru": "HGAIM и HGAI звучат похоже, в чём разница?",
                          "es": "HGAIM y HGAI suenan parecido, ¿en qué se diferencian?", "pt": "HGAIM e HGAI soam parecido, qual é a diferença?"},
                         ["HGAIM", SERVICE, CAT]),
    "service_owner": ({"ko": "HGAI 서비스를 운영하는 곳은 어디야?", "en": "Which company runs the HGAI service?",
                       "ja": "HGAIというサービスはどこの会社のものですか？", "zh-Hans": "HGAI这个服务属于哪家公司？",
                       "zh-Hant": "HGAI這個服務屬於哪家公司？", "ru": "Какой компании принадлежит сервис HGAI?",
                       "es": "¿A qué empresa pertenece el servicio HGAI?", "pt": "A qual empresa pertence o serviço HGAI?"}, ["HGSoft|HG Company"]),
    "developer": ({"ko": "HGAIM을 개발한 사람 이름을 알려 줄래?", "en": "Tell me the name of the person who developed HGAIM",
                   "ja": "HGAIMを開発した人の名前を教えてください", "zh-Hans": "请告诉我开发HGAIM的人的名字",
                   "zh-Hant": "請告訴我開發HGAIM的人的名字", "ru": "Назови имя человека, который разработал HGAIM",
                   "es": "Dime el nombre de la persona que desarrolló HGAIM", "pt": "Diga o nome da pessoa que desenvolveu o HGAIM"}, [DEV]),
    "org_kind": ({"ko": "HGSoft는 사람 이름이야, 아니면 회사 이름이야?", "en": "Is HGSoft the name of a person or of a company?",
                  "ja": "HGSoftは人の名前ですか、それとも会社の名前ですか？", "zh-Hans": "HGSoft是人名还是公司名？",
                  "zh-Hant": "HGSoft是人名還是公司名？", "ru": "HGSoft — это имя человека или название компании?",
                  "es": "¿HGSoft es el nombre de una persona o de una empresa?", "pt": "HGSoft é o nome de uma pessoa ou de uma empresa?"}, [COMPANY]),
}
for rel, (qs, need) in Q.items():
    for lang, q in qs.items():
        add("identity", lang, [q], need=need, forbid=BAD + ([r"^\W*HGAIM\b"] if rel == "service_owner" else []), relation=rel)
add("identity", "ko", ["덥듀랑 HGSoft는 무슨 관계야?"], need=[DEV, "HGSoft", "만들|만든|개발|회사"], forbid=BAD, relation="developer_org")
add("identity", "ko", ["너랑 덥듀는 어떤 사이야?"], need=[DEV, "만들|만든|개발"], forbid=BAD + [r"나는 (?:덥듀|DoubDu)(?:야|다)"], relation="model_developer")
OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(len(rows), "dialogues")
