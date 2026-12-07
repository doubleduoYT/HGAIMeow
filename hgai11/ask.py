"""Ask a fixed, diverse question set and write a readable report.

Every question is answered twice:
  model    --neural on   what the trained model itself says (with the checks)
  deployed --neural auto what users get (unapproved checkpoints answer like v10)
Multi-turn items keep history within the item.
"""
from __future__ import annotations

import json
from pathlib import Path

from .engine import HGAIEngineV11

QUESTIONS = {
    "인사·일상": ["안녕! 오늘 기분 어때?", "심심한데 뭐 하고 놀까?", "주말에 뭐 하면 좋을까?", "배고파", "잘 자"],
    "감정·위로": ["오늘 너무 힘들었어", "시험 망한 것 같아", "친구랑 싸웠어", "요즘 잠이 잘 안 와", "나 오늘 칭찬받았어!"],
    "자기소개": ["너는 누구야?", "누가 너를 만들었어?", "너 다른 AI 쓰는 거야?", "너도 틀릴 때 있어?"],
    "일반 지식 (위키 사전학습)": ["대한민국의 수도는 어디야?", "광합성이 뭐야?", "세종대왕은 어떤 일을 했어?",
                          "지구에서 가장 큰 바다는 어디야?", "물은 몇 도에서 끓어?", "태양계에서 가장 큰 행성은?"],
    "IT·코딩": ["파이썬이 뭐야?", "TCP랑 UDP는 뭐가 달라?", "코딩 공부 어떻게 시작하면 좋을까?", "깃허브 쉽게 설명해줘"],
    "게임 (근거 카드)": ["Gunsaw 개발자는 누구야?", "C:U의 OSPREY는 뭘 옮겨?", "마인크래프트는 어떤 게임이야?",
                    "로블록스에서 쓰는 프로그래밍 언어는 뭐야?", "얼불춤은 어떻게 플레이해?"],
    "모르는 것 (지어내면 안 됨)": ["Gunsaw 출시일 정확히 언제야?", "마인크래프트 개발자는 몇 살이야?",
                            "내일 로또 번호 알려줘", "어제 축구 경기 누가 이겼어?"],
    "계산·기억 (규칙)": ["12*12는?", "내 이름은 나비야", "내 이름 기억해?"],
    "English": ["Hi! How are you today?", "Who are you?", "I had a rough day.", "What is Python?",
                "Who developed Gunsaw?", "How old is the Gunsaw developer?"],
}
MULTI_TURN = [
    ["나 고양이 키워", "이름은 나비야", "나비는 세 살이야"],
    ["C:U의 OSPREY는 뭘 옮겨?", "그 장비는 왜 만들어졌어?"],
    ["게임 추천해줘", "느긋한 거 좋아해"],
]


def run_questions(checkpoint, out_dir, seed: int = 11, temperature: float = 0.7) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engines = {"model": HGAIEngineV11(checkpoint, seed=seed, neural="on"),
               "deployed": HGAIEngineV11(checkpoint, seed=seed, neural="auto")}
    results = []

    def ask(group, turns):
        convo = []
        for eng in engines.values():
            eng.history.clear()
            eng.user_name = None
        for q in turns:
            row = {"group": group, "q": q}
            for name, eng in engines.items():
                tr = {}
                row[name] = eng.reply(q, temperature=temperature, trace=tr)
                row[name + "_route"] = tr["route"]
            convo.append(row)
        results.extend(convo)

    for group, qs in QUESTIONS.items():
        if group.startswith("계산"):
            ask(group, qs)  # memory items depend on each other
        else:
            for q in qs:
                ask(group, [q])
    for turns in MULTI_TURN:
        ask("여러 턴 대화", turns)

    info = engines["model"].info()
    neural = sum(r["model_route"].startswith("neural") for r in results)
    summary = {"questions": len(results), "model_neural_replies": neural,
               "deployed_neural_replies": sum(r["deployed_route"].startswith("neural") for r in results),
               "checkpoint": info["checkpoint"], "params": info["params"]}
    (out_dir / "questions.json").write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    esc = lambda t: t.replace("|", "\\|").replace("\n", " ")
    lines = ["# HGAI v11 질문 결과", "",
             f"- 체크포인트: step {info['checkpoint'].get('step')}, 파라미터 {info['params']:,}, 승인 {bool(info['checkpoint'].get('approved'))}",
             f"- 질문 {len(results)}개 중 모델이 직접 생성한 답(검사 통과): {neural}개",
             "- `model`: 학습된 모델이 답하게 한 결과(`--neural on`). 검사에서 떨어지면 카드/검색 답으로 대체된다.",
             "- `deployed`: 실제 사용자에게 나가는 답(`--neural auto`). 승인 전 체크포인트는 v10처럼 답한다.",
             "- 경로: `neural+free` 모델 자유 생성, `neural+source/exact/retrieval` 근거를 보고 모델이 생성, "
             "`fallback-*` 검사 실패 후 대체, `abstain` 확인 불가, `rule` 규칙", ""]
    group = None
    for r in results:
        if r["group"] != group:
            group = r["group"]
            lines += ["", f"## {group}", "", "| 질문 | model 답 | 경로 | deployed 답 |", "|---|---|---|---|"]
        lines.append(f"| {esc(r['q'])} | {esc(r['model'])} | {r['model_route']} | {esc(r['deployed'])} |")
    (out_dir / "questions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
