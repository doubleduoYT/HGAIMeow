"""Translation requests in the 8 languages: language names and request phrasings.

Shared by the Tatoeba converter (scripts/extra_sources.py), the generated
dialogues (hgai11/gen) and the FLORES-200 evaluation (hgai11/evalml.py).
"""
from __future__ import annotations



LANG_NAME = {  # name of language X as said in request language L
    "ko": {"ko": "한국어", "en": "영어", "ja": "일본어", "zh-Hans": "중국어", "zh-Hant": "중국어", "ru": "러시아어",
           "es": "스페인어", "pt": "포르투갈어"},
    "en": {"ko": "Korean", "en": "English", "ja": "Japanese", "zh-Hans": "Chinese", "zh-Hant": "Chinese",
           "ru": "Russian", "es": "Spanish", "pt": "Portuguese"},
    "ja": {"ko": "韓国語", "en": "英語", "ja": "日本語", "zh-Hans": "中国語", "zh-Hant": "中国語", "ru": "ロシア語",
           "es": "スペイン語", "pt": "ポルトガル語"},
    "zh-Hans": {"ko": "韩语", "en": "英语", "ja": "日语", "zh-Hans": "中文", "zh-Hant": "中文", "ru": "俄语",
                "es": "西班牙语", "pt": "葡萄牙语"},
    "zh-Hant": {"ko": "韓語", "en": "英語", "ja": "日語", "zh-Hans": "中文", "zh-Hant": "中文", "ru": "俄語",
                "es": "西班牙語", "pt": "葡萄牙語"},
    # Russian needs two cases: "на английский" (into) and "по-английски" (in)
    "ru": {"ko": ("корейский", "по-корейски"), "en": ("английский", "по-английски"), "ja": ("японский", "по-японски"),
           "zh-Hans": ("китайский", "по-китайски"), "zh-Hant": ("китайский", "по-китайски"),
           "ru": ("русский", "по-русски"), "es": ("испанский", "по-испански"), "pt": ("португальский", "по-португальски")},
    "es": {"ko": "coreano", "en": "inglés", "ja": "japonés", "zh-Hans": "chino", "zh-Hant": "chino", "ru": "ruso",
           "es": "español", "pt": "portugués"},
    "pt": {"ko": "coreano", "en": "inglês", "ja": "japonês", "zh-Hans": "chinês", "zh-Hant": "chinês", "ru": "russo",
           "es": "espanhol", "pt": "português"},
}

TRANSLATE_TEMPLATES = {
    "ko": ["'{s}'를 {T}로 번역해 줘.", "다음 문장을 {T}로 옮겨 줘: {s}", "{T}로 '{s}'는 어떻게 말해?", "'{s}' 이거 {T}로 뭐라고 해?"],
    "en": ["Translate into {T}: {s}", "How do you say \"{s}\" in {T}?", "What is \"{s}\" in {T}?",
           "Can you put this into {T}? {s}"],
    "ja": ["「{s}」を{T}に翻訳して。", "「{s}」は{T}で何と言いますか？", "次の文を{T}にしてください：{s}"],
    "zh-Hans": ["把“{s}”翻译成{T}。", "“{s}”用{T}怎么说？", "请把这句话翻成{T}：{s}"],
    "zh-Hant": ["把「{s}」翻譯成{T}。", "「{s}」用{T}怎麼說？", "請把這句話翻成{T}：{s}"],
    "ru": ["Переведи на {T0}: {s}", "Как сказать «{s}» {T1}?", "Переведи, пожалуйста, на {T0}: «{s}»"],
    "es": ["Traduce al {T}: {s}", "¿Cómo se dice «{s}» en {T}?", "¿Me traduces esto al {T}? {s}"],
    "pt": ["Traduza para o {T}: {s}", "Como se diz «{s}» em {T}?", "Pode traduzir isto para o {T}? {s}"],
}


CHINESE_NAMES = {
    "ko": ("중국어 간체", "중국어 번체"), "en": ("Simplified Chinese", "Traditional Chinese"),
    "ja": ("簡体字中国語", "繁体字中国語"), "zh-Hans": ("简体中文", "繁体中文"),
    "zh-Hant": ("簡體中文", "繁體中文"), "es": ("chino simplificado", "chino tradicional"),
    "pt": ("chinês simplificado", "chinês tradicional"),
    "ru": (("китайский (упрощённое письмо)", "по-китайски (упрощённое письмо)"),
           ("китайский (традиционное письмо)", "по-китайски (традиционное письмо)")),
}


def translate_request(src_text, req_lang, tgt, rng):
    tpl = rng.choice(TRANSLATE_TEMPLATES[req_lang])
    name = LANG_NAME[req_lang][tgt]
    if tgt.startswith("zh-"):
        name = CHINESE_NAMES[req_lang][int(tgt == "zh-Hant")]
    if req_lang == "ru":
        return tpl.format(s=src_text, T0=name[0], T1=name[1])
    return tpl.format(s=src_text, T=name)
