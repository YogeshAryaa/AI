"""Unicode-safe tokenisation, stop-words and a tiny bilingual business glossary.

Python's \\w does not match Devanagari vowel signs, so we add the Devanagari block
explicitly. Never lower-case or translate Hinglish tokens destructively.
"""
from __future__ import annotations

import re
import unicodedata

TOKEN_RE = r"[\w\u0900-\u097F]+"
_WORD = re.compile(TOKEN_RE)
_MODEL = re.compile(r"\[[A-Z_]+\d*\]|[\w\u0900-\u097F]+(?:['’][\w]+)?|[^\w\s]")

SPECIAL_TOKENS = [
    "[PAD]", "[UNK]", "[BOS]", "[EOS]",
    "[LANG_EN]", "[LANG_HI]", "[LANG_HINGLISH]", "[LANG_OTHER]",
    "[TONE_FRIENDLY]", "[TONE_PROFESSIONAL]", "[TONE_CONCISE]",
    "[STATE_NEW]", "[STATE_FOLLOWUP]",
    "[TYPE_DIRECT]", "[TYPE_EXPLANATION]", "[TYPE_SUMMARY]", "[TYPE_COMPARISON]",
    "[CONTEXT]", "[QUERY]", "[ANSWER]",
] + [f"[E{i}]" for i in range(1, 7)] + [f"[V{i}]" for i in range(1, 7)]

EN_STOP = set("""a an the is are was were be been am of in on at to for from by with and or but as it its this that
these those what which who whom how when where why do does did show me tell give about please can could would should
will shall has have had than then there their they them he she we you your i my our us not no yes also any some into
over under between compare comparison difference vs versus display list summarize summarise summary explain describe
define definition much many more less most so if""".split())
HI_STOP = set("""का की के को से में मे पर और या है हैं था थी थे हो क्या कौन कब कहां कहाँ कैसे क्यों कितना कितनी कितने यह वह ये
वो इस उस इसे उसे तो भी ही नहीं एक दिखाओ बताओ बताइए दिखाइए तुलना कीजिए करो करें बारे अंतर सारांश""".split())
HG_STOP = set("""hai hain tha thi the ka ki ke ko se mein par aur ya kya kaun kab kahan kaise kyun kitna kitni kitne yeh woh ye
wo is us isse usse iska uska iski uski ise to toh bhi hi nahi nahin ek dikhao batao bataiye dikhaiye mujhe hum aap tum karo
kijiye baare tulna antar saar rahi raha rahe""".split())
STOPWORDS = EN_STOP | HI_STOP | HG_STOP

# words that appear in templates / framing and carry no factual claim
DISCOURSE = set("""sure here heres what found says say said according document documents retrieved provided information based
mentioned note however summary short comparison difference higher lower computed figures above same equal increase decrease
couldnt find enough details share relevant source sources page zaroor anusar jaankari mili dastavez ज़रूर दस्तावेज़ दस्तावेजों
अनुसार जानकारी अधिक कम अंतर मुताबिक संक्षेप में सारांश तुलना gaya gayi hota ya dono dusre pehle
ज़रूर दस्तावेज़ों दस्तावेजों दस्तावेज़ दस्तावेज मिली मिला यह जानकारी आँकड़ों गणना ऊपर है antar upar calculate kiya zyada kam jaankari
mili yeh yahan jawab soochi kripya""".split())
DISCOURSE = {unicodedata.normalize("NFC", w).casefold() for w in DISCOURSE}
STOPWORDS = {unicodedata.normalize("NFC", w) for w in STOPWORDS}

# Tiny glossary: Hindi/Hinglish business terms -> English concept (enables cross-script matching)
_GLOSSARY_GROUPS = {
    "sale": "sales sale बिक्री bikri bikree",
    "revenue": "revenue राजस्व income आय कमाई kamai",
    "profit": "profit मुनाफा मुनाफ़ा munafa लाभ labh laabh",
    "expense": "expense expenses cost costs खर्च kharcha kharch व्यय लागत lagat",
    "employee": "employee employees कर्मचारी karmchari karamchari staff",
    "order": "order orders ऑर्डर",
    "attendance": "attendance उपस्थिति upasthiti",
    "total": "total कुल kul",
    "growth": "growth वृद्धि vriddhi",
    "average": "average औसत ausat",
    "customer": "customer customers ग्राहक grahak",
    "report": "report रिपोर्ट",
}
GLOSSARY: dict[str, str] = {}
for _concept, _words in _GLOSSARY_GROUPS.items():
    for _w in _words.split():
        GLOSSARY[unicodedata.normalize("NFC", _w).casefold()] = _concept


def word_tokens(text: str) -> list[str]:
    return [t.casefold() for t in _WORD.findall(unicodedata.normalize("NFC", text or ""))]


def model_tokens(text: str) -> list[str]:
    """Tokens for the seq2seq model. Bracketed special/slot tokens keep their case."""
    out = []
    for t in _MODEL.findall(text or ""):
        out.append(t if (len(t) > 2 and t[0] == "[" and t[-1] == "]") else t.casefold())
    return out


def stem(tok: str) -> str:
    tok = tok.casefold()
    if tok in GLOSSARY:
        return GLOSSARY[tok]
    if len(tok) > 3 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def content_terms(text: str, extra_stop: set[str] | None = None) -> list[str]:
    """Stemmed non-stopword terms (months are mapped to canonical English names)."""
    from app.nlp.entity_extraction import MONTH_LOOKUP, MONTH_NAMES

    out = []
    for t in word_tokens(text):
        if t in STOPWORDS or (extra_stop and t in extra_stop) or len(t) < 2:
            continue
        if t in MONTH_LOOKUP:
            out.append(MONTH_NAMES[MONTH_LOOKUP[t]].casefold())
        else:
            out.append(stem(t))
    return out


def canonical_analyzer(text: str) -> list[str]:
    """Analyzer for word-level TF-IDF: stemmed canonical tokens + bigrams."""
    from app.nlp.entity_extraction import MONTH_LOOKUP, MONTH_NAMES

    toks = []
    for t in word_tokens(text):
        if t in STOPWORDS:
            continue
        toks.append(MONTH_NAMES[MONTH_LOOKUP[t]].casefold() if t in MONTH_LOOKUP else stem(t))
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


def detokenize(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:।%)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    text = re.sub(r"\s+(['’])\s*(\w)", r"\1\2", text)
    for i, ch in enumerate(text):
        if ch.isalpha():
            text = text[:i] + ch.upper() + text[i + 1:]
            break
    return text
