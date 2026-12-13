"""Deterministic multilingual templates (en / hi / hinglish). Also the opener phrases used to build
the synthetic NLG training data, so trained and fallback output share one style."""
from __future__ import annotations

OPENERS = {
    "direct": {
        "en": {"friendly": ["Sure! ", "Here's what I found: "], "professional": ["According to the retrieved documents: "], "concise": [""]},
        "hi": {"friendly": ["ज़रूर! ", "यह जानकारी मिली: "], "professional": ["दस्तावेज़ों के अनुसार: "], "concise": [""]},
        "hinglish": {"friendly": ["Zaroor! ", "Yeh jaankari mili: "], "professional": ["Documents ke anusar: "], "concise": [""]},
    },
    "explanation": {
        "en": {"friendly": ["Here's what the documents say: "], "professional": ["The retrieved documents state: "], "concise": [""]},
        "hi": {"friendly": ["दस्तावेज़ों में यह बताया गया है: "], "professional": ["दस्तावेज़ों के अनुसार: "], "concise": [""]},
        "hinglish": {"friendly": ["Documents mein yeh bataya gaya hai: "], "professional": ["Documents ke anusar: "], "concise": [""]},
    },
    "summary": {
        "en": {"friendly": ["In short: "], "professional": ["Summary: "], "concise": [""]},
        "hi": {"friendly": ["संक्षेप में: "], "professional": ["सारांश: "], "concise": [""]},
        "hinglish": {"friendly": ["Short mein: "], "professional": ["Saar: "], "concise": [""]},
    },
}

T = {
    "en": {
        "greeting": "Hello! Ask me anything about your documents.",
        "farewell": "Goodbye! Come back whenever you have questions about your documents.",
        "out_of_scope": "I can only answer using your documents, so I can't help with that. Could you ask something about your documents?",
        "clarification": "Could you tell me which part you'd like clarified? Please ask your question again with a little more detail.",
        "insufficient": "I couldn't find enough information in the retrieved documents to answer this{detail}. Could you share more details or point me to the relevant document?",
        "insufficient_detail": " ({missing} was not found)",
        "missing_subject": "I found information for {found}, but not for {missing} in the retrieved documents. Could you share the {missing} data or point me to the right document?",
        "need_second_subject": "What would you like to compare {found} with? Please name the second item or period.",
        "discrepancy": "The retrieved documents contain conflicting information, so I can't tell which value is correct:\n{items}\nPlease check these sources.",
        "comparison_header": "Comparison:",
        "diff": "Difference: {b} is {d} {direction} than {a} (computed from the figures above).",
        "same": "{a} and {b} have the same value.",
        "higher": "higher", "lower": "lower",
    },
    "hi": {
        "greeting": "नमस्ते! अपने दस्तावेज़ों के बारे में कुछ भी पूछिए।",
        "farewell": "अलविदा! दस्तावेज़ों से जुड़े सवाल हों तो फिर आइए।",
        "out_of_scope": "मैं केवल आपके दस्तावेज़ों के आधार पर उत्तर दे सकता हूँ, इसलिए इसमें मदद नहीं कर सकता। क्या आप दस्तावेज़ों से जुड़ा कोई सवाल पूछ सकते हैं?",
        "clarification": "आप किस हिस्से को स्पष्ट करवाना चाहते हैं? कृपया थोड़ा और विवरण के साथ अपना सवाल दोबारा पूछिए।",
        "insufficient": "प्राप्त दस्तावेज़ों में इसका उत्तर देने के लिए पर्याप्त जानकारी नहीं मिली{detail}। क्या आप अधिक विवरण दे सकते हैं या सही दस्तावेज़ बता सकते हैं?",
        "insufficient_detail": " ({missing} नहीं मिला)",
        "missing_subject": "मुझे {found} की जानकारी मिली, लेकिन {missing} की जानकारी प्राप्त दस्तावेज़ों में नहीं मिली। क्या आप {missing} का डेटा या सही दस्तावेज़ साझा कर सकते हैं?",
        "need_second_subject": "आप {found} की तुलना किससे करना चाहते हैं? कृपया दूसरा विषय या अवधि बताइए।",
        "discrepancy": "प्राप्त दस्तावेज़ों में परस्पर विरोधी जानकारी है, इसलिए मैं नहीं बता सकता कि कौन सा मान सही है:\n{items}\nकृपया इन स्रोतों की जाँच करें।",
        "comparison_header": "तुलना:",
        "diff": "अंतर: {b} में {a} की तुलना में {d} {direction} है (ऊपर के आँकड़ों से गणना)।",
        "same": "{a} और {b} का मान समान है।",
        "higher": "अधिक", "lower": "कम",
    },
    "hinglish": {
        "greeting": "Namaste! Apne documents ke baare mein kuch bhi poochhiye.",
        "farewell": "Alvida! Documents ke baare mein sawal ho to phir aaiye.",
        "out_of_scope": "Main sirf aapke documents ke aadhaar par jawab de sakta hoon, isliye isme madad nahi kar sakta. Kya aap documents se jude sawal puchh sakte hain?",
        "clarification": "Aap kis hisse ko clear karwana chahte hain? Kripya thode aur detail ke saath apna sawal dobara poochhiye.",
        "insufficient": "Retrieved documents mein iska jawab dene ke liye kaafi jaankari nahi mili{detail}. Kya aap aur details de sakte hain ya sahi document bata sakte hain?",
        "insufficient_detail": " ({missing} nahi mila)",
        "missing_subject": "Mujhe {found} ki jaankari mili, lekin {missing} ki jaankari retrieved documents mein nahi mili. Kya aap {missing} ka data ya sahi document share kar sakte hain?",
        "need_second_subject": "Aap {found} ki tulna kisse karna chahte hain? Kripya doosra item ya period bataiye.",
        "discrepancy": "Retrieved documents mein conflicting jaankari hai, isliye main nahi bata sakta ki kaunsa value sahi hai:\n{items}\nKripya in sources ko check kijiye.",
        "comparison_header": "Comparison:",
        "diff": "Antar: {b} {a} se {d} {direction} hai (upar ke figures se calculate kiya).",
        "same": "{a} aur {b} ka value same hai.",
        "higher": "zyada", "lower": "kam",
    },
}


def lang_key(language: str) -> str:
    return language if language in T else "en"


def tmpl(language: str, name: str) -> str:
    return T[lang_key(language)][name]


def opener(kind: str, language: str, tone: str, idx: int = 0) -> str:
    kind = kind if kind in OPENERS else "direct"
    opts = OPENERS[kind][lang_key(language)].get(tone) or OPENERS[kind][lang_key(language)]["friendly"]
    return opts[min(idx, len(opts) - 1)]


def join_names(names: list[str], language: str) -> str:
    if not names:
        return ""
    conj = {"en": " and ", "hi": " और ", "hinglish": " aur "}[lang_key(language)]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + conj + names[-1]
