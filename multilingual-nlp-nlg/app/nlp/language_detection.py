"""Language detection (en / hi / hinglish / other) + response-language selection."""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.nlp.tokenization import word_tokens

try:  # optional, improves "other language" detection for Latin script
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0
    _HAS_LANGDETECT = True
except Exception:  # pragma: no cover
    _HAS_LANGDETECT = False

_DEV = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")
HINGLISH_MARKERS = set("""hai hain tha thi kya kitna kitni kitne ka ki ke ko se mein aur nahi nahin mujhe batao bataiye dikhao
dikhaiye abhi isse usse iska uska kaise kyun kyu kab kahan wala wali hum aap tum bhi toh yeh woh rahi raha rahe tulna
karo kijiye bataye kaun""".split())


@dataclass
class Detection:
    language: str
    confidence: float
    script: str


def detect_language(text: str) -> Detection:
    text = text or ""
    dev, lat = len(_DEV.findall(text)), len(_LATIN.findall(text))
    letters = dev + lat
    if letters == 0:
        return Detection("unknown", 0.0, "none")
    ratio = dev / letters
    if ratio > 0.6:
        return Detection("hi", min(0.99, 0.6 + 0.4 * ratio), "Devanagari")
    if ratio > 0.1:
        return Detection("hinglish", 0.75, "mixed")
    toks = word_tokens(text)
    hits = sum(1 for t in toks if t in HINGLISH_MARKERS)
    if hits >= 2 or (toks and hits / len(toks) >= 0.3 and len(toks) >= 3):
        return Detection("hinglish", min(0.95, 0.6 + 0.1 * hits), "Latin")
    if hits == 1 and len(toks) <= 3:
        return Detection("hinglish", 0.55, "Latin")
    conf = 0.85 if len(toks) >= 3 else 0.40
    if _HAS_LANGDETECT and len(toks) >= 4:
        try:
            best = detect_langs(text)[0]
            if best.lang != "en" and best.prob > 0.9 and hits == 0:
                return Detection("other", float(best.prob), "Latin")
            if best.lang == "en":
                conf = max(conf, float(best.prob))
        except Exception:
            pass
    return Detection("en", conf, "Latin")


def select_language(explicit: str, det: Detection, session_language: str, supported: list[str],
                    default: str, min_conf: float, short_tokens: int, n_tokens: int) -> tuple[str, str]:
    """Priority: explicit > reliable detection > session language (short/ambiguous) > default."""
    explicit = (explicit or "auto").strip().lower()
    if explicit not in ("", "auto") and explicit in supported:
        return explicit, "explicit_override"
    reliable = det.confidence >= min_conf and det.language in supported and n_tokens > short_tokens - 1
    if reliable or (det.confidence >= min_conf and det.language in supported and not session_language):
        return det.language, "detected"
    if session_language in supported:
        return session_language, "session_language_for_short_or_ambiguous_message"
    if det.language in supported and det.confidence >= 0.5:
        return det.language, "detected_low_confidence"
    return default, "configured_default"
