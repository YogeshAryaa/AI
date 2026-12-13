"""Conservative conflict detection between evidence sentences (identifiable facts only)."""
from __future__ import annotations

import re

from app.evidence.context_processor import EvSentence
from app.nlp.tokenization import STOPWORDS, stem

_NEG = re.compile(r"\b(not|no longer|never|without|didn't|wasn't|isn't|cannot|can't)\b|नहीं|नही|nahi|nahin", re.I)


def _content(s: EvSentence) -> set[str]:
    out = set()
    for t in s.tokens:
        if t in STOPWORDS or t.isdigit() or any(c.isdigit() for c in t):
            continue
        out.add(stem(t))
    return out


def _nums(s: EvSentence) -> set[tuple]:
    return {(n.currency, n.unit, n.value) for n in s.numbers if not n.is_year}


def has_negation(text: str) -> bool:
    return bool(_NEG.search(text))


def negation_mismatch(a: str, b: str) -> bool:
    return has_negation(a) != has_negation(b)


def find_conflicts(sentences: list[EvSentence], min_overlap: float = 0.6) -> list[dict]:
    """Pairs describing the same subject (same entity keys, high content overlap) with different numbers
    or opposite polarity. Different entities (e.g. October vs November) are never a conflict."""
    out = []
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            a, b = sentences[i], sentences[j]
            if a.suspicious or b.suspicious:
                continue
            if set(a.keys) != set(b.keys):
                continue
            ca, cb = _content(a), _content(b)
            if not ca or not cb:
                continue
            jac = len(ca & cb) / len(ca | cb)
            if jac < min_overlap:
                continue
            na, nb = _nums(a), _nums(b)
            if na and nb and na != nb and {(c, u) for c, u, _ in na} == {(c, u) for c, u, _ in nb}:
                out.append({"a": a, "b": b, "reason": "different_values", "overlap": jac})
            elif not (na or nb) and negation_mismatch(a.text, b.text):
                out.append({"a": a, "b": b, "reason": "opposite_polarity", "overlap": jac})
    return out
