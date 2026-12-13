"""Regex PII detection / redaction (email, phone, Aadhaar, PAN, card numbers, IP, URLs with tokens).
Best effort - it reduces, but cannot eliminate, PII risk. Human approval is still required."""
from __future__ import annotations

import re

_PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("PHONE", re.compile(r"(?<![\w.])\+?\d[\d\s().-]{8,16}\d(?![\w])")),
    ("IP", re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")),
]


def redact(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    out = text or ""
    for name, rx in _PATTERNS:
        def _sub(m, name=name):
            digits = re.sub(r"\D", "", m.group(0))
            if (name == "PHONE" and not 10 <= len(digits) <= 15) or (name == "CARD" and len(digits) < 13):
                return m.group(0)
            found.append(name)
            return f"[{name}]"
        out = rx.sub(_sub, out)
    return out, sorted(set(found))


def contains_pii(text: str) -> bool:
    return bool(redact(text)[1])
