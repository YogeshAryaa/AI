from __future__ import annotations

import re
import unicodedata

_ZW_STRIP = dict.fromkeys(map(ord, "\u200b\ufeff"), None)  # keep ZWJ/ZWNJ: they matter in Devanagari
_ABBR = ("rs.", "mr.", "mrs.", "dr.", "vs.", "approx.", "no.", "inc.", "ltd.", "e.g.", "i.e.", "etc.", "st.")
_SPLIT = re.compile(r"(?<=[.!?।॥])\s+(?=\S)")


def normalize_text(text: str, keep_newlines: bool = False) -> str:
    """NFC (never NFKC: it would destroy Devanagari/Hinglish forms), strip control chars, collapse whitespace."""
    text = unicodedata.normalize("NFC", text or "").translate(_ZW_STRIP)
    text = "".join(ch for ch in text
                   if ch in "\n\t" or ch in "\u200c\u200d" or unicodedata.category(ch)[0] != "C")
    if keep_newlines:
        return "\n".join(" ".join(line.split()) for line in text.split("\n")).strip()
    return " ".join(text.split())


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in normalize_text(text, keep_newlines=True).split("\n"):
        line = line.strip()
        if not line:
            continue
        for part in _SPLIT.split(line):
            if out and out[-1].casefold().endswith(_ABBR) and not out[-1].endswith("\n"):
                out[-1] += " " + part
            else:
                out.append(part)
    return [s.strip() for s in out if s.strip()]


def match_key(text: str) -> str:
    return re.sub(r"[\s.,;:!?।]+$", "", " ".join(unicodedata.normalize("NFC", text).casefold().split()))


def dedupe_texts(items: list[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        k = match_key(it)
        if k and k not in seen:
            seen.add(k)
            out.append(it)
    return out
