"""Deterministic entity / number / date / currency extraction (English, Hindi, Hinglish).

This is rule-based extraction, not semantic understanding.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_nfc = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731

MONTH_NAMES = {1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June", 7: "July",
               8: "August", 9: "September", 10: "October", 11: "November", 12: "December"}
_EN_MONTHS = {v.casefold(): k for k, v in MONTH_NAMES.items()}
_EN_ABBR = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
            "oct": 10, "nov": 11, "dec": 12}
_HI_MONTHS = {_nfc(k): v for k, v in {
    "जनवरी": 1, "फरवरी": 2, "फ़रवरी": 2, "मार्च": 3, "अप्रैल": 4, "मई": 5, "जून": 6, "जुलाई": 7, "अगस्त": 8,
    "सितंबर": 9, "सितम्बर": 9, "अक्टूबर": 10, "नवंबर": 11, "नवम्बर": 11, "दिसंबर": 12, "दिसम्बर": 12}.items()}
# lookup of unambiguous lower-case forms (used for term canonicalisation)
MONTH_LOOKUP = {**{k: v for k, v in _EN_MONTHS.items() if k not in ("may", "march")}, **_HI_MONTHS}

_TOK = re.compile(r"[\w\u0900-\u097F]+")
_CAP_STOP = {"I", "INR", "USD", "EUR", "GBP", "RS", "OK"}

CUR = r"(?:INR|Rs\.?|₹|\$|USD|EUR|€|£|GBP)"
UNIT = (r"(?:%|percent|lakhs?|crores?|millions?|billions?|thousand|k\b|लाख|करोड़|करोड|हज़ार|हजार|"
        r"रुपये|रुपए|rupees?|dollars?|यूरो)")
NUM_RE = re.compile(rf"(?<![A-Za-z0-9_])(?P<cur>{CUR}\s?)?(?P<num>\d[\d,]*(?:\.\d+)?)(?:\s?(?P<unit>{UNIT}))?", re.I)
DATE_RE = re.compile(
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b|"
    r"\b\d{1,2}\s(?:" + "|".join(_EN_MONTHS) + r")\s\d{4}\b", re.I)
QUARTER_RE = re.compile(r"(?<![A-Za-z0-9])[Qq]([1-4])(?![A-Za-z0-9])")

_UNIT_CANON = {"lakh": "lakh", "lakhs": "lakh", "लाख": "lakh", "crore": "crore", "crores": "crore", "करोड़": "crore",
               "करोड": "crore", "million": "million", "millions": "million", "billion": "billion",
               "billions": "billion", "thousand": "thousand", "k": "thousand", "हज़ार": "thousand",
               "हजार": "thousand", "%": "%", "percent": "%"}
_UNIT_MULT = {"lakh": 1e5, "crore": 1e7, "million": 1e6, "billion": 1e9, "thousand": 1e3, "%": 1.0, "": 1.0}
_CUR_CANON = {"inr": "INR", "rs": "INR", "rs.": "INR", "₹": "INR", "$": "USD", "usd": "USD", "eur": "EUR",
              "€": "EUR", "£": "GBP", "gbp": "GBP"}


@dataclass
class Number:
    raw: str
    start: int
    end: int
    value: float
    unit: str = ""
    currency: str = ""
    cur_raw: str = ""
    is_year: bool = False

    @property
    def key(self) -> str:
        return f"{self.currency}|{self.unit}|{self.value:g}"

    @property
    def base_value(self) -> float:
        return self.value * _UNIT_MULT.get(self.unit, 1.0)


@dataclass
class Entity:
    text: str
    key: str
    type: str
    start: int
    end: int


def extract_numbers(text: str) -> list[Number]:
    t = (text or "").translate(DEV_DIGITS)  # 1:1 char map -> offsets preserved
    out: list[Number] = []
    for m in NUM_RE.finditer(t):
        raw_num = m.group("num")
        try:
            value = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        unit_raw = (m.group("unit") or "").casefold()
        unit = _UNIT_CANON.get(unit_raw, "")
        cur_raw = (m.group("cur") or "")
        cur = _CUR_CANON.get(cur_raw.strip().casefold(), "")
        if not cur and unit_raw in ("rupees", "rupee", "रुपये", "रुपए"):
            cur = "INR"
        if not cur and unit_raw in ("dollar", "dollars"):
            cur = "USD"
        is_year = (not cur and not unit and not unit_raw and raw_num.isdigit() and len(raw_num) == 4
                   and 1900 <= value <= 2100)
        out.append(Number(text[m.start():m.end()], m.start(), m.end(), value, unit, cur, cur_raw, is_year))
    return out


def extract_dates(text: str) -> list[str]:
    return [m.group(0) for m in DATE_RE.finditer((text or "").translate(DEV_DIGITS))]


def extract_currency(text: str) -> list[str]:
    return [n.raw for n in extract_numbers(text) if n.currency]


def _sentence_starts(text: str) -> set[int]:
    starts = {0}
    for m in re.finditer(r"[.!?।:]\s+", text):
        starts.add(m.end())
    return starts


def extract_entities(text: str) -> list[Entity]:
    text = _nfc(text or "")
    ents: list[Entity] = []
    starts = _sentence_starts(text)
    for m in _TOK.finditer(text):
        tok = m.group(0)
        low = tok.casefold()
        month: Optional[int] = None
        if low in _EN_MONTHS and (low not in ("may", "march") or tok[0].isupper()):
            month = _EN_MONTHS[low]
        elif low in _EN_ABBR and tok[0].isupper():
            month = _EN_ABBR[low]
        elif tok in _HI_MONTHS:
            month = _HI_MONTHS[tok]
        if month:
            ents.append(Entity(tok, f"month:{month}", "month", m.start(), m.end()))
        elif tok[0].isascii() and tok[0].isupper() and tok not in _CAP_STOP and not tok.isdigit() \
                and m.start() not in starts and not tok.isupper():
            ents.append(Entity(tok, f"cap:{low}", "cap", m.start(), m.end()))
    for m in QUARTER_RE.finditer(text):
        ents.append(Entity(m.group(0), f"quarter:q{m.group(1)}", "quarter", m.start(), m.end()))
    for n in extract_numbers(text):
        if n.is_year:
            ents.append(Entity(n.raw, f"year:{int(n.value)}", "year", n.start, n.end))
    ents.sort(key=lambda e: e.start)
    return ents


def entity_keys(text: str) -> list[str]:
    seen, out = set(), []
    for e in extract_entities(text):
        if e.key not in seen:
            seen.add(e.key)
            out.append(e.key)
    return out


def sentence_has_key(sentence: str, key: str, tokens: Optional[set[str]] = None) -> bool:
    """Strict sentence-level check; capitalised names also match sentence-initial words."""
    if key in entity_keys(sentence):
        return True
    if key.startswith("cap:"):
        toks = tokens if tokens is not None else {t.casefold() for t in _TOK.findall(sentence)}
        return key[4:] in toks
    return False


def number_keys(text: str) -> set[str]:
    return {n.key for n in extract_numbers(text)}
