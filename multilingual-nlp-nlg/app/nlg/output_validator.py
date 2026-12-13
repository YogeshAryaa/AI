"""Validates a GRU-generated candidate before it may be shown. Any failure => deterministic fallback."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.evidence.context_processor import EvSentence
from app.evidence.verification import verify_text
from app.nlg.vocabulary import Delexicalizer
from app.nlp.tokenization import DISCOURSE, SPECIAL_TOKENS, STOPWORDS, detokenize, word_tokens

_DEV = re.compile(r"[\u0900-\u097F]")
_LAT = re.compile(r"[A-Za-z]")


@dataclass
class ValidationResult:
    ok: bool
    text: str = ""
    reasons: list[str] = field(default_factory=list)


def script_ok(text: str, language: str) -> bool:
    d, l = len(_DEV.findall(text)), len(_LAT.findall(text))
    tot = d + l
    if tot == 0:
        return False
    r = d / tot
    return {"hi": r >= 0.3, "en": r < 0.05, "hinglish": r < 0.3}.get(language, True)


def surface_ok(claim: str, evidence: list[EvSentence]) -> bool:
    """Strict surface faithfulness: the claim must END with an evidence sentence word-for-word (function words
    included) and may only be preceded by opener words. Catches grammar/agreement slips the overlap check cannot."""
    ct = word_tokens(claim)
    filler = DISCOURSE | STOPWORDS
    for ev in evidence:
        et = word_tokens(ev.text)
        if et and len(et) <= len(ct) and ct[len(ct) - len(et):] == et and all(t in filler or len(t) < 2 for t in ct[:len(ct) - len(et)]):
            return True
    return False


def validate_generated(tokens: list[str], finished: bool, dl: Delexicalizer, language: str,
                       evidence: list[EvSentence], cfg: dict, allowed_derived: set[float] | None = None) -> ValidationResult:
    reasons: list[str] = []
    if not tokens:
        return ValidationResult(False, reasons=["empty_output"])
    if not finished:
        reasons.append("no_eos_within_max_length")
    if "[UNK]" in tokens:
        reasons.append("unknown_token")
    if any(t in SPECIAL_TOKENS and not (t[:2] in ("[V", "[E")) for t in tokens):
        reasons.append("special_token_in_output")
    relexed, ok = dl.relex_tokens(tokens)
    if not ok:
        reasons.append("unmapped_slot")
    words = " ".join(relexed).split()
    if any(words[i] == words[i + 1] == words[i + 2] for i in range(len(words) - 2)):
        reasons.append("repetition")
    if len(words) > 80:
        reasons.append("too_long")
    if reasons:
        return ValidationResult(False, reasons=reasons)
    text = detokenize(relexed)
    text = re.sub(r"(?<![\w'])i(?![\w'])", "I", text)
    if not script_ok(text, language):
        reasons.append("language_script_mismatch")
    v = verify_text(text, evidence, cfg["min_token_overlap"], cfg["min_tfidf_similarity"], allowed_derived)
    if not v.all_supported:
        reasons += [f"unsupported_claim:{c.text[:40]}" for c in v.claims if not c.supported]
    if not reasons and cfg.get("strict_surface", True):
        for c in v.factual:
            if not surface_ok(c.text, evidence):
                reasons.append(f"surface_mismatch:{c.text[:40]}")
    return ValidationResult(not reasons, text, reasons)
