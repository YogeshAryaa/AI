"""Conservative, lightweight claim verification.

NOT semantic entailment. Checks: content-token overlap, TF-IDF similarity, numeric / unit / currency
consistency, entity consistency and negation mismatch against the evidence sentences actually used.
A claim is accepted only if ALL checks pass; uncertain claims are rejected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from app.evidence.contradiction import negation_mismatch
from app.evidence.context_processor import EvSentence
from app.nlp.entity_extraction import entity_keys, extract_numbers
from app.nlp.normalization import split_sentences
from app.nlp.similarity import similarity
from app.nlp.tokenization import DISCOURSE, STOPWORDS, content_terms, stem, word_tokens


@dataclass
class ClaimCheck:
    text: str
    supported: bool
    discourse: bool = False
    support: Optional[EvSentence] = None
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)


@dataclass
class VerificationResult:
    claims: list[ClaimCheck]

    @property
    def factual(self) -> list[ClaimCheck]:
        return [c for c in self.claims if not c.discourse]

    @property
    def support_rate(self) -> float:
        f = self.factual
        return 1.0 if not f else sum(c.supported for c in f) / len(f)

    @property
    def all_supported(self) -> bool:
        return all(c.supported for c in self.claims)

    @property
    def supporting_sentences(self) -> list[EvSentence]:
        seen, out = set(), []
        for c in self.claims:
            if c.supported and c.support is not None and id(c.support) not in seen:
                seen.add(id(c.support))
                out.append(c.support)
        return out


def _claim_terms(text: str) -> set[str]:
    out = set()
    for t in word_tokens(text):
        if t in STOPWORDS or t in DISCOURSE or len(t) < 2 or t.isdigit():
            continue
        out.add(stem(t))
    return {t for t in out if t not in DISCOURSE and not any(c.isdigit() for c in t)}


def _num_ok(claim_text: str, evidence: list[EvSentence], allowed_derived: set[float]) -> tuple[bool, str]:
    ev_nums = [n for s in evidence for n in s.numbers]
    for n in extract_numbers(claim_text):
        if any(abs(n.value - d) < 1e-9 for d in allowed_derived):
            continue
        match = [e for e in ev_nums if abs(e.value - n.value) < 1e-9 and e.unit == n.unit
                 and (not e.currency or not n.currency or e.currency == n.currency)]
        if not match:
            return False, f"number_not_in_evidence:{n.raw}"
    return True, ""


def verify_text(answer: str, evidence: list[EvSentence], min_overlap: float = 0.6, min_sim: float = 0.3,
                allowed_derived: Optional[set[float]] = None) -> VerificationResult:
    allowed_derived = allowed_derived or set()
    claims: list[ClaimCheck] = []
    for raw in split_sentences(answer):
        text = re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", raw).strip()
        if not text:
            continue
        terms = _claim_terms(text)
        nums = extract_numbers(text)
        keys = set(entity_keys(text))
        if not terms and not nums and not keys:
            claims.append(ClaimCheck(text, True, discourse=True))
            continue
        # best supporting evidence sentence by overlap, then TF-IDF similarity
        best, best_ov, best_sim = None, -1.0, 0.0
        for ev in evidence:
            ov = (len(terms & ev.stems) / len(terms)) if terms else 1.0
            sim = similarity(text, ev.text) if ev.stems & terms or not terms else 0.0
            if (ov, sim) > (best_ov, best_sim):
                best, best_ov, best_sim = ev, ov, sim
        reasons: list[str] = []
        if best is None:
            claims.append(ClaimCheck(text, False, reasons=["no_evidence"]))
            continue
        if best_ov < min_overlap:
            reasons.append(f"low_token_overlap:{best_ov:.2f}")
        derived_claim = any(abs(n.value - d) < 1e-9 for n in nums for d in allowed_derived)
        if terms and best_sim < min_sim and best_ov < 0.999 and not derived_claim:
            reasons.append(f"low_similarity:{best_sim:.2f}")
        ok, why = _num_ok(text, evidence, allowed_derived)
        if not ok:
            reasons.append(why)
        ev_keys = {k for s in evidence for k in s.keys}
        ev_toks = {t for s in evidence for t in s.tokens}
        for k in keys:
            if k not in ev_keys and not (k.startswith("cap:") and k[4:] in ev_toks):
                reasons.append(f"entity_not_in_evidence:{k}")
        if negation_mismatch(text, best.text) and terms:
            reasons.append("negation_mismatch")
        claims.append(ClaimCheck(text, not reasons, False, best, 0.5 * max(best_ov, 0) + 0.5 * best_sim, reasons))
    return VerificationResult(claims)
