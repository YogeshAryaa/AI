"""Deterministic extractive answer selection with explicit missing-evidence detection."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.evidence.context_processor import EvSentence
from app.evidence.sentence_ranker import Ranked, coverage
from app.nlp.entity_extraction import sentence_has_key
from app.nlp.tokenization import content_terms

_GENERIC = {"report", "document", "section", "chapter", "file", "text", "page", "policy", "overview"}


@dataclass
class Selection:
    status: str                       # ok | insufficient | missing_subjects
    sentences: list[EvSentence] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)    # display texts of missing entities
    found: list[str] = field(default_factory=list)
    relevance: float = 0.0
    coverage: float = 0.0
    per_subject: dict = field(default_factory=dict)


def _has(s: EvSentence, key: str) -> bool:
    return sentence_has_key(s.text, key, s.tokens)


def _present_anywhere(ranked: list[Ranked], key: str) -> bool:
    return any(_has(r.sentence, key) for r in ranked if not r.sentence.suspicious)


def select_direct(ranked: list[Ranked], subjects: list[dict], query: str, cfg: dict, top_k: int,
                  relaxed: bool = False) -> Selection:
    usable = [r for r in ranked if not r.sentence.suspicious]
    req = [s for s in subjects]
    missing = [s["text"] for s in req if not _present_anywhere(usable, s["key"])]
    if missing:
        found = [s["text"] for s in req if s["text"] not in missing]
        return Selection("insufficient", missing=missing, found=found)
    terms = [t for t in content_terms(query) if not (relaxed and t in _GENERIC)]
    min_score, min_cov = cfg["min_sentence_score"], cfg["min_term_coverage"]
    cands = [r for r in usable if all(_has(r.sentence, s["key"]) for s in req)]
    if relaxed and not terms:      # e.g. "summarize the document": document order, no term filter
        picked = sorted(cands, key=lambda r: (r.sentence.chunk_idx, r.sentence.sent_idx))[:top_k]
        return Selection("ok" if picked else "insufficient", [r.sentence for r in picked], relevance=0.5, coverage=1.0)
    if relaxed:
        cands = [r for r in cands if r.score >= min_score * 0.5 or r.coverage > 0]
    else:
        cands = [r for r in cands if r.score >= min_score and r.coverage >= min_cov]
    if not cands:
        return Selection("insufficient", missing=[], found=[])
    cands.sort(key=lambda r: (-r.score, r.sentence.chunk_idx, r.sentence.sent_idx))
    top = cands[0]
    keep = [r for r in cands if r.score >= cfg["relative_score_keep"] * top.score][:top_k]
    return Selection("ok", [r.sentence for r in keep], relevance=min(1.0, top.score * 1.5 + 0.2 * top.coverage),
                     coverage=top.coverage)


def select_comparison(ranked: list[Ranked], subjects: list[dict], topic_terms: list[str], cfg: dict) -> Selection:
    usable = [r for r in ranked if not r.sentence.suspicious]
    per, missing, found, scores = {}, [], [], []
    for s in subjects:
        cands = [r for r in usable if _has(r.sentence, s["key"])]
        if topic_terms:
            on_topic = [r for r in cands if coverage(topic_terms, r.sentence) > 0]
            cands = on_topic
        if not cands:
            missing.append(s["text"])
            continue
        best = max(cands, key=lambda r: r.score)
        per[s["text"]] = best.sentence
        found.append(s["text"])
        scores.append(best.score)
    if missing:
        return Selection("missing_subjects", [per[k] for k in per], missing, found, per_subject=per)
    rel = min(1.0, (sum(scores) / len(scores)) * 1.5 + 0.2)
    return Selection("ok", list(per.values()), [], found, rel, 1.0, per)
