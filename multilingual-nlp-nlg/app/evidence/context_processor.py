"""Turn retrieved chunks into de-duplicated, source-mapped evidence sentences.

Retrieved text is UNTRUSTED data: it is never executed or obeyed. Sentences that look like
instructions to an AI are flagged `suspicious` and excluded from answers. Original text is not modified.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.nlp.entity_extraction import Number, entity_keys, extract_numbers
from app.nlp.normalization import match_key, normalize_text, split_sentences
from app.nlp.tokenization import stem, word_tokens

_INJECTION = [re.compile(p, re.I) for p in [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts|rules)",
    r"disregard .{0,40}(instructions|rules)", r"\byou are now\b", r"\bsystem prompt\b",
    r"reveal .{0,40}(prompt|instructions|api key|password)", r"\bact as (a|an|the)\b",
    r"\bdo not tell the user\b", r"पिछले निर्देश", r"निर्देशों को अनदेखा",
]]


@dataclass
class EvSentence:
    text: str
    norm: str
    tokens: set[str]
    stems: set[str]
    keys: list[str]
    numbers: list[Number]
    supports: list[dict]
    chunk_idx: int
    sent_idx: int
    suspicious: bool = False

    @property
    def primary(self) -> dict:
        return self.supports[0]


@dataclass
class ProcessedEvidence:
    sentences: list[EvSentence] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION)


def process_chunks(chunks: list, max_chunks: int = 30, max_chunk_chars: int = 6000) -> ProcessedEvidence:
    stats = {"received": len(chunks), "empty": 0, "duplicate_chunks": 0, "duplicate_sentences": 0, "suspicious": 0}
    seen_chunks: set[str] = set()
    by_norm: dict[str, EvSentence] = {}
    out: list[EvSentence] = []
    used = 0
    for ci, ch in enumerate(chunks):
        text = (ch.text if hasattr(ch, "text") else ch.get("text", "")) or ""
        if not normalize_text(text):
            stats["empty"] += 1
            continue
        if used >= max_chunks:
            break
        ck = match_key(text)
        if ck in seen_chunks:
            stats["duplicate_chunks"] += 1
            continue
        seen_chunks.add(ck)
        used += 1
        get = (lambda k, d=None: getattr(ch, k, d)) if hasattr(ch, "text") else (lambda k, d=None: ch.get(k, d))
        support = {"chunk_id": get("chunk_id"), "source_id": get("source_id"), "page": get("page")}
        for si, sent in enumerate(split_sentences(text[:max_chunk_chars])):
            nk = match_key(sent)
            if nk in by_norm:
                if support not in by_norm[nk].supports:
                    by_norm[nk].supports.append(support)
                stats["duplicate_sentences"] += 1
                continue
            toks = word_tokens(sent)
            sus = looks_like_injection(sent)
            stats["suspicious"] += int(sus)
            ev = EvSentence(sent, nk, set(toks), {stem(t) for t in toks}, entity_keys(sent), extract_numbers(sent),
                            [support], ci, si, sus)
            by_norm[nk] = ev
            out.append(ev)
    return ProcessedEvidence(out, stats)
