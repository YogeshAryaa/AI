"""Sentence relevance: TF-IDF (stemmed/glossary-canonical words + char n-grams) cosine + term coverage."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.evidence.context_processor import EvSentence
from app.nlp.tokenization import canonical_analyzer, content_terms, stem


@dataclass
class Ranked:
    sentence: EvSentence
    score: float
    coverage: float


def coverage(terms: list[str], sentence: EvSentence) -> float:
    if not terms:
        return 1.0
    from app.nlp.entity_extraction import MONTH_LOOKUP, MONTH_NAMES
    have = set(sentence.stems)
    for t in list(sentence.tokens):
        if t in MONTH_LOOKUP:
            have.add(MONTH_NAMES[MONTH_LOOKUP[t]].casefold())
    return sum(1 for t in set(terms) if t in have or stem(t) in have) / len(set(terms))


def rank_sentences(query: str, sentences: list[EvSentence], w_word: float = 0.7) -> list[Ranked]:
    if not sentences:
        return []
    texts = [s.text for s in sentences]
    sims = np.zeros(len(texts))
    for analyzer, w in (("word", w_word), ("char", 1 - w_word)):
        try:
            vec = (TfidfVectorizer(analyzer=canonical_analyzer, sublinear_tf=True) if analyzer == "word"
                   else TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
            X = vec.fit_transform([query] + texts)
            sims += w * (X[0] @ X[1:].T).toarray()[0]
        except ValueError:
            continue
    terms = content_terms(query)
    ranked = [Ranked(s, float(sc), coverage(terms, s)) for s, sc in zip(sentences, sims)]
    ranked.sort(key=lambda r: (-r.score, r.sentence.chunk_idx, r.sentence.sent_idx))
    return ranked
