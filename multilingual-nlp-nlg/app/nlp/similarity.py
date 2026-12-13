"""TF-IDF word + character n-gram cosine similarity (query similarity, follow-ups, duplicates)."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.nlp.tokenization import TOKEN_RE


def _vec(analyzer: str):
    if analyzer == "word":
        return TfidfVectorizer(token_pattern=TOKEN_RE, ngram_range=(1, 2), sublinear_tf=True)
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)


def similarity_matrix(queries: list[str], candidates: list[str], w_word: float = 0.6) -> np.ndarray:
    """Cosine similarity (len(queries) x len(candidates)); vectorisers are fit on both sets."""
    if not queries or not candidates:
        return np.zeros((len(queries), len(candidates)))
    corpus = queries + candidates
    total = None
    for analyzer, w in (("word", w_word), ("char", 1 - w_word)):
        try:
            X = _vec(analyzer).fit_transform(corpus)
        except ValueError:  # empty vocabulary
            continue
        sim = (X[: len(queries)] @ X[len(queries):].T).toarray()
        total = sim * w if total is None else total + sim * w
    return total if total is not None else np.zeros((len(queries), len(candidates)))


def similarity(a: str, b: str) -> float:
    return float(similarity_matrix([a], [b])[0, 0])


def most_similar(query: str, candidates: list[str], top_k: int = 3) -> list[tuple[int, float]]:
    sims = similarity_matrix([query], candidates)[0]
    idx = np.argsort(-sims)[:top_k]
    return [(int(i), float(sims[i])) for i in idx]


def is_duplicate_query(a: str, b: str, threshold: float = 0.9) -> bool:
    return similarity(a, b) >= threshold


def is_followup_similar(new_q: str, prev_q: str, threshold: float = 0.35) -> bool:
    return similarity(new_q, prev_q) >= threshold
