"""Rank candidate value spans (numbers) inside a sentence for a query.

Heuristic features; optionally a trained LogisticRegression (training/train_span_ranker.py).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from app.nlp.entity_extraction import Number, extract_numbers
from app.nlp.tokenization import stem, word_tokens

FEATURES = ["token_distance_inv", "has_currency", "has_unit", "is_year", "asks_amount", "is_first", "is_last"]
_ASKS = {"how", "much", "many", "total", "amount", "kitna", "kitni", "kitne", "कितना", "कितनी", "कितने", "कुल", "percentage"}


def _features(query: str, sentence: str, n: Number, idx: int, total: int) -> list[float]:
    q = {stem(t) for t in word_tokens(query)}
    toks = list(__import__("re").finditer(r"[\w\u0900-\u097F]+", sentence))
    best = 99
    for i, m in enumerate(toks):
        if stem(m.group(0)) in q:
            best = min(best, abs(m.start() - n.start) // 6)
    asks = 1.0 if (set(word_tokens(query)) & _ASKS) else 0.0
    return [1.0 / (1 + best), float(bool(n.currency)), float(bool(n.unit)), float(n.is_year), asks,
            float(idx == 0), float(idx == total - 1)]


class SpanRanker:
    def __init__(self, model_dir: Optional[Path] = None):
        self.model = None
        if model_dir and (model_dir / "model.joblib").exists():
            self.model = joblib.load(model_dir / "model.joblib")

    def rank(self, query: str, sentence: str) -> list[tuple[Number, float]]:
        nums = extract_numbers(sentence)
        if not nums:
            return []
        X = np.array([_features(query, sentence, n, i, len(nums)) for i, n in enumerate(nums)])
        if self.model is not None:
            scores = self.model.predict_proba(X)[:, 1]
        else:
            w = np.array([1.5, 1.0, 0.8, -1.5, 0.0, 0.0, 0.0])
            scores = 1 / (1 + np.exp(-(X @ w - 0.8)))
        order = np.argsort(-scores)
        return [(nums[i], float(scores[i])) for i in order]

    def best(self, query: str, sentence: str) -> Optional[Number]:
        r = self.rank(query, sentence)
        return r[0][0] if r else None
