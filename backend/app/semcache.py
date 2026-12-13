"""In-memory index of cached answers, so a cache lookup is one small matrix product instead of a database read.

Before v2.5 every question loaded up to 2000 cached documents (each with a 384-number embedding) from MongoDB and converted
them to a matrix, on the event loop, just to compare one vector. This class keeps the vectors in RAM instead.
MongoDB stays the source of truth (shared by all workers, expires old answers); knowledge.py reloads this index
when the cache is cleared (epoch change) and every so often to pick up answers stored by other workers.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np


class SemanticCache:
    def __init__(self, max_items: int = 3000):
        self.max_items = max_items
        self.entries: list[dict[str, Any]] = []
        self._mat: np.ndarray | None = None      # (capacity, dim) float32, unit-length rows
        self._dim = 0

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def dim(self) -> int:
        return self._dim

    def replace_all(self, docs: list[dict[str, Any]]) -> None:
        """docs: newest first, each with "embedding" (list) plus the fields to return. Rows with a different size are skipped."""
        docs = [d for d in docs if d.get("embedding")][: self.max_items]
        if not docs:
            self.entries, self._mat, self._dim = [], None, 0
            return
        dim = len(docs[0]["embedding"])
        docs = [d for d in docs if len(d["embedding"]) == dim]
        mat = np.empty((max(16, len(docs) * 2), dim), dtype=np.float32)
        for i, d in enumerate(docs):
            mat[i] = d["embedding"]
        self._mat, self._dim = mat, dim
        self.entries = [{k: v for k, v in d.items() if k != "embedding"} for d in docs]

    def add(self, entry: dict[str, Any], vec: np.ndarray) -> None:
        vec = np.asarray(vec, dtype=np.float32)
        if self._mat is None or self._dim != vec.shape[0]:
            self.entries, self._dim = [], int(vec.shape[0])
            self._mat = np.empty((16, self._dim), dtype=np.float32)
        n = len(self.entries)
        if n >= self.max_items:                   # drop the oldest (the list is kept oldest-last, so drop the tail)
            self.entries.pop()
            n -= 1
        if n >= self._mat.shape[0]:
            grown = np.empty((self._mat.shape[0] * 2, self._dim), dtype=np.float32)
            grown[:n] = self._mat[:n]
            self._mat = grown
        # newest first: shift rows down by one (cheap at a few thousand rows) so order matches replace_all()
        self._mat[1:n + 1] = self._mat[:n].copy()
        self._mat[0] = vec
        self.entries.insert(0, {k: v for k, v in entry.items() if k != "embedding"})

    def clear(self, namespaces: list[str] | None = None) -> int:
        """Forget answers that depend on these namespaces (None = everything). Returns how many were removed."""
        if namespaces is None or not self.entries:
            n = len(self.entries)
            self.entries, self._mat, self._dim = [], None, 0
            return n
        drop = set(namespaces) | {"*"}
        keep = [i for i, e in enumerate(self.entries) if not (set(e.get("namespaces") or ["*"]) & drop)]
        removed = len(self.entries) - len(keep)
        if removed and self._mat is not None:
            self._mat[: len(keep)] = self._mat[keep].copy()
            self.entries = [self.entries[i] for i in keep]
        return removed

    def lookup(self, qv: np.ndarray, ns_key: str, threshold: float, question: str,
               same_meaning: Callable[[str, str], bool], prompt_version: Any = None, top: int = 5) -> dict[str, Any] | None:
        n = len(self.entries)
        if not n or self._mat is None or qv.shape[0] != self._dim:
            return None
        sims = self._mat[:n] @ np.asarray(qv, dtype=np.float32)
        for i in np.argsort(-sims)[: max(top * 4, 20)]:
            if float(sims[i]) < threshold:
                break
            e = self.entries[int(i)]
            if e.get("ns_key") != ns_key:
                continue
            if prompt_version is not None and e.get("prompt_version") != prompt_version:
                continue
            if same_meaning(question, e.get("question", "")):
                return e
        return None
