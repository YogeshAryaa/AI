"""Lazy-loading GRU inference (greedy by default, optional beam search). TensorFlow is imported only when
a trained model exists and is first used; `unload()` frees it. Never trains."""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.nlg.vocabulary import Vocabulary

log = logging.getLogger("nlpnlg.nlg")


@dataclass
class GenResult:
    tokens: list[str]
    finished: bool


class NLGGenerator:
    def __init__(self, model_dir: Optional[Path], max_len: int = 48, beam_width: int = 1,
                 no_repeat_ngram: int = 3, tf_threads: int = 2):
        self.model_dir, self.max_len, self.beam_width = model_dir, max_len, max(1, beam_width)
        self.no_repeat, self.tf_threads = no_repeat_ngram, tf_threads
        self.model = self.vocab = self._tf = None
        self._lock = threading.Lock()
        self.version = model_dir.name if model_dir else None
        self.load_error: Optional[str] = None

    @property
    def available(self) -> bool:
        return bool(self.model_dir and (self.model_dir / "model.weights.h5").exists()
                    and (self.model_dir / "vocab.json").exists() and self.load_error is None)

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def _load(self) -> None:
        if self.model is not None:
            return
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        try:
            tf.config.threading.set_intra_op_parallelism_threads(self.tf_threads)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:
            pass
        from app.nlg.seq2seq_model import build_model
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))["model"]
        self.vocab = Vocabulary.load(self.model_dir / "vocab.json")
        model = build_model(cfg, compile_model=False)
        model.load_weights(str(self.model_dir / "model.weights.h5"))
        self.model, self._tf = model, tf
        log.info("NLG model %s loaded (%d params)", self.version, model.count_params())

    def unload(self) -> None:
        with self._lock:
            self.model = self.vocab = self._tf = None

    def generate(self, input_tokens: list[str]) -> Optional[GenResult]:
        if not self.available:
            return None
        with self._lock:
            try:
                self._load()
                return self._decode(self.vocab.encode(input_tokens))
            except Exception as exc:  # any model failure => caller falls back to the deterministic composer
                self.load_error = f"{type(exc).__name__}: {exc}"
                log.error("NLG generation disabled: %s", self.load_error)
                return None

    def _banned(self, seq: list[int]) -> set[int]:
        n = self.no_repeat
        if n < 2 or len(seq) < n - 1:
            return set()
        prefix = tuple(seq[-(n - 1):])
        return {seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix}

    def _decode(self, ids: list[int]) -> GenResult:
        tf, v = self._tf, self.vocab
        enc_out, state, mask = self.model.encode(tf.constant([ids], dtype=tf.int32))
        beams = [(0.0, [v.bos_id], state, False)]
        for _ in range(self.max_len):
            cand = []
            for score, toks, st, done in beams:
                if done:
                    cand.append((score, toks, st, True))
                    continue
                logits, nst, _ = self.model.step(tf.constant([[toks[-1]]], dtype=tf.int32), st, enc_out, mask)
                x = logits[0].numpy().astype(np.float64)
                lp = x - (np.max(x) + np.log(np.sum(np.exp(x - np.max(x)))))
                lp[v.pad_id] = lp[v.bos_id] = -np.inf
                for b in self._banned(toks[1:]):
                    lp[b] = -np.inf
                for i in np.argsort(-lp)[: self.beam_width]:
                    if np.isfinite(lp[i]):
                        cand.append((score + float(lp[i]), toks + [int(i)], nst, int(i) == v.eos_id))
            if not cand:
                break
            cand.sort(key=lambda c: -c[0] / max(1, len(c[1])))
            beams = cand[: self.beam_width]
            if all(b[3] for b in beams):
                break
        best = beams[0]
        return GenResult(v.decode(best[1][1:]), best[3])
