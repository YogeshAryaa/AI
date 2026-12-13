"""TF-IDF (word + char n-gram) intent classifier with calibrated probabilities.

Deterministic high-precision rules run first (greeting/farewell/comparison/summary cues),
then the Scikit-learn model. Without a trained artifact the rules + a keyword fallback are used.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.nlp.entity_extraction import entity_keys
from app.nlp.tokenization import TOKEN_RE, content_terms, word_tokens

_RULES = [
    ("comparison", re.compile(r"\b(compare|comparison|versus|vs\.?|difference between|differ|tulna|antar)\b|तुलना|अंतर", re.I)),
    ("summary", re.compile(r"\b(summari[sz]e|summary|overview|tl;?dr|saar)\b|सारांश|संक्षेप|सार\b", re.I)),
    ("list_request", re.compile(r"\b(list|bullet points?|enumerate)\b|सूची|सूचीबद्ध", re.I)),
    ("definition", re.compile(r"\b(define|definition of|meaning of|what does .{1,30} mean)\b|परिभाषा", re.I)),
]
_GREET = re.compile(r"^\s*(hello|hi|hey|namaste|namaskar|good (morning|evening|afternoon)|नमस्ते|नमस्कार|हेलो|सुप्रभात)\b[\s!.,?]*(there|bhai|assistant|how are you)?[\s!.?]*$", re.I)
_BYE = re.compile(r"^\s*(bye|goodbye|see you|alvida|phir milenge|thanks,? bye|ok bye|chalo bye|बाय|अलविदा|फिर मिलेंगे)\b", re.I)


@dataclass
class IntentResult:
    label: str
    confidence: float
    source: str  # rule | model | keyword_fallback
    low_confidence: bool = False


def build_pipeline(kind: str = "logreg", C: float = 10.0, n_samples: int = 100) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(token_pattern=TOKEN_RE, ngram_range=(1, 2), sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, lowercase=True)),
    ])
    if kind == "svc":  # LinearSVC decision scores are NOT probabilities -> calibrate
        clf = CalibratedClassifierCV(LinearSVC(C=1.0), cv=3, method="sigmoid")
    else:
        clf = LogisticRegression(C=C, max_iter=2000)
    return Pipeline([("features", feats), ("clf", clf)])


class IntentClassifier:
    def __init__(self, model_dir: Optional[Path], min_conf: float = 0.4, oos_threshold: float = 0.45):
        self.model_dir = model_dir
        self.min_conf, self.oos_threshold = min_conf, oos_threshold
        self.pipeline = None
        self.version = None
        if model_dir and (model_dir / "model.joblib").exists():
            self.pipeline = joblib.load(model_dir / "model.joblib")
            self.version = model_dir.name

    @property
    def loaded(self) -> bool:
        return self.pipeline is not None

    def _rules(self, text: str) -> Optional[IntentResult]:
        if _GREET.match(text):
            return IntentResult("greeting", 0.95, "rule")
        if _BYE.match(text):
            return IntentResult("farewell", 0.95, "rule")
        for label, rx in _RULES:
            if rx.search(text):
                return IntentResult(label, 0.90, "rule")
        return None

    def classify(self, text: str) -> IntentResult:
        r = self._rules(text)
        if r:
            return r
        if self.pipeline is not None:
            proba = self.pipeline.predict_proba([text])[0]
            classes = list(self.pipeline.classes_)
            i = int(np.argmax(proba))
            label, conf = classes[i], float(proba[i])
            # Guard against brittle small-data predictions: conversational/compare labels from the model alone
            # are only trusted when the query has no content words or entities (deterministic rules handle cues).
            has_content = bool(content_terms(text)) or bool(entity_keys(text))
            if label in ("greeting", "farewell") and has_content:
                return IntentResult("fact_lookup", conf, "model_guarded", True)
            if label == "comparison":
                return IntentResult("fact_lookup", conf, "model_guarded", True)
            if label == "clarification" and len(content_terms(text)) > 2:
                return IntentResult("fact_lookup", conf, "model_guarded", True)
            if label == "out_of_scope" and conf < self.oos_threshold:
                # not confident enough to refuse -> treat as a normal lookup
                return IntentResult("fact_lookup", conf, "model", True)
            return IntentResult(label, conf, "model", conf < self.min_conf)
        toks = word_tokens(text)
        if re.search(r"\b(why|how does|how do|explain)\b|क्यों|kyun|kaise|समझा", text, re.I):
            return IntentResult("explanation", 0.5, "keyword_fallback", True)
        if re.search(r"\b(how much|how many)\b|kitn[aei]|कितन[ाेी]", text, re.I):
            return IntentResult("numerical", 0.5, "keyword_fallback", True)
        if len(toks) <= 3 and re.match(r"\s*(and|aur|और|what about)\b", text, re.I):
            return IntentResult("follow_up", 0.5, "keyword_fallback", True)
        return IntentResult("fact_lookup", 0.4, "keyword_fallback", True)


def save_model(pipeline: Pipeline, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / "model.joblib")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
