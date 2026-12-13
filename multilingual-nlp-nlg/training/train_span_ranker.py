"""Train the optional span (value) ranker: which number in a sentence answers the query."""
from __future__ import annotations

import json
import random
import re
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from app.config import get_settings
from app.evidence.span_ranker import FEATURES, _features
from app.nlp.entity_extraction import extract_numbers
from training.prepare_data import METRICS, MONTHS, QUERY, SENT, value


def build(n=1500, seed=3):
    rng, X, y = random.Random(seed), [], []
    for _ in range(n):
        lang = rng.choice(["en", "hinglish", "hi"])
        e, m, v = rng.choice(MONTHS[lang]), rng.choice(METRICS[lang]), value(rng, lang)
        sent = rng.choice(SENT[lang]).format(E=e, M=m, V=v)
        extra = rng.choice([f" (FY {rng.randint(2019, 2026)})", f" Page {rng.randint(1, 30)}.", ""])
        sent += extra
        if rng.random() < 0.5:
            sent = f"{rng.randint(2019, 2026)}: " + sent
        q = rng.choice(QUERY[lang]).format(E=e, M=m)
        nums = extract_numbers(sent)
        for i, nm in enumerate(nums):
            X.append(_features(q, sent, nm, i, len(nums)))
            y.append(int(v.replace("INR ", "").split()[0].replace("₹", "").replace("Rs.", "").strip(" ,") in nm.raw.replace(",", "") .replace("₹", "") or nm.raw in v))
    return np.array(X), np.array(y)


def main():
    s = get_settings()
    X, y = build()
    clf = LogisticRegression(max_iter=500).fit(X, y)
    version = s.next_version("span_ranker")
    d = s.artifact_dir / "span_ranker" / version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, d / "model.joblib")
    (d / "meta.json").write_text(json.dumps({"version": version, "features": FEATURES, "n": len(y), "train_acc": float(clf.score(X, y)),
                                             "trained": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    m = s.read_manifest()
    m.setdefault("active", {})["span_ranker"] = version
    m.setdefault("history", {}).setdefault("span_ranker", []).append(version)
    s.write_manifest(m)
    print("saved span_ranker", version, "train_acc", round(float(clf.score(X, y)), 3))


if __name__ == "__main__":
    main()
