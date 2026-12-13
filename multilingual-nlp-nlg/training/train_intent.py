"""Train the Scikit-learn intent model.   python -m training.train_intent [--kind logreg|svc] [--activate]"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from app.config import get_settings
from app.nlp.intent_classifier import build_pipeline, save_model
from app.nlp.intent_seed import INTENTS, seed_rows


def load_rows(data_dir):
    rows = list(seed_rows())
    extra = data_dir / "processed" / "intent_extra.jsonl"
    if extra.exists():
        for line in extra.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                rows.append((d["text"], d["label"], d.get("language", "en")))
    bad = [r for r in rows if r[1] not in INTENTS]
    if bad:
        raise SystemExit(f"label validation failed: unknown labels {sorted({b[1] for b in bad})}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default=None)
    ap.add_argument("--activate", action="store_true")
    a = ap.parse_args()
    s = get_settings()
    kind = a.kind or s.models["intent"].get("classifier", "logreg")
    rows = load_rows(s.data_dir)
    X, y, lang = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=0.2, random_state=1, stratify=y)
    pipe = build_pipeline(kind, s.models["intent"].get("C", 10.0))
    pipe.fit([X[i] for i in tr], [y[i] for i in tr])
    pred = pipe.predict([X[i] for i in te])
    truth = [y[i] for i in te]
    report = {"macro_f1": float(f1_score(truth, pred, average="macro")), "per_language_macro_f1": {}}
    for g in sorted(set(lang)):
        ii = [k for k, i in enumerate(te) if lang[i] == g]
        if ii:
            report["per_language_macro_f1"][g] = float(f1_score([truth[k] for k in ii], [pred[k] for k in ii], average="macro"))
    print(classification_report(truth, pred, zero_division=0))
    print(json.dumps(report, indent=2))
    pipe.fit(X, y)  # final model on all data
    version = s.next_version("intent")
    save_model(pipe, s.artifact_dir / "intent" / version,
               {"version": version, "kind": kind, "n_train": len(X), "holdout_report": report,
                "trained": datetime.now(timezone.utc).isoformat(), "labels": INTENTS})
    m = s.read_manifest()
    if a.activate or "intent" not in m.get("active", {}):
        m.setdefault("active", {})["intent"] = version
        m.setdefault("history", {}).setdefault("intent", []).append(version)
        s.write_manifest(m)
    print("saved intent", version)


if __name__ == "__main__":
    main()
