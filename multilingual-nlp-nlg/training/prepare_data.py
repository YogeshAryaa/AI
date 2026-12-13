"""Builds the datasets: synthetic NLG realisation data (en/hi/hinglish, balanced), intent seed export,
span-ranker data and an evaluation set. Synthetic data teaches PHRASING only - facts always come from evidence.

  python -m training.prepare_data --n 6000
Any unified-format files in data/interim/*.jsonl (from the HF/Kaggle loaders) are merged in.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from app.config import get_settings
from app.nlg.fallback_templates import OPENERS
from app.nlp.intent_seed import seed_rows

MONTHS = {"en": ["January", "February", "March", "April", "June", "July", "August", "September", "October", "November", "December"],
          "hinglish": ["January", "February", "March", "April", "June", "July", "August", "September", "October", "November", "December"],
          "hi": ["जनवरी", "फरवरी", "मार्च", "अप्रैल", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]}
ENTS_EXTRA = ["Q1", "Q2", "Q3", "Q4", "Acme", "Zenith", "Orion", "Nova"]
METRICS = {"en": ["sales", "revenue", "profit", "expenses", "attendance", "income", "cost"],
           "hinglish": ["sales", "revenue", "profit", "expenses", "attendance", "cost", "income"],
           "hi": ["बिक्री", "आय", "उपस्थिति", "लागत", "कमाई"]}
SENT = {"en": ["{E} {M} was {V}.", "{M} in {E} stood at {V}.", "The {M} for {E} came to {V}.", "In {E}, {M} reached {V}."],
        "hinglish": ["{E} mein {M} {V} thi.", "{E} ki {M} {V} rahi.", "{E} ke liye {M} {V} thi."],
        "hi": ["{E} में {M} {V} थी।", "{E} की {M} {V} रही।", "{E} के लिए {M} {V} थी।"]}
QUERY = {"en": ["What was {E} {M}?", "Show {E} {M}.", "How much was the {M} in {E}?", "Tell me {E} {M}."],
         "hinglish": ["{E} ki {M} kitni thi?", "{E} ka {M} batao.", "{E} mein {M} kya rahi?"],
         "hi": ["{E} की {M} कितनी थी?", "{E} की {M} बताओ।", "{E} में {M} क्या रही?"]}
FOLLOW = {"en": "And what about {E}?", "hinglish": "Aur {E} ka kya?", "hi": "और {E} का क्या?"}


def value(rng: random.Random, lang: str) -> str:
    kind = rng.random()
    n = rng.randint(1, 99)
    if kind < 0.35:
        return f"INR {n} lakh" if lang != "hi" else f"{n} लाख रुपये"
    if kind < 0.55:
        return f"₹{n} crore" if lang != "hi" else f"{n} करोड़ रुपये"
    if kind < 0.7:
        return f"{n}%"
    if kind < 0.85:
        return f"Rs. {rng.randint(1000, 99999):,}"
    return f"{rng.randint(10, 9999):,}"


def fact(rng, lang):
    e = rng.choice(MONTHS[lang] + (ENTS_EXTRA if rng.random() < 0.3 else []))
    m, v = rng.choice(METRICS[lang]), value(rng, lang)
    return e, m, v, rng.choice(SENT[lang]).format(E=e, M=m, V=v), rng.choice(QUERY[lang]).format(E=e, M=m)


def make_record(rng: random.Random, lang: str, idx: int) -> dict:
    tone = rng.choice(["friendly", "professional", "concise"])
    atype = rng.choices(["direct", "explanation", "summary"], [0.6, 0.2, 0.2])[0]
    n = 1 if atype == "direct" else rng.choice([1, 2])
    facts = [fact(rng, lang) for _ in range(n)]
    followup = rng.random() < 0.2
    query = FOLLOW[lang].format(E=facts[0][0]) if followup else facts[0][4]
    pre = rng.choice(OPENERS[atype][lang][tone])
    return {"language": lang, "tone": tone, "state": "followup" if followup else "new_question", "answer_type": atype,
            "context": " ".join(f[3] for f in facts), "query": query,
            "target_answer": pre + " ".join(f[3] for f in facts), "source_ids": [f"synthetic-{lang}.pdf"],
            "quality_status": "approved", "group": f"syn-{lang}-{idx // 5}", "origin": "synthetic"}


def eval_cases(rng: random.Random, per_lang: int = 8) -> list[dict]:
    cases = []
    for lang in ("en", "hinglish", "hi"):
        for i in range(per_lang):
            e, m, v, s, q = fact(rng, lang)
            ch = [{"chunk_id": f"c{i}", "text": s, "source_id": "eval.pdf", "page": 1, "metadata": {}}]
            cases.append({"id": f"{lang}-fact-{i}", "language": lang, "kind": "grounded", "query": q, "chunks": ch,
                          "expect_contains": [v.split()[0] if not v.startswith("INR") else v.split()[1]]})
            others = [x for x in MONTHS[lang] if x != e]
            miss = rng.choice(others)
            cases.append({"id": f"{lang}-missing-{i}", "language": lang, "kind": "missing", "chunks": ch,
                          "query": rng.choice(QUERY[lang]).format(E=miss, M=m), "expect_contains": []})
    return cases


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_by_group(rows: list[dict], val=0.08, test=0.05, seed=7):
    groups = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(groups)
    nv, nt = int(len(groups) * val), int(len(groups) * test)
    vg, tg = set(groups[:nv]), set(groups[nv:nv + nt])
    tr = [r for r in rows if r["group"] not in vg | tg]
    return tr, [r for r in rows if r["group"] in vg], [r for r in rows if r["group"] in tg]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000, help="synthetic records in total (split evenly across languages)")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    s = get_settings()
    rng = random.Random(a.seed)
    rows = []
    for lang in ("en", "hinglish", "hi"):           # balanced: equal count per language
        rows += [make_record(rng, lang, i) for i in range(a.n // 3)]
    for p in sorted((s.data_dir / "interim").glob("*.jsonl")):
        rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, uniq = set(), []
    for r in rows:
        k = (r["language"], r["context"], r["query"], r["target_answer"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    tr, va, te = split_by_group(uniq)
    out = s.data_dir / "processed"
    write_jsonl(out / "nlg_train.jsonl", tr)
    write_jsonl(out / "nlg_val.jsonl", va)
    write_jsonl(out / "nlg_test.jsonl", te)
    write_jsonl(out / "intent_seed.jsonl", [{"text": t, "label": l, "language": g} for t, l, g in seed_rows()])
    write_jsonl(s.data_dir / "evaluation" / "eval_cases.jsonl", eval_cases(random.Random(a.seed + 1)))
    print(f"nlg train/val/test = {len(tr)}/{len(va)}/{len(te)}; eval cases written")


if __name__ == "__main__":
    main()
