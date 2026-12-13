"""Cleaning, PII filtering, de-duplication, language balancing and leakage-safe splitting for unified records."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from app.config import get_settings
from app.learning.pii_filter import contains_pii
from app.nlp.entity_extraction import extract_numbers
from app.nlp.normalization import normalize_text, split_sentences

REQUIRED = ("language", "context", "query", "target_answer")


def clean_records(rows: list[dict]) -> tuple[list[dict], Counter]:
    stats, seen, out = Counter(), set(), []
    for r in rows:
        if any(not str(r.get(k, "")).strip() for k in REQUIRED):
            stats["missing_field"] += 1
            continue
        r = {**r, **{k: normalize_text(str(r[k])) for k in ("context", "query", "target_answer")}}
        if any(contains_pii(r[k]) for k in ("context", "query", "target_answer")):
            stats["pii"] += 1
            continue
        if not (3 <= len(r["target_answer"]) <= 600):
            stats["length"] += 1
            continue
        ctx_nums = {(n.value, n.unit) for n in extract_numbers(r["context"])}
        if any((n.value, n.unit) not in ctx_nums for n in extract_numbers(r["target_answer"])):
            stats["unsupported_number_in_target"] += 1   # never train on answers with unsupported facts
            continue
        key = hashlib.md5(f"{r['language']}|{r['context']}|{r['query']}|{r['target_answer']}".encode()).hexdigest()
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        r.setdefault("tone", "friendly"); r.setdefault("state", "new_question"); r.setdefault("answer_type", "direct")
        r.setdefault("source_ids", []); r.setdefault("quality_status", "approved")
        r.setdefault("group", "src:" + hashlib.md5(r["context"].encode()).hexdigest()[:10])
        out.append(r)
    stats["kept"] = len(out)
    return out, stats


def balance_languages(rows: list[dict], ratio: float = 1.5, seed: int = 1) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["language"]].append(r)
    if not by:
        return []
    cap, rng, out = int(min(len(v) for v in by.values()) * ratio), random.Random(seed), []
    for v in by.values():
        rng.shuffle(v)
        out += v[:cap]
    return out


def language_report(rows: list[dict]) -> dict:
    return dict(Counter(r["language"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = get_settings()
    rows = []
    for p in a.inputs:
        rows += [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    kept, stats = clean_records(rows)
    kept = balance_languages(kept, s.training["replay"]["max_per_language_ratio"])
    out = Path(a.out) if a.out else s.data_dir / "interim" / "cleaned.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
    print(dict(stats), "per-language:", language_report(kept), "->", out)


if __name__ == "__main__":
    main()
