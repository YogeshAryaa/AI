"""Automated evaluation. Reports per language. BLEU/ROUGE are supplementary only (never proof of correctness).

  python -m training.evaluate [--label name]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.evidence.context_processor import process_chunks
from app.evidence.sentence_ranker import rank_sentences
from app.evidence.verification import verify_text
from app.nlg.output_validator import script_ok
from app.nlp.entity_extraction import extract_numbers
from app.nlp.tokenization import word_tokens
from app.schemas.requests import Chunk, GenerateRequest


def rouge_l(ref: str, hyp: str) -> float:
    a, b = word_tokens(ref), word_tokens(hyp)
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    l = dp[-1][-1]
    p, r = l / len(b), l / len(a)
    return 0.0 if l == 0 else 2 * p * r / (p + r)


def bleu2(ref: str, hyp: str) -> float:
    a, b = word_tokens(ref), word_tokens(hyp)
    if len(b) < 2:
        return 0.0
    def ng(t, n): return [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]
    ps = []
    for n in (1, 2):
        h, r = ng(b, n), ng(a, n)
        ps.append(max(sum(1 for g in h if g in r), 1e-9) / max(len(h), 1))
    bp = min(1.0, math.exp(1 - len(a) / len(b))) if len(b) < len(a) else 1.0
    return bp * math.exp(sum(math.log(p) for p in ps) / 2)


def ece(conf: list[float], correct: list[int], bins: int = 5) -> float:
    if not conf:
        return float("nan")
    conf, correct = np.array(conf), np.array(correct)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def evaluate(pipeline, data_dir: Path, label: str = "run") -> dict:
    import psutil
    cases = [json.loads(l) for l in (data_dir / "evaluation" / "eval_cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_lang_cases = defaultdict(list)
    for c in cases:
        by_lang_cases[c["language"]].append(c)
    acc = defaultdict(lambda: defaultdict(list))
    lat = []
    sheet = []
    rng = random.Random(5)
    for lang, cs in by_lang_cases.items():
        for i, c in enumerate(cs):
            chunks = [Chunk(**x) for x in c["chunks"]]
            if c["kind"] == "grounded":  # add distractors for evidence-ranking precision@1
                others = [x for x in cs if x is not c and x["kind"] == "grounded"]
                for k, d in enumerate(rng.sample(others, min(2, len(others)))):
                    chunks.append(Chunk(chunk_id=f"d{k}", text=d["chunks"][0]["text"], source_id="distractor.pdf", page=9))
            sid = f"eval-{label}-{lang}-{i}"
            t0 = time.perf_counter()
            r = pipeline.generate(GenerateRequest(session_id=sid, query=c["query"], retrieved_chunks=chunks, language=lang))
            lat.append((time.perf_counter() - t0) * 1000)
            a = acc[lang]
            allsents = process_chunks(chunks).sentences
            if c["kind"] == "grounded":
                a["grounded_correct"].append(int(all(x in r["answer"] for x in c["expect_contains"]) and bool(r["citations"])))
                top = rank_sentences(c["query"], allsents)[0].sentence.text
                a["evidence_p_at_1"].append(int(top == c["chunks"][0]["text"]))
                v = verify_text(r["answer"], allsents)
                a["claim_support"].append(v.support_rate)
                a["unsupported_claim"].append(int(not v.all_supported))
                nums_ok = all(any(abs(e.value - n.value) < 1e-9 for s in allsents for e in s.numbers) for n in extract_numbers(r["answer"]))
                a["numeric_consistency"].append(int(nums_ok))
                cited = {x["chunk_id"] for x in r["citations"]}
                a["citation_correct"].append(int(cited == {c["chunks"][0]["chunk_id"]}))
                a["language_consistent"].append(int(script_ok(r["answer"], lang)))
                a["gru_used"].append(int(r["generation_method"] == "gru_attention"))
                a["rouge_l_vs_evidence"].append(rouge_l(c["chunks"][0]["text"], r["answer"]))
                a["bleu2_vs_evidence"].append(bleu2(c["chunks"][0]["text"], r["answer"]))
                sheet.append([lang, c["query"], r["answer"], "", ""])
            else:
                a["missing_handled"].append(int(r["faithfulness_status"] == "insufficient_evidence" and not r["citations"]))
    report = {"label": label, "languages": {}, "n_cases": len(cases)}
    for lang, a in acc.items():
        report["languages"][lang] = {k: round(float(np.mean(v)), 3) for k, v in a.items() if v}
    allm = defaultdict(list)
    for a in acc.values():
        for k, v in a.items():
            allm[k] += v
    report["overall"] = {k: round(float(np.mean(v)), 3) for k, v in allm.items() if v}
    report["overall"]["unsupported_claim_rate"] = report["overall"].pop("unsupported_claim", 0.0)
    report["overall"]["claim_support_rate"] = report["overall"].pop("claim_support", 1.0)
    report["latency_ms"] = {"mean": round(float(np.mean(lat)), 1), "p95": round(float(np.percentile(lat, 95)), 1)}
    report["peak_rss_mb"] = round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 1)
    # intent: per-language F1 + calibration on the labelled seed (NOTE: seed data is also training data -> optimistic)
    from sklearn.metrics import f1_score
    from app.nlp.intent_seed import seed_rows
    rows = seed_rows()
    ev = data_dir / "evaluation" / "intent_eval.jsonl"
    src = "independent_file" if ev.exists() else "seed_set_(optimistic:_also_used_for_training)"
    if ev.exists():
        rows = [(d["text"], d["label"], d.get("language", "en")) for d in map(json.loads, ev.read_text(encoding="utf-8").splitlines() if ev.read_text(encoding="utf-8").strip() else [])]
    res = [(pipeline.intent.classify(t), y, g) for t, y, g in rows]
    report["intent"] = {"source": src, "macro_f1_by_language": {
        g: round(f1_score([y for r, y, gg in res if gg == g], [r.label for r, y, gg in res if gg == g], average="macro"), 3)
        for g in sorted({g for _, _, g in res})},
        "ece": round(ece([r.confidence for r, y, g in res], [int(r.label == y) for r, y, g in res]), 3),
        "loaded_model": pipeline.intent.loaded}
    out = data_dir / "evaluation" / f"fluency_rating_sheet_{label}.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language", "query", "answer", "fluency_1_to_5 (HUMAN)", "notes"])
        w.writerows(sheet)
    report["human_fluency"] = f"not automated - rate answers in {out.name}"
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="current")
    ap.add_argument("--no-gru", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("AUTH_DISABLED", "true")
    s = get_settings()
    from app.pipeline import Pipeline
    p = Pipeline(s)
    if a.no_gru:
        p.use_gru = False
    t0 = time.perf_counter()
    rep = evaluate(p, s.data_dir, a.label)
    rep["eval_seconds"] = round(time.perf_counter() - t0, 1)
    out = s.artifact_dir / "manifests" / f"eval_{a.label}.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
