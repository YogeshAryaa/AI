"""Gate + promote a trained model version (or roll back).

  python -m training.promote_model --component nlg --version v2
  python -m training.promote_model --component nlg --rollback
Promotion of an NLG model requires: zero unsupported claims, claim-support >= threshold, and no regression in
grounded accuracy vs the currently active pipeline on the evaluation set. --force bypasses (not recommended).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from app.config import get_settings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", required=True, choices=["nlg", "intent", "span_ranker"])
    ap.add_argument("--version")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    s = get_settings()
    m = s.read_manifest()
    m.setdefault("active", {})
    hist = m.setdefault("history", {}).setdefault(a.component, [])
    if a.rollback:
        if len(hist) < 2:
            print("nothing to roll back to")
            return 1
        hist.pop()
        m["active"][a.component] = hist[-1]
        s.write_manifest(m)
        print(f"rolled back {a.component} -> {hist[-1]}")
        return 0
    if not a.version or not (s.artifact_dir / a.component / a.version).exists():
        print("unknown version")
        return 2
    if a.component == "nlg" and not a.force:
        os.environ.setdefault("AUTH_DISABLED", "true")
        from app.nlg.generator import NLGGenerator
        from app.pipeline import Pipeline
        from training.evaluate import evaluate
        cand = Pipeline(s, generator=NLGGenerator(s.artifact_dir / "nlg" / a.version, 48, 1, 3, s.tf_threads))
        rc = evaluate(cand, s.data_dir, f"cand_{a.version}")
        base = Pipeline(s)
        if base.generator.available is False or not m["active"].get("nlg"):
            base.use_gru = False
        rb = evaluate(base, s.data_dir, "baseline")
        g = s.training["promotion"]
        o, b = rc["overall"], rb["overall"]
        problems = []
        if o["unsupported_claim_rate"] > g["max_unsupported_claim_rate"]:
            problems.append(f"unsupported_claim_rate {o['unsupported_claim_rate']}")
        if o["claim_support_rate"] < g["min_claim_support_rate"]:
            problems.append(f"claim_support_rate {o['claim_support_rate']}")
        if o.get("grounded_correct", 0) < b.get("grounded_correct", 0) - 0.02:
            problems.append("grounded accuracy regressed")
        print(json.dumps({"candidate": o, "baseline": b}, indent=2))
        if problems:
            print("PROMOTION REFUSED:", "; ".join(problems))
            return 1
    m["active"][a.component] = a.version
    if not hist or hist[-1] != a.version:
        hist.append(a.version)
    s.write_manifest(m)
    print(f"promoted {a.component} {a.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
