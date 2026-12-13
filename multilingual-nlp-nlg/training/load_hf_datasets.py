"""Download + inspect Hugging Face datasets (XQuAD, MLQA, TyDi QA, XNLI) with the `datasets` library.
Used ONLY as a data source - no Transformer models are loaded. Needs internet + requirements-training.txt.

  python -m training.load_hf_datasets --inspect          # print real configs / splits / columns first
  python -m training.load_hf_datasets --accept-licenses  # convert QA sets into data/interim/*.jsonl

Not run in the build environment (no Hugging Face access there): treat the first run as the schema check.
Hub dataset layouts change; script-based datasets need an older `datasets` version, and this loader never
passes trust_remote_code. Failures are reported per dataset instead of aborting.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from app.config import get_settings
from app.nlp.normalization import split_sentences
from training.prepare_data import write_jsonl

LANG_MAP = {"en": "en", "hi": "hi"}


def _find(cols: list[str], *names):
    return next((n for n in names if n in cols), None)


def _lang_from_config(cfg: str) -> str:
    m = re.findall(r"(?:^|[.\-_])(en|hi)(?:$|[.\-_])", cfg)
    return LANG_MAP.get(m[-1] if m else "", "other")


def qa_to_records(ds, language: str, source: str) -> list[dict]:
    cols = ds.column_names
    ctx_c, q_c, a_c = _find(cols, "context"), _find(cols, "question"), _find(cols, "answers")
    if not (ctx_c and q_c and a_c):
        raise ValueError(f"unexpected QA schema: {cols}")
    rows = []
    for ex in ds:
        ans = ex[a_c]
        texts = ans.get("text") if isinstance(ans, dict) else None
        starts = ans.get("answer_start") if isinstance(ans, dict) else None
        if not texts or not starts:
            continue
        ctx, a_start = ex[ctx_c], int(starts[0])
        pos, sent = 0, None
        for s in split_sentences(ctx):          # context = the sentence that contains the answer span
            i = ctx.find(s, pos)
            if i <= a_start < i + len(s):
                sent = s
                break
            pos = max(pos, i + len(s))
        if not sent or len(sent) > 300:
            continue
        rows.append({"language": language, "tone": "concise", "state": "new_question", "answer_type": "direct",
                     "context": sent, "query": ex[q_c], "target_answer": sent, "source_ids": [source],
                     "quality_status": "approved", "group": f"{source}:{hash(ctx) & 0xFFFFFF}", "origin": source})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--accept-licenses", action="store_true", help="I reviewed the licenses in configs/datasets.yaml")
    ap.add_argument("--max-rows", type=int, default=20000)
    a = ap.parse_args()
    try:
        from datasets import get_dataset_config_names, load_dataset
    except ImportError:
        print("pip install -r requirements-training.txt first")
        return 2
    s = get_settings()
    cfgs = s.datasets["huggingface"]
    for name, d in cfgs.items():
        print(f"\n=== {name} ({d['hf_id']}) license: {d['license']} purpose: {d['purpose']}")
        try:
            print("available configs:", get_dataset_config_names(d["hf_id"])[:40])
        except Exception as exc:
            print("  could not list configs:", type(exc).__name__, str(exc)[:150])
            continue
        for cfg in d["configs"]:
            try:
                ds = load_dataset(d["hf_id"], cfg)
                for split, part in ds.items():
                    print(f"  {cfg}/{split}: {len(part)} rows, columns={part.column_names}")
                if a.inspect or d["purpose"] == "verification_classification":
                    continue   # XNLI is for the verification classifier, never for answer generation
                if not (a.accept_licenses or d.get("reviewed")):
                    print("  skipped conversion: licenses not reviewed (use --accept-licenses after checking)")
                    continue
                split = "validation" if "validation" in ds else next(iter(ds))
                rows = qa_to_records(ds[split].select(range(min(a.max_rows, len(ds[split])))), _lang_from_config(cfg), f"{name}.{cfg}")
                out = s.data_dir / "interim" / f"hf_{name}_{cfg}.jsonl".replace("/", "_")
                write_jsonl(out, rows)
                print(f"  wrote {len(rows)} records -> {out}")
            except Exception as exc:
                print(f"  {cfg}: FAILED {type(exc).__name__}: {str(exc)[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
