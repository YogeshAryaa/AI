"""Generic CSV / JSON / JSONL loader for Kaggle-style FAQ, support-conversation and feedback data.
Columns come from configs/datasets.yaml (kaggle.column_mapping). Requires a license review flag and applies
PII filtering and quality checks. Optional download: `kaggle datasets download -d <owner/name> -p data/raw/kaggle --unzip`.

  python -m training.load_kaggle_data --accept-license
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from app.config import get_settings
from training.clean_data import clean_records
from training.prepare_data import write_jsonl


def read_any(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    if suf == ".jsonl":
        return pd.read_json(path, lines=True, dtype=str)
    if suf == ".json":
        return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    raise ValueError(f"unsupported file type: {path.name}")


def convert(df: pd.DataFrame, mapping: dict, source: str, default_lang: str) -> list[dict]:
    missing = [k for k in ("question", "answer") if mapping.get(k) not in df.columns]
    if missing:
        raise ValueError(f"column mapping not found in file {source}: {missing}; columns are {list(df.columns)}")
    rows = []
    for i, r in df.iterrows():
        ctx = str(r.get(mapping.get("context", ""), "") or r[mapping["answer"]])   # FAQ: the answer is its own context
        rows.append({"language": str(r.get(mapping.get("language", ""), "") or default_lang).lower()[:8],
                     "query": str(r[mapping["question"]]), "context": ctx, "target_answer": str(r[mapping["answer"]]),
                     "source_ids": [source], "group": f"{source}:{r.get(mapping.get('conversation_id', ''), i)}",
                     "origin": "kaggle"})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-license", action="store_true")
    ap.add_argument("--default-language", default="en")
    a = ap.parse_args()
    s = get_settings()
    k = s.datasets["kaggle"]
    if not (a.accept_license or k.get("license_reviewed")):
        print("Review each Kaggle dataset's license and terms, then re-run with --accept-license.")
        return 2
    d = Path(k["input_directory"])
    files = [p for p in d.glob("**/*") if p.suffix.lower() in (".csv", ".json", ".jsonl")] if d.exists() else []
    if not files:
        print(f"no CSV/JSON files in {d}")
        return 1
    rows = []
    for f in files:
        try:
            rows += convert(read_any(f), k["column_mapping"], f.stem, a.default_language)
        except Exception as exc:
            print(f"skipped {f.name}: {exc}")
    kept, stats = clean_records(rows)
    out = s.data_dir / "interim" / "kaggle_unified.jsonl"
    write_jsonl(out, kept)
    print(dict(stats), "->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
