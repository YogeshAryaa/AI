"""Offline continual learning with replay. NEVER runs automatically and NEVER uses unapproved data.

  python -m training.continual_train [--epochs 6] [--promote]
Steps: export approved feedback -> mix with a balanced historical replay sample -> train a NEW version ->
evaluate -> (optionally) promote through the same gate as promote_model.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from app.config import get_settings
from app.learning.feedback_logger import FeedbackStore
from app.learning.training_export import export_approved
from training.prepare_data import write_jsonl
from training.train_nlg import load_jsonl, train


def balance(rows: list[dict], ratio: float, seed: int = 1) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["language"]].append(r)
    if not by:
        return rows
    cap = int(min(len(v) for v in by.values()) * ratio)
    rng, out = random.Random(seed), []
    for v in by.values():
        rng.shuffle(v)
        out += v[:cap] if len(v) > cap else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--promote", action="store_true")
    a = ap.parse_args()
    s = get_settings()
    man = export_approved(FeedbackStore(s.db_path, s.retention_days), s.data_dir / "feedback")
    if man["count"] == 0:
        print("no newly approved feedback -> nothing to train. (Approve items with: python -m app.learning.approval)")
        return
    new = load_jsonl(s.data_dir / "feedback" / man["file"])
    hist = load_jsonl(s.data_dir / "processed" / "nlg_train.jsonl")
    rp = s.training["replay"]
    n_hist = int(len(new) * rp["historical_fraction"] / max(1e-9, 1 - rp["historical_fraction"]))
    random.Random(2).shuffle(hist)
    mixed = balance(new * 3 + hist[: max(n_hist, 500)], rp["max_per_language_ratio"])   # new examples up-weighted x3
    out = s.data_dir / "processed" / f"nlg_train_cl_{man['version']}.jsonl"
    write_jsonl(out, mixed)
    val = load_jsonl(s.data_dir / "processed" / "nlg_val.jsonl")
    version = s.next_version("nlg")
    train(mixed, val, s.artifact_dir / "nlg" / version, s.models["nlg"], s.training["nlg"], a.epochs, a.batch_size)
    print(f"trained {version} on {len(mixed)} rows (dataset {man['version']}, sha256 {man['sha256'][:12]}...)")
    if a.promote:
        import subprocess, sys
        sys.exit(subprocess.call([sys.executable, "-m", "training.promote_model", "--component", "nlg", "--version", version]))
    print("not promoted. Run: python -m training.promote_model --component nlg --version", version)


if __name__ == "__main__":
    main()
