"""Export APPROVED feedback to the unified NLG training format (versioned, with a manifest)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.learning.feedback_logger import FeedbackStore
from app.learning.pii_filter import contains_pii


def export_approved(store: FeedbackStore, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = [int(p.stem.split("_v")[-1]) for p in out_dir.glob("approved_v*.jsonl") if p.stem.split("_v")[-1].isdigit()]
    version = f"v{(max(existing) + 1) if existing else 1}"
    rows = []
    with store._conn() as c:
        for r in c.execute("SELECT f.*, t.query AS q, t.language, t.answer_type, t.verified_spans, t.source_ids, "
                           "t.generated_answer FROM feedback f JOIN turns t ON t.turn_id=f.turn_id "
                           "WHERE f.approval_status='approved' AND f.quality_ok=1 AND f.dataset_version IS NULL"):
            spans = json.loads(r["verified_spans"] or "[]")
            target = (r["corrected_answer"] or "").strip() or (r["generated_answer"] if r["rating"] >= 4 else "")
            context = " ".join(spans).strip()
            if not target or not context or contains_pii(target) or contains_pii(context):
                continue
            rows.append({
                "language": r["language"], "tone": "friendly", "state": "new_question",
                "answer_type": r["answer_type"] if r["answer_type"] in ("direct", "explanation", "summary") else "direct",
                "context": context, "query": r["q"], "target_answer": target,
                "source_ids": json.loads(r["source_ids"] or "[]"), "quality_status": "approved",
                "group": f"fb:{r['session_hash']}", "feedback_id": r["feedback_id"]})
    path = out_dir / f"approved_{version}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if rows:
        with store._lock, store._conn() as c:
            c.executemany("UPDATE feedback SET dataset_version=? WHERE feedback_id=?", [(version, r["feedback_id"]) for r in rows])
    manifest = {"version": version, "count": len(rows), "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "created": datetime.now(timezone.utc).isoformat()}
    (out_dir / f"approved_{version}.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    s = get_settings()
    print(export_approved(FeedbackStore(s.db_path, s.retention_days), s.data_dir / "feedback"))
