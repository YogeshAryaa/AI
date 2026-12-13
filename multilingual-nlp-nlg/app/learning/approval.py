"""Human approval gate (CLI). Only 'approved' feedback can ever reach a training set.

  python -m app.learning.approval list
  python -m app.learning.approval show fb-xxxx
  python -m app.learning.approval approve fb-xxxx --by alice
  python -m app.learning.approval reject  fb-xxxx
"""
from __future__ import annotations

import argparse
import sys

from app.config import get_settings
from app.learning.feedback_logger import FeedbackStore


def set_status(store: FeedbackStore, feedback_id: str, status: str, by: str = "") -> bool:
    with store._lock, store._conn() as c:
        row = c.execute("SELECT quality_ok, pii_found FROM feedback WHERE feedback_id=?", (feedback_id,)).fetchone()
        if not row:
            return False
        if status == "approved" and not row["quality_ok"]:
            raise ValueError("quality filter failed for this item; it cannot be approved")
        c.execute("UPDATE feedback SET approval_status=?, approved_by=? WHERE feedback_id=?", (status, by, feedback_id))
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="approval")
    ap.add_argument("cmd", choices=["list", "show", "approve", "reject"])
    ap.add_argument("feedback_id", nargs="?")
    ap.add_argument("--by", default="reviewer")
    a = ap.parse_args(argv)
    s = get_settings()
    store = FeedbackStore(s.db_path, s.retention_days)
    if a.cmd == "list":
        with store._conn() as c:
            for r in c.execute("SELECT f.feedback_id, f.rating, f.quality_ok, f.pii_found, f.approval_status, "
                               "substr(f.corrected_answer,1,50) c FROM feedback f ORDER BY ts DESC LIMIT 100"):
                print(dict(r))
        return 0
    if not a.feedback_id:
        print("feedback_id required")
        return 2
    if a.cmd == "show":
        with store._conn() as c:
            r = c.execute("SELECT f.*, t.query, t.generated_answer, t.verified_spans FROM feedback f "
                          "JOIN turns t ON t.turn_id=f.turn_id WHERE feedback_id=?", (a.feedback_id,)).fetchone()
        print(dict(r) if r else "not found")
        return 0
    ok = set_status(store, a.feedback_id, "approved" if a.cmd == "approve" else "rejected", a.by)
    print("updated" if ok else "not found")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
