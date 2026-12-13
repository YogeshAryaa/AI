"""SQLite store for turns (redacted) and feedback. Nothing here trains a model."""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from app.learning.pii_filter import redact
from app.learning.quality_filter import assess

log = logging.getLogger("nlpnlg.audit")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns(
  turn_id TEXT PRIMARY KEY, tenant_id TEXT, session_hash TEXT, query TEXT, language TEXT, intent TEXT,
  answer_type TEXT, verified_spans TEXT, source_ids TEXT, generated_answer TEXT, generation_method TEXT,
  faithfulness TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS feedback(
  feedback_id TEXT PRIMARY KEY, turn_id TEXT, tenant_id TEXT, session_hash TEXT, rating INTEGER,
  corrected_answer TEXT, follow_up_query TEXT, pii_found TEXT, quality_ok INTEGER, quality_notes TEXT,
  approval_status TEXT DEFAULT 'pending', approved_by TEXT, dataset_version TEXT, ts TEXT);
CREATE INDEX IF NOT EXISTS ix_fb_status ON feedback(approval_status);
"""


def _h(session_id: str) -> str:
    return hashlib.sha256(session_id.encode()).hexdigest()[:16]


class FeedbackStore:
    def __init__(self, path: Path, retention_days: int = 180):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def writable(self) -> bool:
        try:
            with self._lock, self._conn() as c:
                c.execute("SELECT 1")
            return True
        except Exception:
            return False

    def log_turn(self, turn_id: str, tenant_id: str, session_id: str, query: str, language: str, intent: str,
                 answer_type: str, verified_spans: list[str], source_ids: list[str], answer: str, method: str,
                 faithfulness: str) -> None:
        q, _ = redact(query)
        a, _ = redact(answer)
        spans = [redact(s[:400])[0] for s in verified_spans[:5]]
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO turns VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (turn_id, tenant_id, _h(session_id), q, language, intent, answer_type, json.dumps(spans, ensure_ascii=False),
                       json.dumps(source_ids), a, method, faithfulness, datetime.now(timezone.utc).isoformat()))

    def get_turn(self, turn_id: str, tenant_id: str, session_id: str) -> Optional[dict]:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT * FROM turns WHERE turn_id=? AND tenant_id=? AND session_hash=?",
                          (turn_id, tenant_id, _h(session_id))).fetchone()
        return dict(r) if r else None

    def add_feedback(self, turn_id: str, tenant_id: str, session_id: str, rating: int, corrected: str,
                     follow_up: str) -> Optional[dict]:
        """Server-side data only: verification info comes from the stored turn, never from the client."""
        turn = self.get_turn(turn_id, tenant_id, session_id)
        if not turn:
            return None
        corrected_r, pii1 = redact(corrected)
        follow_r, pii2 = redact(follow_up)
        spans = json.loads(turn["verified_spans"] or "[]")
        ok, notes = assess(rating, corrected_r, turn["generated_answer"], spans)
        pii = sorted(set(pii1 + pii2))
        fid = "fb-" + uuid.uuid4().hex[:12]
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO feedback VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (fid, turn_id, tenant_id, turn["session_hash"], rating, corrected_r, follow_r, ",".join(pii),
                       int(ok), json.dumps(notes), "pending", None, None, datetime.now(timezone.utc).isoformat()))
        log.info("audit feedback_recorded feedback_id=%s turn_id=%s rating=%s pii=%s quality_ok=%s", fid, turn_id, rating, pii, ok)
        return {"feedback_id": fid, "pii_filtered": bool(pii), "quality_ok": ok, "notes": notes}

    def purge_expired(self) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.retention_days)).isoformat()
        with self._lock, self._conn() as c:
            n1 = c.execute("DELETE FROM turns WHERE ts < ?", (cutoff,)).rowcount
            n2 = c.execute("DELETE FROM feedback WHERE ts < ? AND approval_status != 'approved'", (cutoff,)).rowcount
        return n1 + n2
