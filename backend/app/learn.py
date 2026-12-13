"""Self-learning from approved answers.

An AI model's weights cannot change inside this app. What can learn is the app around it: good answers are remembered and
offered as examples the next time a similar question comes (the same mechanism as imported datasets), and they can be exported as
training data for a later fine-tune.

The loop, with its safeguards:
  1. After a coding answer the app checked itself (the code parses, the answer was not cut off, no repair was needed) it keeps a
     *candidate*: question + answer. Answers containing anything that looks like a secret or personal data are never kept.
  2. A person decides: an admin approves or rejects in the Hub (LEARN_MODE=review, the default), or the user who asked gives a
     thumbs-up through POST /learn/{id}/vote (LEARN_MODE=auto, for answers that do not use your database's field names).
  3. An approved answer becomes a record of the dataset "self-learned-<namespace>" (private to your own AI, off for online AI).
     Examples are found by the normal dataset search, so they are used, switched off, exported or deleted like any dataset.

Why a person is in the loop: a model that trains on its own unchecked output repeats and strengthens its own mistakes. The syntax
check removes broken code, but only a person can say the answer was *right*.
"""
from __future__ import annotations

import logging
import re
import uuid
from datetime import timedelta
from typing import Any

from . import codegen
from . import dataset_formats as fmt
from . import dataset_store as store
from .config import cfg
from .db import db, utcnow
from .knowledge import DEFAULT_NS, clean_ns

log = logging.getLogger("rag.learn")

MIN_QUESTION, MAX_QUESTION = 8, 1500
MIN_ANSWER = 40
KEEP_DAYS = 60
MODES = ("off", "review", "auto")

# Anything that looks like a secret or personal data keeps the answer out of the learning set (it is rejected, not redacted).
_SECRET = re.compile(
    r"(?i)(password|passwd|secret|api[_-]?key|access[_-]?key|private[_-]?key|authorization|bearer\s+[a-z0-9._-]{12,})\s*[=:]\s*\S{4,}"
    r"|\b(sk|pk|rk)-[A-Za-z0-9]{16,}|\bAKIA[0-9A-Z]{12,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bhf_[A-Za-z0-9]{20,}|\bKGAT_[A-Za-z0-9]{10,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(mongodb(\+srv)?|postgres(ql)?|mysql|redis|amqp)://[^\s/@:]+:[^\s/@]+@"
    r"|\b[A-Fa-f0-9]{40,}\b|\b[A-Za-z0-9+/]{48,}={0,2}")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(\+?\d[\d\s().-]{8,}\d)(?!\d)")
_PLACEHOLDER_EMAIL = re.compile(r"@(example\.(com|org|net)|test\.com|domain\.com|email\.com|company\.com)$", re.I)


def mode() -> str:
    m = (cfg.learn_mode or "review").strip().lower()
    return m if m in MODES else "review"


def looks_sensitive(text: str) -> bool:
    if _SECRET.search(text):
        return True
    if any(not _PLACEHOLDER_EMAIL.search(m.group(0)) for m in _EMAIL.finditer(text)):
        return True
    return any(len(re.sub(r"\D", "", m.group(1))) >= 10 for m in _PHONE.finditer(text))


def eligible(question: str, answer: str) -> str | None:
    """None if this question/answer pair may be kept, else the reason it may not."""
    q, a = (question or "").strip(), (answer or "").strip()
    if not (MIN_QUESTION <= len(q) <= MAX_QUESTION):
        return "question length"
    if len(a) < MIN_ANSWER or len(a) > fmt.MAX_RESPONSE:
        return "answer length"
    if codegen.has_unclosed_fence(a):
        return "answer cut off"
    if not codegen.extract_blocks(a):
        return "no code block"
    if codegen.find_problems(a):
        return "code does not pass the syntax check"
    if looks_sensitive(q) or looks_sensitive(a):
        return "looks like it contains a secret or personal data"
    return None


def pick_namespace(namespaces: list[str] | None) -> str | None:
    """Where a learned example may live. A key that can read several namespaces is skipped (None): the answer may mix their data
    and one namespace cannot hold it safely. No restriction = the default namespace."""
    if not namespaces:
        return DEFAULT_NS
    return clean_ns(namespaces[0]) if len(namespaces) == 1 else None


def answer_lang(answer: str, question: str) -> str | None:
    for lang, _ in codegen.extract_blocks(answer):
        n = fmt.norm_lang(lang)
        if n:
            return n
    return fmt.question_lang(question)


# --------------------------------------------------------------------------- storage
async def ensure_indexes() -> None:
    await db.rag_learn.create_index("status", name="learn_status")
    await db.rag_learn.create_index("created_at", expireAfterSeconds=int(timedelta(days=KEEP_DAYS).total_seconds()), name="learn_ttl")


def _public(d: dict, full: bool = False) -> dict:
    out = {"id": d["_id"], "status": d.get("status"), "question": d.get("question"), "lang": d.get("lang"), "namespace": d.get("ns"),
           "up": d.get("up", 0), "down": d.get("down", 0), "uses_database_fields": bool(d.get("schema_used")),
           "provider": d.get("provider"), "model": d.get("model"), "created_at": d.get("created_at")}
    out["answer"] = d.get("answer") if full else (d.get("answer") or "")[:1500]
    return out


async def record(payload: dict, owner: str, user_id: str | None = None) -> str | None:
    """Keep a candidate from a finished, self-checked answer. Returns its id, or None when it may not / need not be kept.
    Never raises: learning must not be able to break answering."""
    try:
        if mode() == "off":
            return None
        q, a = payload.get("question", ""), payload.get("answer", "")
        ns = pick_namespace(payload.get("namespaces"))
        if ns is None or eligible(q, a):
            return None
        if await db.rag_learn.count_documents({"status": "pending"}) >= cfg.learn_max_pending:
            return None
        h = fmt.item_hash({"kind": "code", "instruction": q.strip(), "response": a.strip()})
        if await db.rag_learn.find_one({"h": h, "status": {"$in": ["pending", "approved"]}}):
            return None      # the same answer is already waiting or already learned
        cid = uuid.uuid4().hex[:16]
        await db.rag_learn.insert_one({
            "_id": cid, "status": "pending", "h": h, "question": q.strip(), "answer": a.strip(), "lang": answer_lang(a, q), "ns": ns,
            "owner": owner, "user_id": user_id, "up": 0, "down": 0, "schema_used": bool(payload.get("schema_used")),
            "provider": payload.get("provider"), "model": payload.get("model"), "created_at": utcnow()})
        return cid
    except Exception:
        log.exception("could not keep a learning candidate")
        return None


async def list_candidates(status: str = "pending", limit: int = 30) -> list[dict]:
    q = {} if status == "all" else {"status": status}
    docs = await db.rag_learn.find(q).sort("created_at", -1).limit(max(1, min(limit, 100))).to_list(100)
    return [_public(d) for d in docs]


async def stats() -> dict:
    counts = {s: await db.rag_learn.count_documents({"status": s}) for s in ("pending", "approved", "rejected")}
    learned = 0
    async for d in db.rag_datasets.find({"source": "self"}):
        learned += d.get("item_count", 0)
    return {"mode": mode(), "candidates": counts, "learned_examples": learned, "keep_days": KEEP_DAYS}


async def _dataset_for(ns: str) -> str:
    ds_id = f"self-learned-{ns}"
    if not await db.rag_datasets.find_one({"_id": ds_id}):
        now = utcnow()
        await db.rag_datasets.insert_one({
            "_id": ds_id, "source": "self", "ref": "approved answers", "config": None, "split": None, "kind": "code", "namespace": ns,
            "title": f"Learned from approved answers ({ns})", "license": "your own data", "enabled": True, "external_ok": False,
            "item_count": 0, "image_count": 0, "status": "ready", "created_at": now, "updated_at": now})
    return ds_id


async def approve(cid: str, answer: str | None = None) -> dict | None:
    """Make a candidate a learned example. `answer` lets the reviewer fix the text first (it is checked again).
    Raises ValueError when the (edited) answer may not be kept."""
    d = await db.rag_learn.find_one({"_id": cid})
    if not d:
        return None
    text = (answer if answer is not None else d["answer"]).strip()
    why = eligible(d["question"], text)
    if why:
        raise ValueError(f"cannot learn this answer: {why}")
    ds_id = await _dataset_for(d["ns"])
    n = await db.rag_dataset_items.count_documents({"dataset": ds_id})
    item = {"kind": "code", "instruction": d["question"], "response": text, "lang": answer_lang(text, d["question"])}
    await store._store(ds_id, d["ns"], [(item, None)], n)
    await store._recount(ds_id)
    await db.rag_learn.update_one({"_id": cid}, {"$set": {"status": "approved", "answer": text, "decided_at": utcnow()}})
    return _public({**d, "status": "approved", "answer": text})


async def reject(cid: str) -> dict | None:
    d = await db.rag_learn.find_one({"_id": cid})
    if not d:
        return None
    await db.rag_learn.update_one({"_id": cid}, {"$set": {"status": "rejected", "decided_at": utcnow()}})
    return _public({**d, "status": "rejected"})


async def vote(cid: str, owner: str, up: bool) -> dict:
    """The person who asked rates the answer. Only the key that received the answer may vote, once. In auto mode a thumbs-up on an
    answer that does not use your database's field names becomes a learned example; a thumbs-down rejects it. In review mode the
    vote is only a hint for the reviewer."""
    d = await db.rag_learn.find_one({"_id": cid})
    if not d or d.get("owner") != owner:
        raise LookupError("not found")
    if d.get("voted"):
        return {"status": d["status"], "note": "already rated"}
    await db.rag_learn.update_one({"_id": cid}, {"$set": {"voted": True}, "$inc": {"up" if up else "down": 1}})
    if d["status"] != "pending":
        return {"status": d["status"]}
    if not up:
        await reject(cid)
        return {"status": "rejected"}
    if mode() == "auto" and not d.get("schema_used"):
        try:
            await approve(cid)
            return {"status": "approved"}
        except ValueError:
            pass

    return {"status": "pending", "note": "thanks: an admin will review it"}
