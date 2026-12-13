"""Skill state kept in MongoDB (collection rag_skills): which skills are switched off, and how often each one was used.

The skill files on disk stay the source of truth for content; this only holds the admin's choices and usage numbers, so they
are shared by every worker and survive restarts. It also computes the optional embeddings that help skill matching
(Hindi/Hinglish and paraphrases) using the same multilingual embedding model as the rest of the app.
"""
import asyncio
import json
import logging
import time

from . import embeddings, skill_registry
from .db import db, utcnow

log = logging.getLogger("rag.skills")

REFRESH_SECONDS = 5.0
_state = {"checked": 0.0, "dense_for": None}


async def refresh(force: bool = False) -> None:
    """Load the list of disabled skills (one small read at most every few seconds)."""
    now = time.monotonic()
    if not force and now - _state["checked"] < REFRESH_SECONDS:
        return
    _state["checked"] = now
    try:
        off = {d["_id"] async for d in db.rag_skills.find({"enabled": False}, {"_id": 1})}
        skill_registry.set_disabled(off)
    except Exception:
        log.exception("Could not read skill settings")


async def set_enabled(skill_id: str, enabled: bool) -> None:
    await db.rag_skills.update_one({"_id": skill_id}, {"$set": {"enabled": enabled, "updated_at": utcnow()}}, upsert=True)
    await refresh(force=True)


async def set_approved_permissions(skill_id: str, permissions: list[str]) -> None:
    """Persist an administrator's explicit grants for tool names declared by this skill."""
    await db.rag_skills.update_one(
        {"_id": skill_id},
        {"$set": {"approved_permissions": sorted(set(permissions)), "updated_at": utcnow()}},
        upsert=True,
    )


async def validate_tool_use(skill_id: str, tool_name: str, arguments: dict) -> dict:
    """Deny by default; validate skill state, declared/granted permission and bounded JSON arguments.

    A tool dispatcher must call this immediately before every execution and still validate the tool's own schema.
    This app currently has no model-callable tool dispatcher, so skills cannot execute tools or scripts.
    """
    await refresh()
    skill = next((item for item in skill_registry.discover_skills() if item["id"] == skill_id), None)
    if not skill:
        return {"allowed": False, "reason": "unknown_skill"}
    if not skill.get("enabled", True):
        return {"allowed": False, "reason": "skill_disabled"}
    if not skill_registry.dependency_status(skill_id).get("ready"):
        return {"allowed": False, "reason": "skill_dependencies_unavailable"}
    if tool_name not in skill.get("requested_permissions", []):
        return {"allowed": False, "reason": "permission_not_declared"}
    state = (await usage()).get(skill_id, {})
    if tool_name not in state.get("approved_permissions", []):
        return {"allowed": False, "reason": "permission_not_approved"}
    if not isinstance(arguments, dict):
        return {"allowed": False, "reason": "arguments_must_be_object"}
    try:
        encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        return {"allowed": False, "reason": "arguments_not_json"}
    if len(encoded) > 16_384:
        return {"allowed": False, "reason": "arguments_too_large"}
    return {"allowed": True, "reason": "approved"}


async def record_use(skill_ids: list[str]) -> None:
    """Count one use per skill that was offered to the AI for an answer."""
    now = utcnow()
    for sid in skill_ids:
        try:
            await db.rag_skills.update_one({"_id": sid}, {"$inc": {"uses": 1}, "$set": {"last_used": now}}, upsert=True)
        except Exception:
            log.exception("Could not record skill use")


async def usage() -> dict[str, dict]:
    return {d["_id"]: {"uses": d.get("uses", 0), "last_used": d.get("last_used"), "enabled": d.get("enabled", True),
                        "approved_permissions": d.get("approved_permissions", [])}
            async for d in db.rag_skills.find({})}


async def warm_dense() -> int:
    """Embed every skill's name + description once (a few dozen short texts) so matching can use meaning, not only words.
    Re-run when skills change; returns how many were embedded. Safe to fail: matching then uses words only."""
    try:
        texts = skill_registry.dense_texts()
        key = tuple(texts)
        if not texts or _state["dense_for"] == key:
            return 0
        vecs = await embeddings.embed_documents([t for _, t in texts])
        skill_registry.attach_dense({sid: v for (sid, _), v in zip(texts, vecs)})
        _state["dense_for"] = key
        return len(texts)
    except Exception:
        log.exception("Skill embeddings unavailable; skills are matched by words only")
        return 0
