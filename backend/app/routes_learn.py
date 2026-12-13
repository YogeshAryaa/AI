"""Self-learning (see app/learn.py): review answers the AI wrote, approve the good ones so it can reuse them as examples."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from . import learn
from .auth import Principal, require, require_admin

router = APIRouter(prefix="/learn", tags=["learning"])


class ApproveIn(BaseModel):
    answer: str | None = Field(None, max_length=20000, description="Optional corrected answer; it is checked again before it is kept")


class VoteIn(BaseModel):
    vote: Literal["up", "down"]


@router.get("/status", dependencies=[Depends(require_admin)])
async def status():
    return await learn.stats()


@router.get("/candidates", dependencies=[Depends(require_admin)])
async def candidates(status: Literal["pending", "approved", "rejected", "all"] = "pending", limit: int = Query(30, ge=1, le=100)):
    return await learn.list_candidates(status, limit)


@router.post("/candidates/{cid}/approve", dependencies=[Depends(require_admin)])
async def approve(cid: str, body: ApproveIn | None = None):
    try:
        d = await learn.approve(cid, body.answer if body else None)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not d:
        raise HTTPException(404, "Candidate not found")
    return d


@router.post("/candidates/{cid}/reject", dependencies=[Depends(require_admin)])
async def reject(cid: str):
    d = await learn.reject(cid)
    if not d:
        raise HTTPException(404, "Candidate not found")
    return d


@router.post("/{cid}/vote")
async def vote(cid: str, body: VoteIn, p: Principal = Depends(require("chat"))):
    """Thumbs up/down from the person who got the answer. The chat answer's final event carries `learn_id` when this is possible."""
    try:
        return await learn.vote(cid, p.key_id, body.vote == "up")
    except LookupError:
        raise HTTPException(404, "Not found")
