from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionState(BaseModel):
    session_id: str
    tenant_id: str = "default"
    language: str = ""
    tone: str = "friendly"
    current_topic: str = ""
    resolved_entities: list[dict] = Field(default_factory=list)  # [{"text": "October", "key": "month:10"}]
    conversation_summary: str = ""
    recent_turns: list[dict] = Field(default_factory=list)
    last_verified_sources: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)
