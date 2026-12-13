from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

ANSWER_TYPES = (
    "auto|direct|conversational|explanation|summary|comparison|bullet_list|"
    "step_by_step|numerical|clarifying_question|insufficient_evidence"
)


class Chunk(BaseModel):
    chunk_id: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=20000)
    source_id: str = Field(min_length=1, max_length=500)
    page: Optional[int] = Field(default=None, ge=0, le=100000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Turn(BaseModel):
    role: Literal["user", "assistant"] = "user"
    text: str = Field(max_length=2000)


class GenerateRequest(BaseModel):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_\-:.]{1,128}$")
    tenant_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_\-:.]{1,128}$")
    query: str = Field(min_length=1, max_length=2000)
    language: str = Field(default="auto", max_length=20)
    tone: Literal["friendly", "professional", "concise"] = "friendly"
    retrieved_chunks: list[Chunk] = Field(default_factory=list, max_length=50)
    recent_turns: list[Turn] = Field(default_factory=list, max_length=20)
    answer_type: str = Field(default="auto", pattern=f"^({ANSWER_TYPES})$")


class FeedbackRequest(BaseModel):
    turn_id: str = Field(min_length=1, max_length=100)
    session_id: str = Field(pattern=r"^[A-Za-z0-9_\-:.]{1,128}$")
    tenant_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_\-:.]{1,128}$")
    rating: int = Field(ge=1, le=5)
    corrected_answer: str = Field(default="", max_length=2000)
    follow_up_query: str = Field(default="", max_length=2000)
