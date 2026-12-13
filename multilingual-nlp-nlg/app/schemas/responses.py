from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class Citation(BaseModel):
    chunk_id: str
    source_id: str
    page: Optional[int] = None


class GenerateResponse(BaseModel):
    turn_id: str
    session_id: str
    answer: str
    detected_language: str
    response_language: str
    language_confidence: float
    language_selection_reason: str
    intent: str
    intent_confidence: float
    answer_type: str
    citations: list[Citation] = Field(default_factory=list)
    confidence_score: float
    confidence_method: str = "heuristic_evidence_support_v1 (not a calibrated probability)"
    faithfulness_status: str
    generation_method: str
    needs_clarification: bool = False
    discrepancies: list[dict[str, Any]] = Field(default_factory=list)
    derived_values: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    query_understanding: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0


class FeedbackResponse(BaseModel):
    feedback_id: str
    accepted: bool
    pii_filtered: bool
    approval_status: str
    training_eligible: bool
    quality_notes: list[str] = Field(default_factory=list)


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str = ""


class ErrorResponse(BaseModel):
    error: ErrorBody
