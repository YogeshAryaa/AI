"""Builds an explicit answer plan BEFORE any text is generated."""
from __future__ import annotations

from app.evidence.extractive_qa import Selection
from app.nlp.query_understanding import QueryUnderstanding


def make_plan(qu: QueryUnderstanding, tone: str, selection: Selection | None, conflicts: list) -> dict:
    missing: list[str] = []
    answer_type = qu.answer_type
    fmt = "text"
    if not qu.requires_context:
        answer_type, fmt = "conversational", "text"
    elif qu.intent == "comparison" and len(qu.subjects) < 2:
        answer_type, missing, fmt = "clarifying_question", ["second_comparison_subject"], "text"
    elif selection is not None and selection.status == "missing_subjects":
        answer_type, missing, fmt = "clarifying_question", selection.missing, "text"
    elif selection is not None and selection.status == "insufficient":
        answer_type, missing, fmt = "insufficient_evidence", selection.missing, "text"
    elif conflicts:
        answer_type, fmt = "direct", "discrepancy_report"
    elif answer_type in ("comparison", "bullet_list", "step_by_step"):
        fmt = "structured"
    ids = [s.primary["chunk_id"] for s in (selection.sentences if selection else [])]
    return {"answer_type": answer_type, "language": qu.language, "tone": tone, "evidence_ids": ids,
            "missing_information": missing, "format": fmt}
