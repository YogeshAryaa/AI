from __future__ import annotations

from app.evidence.context_processor import EvSentence


def citations_for(sentences: list[EvSentence]) -> list[dict]:
    """Structured citations built ONLY from chunks that actually contain the used sentences."""
    seen, out = set(), []
    for s in sentences:
        for sup in s.supports:
            k = (sup["chunk_id"], sup["source_id"], sup["page"])
            if k not in seen:
                seen.add(k)
                out.append({"chunk_id": sup["chunk_id"], "source_id": sup["source_id"], "page": sup["page"]})
    return out


def source_ids(sentences: list[EvSentence]) -> list[str]:
    return sorted({sup["source_id"] for s in sentences for sup in s.supports})


def format_ref(s: EvSentence) -> str:
    sup = s.primary
    page = f", p.{sup['page']}" if sup.get("page") is not None else ""
    return f"[{sup['source_id']}{page}]"
