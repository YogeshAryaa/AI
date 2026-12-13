"""Small async client for the optional multilingual NLP/NLG service."""
from __future__ import annotations

import logging
from typing import Any

import httpx

from .config import cfg

log = logging.getLogger("rag.nlg")


def enabled() -> bool:
    return bool(cfg.nlg_service_url and cfg.nlg_service_api_key)


async def generate(*, session_id: str, tenant_id: str, query: str, chunks: list[dict],
                   history: list[dict] | None = None, language: str = "auto") -> dict[str, Any] | None:
    if not enabled():
        return None
    payload = {
        "session_id": session_id,
        "tenant_id": tenant_id,
        "query": query,
        "language": language,
        "recent_turns": [{"role": x["role"], "text": x["content"]} for x in (history or [])[-20:]
                          if x.get("role") in ("user", "assistant")],
        "retrieved_chunks": [
            {"chunk_id": str(c.get("doc_id") or c.get("id") or f"chunk-{i}"),
             "text": c["text"], "source_id": str(c.get("source") or c.get("title") or "unknown"),
             "page": c.get("page"), "metadata": {"title": c.get("title"), "namespace": c.get("namespace")}}
            for i, c in enumerate(chunks[:50]) if c.get("text")
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=cfg.nlg_service_timeout_seconds) as client:
            response = await client.post(
                f"{cfg.nlg_service_url.rstrip('/')}/v1/generate-answer", json=payload,
                headers={"X-API-Key": cfg.nlg_service_api_key})
            response.raise_for_status()
            return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("multilingual NLG unavailable; using existing answerer: %s", exc)
        return None
