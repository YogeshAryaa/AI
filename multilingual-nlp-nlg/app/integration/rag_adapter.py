"""Config-driven adapter between YOUR RAG backend and this service. Nothing about your RAG API is guessed:
fill configs/rag_adapter.yaml with your real field names. Authorisation stays in your RAG backend -
send only chunks the user is already allowed to see.
"""
from __future__ import annotations

import os
from typing import Any

import httpx
import yaml

from app.config import ROOT


def _dig(obj: Any, path: str, default=None):
    for part in path.split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            return default
    return obj


def load_adapter_config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "rag_adapter.yaml").read_text(encoding="utf-8"))


def map_chunks(raw_chunks: list[dict], mapping: dict) -> list[dict]:
    out = []
    for i, c in enumerate(raw_chunks):
        text = _dig(c, mapping["text"], "")
        if not text:
            continue
        out.append({"chunk_id": str(_dig(c, mapping["chunk_id"], f"chunk-{i}")), "text": text,
                    "source_id": str(_dig(c, mapping["source_id"], "unknown")),
                    "page": _dig(c, mapping["page"]), "metadata": _dig(c, mapping["metadata"], {}) or {}})
    return out


class NlgClient:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or load_adapter_config()
        svc = cfg["nlg_service"]
        self.base, self.timeout, self.mapping = svc["base_url"].rstrip("/"), svc.get("timeout_seconds", 20), cfg["chunk_field_mapping"]
        self.key = os.environ.get(svc.get("api_key_env", "SERVICE_API_KEY"), "")

    def answer(self, session_id: str, query: str, raw_chunks: list[dict], tenant_id: str | None = None, **kw) -> dict:
        body = {"session_id": session_id, "tenant_id": tenant_id, "query": query,
                "retrieved_chunks": map_chunks(raw_chunks, self.mapping), **kw}
        r = httpx.post(f"{self.base}/v1/generate-answer", json={k: v for k, v in body.items() if v is not None},
                       headers={"X-API-Key": self.key}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()
