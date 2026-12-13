"""Model management for Ollama: see what is installed, download (pull) a model with progress, remove it, make it the first choice.

The Ollama server is always the one configured under Providers (never an address typed into a request), so these admin calls
cannot be used to reach other machines. Pulls are limited to the Ollama library, user models in it, and Hugging Face GGUF repos
("hf.co/owner/repo[:quant]"), which Ollama downloads itself.
"""
from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator

import httpx

from . import ollama
from .db import db
from .security import decrypt

# Approximate sizes are for the default 4-bit builds in the Ollama library; the real size shows after the download.
RECOMMENDED: list[dict[str, Any]] = [
    {"id": "magicoder:7b", "purpose": "code", "title": "Magicoder-S 7B (ise-uiuc/magicoder, OSS-Instruct)", "approx_gb": 3.8, "ram_gb": 8,
     "note": "The model from the Magicoder project, trained on the OSS-Instruct data. Good for short self-contained functions; "
             "it is from 2023, newer coder models usually score higher."},
    {"id": "qwen2.5-coder:7b", "purpose": "code", "title": "Qwen2.5-Coder 7B", "approx_gb": 4.7, "ram_gb": 8,
     "note": "Strong all-round coding model for a 16 GB machine."},
    {"id": "qwen2.5-coder:3b", "purpose": "code", "title": "Qwen2.5-Coder 3B", "approx_gb": 1.9, "ram_gb": 4,
     "note": "Fast on CPU; the best size/speed trade-off for code without a GPU."},
    {"id": "qwen2.5-coder:1.5b", "purpose": "code", "title": "Qwen2.5-Coder 1.5B", "approx_gb": 1.0, "ram_gb": 2,
     "note": "Very fast, for autocomplete-style snippets only."},
    {"id": "deepseek-coder:6.7b", "purpose": "code", "title": "DeepSeek-Coder 6.7B", "approx_gb": 3.8, "ram_gb": 8,
     "note": "The base family Magicoder-DS was built on."},
    {"id": "llama3.2:3b", "purpose": "general", "title": "Llama 3.2 3B", "approx_gb": 2.0, "ram_gb": 4,
     "note": "Quick general answers."},
    {"id": "qwen2.5:3b", "purpose": "general", "title": "Qwen2.5 3B", "approx_gb": 1.9, "ram_gb": 4,
     "note": "Quick general answers; handles Hindi better than most models this size."},
    {"id": "x/z-image-turbo", "purpose": "image", "title": "Z-Image Turbo (image generation)", "approx_gb": None, "ram_gb": None,
     "note": "Ollama's image generation is experimental and, at the time of writing, macOS only. Set IMAGE_PROVIDER=ollama,local to use it."},
    {"id": "x/flux2-klein", "purpose": "image", "title": "FLUX.2 Klein (image generation)", "approx_gb": None, "ram_gb": None,
     "note": "Same limits as above."},
]

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*){0,3}(:[A-Za-z0-9._-]+)?$")


def valid_model_name(name: str) -> bool:
    """A model name Ollama accepts, with no way to point it at another registry: a first part that looks like a host
    (contains a dot) must be hf.co."""
    if not name or len(name) > 200 or not _NAME.match(name):
        return False
    first = name.split("/", 1)[0].split(":", 1)[0]
    return "/" not in name or "." not in first or first == "hf.co"


def hf_pull_name(repo_id: str, quant: str | None = None) -> str:
    return f"hf.co/{repo_id}" + (f":{quant}" if quant else "")


class ModelError(Exception):
    pass


async def ollama_provider(pid: str | None = None) -> dict:
    """The Ollama server to manage: the provider with this id, else the first enabled Ollama provider."""
    if pid:
        from bson import ObjectId
        try:
            p = await db.providers.find_one({"_id": ObjectId(pid)})
        except Exception:
            raise ModelError("invalid provider id")
        if not p:
            raise ModelError("provider not found")
        if not ollama.is_ollama(p):
            raise ModelError("that provider is not an Ollama server (use api_type ollama or port 11434)")
    else:
        docs = await db.providers.find({"enabled": True}).sort("priority", 1).to_list(100)
        p = next((d for d in docs if ollama.is_ollama(d)), None)
        if not p:
            raise ModelError("no Ollama server is configured: add one under Providers (preset Ollama, http://localhost:11434/v1)")
    p["api_key"] = decrypt(p.get("api_key_enc", "")) if p.get("api_key_enc") else ""
    return p


def _headers(p: dict) -> dict:
    h = dict(p.get("extra_headers") or {})
    if p.get("api_key"):
        h["Authorization"] = f"Bearer {p['api_key']}"
    return h


def _root(p: dict) -> str:
    return ollama.native_root(p["base_url"])


async def _json(p: dict, method: str, path: str, body: dict | None = None, timeout: float = 20,
                client: httpx.AsyncClient | None = None) -> Any:
    own = client is None
    c = client or httpx.AsyncClient(timeout=timeout)
    try:
        r = await c.request(method, _root(p) + path, headers=_headers(p), json=body)
    except httpx.HTTPError as e:
        raise ModelError(f"could not reach Ollama at {_root(p)} ({type(e).__name__})") from None
    finally:
        if own:
            await c.aclose()
    if r.status_code >= 400:
        try:
            detail = r.json().get("error")
        except ValueError:
            detail = None
        raise ModelError(f"Ollama answered {r.status_code}" + (f": {detail}" if detail else ""))
    return r.json() if r.content else {}


def _brief(m: dict) -> dict:
    d = m.get("details") or {}
    return {"name": m.get("name") or m.get("model"), "size_bytes": m.get("size"), "family": d.get("family"),
            "parameters": d.get("parameter_size"), "quantization": d.get("quantization_level"), "modified": m.get("modified_at")}


async def installed(p: dict, client: httpx.AsyncClient | None = None) -> list[dict]:
    tags = await _json(p, "GET", "/api/tags", client=client)
    return sorted((_brief(m) for m in tags.get("models", []) if m.get("name")), key=lambda m: m["name"])


async def running(p: dict, client: httpx.AsyncClient | None = None) -> list[dict]:
    try:
        data = await _json(p, "GET", "/api/ps", client=client)
    except ModelError:
        return []     # older Ollama versions have no /api/ps
    return [{**_brief(m), "expires_at": m.get("expires_at")} for m in data.get("models", [])]


def mark_installed(catalog: list[dict], have: list[dict]) -> list[dict]:
    names = {m["name"] for m in have}
    bare = {n.split(":")[0] for n in names}
    return [{**c, "installed": c["id"] in names or (":" not in c["id"] and c["id"] in bare)} for c in catalog]


async def delete(p: dict, name: str, client: httpx.AsyncClient | None = None) -> None:
    if not valid_model_name(name):
        raise ModelError("invalid model name")
    await _json(p, "DELETE", "/api/delete", {"model": name}, client=client)


def progress_event(obj: dict) -> dict:
    """One Ollama pull line -> {status, percent?, completed?, total?, error?}."""
    if obj.get("error"):
        return {"status": "error", "error": str(obj["error"])[:300]}
    ev: dict[str, Any] = {"status": str(obj.get("status", ""))[:80]}
    total, done = obj.get("total"), obj.get("completed")
    if isinstance(total, int) and total > 0 and isinstance(done, int):
        ev.update(total=total, completed=done, percent=round(100 * done / total, 1))
    return ev


async def pull(p: dict, name: str, client: httpx.AsyncClient | None = None) -> AsyncIterator[dict]:
    """Download a model, yielding progress events until {"status": "success"} or an error event."""
    if not valid_model_name(name):
        raise ModelError("invalid model name")
    own = client is None
    c = client or httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10))
    try:
        async with c.stream("POST", _root(p) + "/api/pull", headers=_headers(p), json={"model": name, "stream": True}) as r:
            if r.status_code >= 400:
                await r.aread()
                raise ModelError(f"Ollama answered {r.status_code} (is the model name right?)")
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                try:
                    yield progress_event(json.loads(line))
                except ValueError:
                    continue
    except httpx.HTTPError as e:
        raise ModelError(f"connection to Ollama lost ({type(e).__name__})") from None
    finally:
        if own:
            await c.aclose()


def put_first(current: str, name: str) -> str:
    """Provider model list ("a, b") with `name` moved to the front."""
    rest = [m.strip() for m in (current or "").split(",") if m.strip() and m.strip() != name]
    return ", ".join([name] + rest)
