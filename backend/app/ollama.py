"""Ollama's native API, as pure functions (no network here, so it is easy to test).

Why not just use Ollama's OpenAI-compatible /v1 endpoint? Three things matter for speed and quality on a local machine and
the compatible endpoint cannot set them per request:
  * num_ctx   - Ollama's default context is small (2048-4096 tokens). A long system prompt plus retrieved text is silently
                cut from the start, so instructions or context vanish without any error.
  * keep_alive - how long the model stays in memory. A cold load can take many seconds.
  * num_predict / options - a hard cap on the answer length and the sampling settings.
llm.py uses these helpers for providers that point at Ollama (port 11434, or api_type "ollama") and keeps using the
OpenAI-compatible path for everything else.
"""
from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlparse

DEFAULT_NUM_CTX = 8192
MAX_NUM_CTX = 32768
CHARS_PER_TOKEN = 3.0        # deliberately pessimistic (Hindi and code tokenise worse than English)


def is_ollama(p: dict) -> bool:
    """True for a provider that talks to an Ollama server. api_type "openai" forces the compatible endpoint."""
    kind = str(p.get("api_type") or "").lower()
    if kind:
        return kind == "ollama"
    url = urlparse(str(p.get("base_url", "")))
    return url.port == 11434 or (url.hostname or "").lower() == "ollama"


def native_root(base_url: str) -> str:
    """http://localhost:11434/v1  ->  http://localhost:11434"""
    root = str(base_url).strip().rstrip("/")
    return re.sub(r"/v1$", "", root)


def estimate_tokens(messages: list[dict]) -> int:
    return int(sum(len(str(m.get("content", ""))) / CHARS_PER_TOKEN + 6 for m in messages)) + 8


def pick_num_ctx(messages: list[dict], max_tokens: int | None, base: int = DEFAULT_NUM_CTX, ceiling: int = MAX_NUM_CTX) -> int:
    """Smallest power-of-two multiple of `base` that fits prompt + answer.

    Powers of two (and always at least `base`) keep the value stable between requests: Ollama reloads the model when
    num_ctx changes, so a value that wobbled with every prompt length would make each request slow."""
    need = estimate_tokens(messages) + int(max_tokens or 1024) + 64
    ctx = max(512, int(base))
    while ctx < need and ctx < ceiling:
        ctx *= 2
    return min(ctx, max(ceiling, int(base)))


def chat_request(p: dict, messages: list[dict], stream: bool, temperature: float, max_tokens: int | None,
                 keep_alive: str = "24h", base_ctx: int = DEFAULT_NUM_CTX) -> tuple[str, dict, dict]:
    """(url, headers, json body) for POST /api/chat."""
    headers = {"Content-Type": "application/json", **(p.get("extra_headers") or {})}
    if p.get("api_key"):
        headers["Authorization"] = f"Bearer {p['api_key']}"
    options: dict[str, Any] = {"temperature": temperature, "num_ctx": pick_num_ctx(messages, max_tokens, base_ctx)}
    if max_tokens:
        options["num_predict"] = int(max_tokens)
    body: dict[str, Any] = {"model": p["model"], "messages": messages, "stream": stream, "options": options}
    if keep_alive:
        body["keep_alive"] = _keep_alive(keep_alive)
    return native_root(p["base_url"]) + "/api/chat", headers, body


def warmup_request(p: dict, keep_alive: str = "24h", base_ctx: int = DEFAULT_NUM_CTX) -> tuple[str, dict, dict]:
    """An empty /api/generate call loads the model into memory (with the context size real requests will use)."""
    headers = {"Content-Type": "application/json", **(p.get("extra_headers") or {})}
    if p.get("api_key"):
        headers["Authorization"] = f"Bearer {p['api_key']}"
    body = {"model": p["model"], "prompt": "", "stream": False, "keep_alive": _keep_alive(keep_alive or "24h"),
            "options": {"num_ctx": int(base_ctx)}}
    return native_root(p["base_url"]) + "/api/generate", headers, body


def _keep_alive(value: str | int) -> str | int:
    """"24h" stays text, "-1" / "0" / "300" become numbers (what Ollama expects for seconds)."""
    s = str(value).strip()
    return int(s) if re.fullmatch(r"-?\d+", s) else s


def parse_line(line: str) -> dict:
    """One line of Ollama's newline-delimited JSON stream.

    Returns {"text": str, "done": bool, "error": str | None, "stats": dict}. Unparseable lines give an empty event."""
    line = (line or "").strip()
    if not line:
        return {"text": "", "done": False, "error": None, "stats": {}}
    try:
        obj = json.loads(line)
    except ValueError:
        return {"text": "", "done": False, "error": None, "stats": {}}
    if not isinstance(obj, dict):
        return {"text": "", "done": False, "error": None, "stats": {}}
    msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
    text = msg.get("content") or obj.get("response") or ""
    return {"text": str(text), "done": bool(obj.get("done")), "error": obj.get("error"),
            "stats": final_stats(obj) if obj.get("done") else {}}


def final_stats(obj: dict) -> dict:
    """Speed numbers from the last stream line (Ollama reports durations in nanoseconds)."""
    out: dict[str, float] = {}
    ev, ev_ns = obj.get("eval_count"), obj.get("eval_duration")
    if ev and ev_ns:
        out["tokens_per_second"] = round(ev / (ev_ns / 1e9), 2)
    pe = obj.get("prompt_eval_count")
    if pe is not None:
        out["prompt_tokens"] = pe
    if ev is not None:
        out["output_tokens"] = ev
    load, pe_ns = obj.get("load_duration"), obj.get("prompt_eval_duration")
    if load is not None or pe_ns is not None:
        out["server_first_token_ms"] = round(((load or 0) + (pe_ns or 0)) / 1e6)
    if load:
        out["load_ms"] = round(load / 1e6)
    return out


def parse_chat_response(obj: dict) -> str:
    """Text of a non-streaming /api/chat response."""
    msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
    return str(msg.get("content") or "").strip()


# ------------------------------------------------------------------ choosing installed models
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*b\b", re.I)


def _params_b(tag: dict) -> float:
    detail = (tag.get("details") or {}).get("parameter_size") or ""
    m = _SIZE.search(str(detail)) or _SIZE.search(str(tag.get("name", "")))
    return float(m.group(1)) if m else 0.0


def choose_models(tags: dict, max_models: int = 3) -> dict:
    """From GET /api/tags, pick the models worth trying, in the order llm.py should try them.

    Returns {"models": [...], "coder": name|None, "fast": name|None, "skipped": [...]}. Embedding models are ignored.
    The best coder model goes first so coding questions use it (intelligence.rank_providers prefers *coder* models for
    code); a small general model follows for quick answers and Hindi/Hinglish."""
    items = [t for t in (tags.get("models") or []) if isinstance(t, dict) and t.get("name")]
    chat, skipped = [], []
    for t in items:
        name = str(t["name"])
        fam = " ".join([name, " ".join((t.get("details") or {}).get("families") or []), str((t.get("details") or {}).get("family", ""))]).lower()
        if re.search(r"embed|bge|nomic|minilm|e5-|rerank|clip|bert", fam):
            skipped.append(name)
        else:
            chat.append(t)
    coders = sorted((t for t in chat if "coder" in t["name"].lower() or "code" in t["name"].lower()), key=lambda t: -_params_b(t))
    general = sorted((t for t in chat if t not in coders), key=lambda t: _params_b(t))
    # Fast general model: the smallest one that is at least 1B (very tiny models answer poorly).
    fast = next((t for t in general if _params_b(t) >= 1.5), general[0] if general else None)
    ordered: list[str] = []
    for t in ([coders[0]] if coders else []) + ([fast] if fast else []) + [x for x in general if x is not fast][::-1] + coders[1:]:
        if t["name"] not in ordered:
            ordered.append(t["name"])
    return {"models": ordered[:max_models], "coder": coders[0]["name"] if coders else None,
            "fast": fast["name"] if fast else None, "skipped": skipped}
