"""Task-aware router over OpenAI-compatible chat APIs.

Provider choice is ranked by task profile and configured model-family hints, with configured
priority as a tie-breaker. Cool-downs and rate limits remain shared through MongoDB.
Model-name matching is heuristic; it does not measure or improve the underlying model weights.

Providers that point at Ollama use Ollama's native /api/chat (context size, keep_alive and answer cap per request;
see ollama.py). Every other provider uses the OpenAI-compatible /chat/completions. Callers may pass `messages_for`
to build the prompt per provider, so a small local model gets a short prompt and only trusted providers see database context.
"""
import json
import time
from typing import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from . import limits, intelligence, ollama
from .config import cfg
from .db import db, utcnow
from .security import decrypt

DEFAULT_TIMEOUT = 60


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str


class AllProvidersFailed(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors) or "no providers available")


def _models_of(p: dict) -> list[str]:
    """`model` may hold several comma-separated models, tried in order."""
    return [m.strip() for m in str(p.get("model", "")).split(",") if m.strip()]



def _skey(pid: str, model: str) -> str:
    return f"{pid}|{model}"


def _timeout(p: dict) -> httpx.Timeout:
    t = float(p.get("timeout_seconds") or DEFAULT_TIMEOUT)
    return httpx.Timeout(t, connect=min(10.0, t))


# ------------------------------------------------------------ shared provider state
async def load_states(pids: list[str] | None = None) -> dict[str, dict]:
    q = {} if pids is None else {"pid": {"$in": pids}}
    return {d["_id"]: d async for d in db.rag_provider_state.find(q)}


def _cooldown_left(states: dict, pid: str, model: str) -> int:
    s = states.get(_skey(pid, model))
    left = (s["open_until"] - time.time()) if s else 0
    return int(left) + 1 if left > 0 else 0


def provider_status(p: dict, states: dict) -> dict:
    """A provider is 'cooling down' only if EVERY one of its models is paused."""
    pid = str(p["_id"])
    lefts = [_cooldown_left(states, pid, m) for m in _models_of(p)]
    if lefts and all(x > 0 for x in lefts):
        return {"state": "cooling_down", "retry_in_seconds": min(lefts)}
    return {"state": "ready", "retry_in_seconds": 0}


async def _available(p: dict, states: dict) -> tuple[bool, str]:
    pid = str(p["_id"])
    left = _cooldown_left(states, pid, p["model"])
    if left > 0:
        return False, f"{p['model']} cooling down for {left}s"
    if p.get("rpm_limit") and (await limits.count(f"prov:{pid}", 60)) >= p["rpm_limit"]:
        return False, "per-minute limit reached"
    if p.get("rpd_limit") and (await limits.count(f"prov:{pid}", 86400)) >= p["rpd_limit"]:
        return False, "daily limit reached"
    return True, ""


async def _count_call(p: dict) -> None:
    pid = str(p["_id"])
    if p.get("rpm_limit"):
        await limits.hit(f"prov:{pid}", 60, 1 << 30)
    if p.get("rpd_limit"):
        await limits.hit(f"prov:{pid}", 86400, 1 << 30)


def _ewma(old, new: float | None) -> float | None:
    if new is None:
        return old
    return round(new if not old else 0.7 * float(old) + 0.3 * new, 1)


async def _ok(p: dict, states: dict, ttft_ms: float | None = None, tps: float | None = None) -> None:
    key = _skey(str(p["_id"]), p["model"])
    if key in states:
        await db.rag_provider_state.delete_one({"_id": key})
        states.pop(key, None)
    stats = p.get("stats") or {}
    sets: dict = {"stats.last_used": utcnow()}
    if ttft_ms is not None:   # moving averages of measured speed; intelligence.model_score uses ttft_ms for quick tasks
        sets["stats.ttft_ms"] = _ewma(stats.get("ttft_ms"), ttft_ms)
    if tps is not None:
        sets["stats.tokens_per_second"] = _ewma(stats.get("tokens_per_second"), tps)
    await db.providers.update_one({"_id": p["_id"]}, {"$inc": {"stats.success": 1}, "$set": sets})


async def _fail(p: dict, states: dict, status: int | None, retry_after: str | None, err: str) -> None:
    pid = str(p["_id"])
    key = _skey(pid, p["model"])
    fails = states.get(key, {}).get("fails", 0) + 1
    cooldown = 0
    if status == 429:
        try:
            cooldown = min(int(float(retry_after)), 3600) if retry_after else 60
        except ValueError:
            cooldown = 60
    elif status in (401, 403):
        cooldown = 600
    elif status == 404:  # model retired / renamed: skip it for a while, try the next one
        cooldown = 1800
    elif fails >= 3:
        cooldown = min(60 * fails, 600)
    state = {"pid": pid, "fails": fails, "open_until": time.time() + cooldown if cooldown else 0}
    states[key] = state
    await db.rag_provider_state.update_one({"_id": key}, {"$set": state}, upsert=True)
    await db.providers.update_one(
        {"_id": p["_id"]},
        {"$inc": {"stats.failure": 1},
         "$set": {"stats.last_error": f"{status or 'ERR'}: {err}"[:300], "stats.last_error_at": datetime.now(timezone.utc)}},
    )


async def load_providers(require_trusted: bool = False) -> list[dict]:
    q: dict = {"enabled": True}
    if require_trusted:
        q["trusted"] = True
    docs = await db.providers.find(q).sort("priority", 1).to_list(100)
    out: list[dict] = []
    for d in docs:
        d["api_key"] = decrypt(d.get("api_key_enc", "")) if d.get("api_key_enc") else ""
        for m in _models_of(d):  # one attempt per model, in the order written
            out.append({**d, "model": m})
    return out


def _request(p: dict, messages: list[dict], stream: bool, temperature: float, max_tokens: int | None):
    """(url, headers, body, native). Native = Ollama's own API, otherwise the OpenAI-compatible one."""
    if cfg.ollama_native and ollama.is_ollama(p):
        url, headers, body = ollama.chat_request(p, messages, stream, temperature, max_tokens,
                                                 cfg.ollama_keep_alive, cfg.ollama_num_ctx)
        return url, headers, body, True
    headers = {"Content-Type": "application/json", **(p.get("extra_headers") or {})}
    if p.get("api_key"):
        headers["Authorization"] = f"Bearer {p['api_key']}"
    body = {"model": p["model"], "messages": messages, "temperature": temperature, "stream": stream}
    if max_tokens:
        body["max_tokens"] = max_tokens
    return p["base_url"].rstrip("/") + "/chat/completions", headers, body, False


def _no_providers(require_trusted: bool) -> AllProvidersFailed:
    return AllProvidersFailed(["no enabled local/trusted providers" if require_trusted else "no enabled providers"])


async def _events(r, native: bool):
    """One stream format in, one out: {"text"} | {"done", "stats"} | {"error"}."""
    async for line in r.aiter_lines():
        if native:
            ev = ollama.parse_line(line)
            if ev["error"]:
                yield {"error": str(ev["error"])[:200]}
                return
            if ev["text"]:
                yield {"text": ev["text"]}
            if ev["done"]:
                yield {"done": True, "stats": ev["stats"]}
                return
        else:
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                yield {"done": True, "stats": {}}
                return
            try:
                delta = json.loads(payload)["choices"][0].get("delta", {}).get("content")
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            if delta:
                yield {"text": delta}


# ------------------------------------------------------------ public API
async def chat(messages: list[dict], require_trusted: bool = False, temperature: float = 0.2,
               max_tokens: int | None = 1024, profile: str = "balanced",
               messages_for: Callable[[dict], list[dict]] | None = None) -> LLMResult:
    providers = intelligence.rank_providers(await load_providers(require_trusted), profile)
    if not providers:
        raise _no_providers(require_trusted)
    states = await load_states()
    errors: list[str] = []
    async with httpx.AsyncClient() as client:
        for p in providers:
            ok, why = await _available(p, states)
            if not ok:
                errors.append(f"{p['name']}: {why}")
                continue
            await _count_call(p)
            try:
                msgs = messages_for(p) if messages_for else messages
                url, headers, body, native = _request(p, msgs, False, temperature, max_tokens)
                t0 = time.perf_counter()
                r = await client.post(url, headers=headers, json=body, timeout=_timeout(p))
                if r.status_code == 200:
                    data = r.json()
                    text = ollama.parse_chat_response(data) if native else (data["choices"][0]["message"].get("content") or "").strip()
                    await _ok(p, states)
                    return LLMResult(text, p["name"], p["model"])
                await _fail(p, states, r.status_code, r.headers.get("retry-after"), r.text[:200])
                errors.append(f"{p['name']}: HTTP {r.status_code}")
            except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as e:
                await _fail(p, states, None, None, repr(e))
                errors.append(f"{p['name']}: {type(e).__name__}")
    raise AllProvidersFailed(errors)


async def stream_chat(messages: list[dict], require_trusted: bool = False, temperature: float = 0.3,
                      max_tokens: int | None = 1500, profile: str = "balanced",
                      messages_for: Callable[[dict], list[dict]] | None = None):
    """Yields {"type":"meta"|"token"|"error"}. Fails over to the next provider only before the first token.
    `messages_for(provider)` (optional) builds the prompt for the provider about to be tried."""
    providers = intelligence.rank_providers(await load_providers(require_trusted), profile)
    if not providers:
        raise _no_providers(require_trusted)
    states = await load_states()
    errors: list[str] = []
    async with httpx.AsyncClient() as client:
        for p in providers:
            ok, why = await _available(p, states)
            if not ok:
                errors.append(f"{p['name']}: {why}")
                continue
            await _count_call(p)
            started = False
            try:
                msgs = messages_for(p) if messages_for else messages
                url, headers, body, native = _request(p, msgs, True, temperature, max_tokens)
                t0 = time.perf_counter()
                ttft = tps = None
                failed = ""
                async with client.stream("POST", url, headers=headers, json=body, timeout=_timeout(p)) as r:
                    if r.status_code != 200:
                        detail = (await r.aread()).decode(errors="ignore")[:200]
                        await _fail(p, states, r.status_code, r.headers.get("retry-after"), detail)
                        errors.append(f"{p['name']}: HTTP {r.status_code}")
                        continue
                    async for ev in _events(r, native):
                        if "error" in ev:
                            failed = ev["error"]
                            break
                        if "text" in ev:
                            if not started:
                                started = True
                                ttft = (time.perf_counter() - t0) * 1000
                                yield {"type": "meta", "provider": p["name"], "model": p["model"]}
                            yield {"type": "token", "text": ev["text"]}
                        elif ev.get("done"):
                            tps = ev["stats"].get("tokens_per_second")
                if failed:
                    await _fail(p, states, None, None, failed)
                    if started:
                        yield {"type": "error", "message": f"{p['name']} stopped mid-answer"}
                        return
                    errors.append(f"{p['name']}: {failed[:80]}")
                    continue
                if started:
                    await _ok(p, states, ttft, tps)
                    return
                await _fail(p, states, None, None, "empty stream")
                errors.append(f"{p['name']}: empty response")
            except httpx.HTTPError as e:
                await _fail(p, states, None, None, repr(e))
                if started:
                    yield {"type": "error", "message": f"{p['name']} dropped mid-answer"}
                    return
                errors.append(f"{p['name']}: {type(e).__name__}")
    raise AllProvidersFailed(errors)


async def warm_ollama() -> list[dict]:
    """Load the first model of every enabled Ollama provider into memory so the first question is not slow.
    Safe to call repeatedly; returns [{provider, model, ok, ms | error}]."""
    out: list[dict] = []
    if not (cfg.ollama_native and cfg.ollama_warmup):
        return out
    try:
        providers = await load_providers()
    except Exception:  # database not ready yet
        return out
    seen: set[str] = set()
    async with httpx.AsyncClient() as client:
        for p in providers:
            pid = str(p["_id"])
            if pid in seen or not ollama.is_ollama(p):
                continue
            seen.add(pid)   # load_providers lists one entry per model; warm only the first (the admin's top choice)
            t0 = time.perf_counter()
            try:
                url, headers, body = ollama.warmup_request(p, cfg.ollama_keep_alive, cfg.ollama_num_ctx)
                r = await client.post(url, headers=headers, json=body, timeout=_timeout(p))
                out.append({"provider": p["name"], "model": p["model"], "ok": r.status_code == 200,
                            "ms": int((time.perf_counter() - t0) * 1000), **({} if r.status_code == 200 else {"error": f"HTTP {r.status_code}"})})
            except httpx.HTTPError as e:
                out.append({"provider": p["name"], "model": p["model"], "ok": False, "error": type(e).__name__})
    return out


async def ollama_tags(p: dict) -> dict:
    """Installed models of an Ollama server and which ones to use (see ollama.choose_models)."""
    headers = dict(p.get("extra_headers") or {})
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(ollama.native_root(p["base_url"]) + "/api/tags", headers=headers)
        r.raise_for_status()
        tags = r.json()
    return {**ollama.choose_models(tags), "installed": sorted(str(m.get("name")) for m in tags.get("models", []) if m.get("name"))}


async def test_provider(p: dict) -> dict:
    results: dict[str, dict] = {}
    async with httpx.AsyncClient() as client:
        for m in _models_of(p):
            start = time.time()
            try:
                url, headers, body, _native = _request(
                    {**p, "model": m}, [{"role": "user", "content": "Reply with the single word: OK"}], False, 0, 10
                )
                r = await client.post(url, headers=headers, json=body, timeout=_timeout(p))
                ms = int((time.time() - start) * 1000)
                if r.status_code == 200:
                    results[m] = {"ok": True, "latency_ms": ms}
                    await db.rag_provider_state.delete_one({"_id": _skey(str(p["_id"]), m)})
                else:
                    results[m] = {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:150]}"}
            except httpx.HTTPError as e:
                results[m] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    if not results:
        return {"ok": False, "error": "No model set"}
    good = [m for m, r in results.items() if r["ok"]]
    bad = [f"{m} ({r['error']})" for m, r in results.items() if not r["ok"]]
    if good:
        note = "Working: " + ", ".join(good) + ("" if not bad else " | Failed: " + "; ".join(bad))
        return {"ok": True, "latency_ms": results[good[0]]["latency_ms"], "note": note}
    return {"ok": False, "error": " | ".join(bad)}


async def list_models(p: dict) -> list[str]:
    headers = dict(p.get("extra_headers") or {})
    if p.get("api_key"):
        headers["Authorization"] = f"Bearer {p['api_key']}"
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(p["base_url"].rstrip("/") + "/models", headers=headers)
        r.raise_for_status()
        data = r.json()
    items = data.get("data") or data.get("models") or []
    ids = []
    for m in items:
        mid = (m.get("id") or m.get("name")) if isinstance(m, dict) else m
        if mid:
            ids.append(str(mid).removeprefix("models/"))
    return sorted(ids)
