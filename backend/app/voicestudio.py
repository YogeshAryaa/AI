"""Async client and settings store for VoiceStudio (https://github.com/debpalash/VoiceStudio)."""
from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

import httpx

from .config import cfg
from .db import db, utcnow
from .security import decrypt, encrypt, mask

log = logging.getLogger("rag.voicestudio")

AUDIO_FORMATS: dict[str, tuple[str, str]] = {
    "wav": ("audio/wav", "wav"),
    "mp3": ("audio/mpeg", "mp3"),
    "opus": ("audio/opus", "opus"),
    "flac": ("audio/flac", "flac"),
    "aac": ("audio/aac", "aac"),
    "pcm": ("audio/L16", "pcm"),
}
TRANSCRIBE_FORMATS = ("json", "text", "verbose_json", "srt", "vtt")
MAX_SPEECH_CHARS = 4096


class VoiceStudioError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def clean_url(raw: str) -> str:
    url = (raw or "").strip().rstrip("/")
    if not url:
        raise ValueError("VoiceStudio URL is required")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("VoiceStudio URL must start with http:// or https:// and include a host")
    return url


def plain_speech_text(text: str, limit: int = MAX_SPEECH_CHARS) -> str:
    """Turn Markdown answer text into clean spoken prose bounded to VoiceStudio's input limit."""
    s = (text or "").strip()
    if not s:
        return ""
    s = re.sub(r"```[\s\S]*?```", " Code snippet omitted. ", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"^\s{0,3}#{1,6}\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-*+]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", s)
    s = re.sub(r"\s*\n+\s*", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if len(s) <= limit:
        return s
    cut = s[:limit]
    for sep in (". ", "! ", "? ", "। ", " "):
        idx = cut.rfind(sep)
        if idx > limit // 2:
            return cut[: idx + (1 if sep.strip() else 0)].strip()
    return cut.strip()


def normalize_voices(payload: object) -> list[dict]:
    """Normalize VoiceStudio /v1/audio/voices or /profiles responses into a uniform list."""
    raw_items: list = []
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        for key in ("voices", "profiles", "data", "items"):
            val = payload.get(key)
            if isinstance(val, list):
                raw_items = val
                break
        if not raw_items and isinstance(payload.get("aliases"), list):
            raw_items = payload["aliases"]

    out: list[dict] = []
    seen: set[str] = set()
    for item in raw_items:
        if isinstance(item, str):
            vid = item.strip()
            if vid and vid not in seen:
                seen.add(vid)
                out.append({"id": vid, "name": vid, "kind": "preset", "engine": None, "language": None})
            continue
        if not isinstance(item, dict):
            continue
        vid = str(item.get("voice_id") or item.get("id") or item.get("profile_id") or item.get("name") or "").strip()
        if not vid or vid in seen:
            continue
        seen.add(vid)
        name = str(item.get("name") or item.get("display_name") or item.get("label") or vid).strip()
        out.append({
            "id": vid,
            "name": name,
            "kind": str(item.get("kind") or item.get("type") or "voice"),
            "engine": item.get("engine") or item.get("backend") or None,
            "language": item.get("language") or item.get("lang") or None,
        })
    return out


async def get_config(*, include_secret: bool = False) -> dict:
    doc = await db.settings.find_one({"_id": "voicestudio"}) or {}
    raw_url = doc.get("url") or cfg.voicestudio_url
    try:
        url = clean_url(raw_url)
    except ValueError:
        url = cfg.voicestudio_url.rstrip("/")
    enc_key = doc.get("api_key_enc") or ""
    api_key = decrypt(enc_key) if enc_key else (cfg.voicestudio_api_key or "")
    fmt = (doc.get("response_format") or cfg.voicestudio_format or "wav").lower()
    if fmt not in AUDIO_FORMATS:
        fmt = "wav"
    out = {
        "url": url,
        "has_api_key": bool(api_key),
        "masked_key": mask(api_key) if api_key else "",
        "default_model": (doc.get("default_model") or cfg.voicestudio_model or "tts-1").strip(),
        "default_voice": (doc.get("default_voice") or cfg.voicestudio_voice or "alloy").strip(),
        "response_format": fmt,
        "updated_at": doc.get("updated_at"),
    }
    if include_secret:
        out["api_key"] = api_key
    return out


async def save_config(
    url: str | None = None,
    api_key: str | None = None,
    default_model: str | None = None,
    default_voice: str | None = None,
    response_format: str | None = None,
) -> dict:
    updates: dict = {"updated_at": utcnow()}
    if url is not None:
        updates["url"] = clean_url(url)
    if api_key is not None:
        cleaned = api_key.strip()
        updates["api_key_enc"] = encrypt(cleaned) if cleaned else ""
    if default_model is not None and default_model.strip():
        updates["default_model"] = default_model.strip()
    if default_voice is not None and default_voice.strip():
        updates["default_voice"] = default_voice.strip()
    if response_format is not None:
        fmt = response_format.strip().lower()
        if fmt not in AUDIO_FORMATS:
            raise ValueError(f"Unsupported audio format '{fmt}'")
        updates["response_format"] = fmt
    await db.settings.update_one({"_id": "voicestudio"}, {"$set": updates}, upsert=True)
    return await get_config(include_secret=False)


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _error_detail(res: httpx.Response) -> str:
    try:
        j = res.json()
        if isinstance(j, dict):
            detail = j.get("detail") or j.get("error") or j.get("message")
            if isinstance(detail, dict):
                return str(detail.get("message") or detail)
            if detail:
                return str(detail)
    except Exception:
        pass
    return (res.text or res.reason_phrase or f"HTTP {res.status_code}")[:400]


def _raise_http(res: httpx.Response, context: str) -> None:
    msg = _error_detail(res)
    if res.status_code in (401, 403):
        raise VoiceStudioError(
            f"VoiceStudio authentication failed ({res.status_code}): {msg}. Set a valid VoiceStudio API key in Voice settings.",
            status=res.status_code,
        )
    if res.status_code in (400, 404, 422):
        raise VoiceStudioError(f"VoiceStudio rejected {context} ({res.status_code}): {msg}", status=res.status_code)
    raise VoiceStudioError(f"VoiceStudio {context} error ({res.status_code}): {msg}", status=502)


async def _request(method: str, path: str, *, timeout: float | None = None, **kwargs) -> httpx.Response:
    conf = await get_config(include_secret=True)
    url = conf["url"] + path
    headers = {**_headers(conf["api_key"]), **kwargs.pop("headers", {})}
    try:
        async with httpx.AsyncClient(timeout=timeout or cfg.voicestudio_timeout_seconds) as client:
            return await client.request(method, url, headers=headers, **kwargs)
    except httpx.ConnectError as e:
        raise VoiceStudioError(
            f"Cannot reach VoiceStudio at {conf['url']}. Start VoiceStudio or update its URL in Voice settings. ({e})",
            status=503,
        )
    except httpx.TimeoutException:
        raise VoiceStudioError(
            f"VoiceStudio at {conf['url']} timed out after {timeout or cfg.voicestudio_timeout_seconds}s.",
            status=504,
        )
    except httpx.HTTPError as e:
        raise VoiceStudioError(f"VoiceStudio request failed: {e}", status=502)


async def health() -> dict:
    conf = await get_config(include_secret=True)
    base = conf["url"]
    headers = _headers(conf["api_key"])
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{base}/health", headers=headers)
            if r.status_code in (401, 403):
                return {"reachable": True, "ok": False, "auth_error": True, "url": base, "error": _error_detail(r)}
            if r.status_code >= 400:
                return {"reachable": True, "ok": False, "url": base, "error": _error_detail(r)}
            info = None
            try:
                sys_r = await client.get(f"{base}/system/info", headers=headers)
                if sys_r.status_code == 200:
                    info = sys_r.json()
            except Exception:
                pass
            try:
                body = r.json()
            except Exception:
                body = {"status": "ok"}
            return {"reachable": True, "ok": True, "url": base, "health": body, "system": info}
    except httpx.HTTPError as e:
        return {"reachable": False, "ok": False, "url": base, "error": str(e)}


async def list_voices() -> list[dict]:
    res = await _request("GET", "/v1/audio/voices", timeout=15.0)
    if res.status_code >= 400:
        _raise_http(res, "voice listing")
    voices = normalize_voices(res.json())
    # Best-effort merge of native /profiles if VoiceStudio exposes them separately
    try:
        prof_res = await _request("GET", "/profiles", timeout=10.0)
        if prof_res.status_code == 200:
            existing = {v["id"] for v in voices}
            for p in normalize_voices(prof_res.json()):
                if p["id"] not in existing:
                    voices.append(p)
                    existing.add(p["id"])
    except VoiceStudioError:
        pass
    return voices


async def synthesize(
    text: str,
    *,
    voice: str | None = None,
    model: str | None = None,
    response_format: str | None = None,
    speed: float = 1.0,
) -> tuple[bytes, str, str, dict]:
    conf = await get_config(include_secret=False)
    cleaned = (text or "").strip()
    if not cleaned:
        raise VoiceStudioError("Text to speak cannot be empty", status=422)
    if len(cleaned) > MAX_SPEECH_CHARS:
        raise VoiceStudioError(f"Text exceeds {MAX_SPEECH_CHARS} characters (got {len(cleaned)})", status=422)

    fmt = (response_format or conf["response_format"] or "wav").lower()
    if fmt not in AUDIO_FORMATS:
        raise VoiceStudioError(f"Unsupported audio format '{fmt}'", status=422)
    mime, ext = AUDIO_FORMATS[fmt]
    chosen_voice = (voice or conf["default_voice"] or "alloy").strip()
    chosen_model = (model or conf["default_model"] or "tts-1").strip()

    payload = {
        "model": chosen_model,
        "voice": chosen_voice,
        "input": cleaned,
        "response_format": fmt,
        "speed": speed,
    }
    res = await _request("POST", "/v1/audio/speech", json=payload)
    if res.status_code >= 400:
        _raise_http(res, "speech generation")
    ctype = (res.headers.get("content-type") or "").lower()
    if "application/json" in ctype or "text/html" in ctype:
        raise VoiceStudioError(f"VoiceStudio returned {ctype} instead of audio: {_error_detail(res)}", status=502)
    if not res.content:
        raise VoiceStudioError("VoiceStudio returned empty audio", status=502)
    return res.content, mime, ext, {"voice": chosen_voice, "model": chosen_model, "format": fmt}


async def transcribe(
    filename: str,
    data: bytes,
    *,
    language: str | None = None,
    response_format: str = "json",
    model: str = "whisper-1",
) -> dict:
    if not data:
        raise VoiceStudioError("Empty audio file", status=422)
    fmt = (response_format or "json").lower()
    if fmt not in TRANSCRIBE_FORMATS:
        raise VoiceStudioError(f"Unsupported transcription format '{fmt}'", status=422)

    form_data: dict[str, str] = {"model": model or "whisper-1", "response_format": fmt}
    if language and language.strip():
        form_data["language"] = language.strip()

    res = await _request(
        "POST",
        "/v1/audio/transcriptions",
        data=form_data,
        files={"file": (filename or "audio.wav", data)},
    )
    if res.status_code >= 400:
        _raise_http(res, "transcription")

    ctype = (res.headers.get("content-type") or "").lower()
    if "application/json" in ctype or fmt in ("json", "verbose_json"):
        try:
            body = res.json()
            text = body.get("text") if isinstance(body, dict) else str(body)
            return {"filename": filename, "text": text or "", "format": fmt, "raw": body}
        except Exception:
            pass
    return {"filename": filename, "text": res.text, "format": fmt, "raw": None}


async def create_profile(
    *,
    name: str,
    kind: str,
    ref_audio: bytes | None = None,
    ref_filename: str | None = None,
    ref_text: str | None = None,
    description: str | None = None,
    language: str | None = None,
) -> dict:
    form: dict[str, str] = {"name": name.strip(), "kind": kind}
    if ref_text and ref_text.strip():
        form["ref_text"] = ref_text.strip()
    if description and description.strip():
        form["description"] = description.strip()
    if language and language.strip():
        form["language"] = language.strip()

    files = {"ref_audio": (ref_filename or "reference.wav", ref_audio)} if ref_audio else None
    if files:
        res = await _request("POST", "/profiles", data=form, files=files)
    else:
        res = await _request("POST", "/profiles", json=form)
    if res.status_code >= 400:
        _raise_http(res, "profile creation")
    try:
        return res.json()
    except Exception:
        return {"ok": True, "detail": res.text}

