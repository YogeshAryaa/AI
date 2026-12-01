"""Small authenticated client for a separately running VoiceStudio speech service."""
from __future__ import annotations

import json
from urllib.parse import urlparse

import httpx

from .config import cfg
from .media import MAX_FILE_BYTES


class VoiceStudioError(RuntimeError):
    pass


def _url(path: str) -> str:
    return cfg.voicestudio_url.strip().rstrip("/") + path


def _headers() -> dict[str, str]:
    headers = {}
    key = cfg.voicestudio_api_key.strip()
    if key:
        parsed = urlparse(cfg.voicestudio_url)
        if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise VoiceStudioError("VoiceStudio API keys require HTTPS for non-local servers")
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _message(response: httpx.Response) -> str:
    try:
        body = response.json()
        return (body.get("error", {}).get("message") or body.get("detail")
                or json.dumps(body)[:500])
    except Exception:
        return response.text[:500] or f"HTTP {response.status_code}"


async def status() -> dict:
    timeout = httpx.Timeout(8.0, connect=3.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(_url("/health"), headers=_headers())
            response.raise_for_status()
            return {"connected": True}
    except VoiceStudioError as exc:
        return {"connected": False, "error": str(exc)}
    except Exception as exc:
        return {"connected": False, "error": f"VoiceStudio is unavailable ({type(exc).__name__})"}


async def voices() -> list[dict]:
    timeout = httpx.Timeout(12.0, connect=3.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(_url("/v1/audio/voices"), headers=_headers())
            if not response.is_success:
                raise VoiceStudioError(_message(response))
            body = response.json()
    except VoiceStudioError:
        raise
    except Exception as exc:
        raise VoiceStudioError(f"Could not load VoiceStudio voices ({type(exc).__name__})") from exc
    values = body if isinstance(body, list) else body.get("voices", body.get("data", []))
    if not isinstance(values, list):
        raise VoiceStudioError("VoiceStudio returned an unsupported voice list")
    return [{"id": str(row.get("voice_id") or row.get("id") or row.get("name") or ""),
             "name": str(row.get("name") or row.get("voice_id") or row.get("id") or "Voice")}
            for row in values if isinstance(row, dict) and (row.get("voice_id") or row.get("id") or row.get("name"))]


async def synthesize(text: str, voice: str, model: str, response_format: str, instructions: str = "") -> tuple[bytes, str]:
    payload = {"model": model or "tts-1", "voice": voice or "alloy", "input": text,
               "response_format": response_format}
    if instructions.strip():
        payload["instructions"] = instructions.strip()
    timeout = httpx.Timeout(cfg.voicestudio_timeout_seconds, connect=5.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", _url("/v1/audio/speech"), headers=_headers(), json=payload) as response:
                if not response.is_success:
                    data = await response.aread()
                    raise VoiceStudioError(_message(httpx.Response(response.status_code, content=data,
                                                                   headers=response.headers)))
                content_type = response.headers.get("content-type", "audio/mpeg").split(";", 1)[0]
                chunks, total = [], 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > MAX_FILE_BYTES:
                        raise VoiceStudioError("Generated audio exceeds the app's 12 MB file limit")
                    chunks.append(chunk)
                data = b"".join(chunks)
                if not data:
                    raise VoiceStudioError("VoiceStudio returned an empty audio file")
                return data, content_type
    except VoiceStudioError:
        raise
    except Exception as exc:
        raise VoiceStudioError(f"VoiceStudio speech generation failed ({type(exc).__name__})") from exc


async def transcribe(filename: str, mime: str, data: bytes) -> dict:
    safe_name = (filename or "recording").replace("\\", "/").rsplit("/", 1)[-1][:180] or "recording"
    timeout = httpx.Timeout(cfg.voicestudio_timeout_seconds, connect=5.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                _url("/v1/audio/transcriptions"), headers=_headers(),
                files={"file": (safe_name, data, mime or "application/octet-stream")},
                data={"model": "whisper-1", "response_format": "json"},
            )
            if not response.is_success:
                raise VoiceStudioError(_message(response))
            result = response.json()
            if not isinstance(result, dict):
                raise VoiceStudioError("VoiceStudio returned an unsupported transcription response")
            return result
    except VoiceStudioError:
        raise
    except Exception as exc:
        raise VoiceStudioError(f"VoiceStudio transcription failed ({type(exc).__name__})") from exc
