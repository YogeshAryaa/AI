"""VoiceStudio API routes: status, settings, voice listing, text-to-speech, transcription, and voice profiles."""
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import voicestudio as vs
from .auth import Principal, require, require_admin
from .config import cfg
from .db import db
from .media import _slug, save_file

router = APIRouter(prefix="/voice", tags=["voice"])


def _http_err(e: vs.VoiceStudioError) -> HTTPException:
    return HTTPException(e.status, str(e))


class VoiceSettingsIn(BaseModel):
    url: str | None = Field(default=None, max_length=300)
    api_key: str | None = Field(default=None, max_length=300)  # None = keep existing, "" = clear
    default_model: str | None = Field(default=None, max_length=80)
    default_voice: str | None = Field(default=None, max_length=120)
    response_format: Literal["wav", "mp3", "opus", "flac", "aac", "pcm"] | None = None


class SpeechIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    voice: str | None = Field(default=None, max_length=120)
    model: str | None = Field(default=None, max_length=80)
    response_format: Literal["wav", "mp3", "opus", "flac", "aac", "pcm"] | None = None
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    plain_text: bool = True
    conversation_id: str | None = Field(default=None, max_length=64)


@router.get("/status")
async def status(p: Principal = Depends(require("chat"))):
    conf = await vs.get_config(include_secret=False)
    h = await vs.health()
    return {
        **conf,
        "health": h,
        "formats": sorted(vs.AUDIO_FORMATS),
        "transcribe_formats": list(vs.TRANSCRIBE_FORMATS),
    }


@router.put("/settings")
async def update_settings(body: VoiceSettingsIn, p: Principal = Depends(require_admin)):
    try:
        conf = await vs.save_config(
            url=body.url,
            api_key=body.api_key,
            default_model=body.default_model,
            default_voice=body.default_voice,
            response_format=body.response_format,
        )
    except ValueError as e:
        raise HTTPException(422, str(e))
    h = await vs.health()
    return {**conf, "health": h}


@router.get("/voices")
async def voices(p: Principal = Depends(require("chat"))):
    try:
        return {"voices": await vs.list_voices()}
    except vs.VoiceStudioError as e:
        raise _http_err(e)


@router.post("/speech")
async def speech(body: SpeechIn, p: Principal = Depends(require("chat"))):
    text = vs.plain_speech_text(body.text) if body.plain_text else body.text.strip()
    if not text:
        raise HTTPException(422, "Nothing speakable left after formatting")
    try:
        audio_bytes, mime, ext, meta = await vs.synthesize(
            text,
            voice=body.voice,
            model=body.model,
            response_format=body.response_format,
            speed=body.speed,
        )
    except vs.VoiceStudioError as e:
        raise _http_err(e)

    try:
        f = await save_file(
            p.key_id,
            None,
            body.conversation_id,
            "audio",
            _slug(text[:48], ext),
            mime,
            audio_bytes,
            recipe={"text": text[:240], **meta},
            label=meta["voice"],
        )
    except ValueError as e:
        raise HTTPException(413, str(e))
    return {"files": [f], **meta}


def _studio_audio(p: Principal) -> dict:
    return {"owner": p.key_id, "conversation_id": None, "kind": "audio"}


@router.get("/audio")
async def list_audio(limit: int = 40, skip: int = 0, p: Principal = Depends(require("chat"))):
    cur = (
        db.rag_files.find(_studio_audio(p), {"data": 0})
        .sort("created_at", -1)
        .skip(max(0, skip))
        .limit(max(1, min(limit, 100)))
    )
    return [
        {
            "id": d["_id"],
            "kind": d["kind"],
            "name": d["name"],
            "mime": d["mime"],
            "size": d["size"],
            "url": f"/files/{d['_id']}",
            "label": d.get("label"),
            "created_at": d["created_at"],
            "recipe": d.get("recipe"),
        }
        async for d in cur
    ]


@router.delete("/audio/{fid}")
async def delete_audio(fid: str, p: Principal = Depends(require("chat"))):
    res = await db.rag_files.delete_one({"_id": fid, **_studio_audio(p)})
    if not res.deleted_count:
        raise HTTPException(404, "Audio file not found")
    return {"deleted": True}


@router.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form(default=""),
    response_format: str = Form(default="json"),
    model: str = Form(default="whisper-1"),
    p: Principal = Depends(require("chat")),
):
    if not file or not file.filename:
        raise HTTPException(400, "Audio file is required")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > cfg.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"{file.filename} is larger than {cfg.max_upload_mb} MB")
    try:
        return await vs.transcribe(
            file.filename,
            data,
            language=language or None,
            response_format=response_format,
            model=model,
        )
    except vs.VoiceStudioError as e:
        raise _http_err(e)


@router.post("/profiles")
async def create_profile(
    name: str = Form(..., min_length=1, max_length=100),
    kind: Literal["clone", "design"] = Form(...),
    ref_text: str = Form(default=""),
    description: str = Form(default=""),
    language: str = Form(default=""),
    ref_audio: UploadFile | None = File(default=None),
    p: Principal = Depends(require_admin),
):
    audio_bytes: bytes | None = None
    audio_name: str | None = None
    if ref_audio and ref_audio.filename:
        audio_bytes = await ref_audio.read()
        audio_name = ref_audio.filename
        if len(audio_bytes) > cfg.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"{ref_audio.filename} is larger than {cfg.max_upload_mb} MB")
    if kind == "clone" and not audio_bytes:
        raise HTTPException(422, "Reference audio file is required when kind is 'clone'")
    if kind == "design" and not description.strip():
        raise HTTPException(422, "Voice description is required when kind is 'design'")
    try:
        return await vs.create_profile(
            name=name,
            kind=kind,
            ref_audio=audio_bytes,
            ref_filename=audio_name,
            ref_text=ref_text,
            description=description,
            language=language,
        )
    except vs.VoiceStudioError as e:
        raise _http_err(e)

