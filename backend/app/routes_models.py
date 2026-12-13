"""Model management (admin): what Ollama has installed, download / remove models, find GGUF models on Hugging Face,
choose which model answers first. The Ollama server is the one configured under Providers."""
import json

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import dataset_store, hub_clients as hub, local_image, media, model_manager as mm
from .auth import require_admin
from .config import cfg
from .db import db

router = APIRouter(prefix="/models", tags=["models"], dependencies=[Depends(require_admin)])


class PullIn(BaseModel):
    model: str = Field(..., min_length=1, max_length=200)
    provider_id: str | None = None


class UseIn(PullIn):
    pass


async def _provider(pid: str | None) -> dict:
    try:
        return await mm.ollama_provider(pid)
    except mm.ModelError as e:
        raise HTTPException(400, str(e))


@router.get("/overview")
async def overview(provider_id: str | None = None):
    """Everything the Models screen needs in one call. Works even when Ollama is not reachable (then `ollama.reachable` is false)."""
    out: dict = {"recommended": mm.RECOMMENDED, "ollama": {"configured": False, "reachable": False, "installed": [], "running": []},
                 "image": {"chain": media.image_chain(), "local_model": cfg.image_local_model, "local_installed": local_image.installed(),
                           "ollama_model": cfg.image_ollama_model}}
    try:
        p = await mm.ollama_provider(provider_id)
    except mm.ModelError as e:
        out["ollama"]["problem"] = str(e)
        return out
    out["ollama"].update(configured=True, provider_id=str(p["_id"]), url=mm._root(p), answering_models=[m.strip() for m in (p.get("model") or "").split(",") if m.strip()])
    try:
        have = await mm.installed(p)
        out["ollama"].update(reachable=True, installed=have, running=await mm.running(p))
        out["recommended"] = mm.mark_installed(mm.RECOMMENDED, have)
    except mm.ModelError as e:
        out["ollama"]["problem"] = str(e)
    return out


@router.get("/hf-search")
async def hf_search(q: str = Query(..., min_length=2, max_length=100)):
    """GGUF models on Hugging Face that Ollama can download directly (name hf.co/owner/repo)."""
    try:
        found = await hub.hf_search("models", q, await dataset_store.get_creds(), gguf=True)
    except hub.HubError as e:
        raise HTTPException(e.status if e.status in (401, 403, 404, 429) else 502, str(e))
    return {"results": [{**m, "ollama_name": mm.hf_pull_name(m["id"])} for m in found]}


@router.post("/pull")
async def pull(body: PullIn):
    """Download a model. The answer is a stream of JSON lines: {"status","percent","completed","total"} ... and finally
    {"status":"success"} (or {"status":"error","error":...}). Closing the connection stops the download; starting it again resumes."""
    if not mm.valid_model_name(body.model):
        raise HTTPException(400, "Invalid model name. Use e.g. magicoder:7b, qwen2.5-coder:3b or hf.co/owner/repo:Q4_K_M")
    p = await _provider(body.provider_id)

    async def lines():
        try:
            async for ev in mm.pull(p, body.model):
                yield json.dumps(ev) + "\n"
        except mm.ModelError as e:
            yield json.dumps({"status": "error", "error": str(e)}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@router.delete("/{name:path}")
async def remove(name: str, provider_id: str | None = None):
    p = await _provider(provider_id)
    try:
        await mm.delete(p, name)
    except mm.ModelError as e:
        raise HTTPException(400, str(e))
    return {"deleted": name}


@router.post("/use")
async def use(body: UseIn):
    """Make this installed model the first one the app tries on that Ollama provider (the others stay as backups)."""
    p = await _provider(body.provider_id)
    if not mm.valid_model_name(body.model):
        raise HTTPException(400, "Invalid model name")
    try:
        have = {m["name"] for m in await mm.installed(p)}
    except mm.ModelError as e:
        raise HTTPException(502, str(e))
    if body.model not in have and f"{body.model}:latest" not in have:
        raise HTTPException(404, "That model is not installed on the Ollama server yet: pull it first")
    models = mm.put_first(p.get("model", ""), body.model)
    await db.providers.update_one({"_id": p["_id"]}, {"$set": {"model": models}})
    return {"provider_id": str(p["_id"]), "models": models}
