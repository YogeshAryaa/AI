"""Dataset management (admin): search Hugging Face / Kaggle, preview, import into MongoDB, switch on/off, export for training."""
import os
import tempfile
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from . import dataset_formats as fmt
from . import dataset_store as store
from . import hub_clients as hub
from .auth import require_admin
from .config import cfg
from .db import db

router = APIRouter(prefix="/datasets", tags=["datasets"], dependencies=[Depends(require_admin)])


def _hub_error(e: hub.HubError) -> HTTPException:
    status = e.status if e.status in (401, 403, 404, 429) else 502
    return HTTPException(status, str(e))


class CredentialsIn(BaseModel):
    """Omit a field to keep it, send "" to remove it."""
    hf_token: str | None = Field(None, max_length=300)
    kaggle_username: str | None = Field(None, max_length=100)
    kaggle_key: str | None = Field(None, max_length=300)
    kaggle_token: str | None = Field(None, max_length=300)


class PreviewIn(BaseModel):
    source: Literal["hf", "kaggle"]
    ref: str = Field(..., max_length=200)
    config: str | None = Field(None, max_length=100)
    split: str | None = Field(None, max_length=100)


class MappingIn(BaseModel):
    kind: Literal["code", "text", "image"]
    instruction: str | None = None
    response: str | None = None
    lang: str | None = None
    image: str | None = None
    caption: str | None = None
    messages: str | None = None


class ImportIn(PreviewIn):
    kind: Literal["code", "text", "image"] | None = None
    mapping: MappingIn | None = None
    max_items: int = Field(5000, ge=1, le=1_000_000)
    namespace: str = "default"
    title: str | None = Field(None, max_length=120)
    license: str | None = Field(None, max_length=80)
    external_ok: bool | None = None


class PatchIn(BaseModel):
    enabled: bool | None = None
    external_ok: bool | None = None
    namespace: str | None = None
    title: str | None = Field(None, max_length=120)
    license: str | None = Field(None, max_length=80)


class RetrieveIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)


@router.get("/status")
async def status():
    return {"credentials": await store.cred_status(),
            "limits": {"max_items": cfg.dataset_max_items, "max_download_mb": cfg.dataset_max_mb, "max_image_mb": cfg.dataset_image_max_mb},
            "examples_in_prompts": cfg.dataset_examples, "export_formats": sorted(fmt.EXPORT_FORMATS)}


@router.put("/credentials")
async def set_credentials(body: CredentialsIn):
    await store.save_creds(body.hf_token, body.kaggle_username, body.kaggle_key, body.kaggle_token)
    return await store.cred_status()


@router.get("/presets")
async def presets():
    return store.PRESETS


@router.get("/search")
async def search(source: Literal["hf", "kaggle"], q: str = Query("", max_length=100), page: int = Query(1, ge=1, le=50)):
    creds = await store.get_creds()
    try:
        if source == "hf":
            return {"results": await hub.hf_search("datasets", q, creds)}
        return {"results": await hub.kaggle_search(q, creds, page)}
    except hub.HubError as e:
        raise _hub_error(e)


@router.post("/preview")
async def preview(body: PreviewIn):
    """What an import would read: the configs/splits, the columns, a few sample rows and the guessed column mapping."""
    creds = await store.get_creds()
    try:
        if body.source == "kaggle":
            ref = body.ref.lower()
            return {"source": "kaggle", "info": await hub.kaggle_view(ref, creds),
                    "note": "Kaggle files are inspected during the import (the zip is read in memory with size limits); "
                            "tables with instruction/response columns and image files are recognised automatically."}
        splits = await hub.hf_splits(body.ref, creds)
        try:
            config, split = store._pick_split(splits, body.config, body.split)
        except ValueError as e:
            raise HTTPException(400, str(e))
        page = await hub.hf_rows(body.ref, config, split, 0, 5, creds)
    except hub.HubError as e:
        raise _hub_error(e)
    rows = [r.get("row") or {} for r in page["rows"]]
    cols = [f.get("name", "") for f in page["features"]]
    mapping = fmt.detect_mapping(cols, rows, hub.feature_types(page["features"]))

    def short(v):
        if isinstance(v, dict):
            return {k: ("<bytes>" if isinstance(x, (bytes, bytearray)) else short(x)) for k, x in list(v.items())[:6]}
        return v[:300] if isinstance(v, str) else v

    return {"source": "hf", "splits": splits, "config": config, "split": split, "columns": cols, "total_rows": page["num_rows_total"],
            "sample": [{k: short(v) for k, v in r.items()} for r in rows[:3]], "suggested_mapping": mapping}


@router.post("/import", status_code=202)
async def start_import(body: ImportIn, admin=Depends(require_admin)):
    spec = body.model_dump()
    try:
        return await store.start_import(spec, admin.key_id)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/jobs")
async def jobs_list():
    docs = await db.rag_jobs.find({"kind": "dataset_import"}).sort("created_at", -1).limit(30).to_list(30)
    from . import jobs
    return [jobs.public(d) for d in docs]


@router.get("/jobs/{job_id}")
async def job_status(job_id: str):
    from . import jobs
    j = await jobs.get(job_id)
    if not j or j.get("kind") != "dataset_import":
        raise HTTPException(404, "Job not found")
    return j


@router.post("/jobs/{job_id}/cancel")
async def job_cancel(job_id: str):
    if not await store.cancel_job(job_id):
        raise HTTPException(404, "Job not found")
    return {"cancelling": True}


@router.post("/retrieve")
async def retrieve(body: RetrieveIn):
    """Preview: which examples (and image captions) would be offered to the AI for this question."""
    ex = await store.examples_for(body.question, None, 3)
    caps = await store.captions_for(body.question, None, 3)
    return {"language": fmt.question_lang(body.question),
            "examples": [{"source": e["source"], "lang": e["lang"], "external_ok": e["external_ok"], "instruction": e["instruction"][:400],
                          "response_chars": len(e["response"])} for e in ex],
            "image_captions": caps,
            "prompt_text_local_7b": fmt.render_examples(ex, 2500)}


@router.get("")
async def list_datasets():
    return await store.list_datasets()


@router.get("/{ds_id}")
async def one(ds_id: str):
    d = await store.get_dataset(ds_id)
    if not d:
        raise HTTPException(404, "Dataset not found")
    return d


@router.patch("/{ds_id}")
async def patch(ds_id: str, body: PatchIn):
    try:
        d = await store.patch_dataset(ds_id, body.model_dump(exclude_none=True))
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not d:
        raise HTTPException(404, "Dataset not found")
    return d


@router.delete("/{ds_id}")
async def remove(ds_id: str):
    if not await store.delete_dataset(ds_id):
        raise HTTPException(404, "Dataset not found")
    return {"deleted": True}


@router.get("/{ds_id}/items")
async def items(ds_id: str, skip: int = 0, limit: int = 20):
    if not await store.get_dataset(ds_id):
        raise HTTPException(404, "Dataset not found")
    return await store.list_items(ds_id, skip, limit)


@router.get("/{ds_id}/images/{image_id}")
async def image(ds_id: str, image_id: str):
    im = await store.get_image(ds_id, image_id)
    if not im:
        raise HTTPException(404, "Image not found")
    return Response(bytes(im["data"]), media_type=im["mime"], headers={"Cache-Control": "private, max-age=3600",
                                                                       "Content-Security-Policy": "default-src 'none'"})


@router.get("/{ds_id}/export")
async def export(ds_id: str, format: str = "magicoder"):
    """Training file. Code/text datasets: format magicoder | chat | alpaca (JSONL). Image datasets: a zip with images/ and
    metadata.jsonl (any `format` value). The dataset's licence and terms are in the file (dataset_card.json) or the
    response header X-Dataset-License."""
    ds = await store.get_dataset(ds_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    name = fmt.safe_filename(ds_id)
    if ds.get("kind") == "image":
        if (ds.get("image_count") or 0) > 50_000:
            raise HTTPException(413, "Too many pictures for one export; import a smaller subset")
        tmp = tempfile.NamedTemporaryFile(prefix="ds_export_", suffix=".zip", delete=False)
        try:
            await store.build_image_zip(ds_id, ds, tmp)
        except Exception:
            tmp.close()
            os.unlink(tmp.name)
            raise
        tmp.close()
        return FileResponse(tmp.name, media_type="application/zip", filename=f"{name}-images.zip",
                            background=BackgroundTask(os.unlink, tmp.name))
    if format not in fmt.EXPORT_FORMATS:
        raise HTTPException(400, "format must be one of: " + ", ".join(sorted(fmt.EXPORT_FORMATS)))
    return StreamingResponse(store.iter_export(ds_id, format), media_type="application/x-ndjson",
                             headers={"Content-Disposition": f'attachment; filename="{name}-{format}.jsonl"',
                                      "X-Dataset-License": (ds.get("license") or "unknown")[:80].encode("ascii", "ignore").decode()})
