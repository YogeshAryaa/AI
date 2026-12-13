from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.api.deps import get_pipeline, require_api_key
from app.config import get_settings

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/ready")
async def ready(pipeline=Depends(get_pipeline)):
    r = pipeline.ready()
    return JSONResponse(r, status_code=200 if r["ready"] else 503)


@router.get("/v1/model-info", dependencies=[Depends(require_api_key)])
async def model_info(pipeline=Depends(get_pipeline)):
    return pipeline.model_info()


@router.get("/v1/supported-languages", dependencies=[Depends(require_api_key)])
async def supported_languages():
    s = get_settings()
    langs = s.languages.get("supported", {})
    return {"default": s.default_language,
            "languages": [{"code": k, "name": v.get("name"), "script": v.get("script")} for k, v in langs.items()],
            "note": "Listed languages are handled by the pipeline. Measured quality per language comes from "
                    "training/evaluate.py; do not assume parity between languages."}
