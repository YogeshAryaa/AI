import asyncio

from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from app.api.deps import ApiError, get_pipeline, require_api_key
from app.config import get_settings
from app.schemas.requests import GenerateRequest
from app.schemas.responses import GenerateResponse

router = APIRouter()


@router.post("/v1/generate-answer", response_model=GenerateResponse, dependencies=[Depends(require_api_key)])
async def generate_answer(req: GenerateRequest, request: Request, pipeline=Depends(get_pipeline)):
    sem: asyncio.Semaphore = request.app.state.semaphore
    timeout = get_settings().request_timeout
    async with sem:  # configurable concurrency
        try:
            return await asyncio.wait_for(run_in_threadpool(pipeline.generate, req), timeout=timeout)
        except asyncio.TimeoutError:
            raise ApiError(504, "timeout", f"generation exceeded {timeout:g}s")
