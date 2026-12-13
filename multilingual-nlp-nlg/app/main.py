from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import feedback, generate, health, sessions
from app.api.deps import ApiError
from app.config import get_settings
from app.pipeline import Pipeline

log = logging.getLogger("nlpnlg")


def _err(status: int, code: str, message: str, request: Request) -> JSONResponse:
    rid = getattr(request.state, "request_id", "")
    return JSONResponse({"error": {"code": code, "message": message, "request_id": rid}}, status_code=status,
                        headers={"X-Request-ID": rid})


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    s = get_settings()
    logging.basicConfig(level=s.log_level, format='{"ts":"%(asctime)s","lvl":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}')

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or Pipeline(s)
        app.state.semaphore = asyncio.Semaphore(s.max_concurrency)
        log.info("service started; models=%s", app.state.pipeline.model_info()["nlg"])
        yield
        app.state.pipeline.close()   # graceful shutdown: unload model, close redis
        log.info("service stopped")

    app = FastAPI(title="Multilingual NLP + NLG Answer Engine", version="1.0.0", lifespan=lifespan)
    if s.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["X-API-Key", "Content-Type", "X-Request-ID"])

    hits: dict[str, deque] = defaultdict(deque)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        path = request.url.path
        limit_bytes = s.thresholds["api"]["max_request_bytes"]
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > limit_bytes:
            return _err(413, "payload_too_large", f"request body exceeds {limit_bytes} bytes", request)
        if path not in ("/health", "/ready"):
            who = request.headers.get("x-api-key", "") or (request.client.host if request.client else "?")
            now, dq = time.time(), hits[who[:64]]
            while dq and dq[0] < now - 60:
                dq.popleft()
            if len(dq) >= s.thresholds["api"]["rate_limit_per_minute"]:
                r = _err(429, "rate_limited", "too many requests", request)
                r.headers["Retry-After"] = "30"
                return r
            dq.append(now)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return _err(exc.status, exc.code, exc.message, request)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        fields = sorted({".".join(str(p) for p in e["loc"] if p != "body") for e in exc.errors()})
        return _err(422, "validation_error", "invalid request fields: " + ", ".join(fields), request)  # never echo input

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        return _err(exc.status_code, "http_error", str(exc.detail), request)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        log.exception("unhandled error request_id=%s", getattr(request.state, "request_id", ""))
        return _err(500, "internal_error", "internal server error", request)

    for r in (health.router, generate.router, feedback.router, sessions.router):
        app.include_router(r)
    return app


app = create_app()
