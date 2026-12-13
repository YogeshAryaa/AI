---
name: fastapi-patterns
description: FastAPI backend patterns: async endpoints, Pydantic v2 models and validation, dependencies, error handling, streaming (SSE), background work, settings, testing and avoiding blocking calls in async code.
tags: fastapi, python, api, backend, pydantic, async, endpoint, router, streaming, sse
source: first-party (written for this app's stack; review before relying on it)
---
# FastAPI patterns

## Structure
One `APIRouter` per area in its own module, included from `main.py`. Keep request/response models next to the router. Put shared logic in plain functions or services, not inside the endpoint.

## Models and validation
- Use Pydantic v2: `Field(min_length=1, max_length=4000)`, `Literal[...]` for fixed choices, `model_dump()` (not `.dict()`).
- Declare `response_model` or a return type so secrets and internal fields are never leaked.
- Validate everything that comes from the client; never trust ids, paths or filenames.

## Async rules
- Endpoints that await I/O are `async def`. CPU-bound or blocking library calls (embedding models, PDF, OCR, `requests`) must run in `await asyncio.to_thread(fn, ...)` so one slow request does not freeze all others.
- Reuse one `httpx.AsyncClient` or one Motor client; do not create a client per request.

## Dependencies and auth
Use `Depends(...)` for auth, database handles and settings. Read the API key from the `X-API-Key` header, compare with `secrets.compare_digest`, and check scopes in the dependency so every route is protected by default.

## Errors
Raise `HTTPException(status_code, detail)` for client errors. Do not return stack traces. Log the exception with `log.exception` and return a short message. Use 404 for missing, 409 for conflicts, 422 for validation (automatic), 429 for rate limits.

## Streaming
For tokens as they are produced use `StreamingResponse(gen(), media_type="text/event-stream")` and yield `f"data: {json.dumps(event)}\n\n"`. Send `Cache-Control: no-cache` and `X-Accel-Buffering: no`. Catch exceptions inside the generator and send an error event, otherwise the client hangs.

## Background work
Short fire-and-forget work: `BackgroundTasks`. Long or scheduled work: a background `asyncio.create_task` started in the `lifespan` context and cancelled on shutdown. Anything that must survive a restart belongs in a job collection, not in memory.

## Settings
Use `pydantic-settings` (`BaseSettings`) with a `.env` file; never hard-code secrets or URLs.

## Testing
Use `TestClient` (sync) or `httpx.AsyncClient(transport=ASGITransport(app=app))` (async) with `pytest`. Override dependencies with `app.dependency_overrides` instead of patching internals. Test the 401/403/422 paths as well as success.

## In this app
Routes use `require("scope")` returning a `Principal` that carries the allowed namespaces (`p.read_namespaces(...)`); admin-only routes use `require_admin`. Internal data is in MongoDB through the shared `db` handle from `app.db`.
