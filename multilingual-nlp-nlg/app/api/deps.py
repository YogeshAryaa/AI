from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, Request

from app.config import get_settings


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def require_api_key(x_api_key: str = Header(default="")) -> str:
    """Service-to-service auth. Fails closed when no key is configured (unless AUTH_DISABLED=true, dev only)."""
    s = get_settings()
    if s.auth_disabled:
        return "dev"
    if not s.api_key:
        raise ApiError(503, "auth_not_configured", "SERVICE_API_KEY is not configured on the server")
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), s.api_key.encode()):
        raise ApiError(401, "unauthorized", "missing or invalid API key")
    return x_api_key


def get_pipeline(request: Request):
    return request.app.state.pipeline
