"""Optional multi-agent answer endpoints."""
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from . import autogen_service, llm
from .auth import Principal, require

router = APIRouter(prefix="/agents", tags=["agents"])
log = logging.getLogger("rag.routes.agents")


class AutoGenIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    web_search: bool = True
    free_ai_only: bool = True


@router.post("/autogen")
async def autogen_answer(body: AutoGenIn, _: Principal = Depends(require("chat"))):
    """Ground AutoGen answers in filtered public web results and prefer free-tier providers."""
    try:
        return await autogen_service.answer(body.question, web_search=body.web_search,
                                            free_ai_only=body.free_ai_only)
    except autogen_service.AutoGenUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except llm.AllProvidersFailed as exc:
        raise HTTPException(503, "No available configured provider for the AutoGen request") from exc
    except Exception as exc:
        log.exception("AutoGen orchestration failed")
        raise HTTPException(502, "AutoGen orchestration failed. Check the configured provider and backend logs.") from exc
