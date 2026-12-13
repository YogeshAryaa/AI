from typing import Optional

from fastapi import APIRouter, Depends, Query

from app.api.deps import ApiError, get_pipeline, require_api_key

router = APIRouter()


@router.delete("/v1/session/{session_id}", dependencies=[Depends(require_api_key)])
async def delete_session(session_id: str, tenant_id: Optional[str] = Query(default=None), pipeline=Depends(get_pipeline)):
    if not pipeline.delete_session(tenant_id, session_id):
        raise ApiError(404, "session_not_found", "no such session")
    return {"deleted": True, "session_id": session_id}
