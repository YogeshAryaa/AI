from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from app.api.deps import ApiError, get_pipeline, require_api_key
from app.schemas.requests import FeedbackRequest
from app.schemas.responses import FeedbackResponse

router = APIRouter()


@router.post("/v1/feedback", response_model=FeedbackResponse, dependencies=[Depends(require_api_key)])
async def post_feedback(req: FeedbackRequest, pipeline=Depends(get_pipeline)):
    # Only turn_id/session_id/tenant_id are used to look the turn up; every verification fact comes from
    # the server-side record, never from the client.
    res = await run_in_threadpool(pipeline.feedback.add_feedback, req.turn_id, req.tenant_id or "default",
                                  req.session_id, req.rating, req.corrected_answer, req.follow_up_query)
    if res is None:
        raise ApiError(404, "turn_not_found", "unknown turn_id for this session")
    return FeedbackResponse(feedback_id=res["feedback_id"], accepted=True, pii_filtered=res["pii_filtered"],
                            approval_status="pending", training_eligible=False, quality_notes=res["notes"])
