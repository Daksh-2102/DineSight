"""
DineSight AI - Supervisor Module 3 API Routes (Intelligent Natural-Language Video Search)
=========================================================================================
Covers FR-30 to FR-38 & AC-08 / AC-09.
"""

from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_permitted_cameras, require_role
from backend.app.core.supervisor.video_search import search_indexed_events
from backend.app.db.connection import get_db
from backend.app.db.models import SearchFeedbackRecord
from backend.app.services.audit_service import record_audit

router = APIRouter(prefix="/supervisor", tags=["Intelligent Video Search"])


class VideoSearchRequest(BaseModel):
    query: str = Field(default="", max_length=256)
    camera_id: Optional[str] = None
    category: Optional[str] = None
    severity: Optional[str] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    limit: int = Field(default=20, ge=1, le=100)


class SearchFeedbackRequest(BaseModel):
    query_text: str = Field(..., min_length=1, max_length=256)
    event_id: str = Field(..., min_length=1, max_length=64)
    relevant: bool


@router.post("/search", summary="Natural-Language & Structured Event Video Search")
def search_videos(
    payload: VideoSearchRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    perms = get_permitted_cameras(current_user, db)
    if perms is not None and len(perms) == 0:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Role lacks camera permission for video search.",
        )

    res = search_indexed_events(
        db=db,
        query_text=payload.query,
        permitted_cameras=perms,
        camera_filter=payload.camera_id,
        category_filter=payload.category,
        severity_filter=payload.severity,
        date_from=payload.date_from,
        date_to=payload.date_to,
        limit=payload.limit,
    )
    if res.get("status") == "forbidden":
        raise HTTPException(status_code=403, detail=res.get("message", "Forbidden"))

    record_audit(
        db,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="video_search_query",
        target_type="event_search",
        target_id=payload.query[:64] or "browse",
        new_state={"results_count": len(res.get("results", [])), "status": res.get("status")},
    )
    return res


@router.post("/search/feedback", summary="Record Search Result Relevance Feedback (UC-06)")
def submit_search_feedback(
    payload: SearchFeedbackRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    fb = SearchFeedbackRecord(
        query_text=payload.query_text.strip(),
        event_id=payload.event_id,
        relevant=payload.relevant,
        actor_username=current_user["username"],
    )
    db.add(fb)
    db.commit()
    return {"status": "recorded", "id": fb.id}
