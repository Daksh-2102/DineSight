"""
DineSight AI - Health API Route (Module 4: API)
================================================
Health and diagnostic endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.db.connection import get_db

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("", summary="System Health Check")
def check_health(db: Session = Depends(get_db)):
    """
    Returns overall system health status and validates database connectivity.
    """
    db_status = "connected"
    try:
        # Simple test query
        db.execute(text("SELECT 1"))
    except Exception as e:
        db_status = f"error: {str(e)}"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "unhealthy", "database": db_status},
        )

    return {
        "status": "healthy",
        "database": db_status,
        "app_name": "DineSight AI Backend",
        "version": "1.0.0",
    }
