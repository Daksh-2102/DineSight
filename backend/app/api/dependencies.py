"""
DineSight AI - API Dependency Injection (Module 4: API)
========================================================
Provides dependency factories for database sessions, repositories, and live state service.
"""

from typing import Callable, Generator, Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.app.db.connection import get_db
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.session_repository import SessionRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.auth_service import decode_access_token
from backend.app.services.live_state_service import LiveStateService


_bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> dict:
    """Validate Bearer JWT token and return authenticated user claims."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    claims = decode_access_token(credentials.credentials)
    if not claims:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {
        "username": claims.get("sub"),
        "role": claims.get("role", "manager"),
        "full_name": claims.get("full_name", claims.get("sub")),
    }


def require_role(*allowed_roles: str) -> Callable:
    """Dependency factory enforcing role-based access control (e.g. 'owner', 'manager')."""
    normalized = {r.lower() for r in allowed_roles}

    def _role_checker(current_user: dict = Depends(get_current_user)) -> dict:
        user_role = str(current_user.get("role", "")).lower()
        if user_role not in normalized:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user_role}' lacks permission for this action. Required: {sorted(normalized)}",
            )
        return current_user

    return _role_checker


def get_live_service() -> LiveStateService:
    """Return shared singleton LiveStateService instance."""
    return LiveStateService()


def get_table_repo(db: Session = Depends(get_db)) -> TableRepository:
    """Provide TableRepository dependency."""
    return TableRepository(db)


def get_event_repo(db: Session = Depends(get_db)) -> EventRepository:
    """Provide EventRepository dependency."""
    return EventRepository(db)


def get_queue_repo(db: Session = Depends(get_db)) -> QueueRepository:
    """Provide QueueRepository dependency."""
    return QueueRepository(db)


def get_analytics_repo(db: Session = Depends(get_db)) -> AnalyticsRepository:
    """Provide AnalyticsRepository dependency."""
    return AnalyticsRepository(db)


def get_session_repo(db: Session = Depends(get_db)) -> SessionRepository:
    """Provide SessionRepository dependency."""
    return SessionRepository(db)


def get_permitted_cameras(current_user: dict, db: Session) -> Optional[list]:
    """
    Return permitted camera_ids for the authenticated user (Section 3.3, AC-09):
    - 'owner': None (all cameras permitted)
    - 'manager': explicit list from UserAccount.camera_permissions_json, or None if unrestricted
    - 'administrator': [] (no footage/camera access by default)
    """
    import json
    from backend.app.db.models import UserAccount

    role = str(current_user.get("role", "")).lower()
    if role == "administrator":
        return []
    if role == "owner":
        return None
    acct = (
        db.query(UserAccount)
        .filter(UserAccount.username == current_user.get("username"))
        .first()
    )
    if not acct or not acct.camera_permissions_json:
        return None
    try:
        perms = json.loads(acct.camera_permissions_json)
        return list(perms) if isinstance(perms, list) else None
    except Exception:
        return None


def assert_camera_permitted(camera_id: str, current_user: dict, db: Session) -> None:
    """Enforce camera-level footage/search access control (FR-38, FR-57, AC-09)."""
    perms = get_permitted_cameras(current_user, db)
    if perms is None:
        return
    if camera_id not in perms:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"User lacks footage permission for camera '{camera_id}'.",
        )
