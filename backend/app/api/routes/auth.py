"""
DineSight AI - Authentication & Role-Based Access Control API Routes
====================================================================
Provides JWT login, user identity lookup, and Owner-only account inspection.
"""

from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_current_user, require_role
from backend.app.db.connection import get_db
from backend.app.db.models import UserAccount
from backend.app.services.auth_service import (
    authenticate_user,
    create_access_token,
    seed_default_users,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


class LoginRequest(BaseModel):
    username: str
    password: str


class UserSummary(BaseModel):
    username: str
    role: str
    full_name: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserSummary


@router.post("/login", response_model=LoginResponse, summary="Authenticate Owner or Manager")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    """Authenticate credentials against salted PBKDF2 hashes and return a JWT token."""
    # Ensure default accounts exist when database starts fresh
    seed_default_users(db)

    user = authenticate_user(db, payload.username, payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    token = create_access_token(
        username=user.username,
        role=user.role,
        full_name=user.full_name,
    )
    return LoginResponse(
        access_token=token,
        user=UserSummary(
            username=user.username,
            role=user.role,
            full_name=user.full_name,
        ),
    )


@router.get("/me", response_model=UserSummary, summary="Get Current Authenticated User")
def get_me(current_user: dict = Depends(get_current_user)):
    """Return profile and role of the currently authenticated user."""
    return UserSummary(
        username=current_user["username"],
        role=current_user["role"],
        full_name=current_user["full_name"],
    )


@router.get("/users", response_model=List[UserSummary], summary="List Accounts (Owner Only)")
def list_users(
    current_user: dict = Depends(require_role("owner")),
    db: Session = Depends(get_db),
):
    """List active dashboard accounts. Restricted strictly to Owner role."""
    users = db.query(UserAccount).filter(UserAccount.is_active == True).all()  # noqa: E712
    return [
        UserSummary(username=u.username, role=u.role, full_name=u.full_name)
        for u in users
    ]
