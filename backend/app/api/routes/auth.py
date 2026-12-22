"""
DineSight AI - Authentication & Role-Based Access Control API Routes
====================================================================
Provides JWT login, user identity lookup, and Owner-only account inspection.
"""

from typing import List, Optional
import json
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_current_user, require_role
from backend.app.db.connection import get_db
from backend.app.db.models import UserAccount
from backend.app.services.audit_service import record_audit
from backend.app.services.auth_service import (
    authenticate_user,
    create_access_token,
    hash_password,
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
    camera_permissions: Optional[List[str]] = None


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(..., pattern="^(owner|manager|administrator)$")
    full_name: str = Field(..., min_length=2, max_length=120)
    camera_permissions: Optional[List[str]] = None


class UpdatePermissionsRequest(BaseModel):
    camera_permissions: Optional[List[str]] = None
    is_active: Optional[bool] = None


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
    record_audit(
        db,
        actor_username=user.username,
        actor_role=user.role,
        action="user_login",
        target_type="user_account",
        target_id=user.username,
        new_state={"role": user.role},
    )
    perms = None
    if user.camera_permissions_json:
        try:
            perms = json.loads(user.camera_permissions_json)
        except Exception:
            perms = None
    return LoginResponse(
        access_token=token,
        user=UserSummary(
            username=user.username,
            role=user.role,
            full_name=user.full_name,
            camera_permissions=perms,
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
    out = []
    for u in users:
        perms = None
        if u.camera_permissions_json:
            try:
                perms = json.loads(u.camera_permissions_json)
            except Exception:
                perms = None
        out.append(
            UserSummary(
                username=u.username,
                role=u.role,
                full_name=u.full_name,
                camera_permissions=perms,
            )
        )
    return out


@router.post("/users", response_model=UserSummary, summary="Create User Account (Owner Only)")
def create_user(
    payload: CreateUserRequest,
    current_user: dict = Depends(require_role("owner")),
    db: Session = Depends(get_db),
):
    """Create a new owner, manager, or administrator account (FR-57, UC-11)."""
    uname = payload.username.strip()
    if db.query(UserAccount).filter(UserAccount.username == uname).first():
        raise HTTPException(status_code=400, detail=f"Username '{uname}' already exists.")
    acct = UserAccount(
        username=uname,
        password_hash=hash_password(payload.password),
        role=payload.role,
        full_name=payload.full_name.strip(),
        camera_permissions_json=(
            json.dumps(payload.camera_permissions)
            if payload.camera_permissions is not None
            else None
        ),
        is_active=True,
    )
    db.add(acct)
    db.commit()
    db.refresh(acct)
    record_audit(
        db,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="user_created",
        target_type="user_account",
        target_id=acct.username,
        new_state={"role": acct.role, "camera_permissions": payload.camera_permissions},
    )
    return UserSummary(
        username=acct.username,
        role=acct.role,
        full_name=acct.full_name,
        camera_permissions=payload.camera_permissions,
    )


@router.put("/users/{username}/permissions", response_model=UserSummary, summary="Update Camera Permissions (Owner Only)")
def update_user_permissions(
    username: str,
    payload: UpdatePermissionsRequest,
    current_user: dict = Depends(require_role("owner")),
    db: Session = Depends(get_db),
):
    """Update permitted cameras or activation status for a user account (Section 3.3)."""
    acct = db.query(UserAccount).filter(UserAccount.username == username).first()
    if not acct:
        raise HTTPException(status_code=404, detail=f"User '{username}' not found.")
    old_state = {
        "camera_permissions": acct.camera_permissions_json,
        "is_active": acct.is_active,
    }
    if payload.camera_permissions is not None:
        acct.camera_permissions_json = json.dumps(payload.camera_permissions)
    if payload.is_active is not None:
        acct.is_active = payload.is_active
    db.commit()
    db.refresh(acct)
    record_audit(
        db,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="user_permissions_updated",
        target_type="user_account",
        target_id=acct.username,
        old_state=old_state,
        new_state={
            "camera_permissions": payload.camera_permissions,
            "is_active": acct.is_active,
        },
    )
    return UserSummary(
        username=acct.username,
        role=acct.role,
        full_name=acct.full_name,
        camera_permissions=payload.camera_permissions,
    )
