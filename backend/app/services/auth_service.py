"""
DineSight AI - Role-Based Authentication & Authorization Service
===============================================================
Provides salted PBKDF2-HMAC-SHA256 password hashing, HS256 JWT bearer token
generation/verification, and role-based access control ('owner', 'manager')
using Python standard library cryptography primitives.
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from backend.app.db.models import UserAccount


# Signing secret loaded from environment (falls back to stable per-process random dev secret)
_DEV_FALLBACK_SECRET = secrets.token_hex(32)


def _get_jwt_secret() -> str:
    return os.getenv("DINESIGHT_JWT_SECRET") or _DEV_FALLBACK_SECRET


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt_hex = salt or secrets.token_hex(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        120_000,
    )
    return f"pbkdf2_sha256${salt_hex}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a candidate password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, salt_hex, expected_hex = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        recomputed = hash_password(password, salt=salt_hex)
        return hmac.compare_digest(recomputed, stored_hash)
    except Exception:
        return False


def create_access_token(
    username: str,
    role: str,
    full_name: str,
    expires_minutes: int = 480,
) -> str:
    """Create a signed HS256 JWT token embedding username, role, and expiry."""
    now_ts = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": username,
        "role": role,
        "full_name": full_name,
        "iat": now_ts,
        "exp": now_ts + (expires_minutes * 60),
    }
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(_get_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Verify signature & expiry of an HS256 JWT token. Returns claims dict or None."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        h_b64, p_b64, s_b64 = parts
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        expected_sig = hmac.new(
            _get_jwt_secret().encode("utf-8"), signing_input, hashlib.sha256
        ).digest()
        provided_sig = _b64url_decode(s_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None

        payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def authenticate_user(db: Session, username: str, password: str) -> Optional[UserAccount]:
    """Look up user by username and verify salted password hash."""
    user = (
        db.query(UserAccount)
        .filter(UserAccount.username == username.strip(), UserAccount.is_active == True)  # noqa: E712
        .first()
    )
    if not user:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


def seed_default_users(db: Session) -> None:
    """
    Ensure local demonstration 'owner', 'manager', and optional 'administrator' accounts
    exist in SQLite with PBKDF2-HMAC-SHA256 salted password hashes.
    """
    defaults = [
        (
            "owner",
            os.getenv("DINESIGHT_OWNER_PASSWORD", "owner123"),
            "owner",
            "Restaurant Owner",
        ),
        (
            "manager",
            os.getenv("DINESIGHT_MANAGER_PASSWORD", "manager123"),
            "manager",
            "Floor Operations Manager",
        ),
        (
            "admin",
            os.getenv("DINESIGHT_ADMIN_PASSWORD", "admin123"),
            "administrator",
            "Authorized Technical Administrator",
        ),
    ]
    created_any = False
    for username, raw_pwd, role, full_name in defaults:
        existing = db.query(UserAccount).filter(UserAccount.username == username).first()
        if not existing:
            db.add(
                UserAccount(
                    username=username,
                    password_hash=hash_password(raw_pwd),
                    role=role,
                    full_name=full_name,
                    is_active=True,
                )
            )
            created_any = True
    if created_any:
        db.commit()
