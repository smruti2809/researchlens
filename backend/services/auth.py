"""
[Member 1] Authentication: users, password hashing and JWT tokens.

* Passwords are hashed with PBKDF2-HMAC-SHA256 (200k iterations, random
  salt) from Python's standard library - plain passwords are never stored.
* Logins return a signed JWT (HS256) that expires after JWT_EXPIRE_MINUTES.
* get_current_user() is a FastAPI dependency: add it to any endpoint to
  require a valid token and get the caller's user_id.

Set JWT_SECRET in .env for deployment. Without it, a random secret is
generated once and saved to storage/.jwt_secret (gitignored), so logins
keep working across restarts on the same machine.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from services import settings

logger = logging.getLogger("researchlens.auth")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

_PBKDF2_ITERATIONS = 200_000
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LENGTH = 8

_lock = threading.Lock()
_fallback_secret: str | None = None


class AuthError(ValueError):
    """Bad registration or login input."""


# ---------------------------------------------------------------------------
# Password hashing
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), bytes.fromhex(salt_hex), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)


# ---------------------------------------------------------------------------
# User store (storage/users.json)
# ---------------------------------------------------------------------------

def _users_path() -> Path:
    return settings.storage_dir() / "users.json"


def _read_users() -> dict:
    path = _users_path()
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_users(users: dict) -> None:
    path = _users_path()
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    tmp.replace(path)


def create_user(username: str, password: str) -> dict:
    if not _USERNAME_RE.fullmatch(username or ""):
        raise AuthError("Username must be 3-32 characters: letters, digits, _ . -")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    key = username.lower()
    with _lock:
        users = _read_users()
        if key in users:
            raise AuthError("That username is already taken.")
        user = {
            "user_id": str(uuid.uuid4()),
            "username": username,
            "password_hash": hash_password(password),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        users[key] = user
        _write_users(users)
    return public_user(user)


def authenticate(username: str, password: str) -> dict | None:
    """The user if the password is right, else None. Same answer for an
    unknown user and a wrong password, so usernames cannot be probed."""
    with _lock:
        user = _read_users().get((username or "").lower())
    if user is None:
        verify_password(password or "", hash_password("timing-equaliser"))
        return None
    if not verify_password(password or "", user["password_hash"]):
        return None
    return public_user(user)


def get_user_by_id(user_id: str) -> dict | None:
    with _lock:
        users = _read_users()
    for user in users.values():
        if user["user_id"] == user_id:
            return public_user(user)
    return None


def public_user(user: dict) -> dict:
    return {"user_id": user["user_id"], "username": user["username"]}


# ---------------------------------------------------------------------------
# JWT tokens
# ---------------------------------------------------------------------------

def _secret() -> str:
    global _fallback_secret
    configured = settings.jwt_secret()
    if configured:
        return configured
    if _fallback_secret is None:
        path = settings.jwt_secret_file()
        with _lock:
            if path.is_file() and path.read_text(encoding="utf-8").strip():
                _fallback_secret = path.read_text(encoding="utf-8").strip()
            else:
                _fallback_secret = secrets.token_urlsafe(48)
                path.write_text(_fallback_secret, encoding="utf-8")
                try:
                    os.chmod(path, 0o600)
                except OSError:
                    pass
                logger.warning("JWT_SECRET is not set: generated one and saved it to %s", path)
    return _fallback_secret


def create_access_token(user: dict) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user["user_id"],
        "username": user["username"],
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt_expire_minutes()),
    }
    return jwt.encode(payload, _secret(), algorithm="HS256")


_CREDENTIALS_ERROR = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Invalid or expired token. Log in again.",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    """FastAPI dependency: the logged-in user, or 401."""
    try:
        payload = jwt.decode(token, _secret(), algorithms=["HS256"], options={"require": ["exp", "sub"]})
    except jwt.PyJWTError:
        raise _CREDENTIALS_ERROR
    user = get_user_by_id(payload["sub"])
    if user is None:
        raise _CREDENTIALS_ERROR
    return user
