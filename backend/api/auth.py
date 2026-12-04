"""
[Member 1] Authentication endpoints.

POST /auth/register   create an account (JSON: username, password)
POST /auth/login      OAuth2 password form -> bearer token
GET  /auth/me         the logged-in user
GET  /auth/activity   the logged-in user's recent audit-log events

In the FastAPI /docs page, click "Authorize" and log in with your username
and password; every protected endpoint then sends the token automatically.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from services import audit, auth, rate_limit

router = APIRouter(prefix="/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=auth.MIN_PASSWORD_LENGTH, max_length=128)


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, request: Request):
    client = request.client.host if request.client else "unknown"
    rate_limit.enforce(f"register:{client}", "login")
    try:
        user = auth.create_user(body.username, body.password)
    except auth.AuthError as exc:
        audit.log_event("register", status="rejected")
        raise HTTPException(status_code=400, detail=str(exc))
    audit.log_event("register", user_id=user["user_id"])
    return user


@router.post("/login")
def login(form: OAuth2PasswordRequestForm = Depends()):
    # Limit attempts per username to slow down password guessing.
    rate_limit.enforce(f"login:{form.username.lower()}", "login")
    user = auth.authenticate(form.username, form.password)
    if user is None:
        audit.log_event("login", status="failed")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    audit.log_event("login", user_id=user["user_id"])
    return {"access_token": auth.create_access_token(user), "token_type": "bearer"}


@router.get("/me")
def me(user: dict = Depends(auth.get_current_user)):
    return user


@router.get("/activity")
def activity(
    limit: int = Query(50, ge=1, le=500),
    user: dict = Depends(auth.get_current_user),
):
    return {"events": audit.read_events(user["user_id"], limit)}
