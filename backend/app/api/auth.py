"""Cookie-only authentication. Credentials never appear in response bodies."""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, EmailStr, Field, SecretStr, field_validator

from app.config import settings
from app.core import auth
from app.core.auth import User

router = APIRouter(prefix="/auth", tags=["auth"])
ACCESS = "__Host-knowvia-access"
REFRESH = "__Host-knowvia-refresh"


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: EmailStr
    password: SecretStr = Field(min_length=12, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def normalize(cls, value: str) -> str:
        if not isinstance(value, str) or not value.isascii() or "<" in value or ">" in value:
            raise ValueError("Invalid email")
        return value.strip().lower()

    @field_validator("password")
    @classmethod
    def check_password(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("Invalid password")
        return value


def current_user(request: Request) -> User:
    token = request.cookies.get(ACCESS)
    user = auth.current(token) if token else None
    if not user:
        raise HTTPException(401, "Sign in required.")
    return user


Authenticated = Annotated[User, Depends(current_user)]


def issue(response: Response, session: tuple[User, str, str]) -> User:
    user, access, refresh = session
    for name, value, ttl in ((ACCESS, access, settings.access_ttl_seconds),
                             (REFRESH, refresh, settings.refresh_ttl_seconds)):
        response.set_cookie(name, value, max_age=ttl, secure=True, httponly=True,
                            samesite="lax", path="/")
    return user


@router.post("/signup", status_code=201)
def signup(body: Credentials, response: Response) -> User:
    auth.signing_key()
    session = auth.new_session(body.email, None, body.password.get_secret_value())
    if not session:
        raise HTTPException(409, "Unable to register this email.")
    return issue(response, session)


@router.post("/login")
def login(body: Credentials, response: Response) -> User:
    auth.signing_key()
    if not auth.allowed(body.email):
        raise HTTPException(429, "Too many attempts. Try again in five minutes.")
    user = auth.authenticate(body.email, body.password.get_secret_value())
    if not user:
        raise HTTPException(401, "Invalid email or password.")
    session = auth.new_session(user.email, user, "")
    assert session is not None
    return issue(response, session)


@router.post("/refresh")
def refresh(request: Request, response: Response) -> User:
    secret = request.cookies.get(REFRESH)
    session = auth.rotate(secret) if secret else None
    if not session:
        raise HTTPException(401, "Session expired. Sign in again.")
    return issue(response, session)


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response) -> None:
    if ACCESS in request.cookies or REFRESH in request.cookies:
        auth.revoke(request.cookies.get(REFRESH, ""), request.cookies.get(ACCESS, ""))
    for name in (ACCESS, REFRESH):
        response.delete_cookie(name, path="/", secure=True, httponly=True, samesite="lax")


@router.get("/me")
def me(user: Authenticated) -> User:
    return user
