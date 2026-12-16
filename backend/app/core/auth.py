"""Password and session primitives. One opaque refresh credential per device session."""
from contextlib import contextmanager
from hashlib import sha256
from secrets import token_urlsafe
from time import time
from typing import Iterator
from uuid import UUID

import jwt
import psycopg
from argon2 import PasswordHasher, Type
from argon2.exceptions import VerificationError
from psycopg import sql
from pydantic import BaseModel

from app.config import settings
from app.core.vector_store import StorageError, connection

SCHEMA = "knowvia"
hasher = PasswordHasher(type=Type.ID, memory_cost=32768, time_cost=3, parallelism=1)
_dummy = hasher.hash(token_urlsafe())


class User(BaseModel):
    id: UUID
    email: str


@contextmanager
def database() -> Iterator[psycopg.Connection]:
    with connection() as db:
        db.execute(sql.SQL("SET LOCAL search_path TO pg_catalog, {}, pg_temp").format(
            sql.Identifier(SCHEMA)))
        yield db


def signing_key() -> bytes:
    key = settings.jwt_secret.get_secret_value().strip().encode()
    if len(key) < 32:
        raise StorageError("Session signing is not configured.")
    return key


def access_token(user_id: UUID, session_id: UUID) -> str:
    now = int(time())
    return jwt.encode({"sub": str(user_id), "sid": str(session_id), "iat": now,
                       "exp": now + settings.access_ttl_seconds, "iss": "knowvia",
                       "aud": "knowvia-api", "type": "access"}, signing_key(), algorithm="HS256")


def identity(token: str) -> tuple[UUID, UUID] | None:
    try:
        claims = jwt.decode(token, signing_key(), algorithms=["HS256"], audience="knowvia-api",
                            issuer="knowvia", options={"require": ["iat", "exp", "sub", "sid", "type"]})
        if claims["type"] == "access":
            return UUID(claims["sub"]), UUID(claims["sid"])
    except (jwt.InvalidTokenError, ValueError, AttributeError, TypeError):
        pass
    return None


def current(token: str) -> User | None:
    ids = identity(token)
    if not ids:
        return None
    with database() as db:
        row = db.execute("""
            SELECT u.id, u.email FROM users u JOIN refresh_tokens t ON t.user_id=u.id
            WHERE u.id=%s AND t.id=%s AND t.revoked_at IS NULL AND t.expires_at > now()
        """, ids).fetchone()
    return User(id=row[0], email=row[1]) if row else None


def allowed(email: str) -> bool:
    """Reserve a login attempt atomically across workers, including unknown accounts."""
    with database() as db:
        db.execute("DELETE FROM login_limits WHERE reset_at <= now()")
        row = db.execute("""
            INSERT INTO login_limits VALUES (%s, 1, now() + interval '5 minutes')
            ON CONFLICT (bucket) DO UPDATE SET attempts=login_limits.attempts+1
            WHERE login_limits.attempts < 10 RETURNING attempts
        """, (sha256(email.encode()).digest(),)).fetchone()
    return row is not None


def authenticate(email: str, password: str) -> User | None:
    with database() as db:
        row = db.execute("SELECT id, password_hash FROM users WHERE email=%s", (email,)).fetchone()
    try:
        hasher.verify(row[1] if row else _dummy, password)
    except VerificationError:
        return None
    return User(id=row[0], email=email) if row else None


def new_session(email: str, user: User | None, password: str) -> tuple[User, str, str] | None:
    """Create a signup account and its first session in the same transaction."""
    secret = token_urlsafe(32)
    password_hash = hasher.hash(password) if user is None else None
    with database() as db:
        if user is None:
            row = db.execute("""
                INSERT INTO users(email,password_hash) VALUES (%s,%s)
                ON CONFLICT (email) DO NOTHING RETURNING id
            """, (email, password_hash)).fetchone()
            if not row:
                return None
            user = User(id=row[0], email=email)
        sid, = db.execute("""
            INSERT INTO refresh_tokens(user_id,token_hash,expires_at)
            VALUES (%s,%s,now()+%s * interval '1 second') RETURNING id
        """, (user.id, sha256(secret.encode()).digest(), settings.refresh_ttl_seconds)).fetchone()
        return user, access_token(user.id, sid), secret


def rotate(secret: str) -> tuple[User, str, str] | None:
    replacement = token_urlsafe(32)
    with database() as db:
        row = db.execute("""
            UPDATE refresh_tokens t SET token_hash=%s FROM users u
            WHERE t.token_hash=%s AND u.id=t.user_id AND t.revoked_at IS NULL
              AND t.expires_at > now() RETURNING u.id, u.email, t.id
        """, (sha256(replacement.encode()).digest(), sha256(secret.encode()).digest())).fetchone()
        if row:
            return User(id=row[0], email=row[1]), access_token(row[0], row[2]), replacement
    return None


def revoke(secret: str, token: str) -> None:
    ids = identity(token) if token else None
    with database() as db:
        db.execute("""
            UPDATE refresh_tokens SET revoked_at=now()
            WHERE (token_hash=%s OR id=%s) AND revoked_at IS NULL
        """, (sha256(secret.encode()).digest(), ids[1] if ids else None))
