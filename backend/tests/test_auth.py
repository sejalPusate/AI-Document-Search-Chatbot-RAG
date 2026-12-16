"""Synthetic accounts only. Real database cases require an isolated schema."""
import secrets
from hashlib import sha256
from uuid import uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api import routes
from app.api.auth import ACCESS, REFRESH
from app.config import settings
from app.core import auth, llm
from app.core.vector_store import VectorStore
from app.main import app


@pytest.fixture(autouse=True)
def isolated_keys(monkeypatch):
    monkeypatch.setattr(settings, "jwt_secret", SecretStr(secrets.token_urlsafe(48)))
    monkeypatch.setattr(settings, "frontend_origin", "https://testserver")
    monkeypatch.setattr(settings, "access_ttl_seconds", 900)
    monkeypatch.setattr(settings, "refresh_ttl_seconds", 3600)


def browser():
    return TestClient(app, base_url="https://testserver",
                      headers={"Origin": settings.frontend_origin, "X-Knowvia-Request": "1"})


def test_protected_routes_and_csrf():
    with browser() as client:
        assert client.get("/health").status_code == 200
        for method, path in [("get", "/auth/me"), ("get", "/documents"),
                             ("get", "/documents/1"), ("delete", "/documents/1"),
                             ("post", "/upload"), ("post", "/ask"), ("post", "/auth/refresh")]:
            assert client.request(method, path).status_code == 401
        for headers in [{"Origin": "https://other.example"}, {"X-Knowvia-Request": ""}]:
            assert client.post("/auth/login", headers=headers).status_code == 403
        result = client.post("/auth/signup", json={"email": "invalid", "password": "short"})
        assert result.status_code == 422 and "short" not in result.text


def test_jwt_validation(monkeypatch):
    ids = uuid4(), uuid4()
    token = auth.access_token(*ids)
    assert auth.identity(token) == ids
    assert auth.identity("invalid") is None
    assert auth.identity(token + "x") is None
    monkeypatch.setattr(auth, "time", lambda: 1)
    assert auth.identity(auth.access_token(*ids)) is None
    claims = jwt.decode(token, auth.signing_key(), algorithms=["HS256"], audience="knowvia-api")
    for key, value in [("type", "refresh"), ("aud", "other"), ("iss", "other")]:
        assert auth.identity(jwt.encode({**claims, key: value}, auth.signing_key(), algorithm="HS256")) is None


@pytest.fixture
def private_db(database_schema, monkeypatch):
    monkeypatch.setattr(auth, "SCHEMA", database_schema)
    monkeypatch.setattr(routes, "VectorStore", lambda owner: VectorStore(owner, database_schema))


@pytest.mark.database
def test_session_lifecycle(private_db):
    body = {"email": "  Person@Example.com ", "password": secrets.token_urlsafe(24)}
    with browser() as client:
        signup = client.post("/auth/signup", json=body)
        assert signup.status_code == 201
        assert signup.json()["email"] == "person@example.com"
        assert set(signup.json()) == {"id", "email"}
        assert all("HttpOnly" in h and "Secure" in h and "SameSite=lax" in h
                   for h in signup.headers.get_list("set-cookie"))
        old = client.cookies[REFRESH]
        with auth.database() as db:
            password_hash, digest = db.execute("""
                SELECT password_hash, token_hash FROM users JOIN refresh_tokens
                ON users.id=refresh_tokens.user_id WHERE email='person@example.com'
            """).fetchone()
            assert password_hash.startswith("$argon2id$")
            assert auth.hasher.verify(password_hash, body["password"])
            assert digest == sha256(old.encode()).digest()
        body["email"] = "person@example.com"
        assert client.post("/auth/signup", json=body).status_code == 409
        assert client.get("/auth/me").json() == signup.json()
        client.cookies.delete(ACCESS)
        assert client.get("/auth/me").status_code == 401
        assert client.post("/auth/refresh").status_code == 200
        assert client.cookies[REFRESH] != old
        with browser() as replay:
            replay.cookies.set(REFRESH, old)
            assert replay.post("/auth/refresh").status_code == 401
        access, refresh = client.cookies[ACCESS], client.cookies[REFRESH]
        assert client.post("/auth/logout").status_code == 204
        assert not client.cookies
        client.cookies.set(ACCESS, access)
        client.cookies.set(REFRESH, refresh)
        assert client.get("/auth/me").status_code == 401
        assert client.post("/auth/refresh").status_code == 401
        client.cookies.clear()
        wrong = {**body, "password": secrets.token_urlsafe(20)}
        assert client.post("/auth/login", json=wrong).status_code == 401
        assert client.post("/auth/login", json=body).json() == signup.json()
        with auth.database() as db:
            db.execute("UPDATE login_limits SET attempts=10")
        assert client.post("/auth/login", json=body).status_code == 429


@pytest.mark.database
@pytest.mark.integration
def test_two_user_ownership(private_db, monkeypatch):
    """Real auth, MiniLM, pgvector and API. No hosted inference."""
    import os
    if not os.getenv("KNOWVIA_TEST_MODEL_DIR"):
        pytest.skip("Requires the local MiniLM snapshot")
    monkeypatch.setattr(llm, "generate_from_prompt", lambda prompt: "Synthetic [1]")
    with browser() as a, browser() as b:
        paths = []
        for client, subject in [(a, "vacation"), (b, "security")]:
            credentials = {"email": subject + "@example.org", "password": secrets.token_urlsafe(24)}
            assert client.post("/auth/signup", json=credentials).status_code == 201
            result = client.post("/upload", files={"file": ("policy.txt", subject.encode())})
            assert result.status_code == 200
            paths.append(result.headers["location"])
        for client, own, other, text in [(a, paths[0], paths[1], "vacation"),
                                         (b, paths[1], paths[0], "security")]:
            docs = client.get("/documents").json()
            assert [d["id"] for d in docs] == [int(own.split("/")[-1])]
            assert client.get(other).status_code == client.delete(other).status_code == 404
            q = {"question": "security or vacation"}
            foreign = int(other.split("/")[-1])
            assert client.post("/ask", json={**q, "document_id": foreign}).status_code == 404
            answer = client.post("/ask", json=q).json()
            assert answer["sources"] == [text]
            assert answer["citations"][0]["document_id"] == docs[0]["id"]
        for client in (a, b):
            files = {"file": ("common.txt", b"Shared synthetic file")}
            assert client.post("/upload", files=files).status_code == 200
            assert client.post("/upload", files=files).status_code == 409
