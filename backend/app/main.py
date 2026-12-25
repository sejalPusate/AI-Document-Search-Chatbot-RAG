"""FastAPI application entrypoint for the RAG backend."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.api import auth, conversations
from app.core import history
from app.api.routes import MAX_UPLOAD_BYTES
from app.config import settings
from app.core.vector_store import StorageError

from app.api import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan: database connections are scoped to individual operations."""
    yield


app = FastAPI(
    title="AI Document Search Chatbot",
    description="RAG backend: upload PDF/TXT, ask questions.",
    version="0.1.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def session_security(request: Request, call_next):
    # Browser mutations must come through the trusted frontend. No cross-origin grants.
    if request.method not in {"GET", "HEAD", "OPTIONS"} and (
        request.url.path.startswith("/auth/") or auth.ACCESS in request.cookies
        or auth.REFRESH in request.cookies
    ):
        if (request.headers.get("origin") != settings.frontend_origin
                or request.headers.get("x-knowvia-request") != "1"):
            return JSONResponse({"detail": "Request origin rejected."}, status_code=403)
    if request.url.path.rstrip("/") == "/upload" and request.method == "POST":
        # Bound multipart spooling before FastAPI parses the body. Allow form overhead.
        size = request.headers.get("content-length", "")
        if not size.isdecimal() or len(size) > 16 or "transfer-encoding" in request.headers:
            return JSONResponse({"detail": "Content length required."}, status_code=411)
        if int(size) > MAX_UPLOAD_BYTES + 65536:
            return JSONResponse({"detail": "Upload too large."}, status_code=413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default validation errors include rejected input values.
    return JSONResponse({"detail": "Invalid request. Check the submitted fields."}, status_code=422)


@app.exception_handler(StorageError)
async def unavailable(request: Request, exc: StorageError) -> JSONResponse:
    return JSONResponse({"detail": "Service unavailable."}, status_code=503)


@app.exception_handler(history.NotFound)
async def missing_conversation(request: Request, exc: history.NotFound) -> JSONResponse:
    return JSONResponse({"detail": "Conversation not found."}, status_code=404)


@app.exception_handler(history.Conflict)
async def conflict(request: Request, exc: history.Conflict) -> JSONResponse:
    return JSONResponse({"detail": "Conversation busy or changed. Reopen it and try again."}, status_code=409)


app.include_router(conversations.router)
app.include_router(auth.router)
app.include_router(api_router, prefix="")


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check for load balancers and monitoring."""
    return {"status": "ok"}
