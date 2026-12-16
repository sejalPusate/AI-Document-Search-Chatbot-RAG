"""FastAPI application entrypoint for the RAG backend."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.api import auth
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


app.include_router(auth.router)
app.include_router(api_router, prefix="")


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check for load balancers and monitoring."""
    return {"status": "ok"}
