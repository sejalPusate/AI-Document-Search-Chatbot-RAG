"""API routes."""

from fastapi import APIRouter

from app.api.routes import router as main_router

router = APIRouter()
router.include_router(main_router, tags=["rag"])
