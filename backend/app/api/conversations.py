"""Authenticated conversation management."""
from uuid import UUID, uuid4

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from app.api.auth import Authenticated
from app.core import history

router = APIRouter(prefix="/conversations", tags=["conversations"])


class Create(BaseModel):
    id: UUID = Field(default_factory=uuid4)


class Rename(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=120, pattern=r"^[^\x00]+$")


@router.post("", status_code=201)
def create(user: Authenticated, body: Create | None = None) -> history.Conversation:
    return history.create(user.id, body.id if body else uuid4())


@router.get("")
def recent(user: Authenticated, limit: int = Query(20, ge=1, le=100),
           offset: int = Query(0, ge=0, le=2**63 - 1)) -> list[history.Conversation]:
    return history.recent(user.id, limit, offset)


@router.get("/{cid}")
def metadata(cid: UUID, user: Authenticated) -> history.Conversation:
    return history.metadata(user.id, cid)


@router.patch("/{cid}")
def rename(cid: UUID, body: Rename, user: Authenticated) -> history.Conversation:
    return history.rename(user.id, cid, body.title)


@router.delete("/{cid}", status_code=204)
def delete(cid: UUID, user: Authenticated) -> None:
    history.delete(user.id, cid)


@router.get("/{cid}/messages")
def messages(cid: UUID, user: Authenticated, before: int | None = Query(None, gt=0, le=2**63-1),
             limit: int = Query(40, ge=1, le=100)) -> list[history.Message]:
    return history.messages(user.id, cid, before, limit)
