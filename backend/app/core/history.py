"""User-owned turn storage. Never hold a database connection during inference."""
import re
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel

from app.core.auth import database
from app.models.schemas import AskRequest, AskResponse, Citation


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


class Conversation(BaseModel):
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int
    busy: bool


class Message(BaseModel):
    id: UUID
    request_id: UUID
    position: int
    role: str
    content: str
    document_id: int | None
    filename: str | None
    citation_status: str | None
    citations: list[Citation]
    created_at: datetime


# Fixed SQL projection, never composed from client input.
_FIELDS = """id, coalesce(title, 'New chat'), created_at, updated_at, message_count,
             coalesce(lease_until > now(), false)"""


def _conversation(row: tuple | None) -> Conversation:
    if not row:
        raise NotFound
    return Conversation(id=row[0], title=row[1], created_at=row[2], updated_at=row[3],
                        message_count=row[4], busy=row[5])


def create(owner: UUID, cid: UUID) -> Conversation:
    with database() as db:
        row = db.execute(f"""INSERT INTO conversations(user_id,id) VALUES (%s,%s)
            ON CONFLICT (id) DO NOTHING RETURNING {_FIELDS}""", (owner, cid)).fetchone()
        if not row:
            row = db.execute(f"SELECT {_FIELDS} FROM conversations WHERE user_id=%s AND id=%s",
                             (owner, cid)).fetchone()
        return _conversation(row)


def recent(owner: UUID, limit: int, offset: int) -> list[Conversation]:
    with database() as db:
        rows = db.execute(f"""SELECT {_FIELDS} FROM conversations WHERE user_id=%s
            ORDER BY updated_at DESC,id DESC LIMIT %s OFFSET %s""", (owner, limit, offset)).fetchall()
    return [_conversation(row) for row in rows]


def metadata(owner: UUID, cid: UUID) -> Conversation:
    with database() as db:
        return _conversation(db.execute(
            f"SELECT {_FIELDS} FROM conversations WHERE user_id=%s AND id=%s",
            (owner, cid)).fetchone())


def rename(owner: UUID, cid: UUID, title: str) -> Conversation:
    with database() as db:
        return _conversation(db.execute(f"""UPDATE conversations SET title=%s,updated_at=now()
            WHERE user_id=%s AND id=%s RETURNING {_FIELDS}""", (title, owner, cid)).fetchone())


def delete(owner: UUID, cid: UUID) -> None:
    with database() as db:
        if not db.execute("DELETE FROM conversations WHERE user_id=%s AND id=%s",
                          (owner, cid)).rowcount:
            raise NotFound


def messages(owner: UUID, cid: UUID, before: int | None, limit: int) -> list[Message]:
    with database() as db:
        if not db.execute("SELECT 1 FROM conversations WHERE user_id=%s AND id=%s",
                          (owner, cid)).fetchone():
            raise NotFound
        rows = db.execute("""
            SELECT id,request_id,position,role,content,document_id,filename,citation_status,citations,created_at
            FROM messages WHERE user_id=%s AND conversation_id=%s
              AND (%s::bigint IS NULL OR position < %s)
            ORDER BY position DESC LIMIT %s
        """, (owner, cid, before, before, limit)).fetchall()
    return [Message(**dict(zip(Message.model_fields, row, strict=True))) for row in reversed(rows)]


_FOLLOWUP = re.compile(
    r"\b(it|its|they|their|them|that|those|this|these|he|she|there|same|former|latter)\b"
    r"|^(and|also|what about|how about|why|when|how long|tell me more|explain more)\b", re.I)


def context(question: str, previous: list[str]) -> list[str]:
    """Use the nearest topic and follow-ups, newest first in storage, oldest first in prompt."""
    if not _FOLLOWUP.search(question):
        return []
    hints = []
    for item in previous[:3]:
        hints.append(item[:240])
        if not _FOLLOWUP.search(item):
            break
    return hints[::-1]


@dataclass(frozen=True)
class Turn:
    owner: UUID
    conversation: UUID
    request: UUID
    lease: UUID
    hints: list[str]


def reserve(owner: UUID, body: AskRequest) -> Turn | AskResponse:
    cid = body.conversation_id
    assert cid is not None
    rid = body.request_id or uuid4()
    lease = uuid4()
    with database() as db:
        row = db.execute("""SELECT lease_until > now() FROM conversations
            WHERE user_id=%s AND id=%s FOR UPDATE""", (owner, cid)).fetchone()
        if not row:
            raise NotFound
        saved = db.execute("""SELECT content,document_id,sources,citations,citation_status
            FROM messages WHERE user_id=%s AND conversation_id=%s AND request_id=%s
            ORDER BY position""", (owner, cid, rid)).fetchall()
        if saved:
            if saved[0][:2] != (body.question.strip(), body.document_id):
                raise Conflict
            answer, _, sources, citations, status = saved[1]
            return AskResponse(answer=answer, sources=sources, citations=citations, citation_status=status)
        if row[0]:
            raise Conflict
        db.execute("""UPDATE conversations SET lease_id=%s,lease_until=now()+interval '20 minutes'
            WHERE user_id=%s AND id=%s""", (lease, owner, cid))
        # Only previous user questions may act as hints. Never replay answers or excerpts.
        rows = db.execute("""SELECT left(content,240), document_id FROM messages
            WHERE user_id=%s AND conversation_id=%s AND role='user'
            ORDER BY position DESC LIMIT 3""", (owner, cid)).fetchall()
    previous = []
    for question, scope in rows:
        if scope != body.document_id:
            break
        previous.append(question)
    return Turn(owner, cid, rid, lease, context(body.question.strip(), previous))


def release(turn: Turn) -> None:
    with database() as db:
        db.execute("""UPDATE conversations SET lease_id=NULL,lease_until=NULL
            WHERE user_id=%s AND id=%s AND lease_id=%s""",
                   (turn.owner, turn.conversation, turn.lease))


def complete(turn: Turn, body: AskRequest, result: AskResponse, evidence: set[int]) -> None:
    question = body.question.strip()
    with database() as db:
        # Recheck all prompt sources, including uncited ones, if deletion raced inference.
        docs = dict(db.execute("""SELECT id,filename FROM documents WHERE user_id=%s
            AND id=ANY(%s::bigint[]) FOR KEY SHARE""", (turn.owner, list(evidence))).fetchall())
        if docs.keys() != evidence or (body.document_id and body.document_id not in docs):
            raise Conflict
        row = db.execute("""UPDATE conversations SET message_count=message_count+2,
            title=coalesce(title,%s), updated_at=now(), lease_id=NULL,lease_until=NULL
            WHERE user_id=%s AND id=%s AND lease_id=%s RETURNING message_count""",
            (" ".join(question.split())[:80], turn.owner, turn.conversation, turn.lease)).fetchone()
        if not row:
            raise Conflict
        common = (turn.owner, turn.conversation, turn.request, body.document_id, docs.get(body.document_id))
        db.execute("""INSERT INTO messages
            (user_id,conversation_id,request_id,document_id,filename,position,role,content,
             citation_status,citations,sources) VALUES
            (%s,%s,%s,%s,%s,%s,'user',%s,NULL,'[]','[]'),
            (%s,%s,%s,%s,%s,%s,'assistant',%s,%s,%s,%s)""",
            (*common, row[0]-1, question, *common, row[0], result.answer, result.citation_status,
             Jsonb([c.model_dump() for c in result.citations]), Jsonb(result.sources)))
