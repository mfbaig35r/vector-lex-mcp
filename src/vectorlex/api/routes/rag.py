"""SSE streaming RAG endpoint."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from vectorlex.core.rag.streaming import stream_rag

router = APIRouter(tags=["rag"])


class AskRequest(BaseModel):
    query: str
    user_id: str
    session_id: str | None = None
    top_k: int = 10
    filters: dict | None = None


@router.post("/ask")
async def ask(request: AskRequest):
    """Stream a RAG response via Server-Sent Events."""
    return EventSourceResponse(
        stream_rag(
            user_id=request.user_id,
            session_id=request.session_id,
            query=request.query,
            top_k=request.top_k,
            filters=request.filters,
        )
    )
