"""SSE streaming RAG pipeline."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator

from ..config import settings
from ..llm.client import get_client
from ..llm.prompts import RAG_SYSTEM_PROMPT
from ..search.pgvector import search as vector_search
from .context import build_context, build_sources
from .sessions import get_or_create_session, trim_history

logger = logging.getLogger(__name__)


def _sse(event_type: str, data: dict | str) -> str:
    """Format a single SSE line."""
    if isinstance(data, str):
        payload = data
    else:
        payload = json.dumps(data)
    return f"data: {payload}\n\n"


async def stream_rag(
    user_id: str,
    session_id: str | None,
    query: str,
    top_k: int = 10,
    filters: dict | None = None,
) -> AsyncGenerator[str, None]:
    """Main RAG pipeline: retrieve -> augment -> stream LLM -> yield SSE events."""

    # 1. Session
    sid, history = get_or_create_session(session_id)
    yield _sse("session_id", {"type": "session_id", "session_id": sid})

    try:
        # 2. Retrieve (with user_id for multi-tenant isolation)
        search_filters = filters or {}
        chunks = vector_search(
            query=query,
            user_id=user_id,
            top_k=top_k,
            document_type=search_filters.get("document_type"),
            filing_party=search_filters.get("filing_party"),
            relevance=search_filters.get("relevance"),
            document_id=search_filters.get("document_id"),
        )

        if not chunks:
            yield _sse(
                "token",
                {
                    "type": "token",
                    "content": "I wasn't able to find anything in the case documents "
                    "that matches that question. It might help to rephrase "
                    "it, or I can look more broadly if you'd like to try "
                    "a different angle.",
                },
            )
            yield _sse("done", {"type": "done"})
            return

        # 3. Build context
        context = build_context(chunks)

        # 4. Construct messages — documents above the query per Anthropic guidance
        user_message = (
            f"{context}\n\n"
            f"Based on the documents above, please answer the following question.\n\n"
            f"Question: {query}"
        )

        trimmed = trim_history(history)
        messages = [{"role": "system", "content": RAG_SYSTEM_PROMPT}]
        messages.extend(trimmed)
        messages.append({"role": "user", "content": user_message})

        # 5. Stream completion
        client = get_client()
        stream = client.chat.completions.create(
            model=settings.openai_model,
            messages=messages,
            stream=True,
            temperature=0.2,
            max_tokens=settings.max_tokens,
        )

        full_response = []
        for event in stream:
            choice = event.choices[0] if event.choices else None
            if choice and choice.delta and choice.delta.content:
                token = choice.delta.content
                full_response.append(token)
                yield _sse("token", {"type": "token", "content": token})

        # 6. Save to history (store plain query, not augmented)
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": "".join(full_response)})

        # 7. Sources
        sources = build_sources(chunks)
        yield _sse("sources", {"type": "sources", "sources": sources})

        # 8. Done
        yield _sse("done", {"type": "done"})

    except Exception as e:
        logger.exception("RAG streaming error")
        yield _sse("error", {"type": "error", "content": str(e)})
