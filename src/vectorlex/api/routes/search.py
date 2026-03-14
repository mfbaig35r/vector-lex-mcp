"""Vector search endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from vectorlex.core.models.search import SearchRequest
from vectorlex.core.search.pgvector import search

router = APIRouter(tags=["search"])


@router.post("/search")
async def search_documents(request: SearchRequest):
    """Perform semantic search over document chunks."""
    results = search(
        query=request.query,
        user_id=request.user_id,
        top_k=request.top_k,
        document_type=request.document_type,
        filing_party=request.filing_party,
        relevance=request.relevance,
        document_id=request.document_id,
    )
    return {"results": results, "count": len(results)}
