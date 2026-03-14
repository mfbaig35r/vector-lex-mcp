"""Document CRUD endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from vectorlex.core.db.chunks import get_chunks_for_document
from vectorlex.core.db.documents import get_document, list_documents

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("")
async def get_documents(
    user_id: str = Query(..., description="User ID to filter documents"),
    document_type: str | None = Query(None, description="Filter by document type"),
):
    """List all documents for a user."""
    docs = list_documents(user_id, document_type=document_type)
    return {"documents": docs, "count": len(docs)}


@router.get("/{document_id}")
async def get_document_by_id(document_id: str):
    """Get a single document by ID."""
    doc = get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@router.get("/{document_id}/chunks")
async def get_document_chunks(document_id: str):
    """Get all chunks for a document."""
    doc = get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    chunks = get_chunks_for_document(document_id)
    return {"document_id": document_id, "chunks": chunks, "count": len(chunks)}
