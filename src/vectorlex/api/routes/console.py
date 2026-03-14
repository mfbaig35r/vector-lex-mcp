"""Console API — local-only ops endpoints for the VL Console UI."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from vectorlex.core.config import settings
from vectorlex.core.db.chunks import delete_chunks_for_document, get_chunks_for_document
from vectorlex.core.db.documents import (
    delete_document,
    get_aggregate_stats,
    get_document,
    get_document_by_file_id,
    get_processing_runs,
    get_processing_status,
    get_validation,
    list_all_files,
    list_pending_files,
)
from vectorlex.core.db.similarities import (
    get_similarities_for_document,
    recompute_similarities,
)
from vectorlex.core.pipeline.orchestrator import run_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/console", tags=["console"])


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

@router.get("/files")
async def console_list_files(user_id: str = Query(...)):
    """List all files for a user (all statuses)."""
    files = list_all_files(user_id)
    return {"files": files, "count": len(files)}


@router.get("/files/pending")
async def console_pending_files(user_id: str = Query(...)):
    """List pending/failed files for a user."""
    files = list_pending_files(user_id)
    return {"files": files, "count": len(files)}


@router.get("/files/{file_id}/status")
async def console_file_status(file_id: str):
    """Get processing status for a file."""
    result = get_processing_status(file_id)
    if not result:
        raise HTTPException(status_code=404, detail="File not found")
    return result


@router.get("/files/{file_id}/runs")
async def console_file_runs(file_id: str):
    """Get all processing runs for a file."""
    runs = get_processing_runs(file_id)
    return {"runs": runs, "count": len(runs)}


@router.get("/files/{file_id}/document")
async def console_file_document(file_id: str):
    """Get the document associated with a file."""
    doc = get_document_by_file_id(file_id)
    if not doc:
        raise HTTPException(status_code=404, detail="No document for this file")
    return doc


# ---------------------------------------------------------------------------
# Pipeline SSE streaming
# ---------------------------------------------------------------------------

@router.post("/process/{file_id}/stream")
async def console_process_stream(file_id: str):
    """Run the pipeline for a file with SSE progress streaming."""
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def on_progress(stage: str, data: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"stage": stage, **data})

    async def run_in_thread():
        try:
            result = await loop.run_in_executor(
                None, run_pipeline, file_id, on_progress
            )
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"stage": "complete", "result": result},
            )
        except Exception as e:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"stage": "error", "error": str(e)},
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    asyncio.ensure_future(run_in_thread())

    async def event_generator():
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
            except asyncio.TimeoutError:
                yield f"data: {json.dumps({'stage': 'heartbeat'})}\n\n"
                continue

            if event is None:
                break

            yield f"data: {json.dumps(event)}\n\n"

            if event.get("stage") in ("complete", "error"):
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

@router.get("/documents/{doc_id}/validation")
async def console_document_validation(doc_id: str):
    """Get validation record for a document."""
    val = get_validation(doc_id)
    if not val:
        raise HTTPException(status_code=404, detail="No validation found")
    return val


@router.get("/documents/{doc_id}/similarities")
async def console_document_similarities(doc_id: str):
    """Get similarity pairs for a document."""
    pairs = get_similarities_for_document(doc_id)
    return {"similarities": pairs, "count": len(pairs)}


@router.delete("/documents/{doc_id}")
async def console_delete_document(doc_id: str):
    """Delete a document and its chunks."""
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    chunks_deleted = delete_chunks_for_document(doc_id)
    doc_deleted = delete_document(doc_id)
    return {
        "deleted": doc_deleted,
        "chunks_removed": chunks_deleted,
        "document_id": doc_id,
    }


# ---------------------------------------------------------------------------
# Similarities
# ---------------------------------------------------------------------------

@router.post("/similarities/recompute")
async def console_recompute_similarities(user_id: str = Query(...)):
    """Recompute document similarities for a user."""
    loop = asyncio.get_event_loop()
    count = await loop.run_in_executor(None, recompute_similarities, user_id)
    return {"pairs_computed": count}


# ---------------------------------------------------------------------------
# Stats & Config
# ---------------------------------------------------------------------------

@router.get("/stats")
async def console_stats(user_id: str = Query(...)):
    """Get aggregate stats for a user."""
    return get_aggregate_stats(user_id)


@router.get("/config")
async def console_config():
    """Expose non-secret config values."""
    return {
        "openai_model": settings.openai_model,
        "embedding_model": settings.embedding_model,
        "chunk_target_tokens": settings.chunk_target_tokens,
        "chunk_overlap_chars": settings.chunk_overlap_chars,
        "max_chunk_tokens": settings.max_chunk_tokens,
        "structuring_coverage_threshold": settings.structuring_coverage_threshold,
        "chunking_coverage_threshold": settings.chunking_coverage_threshold,
        "enrich_chunks": settings.enrich_chunks,
        "large_doc_char_threshold": settings.large_doc_char_threshold,
        "llm_page_window_size": settings.llm_page_window_size,
        "llm_page_window_overlap": settings.llm_page_window_overlap,
    }
