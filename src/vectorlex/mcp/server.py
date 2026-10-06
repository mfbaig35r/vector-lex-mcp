"""FastMCP server — tool registrations over core functions."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from vectorlex.contract_theory.config import contract_theory_settings as _ct_settings
from vectorlex.core.db.chunks import get_chunks_for_document
from vectorlex.core.db.documents import (
    get_document,
    get_document_by_file_id,
    get_file_record,
    get_processing_status,
    list_documents,
    list_pending_files,
)
from vectorlex.core.db.memories import (
    get_memory,
    log_search,
    memory_stats,
    recall_memories,
    save_memory,
    update_memory,
)
from vectorlex.core.pipeline.orchestrator import run_pipeline
from vectorlex.core.search.pgvector import search

mcp = FastMCP(
    "Vector Lex",
    instructions="""\
Legal document intelligence server. Processes uploaded PDFs into searchable,
structured documents with vector embeddings backed by Supabase PostgreSQL.

## Workflow 1: Process Uploaded Files

Use this when the user has uploaded files and wants them processed.

1. `list_files_pending_processing(user_id)` — see what needs processing
2. To process a single file: `process_file(file_id)` — runs the full pipeline
   (extract → classify → structure → chunk → embed → store). Takes 30-60s per file.
3. To process everything: `process_all_pending(user_id)` — runs all pending/failed
   files sequentially and returns a success/failure summary.
4. To check on a file: `get_file_processing_status(file_id)` — shows current status
   and latest run details including error messages.

Notes:
- `process_file` is idempotent — if a file is already processed, it returns the
  existing document instead of re-processing.
- Processing can fail (bad PDF, LLM errors). Failed files show up in
  `list_files_pending_processing` and can be retried.

## Workflow 2: Search and Research

Use this when the user wants to find information across their processed documents.

1. `search_documents(query, user_id)` — semantic search over document chunks.
   Returns ranked results with text snippets, similarity scores, and metadata.
   Supports filters: document_type, filing_party, relevance, document_id.
2. `get_document_details(document_id)` — get full metadata and structured content
   for a specific document (title, type, parties, sections, citations, etc.).
3. `get_document_chunk_list(document_id)` — get all chunks for a document in order.
   Useful for reading through a document's full breakdown.
4. `list_user_documents(user_id)` — list all processed documents for a user.

Typical pattern: search → read relevant documents → answer the user's question.

## Workflow 3: Memory (Persistent Analysis)

Use this to save and recall analytical work across sessions.

1. **Before starting analysis**: `recall_analysis_memories(user_id, query=...)`
   — check if similar work was already done.
2. **After completing analysis**: `save_analysis_memory(user_id, memory_type, title, content)`
   — persist insights for future recall. Types: analysis, summary, timeline,
   comparison, question_answer, insight, briefing, checklist.
3. `get_memory_details(memory_id)` — retrieve full content of a saved memory.
4. `update_memory_record(memory_id, ...)` — pin, tag, rename, or supersede a memory.
5. `get_memory_statistics(user_id)` — overview of the user's memory store.

Save memories after significant analytical work so you don't repeat it next session.
""",
)


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------


@mcp.tool()
def process_file(file_id: str) -> dict:
    """Process an uploaded file through the full document intelligence pipeline.

    Runs extraction, classification, structuring, chunking, embedding, and
    storage. Takes 30-60+ seconds per file. If the file is already processed,
    returns its existing document info instead of re-processing.

    Args:
        file_id: UUID of the file in the files table.
    """
    file_rec = get_file_record(file_id)
    if not file_rec:
        return {"error": f"File {file_id} not found"}

    if file_rec["processing_status"] == "processed":
        doc = get_document_by_file_id(file_id)
        return {
            "file_id": file_id,
            "status": "already_processed",
            "document": doc,
        }

    return run_pipeline(file_id)


@mcp.tool()
def list_files_pending_processing(user_id: str) -> list[dict]:
    """List files awaiting processing (status: pending or failed).

    Use this to see which uploaded files still need to be processed.

    Args:
        user_id: User ID to filter files.
    """
    return list_pending_files(user_id)


@mcp.tool()
def get_file_processing_status(file_id: str) -> dict | None:
    """Get the current processing status and latest run details for a file.

    Returns the file's processing_status and the most recent
    file_processing_runs entry (including error messages for failed runs).

    Args:
        file_id: UUID of the file.
    """
    return get_processing_status(file_id)


@mcp.tool()
def process_all_pending(user_id: str) -> dict:
    """Process all pending/failed files for a user sequentially.

    Iterates through all files with processing_status 'pending' or 'failed'
    and runs the pipeline on each. Returns a summary of results.

    Args:
        user_id: User ID whose files to process.
    """
    pending = list_pending_files(user_id)
    if not pending:
        return {"message": "No pending files to process", "results": []}

    results = []
    succeeded = 0
    failed = 0

    for f in pending:
        fid = f["file_id"]
        result = run_pipeline(fid)
        results.append(result)
        if result.get("status") == "succeeded":
            succeeded += 1
        else:
            failed += 1

    return {
        "total": len(pending),
        "succeeded": succeeded,
        "failed": failed,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


@mcp.tool()
def search_documents(
    query: str,
    user_id: str,
    top_k: int = 10,
    document_type: str | None = None,
    filing_party: str | None = None,
    relevance: str | None = None,
    document_id: str | None = None,
) -> list[dict]:
    """Semantic search over document chunks using pgvector cosine similarity.

    Args:
        query: Natural language search query.
        user_id: User ID for multi-tenant filtering.
        top_k: Number of results to return (default 10).
        document_type: Filter by document type (e.g., "motion", "order").
        filing_party: Filter by filing party.
        relevance: Filter by relevance level ("high", "medium", "low").
        document_id: Filter to a specific document.
    """
    results = search(
        query=query,
        user_id=user_id,
        top_k=top_k,
        document_type=document_type,
        filing_party=filing_party,
        relevance=relevance,
        document_id=document_id,
    )

    log_search(
        user_id=user_id,
        query_text=query,
        filters={
            "document_type": document_type,
            "filing_party": filing_party,
            "relevance": relevance,
            "document_id": document_id,
        },
        top_k=top_k,
        result_count=len(results),
        top_chunk_ids=[r["chunk_id"] for r in results[:5]],
    )

    return results


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


@mcp.tool()
def get_document_details(document_id: str) -> dict | None:
    """Get full details for a processed document by ID.

    Returns metadata, structured content, and validation info.
    """
    return get_document(document_id)


@mcp.tool()
def list_user_documents(
    user_id: str,
    document_type: str | None = None,
) -> list[dict]:
    """List all processed documents for a user.

    Args:
        user_id: User ID.
        document_type: Optional filter by document type.
    """
    return list_documents(user_id, document_type=document_type)


@mcp.tool()
def get_document_chunk_list(document_id: str) -> list[dict]:
    """Get all chunks for a document, ordered by chunk_index.

    Useful for seeing the full breakdown of a processed document.
    """
    return get_chunks_for_document(document_id)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


@mcp.tool()
def save_analysis_memory(
    user_id: str,
    memory_type: str,
    title: str,
    content: dict[str, Any],
    query: str | None = None,
    document_ids: list[str] | None = None,
    tags: list[str] | None = None,
    parent_id: str | None = None,
) -> dict:
    """Save an analytical memory for future recall.

    Use this after completing significant analysis to preserve insights
    across sessions.

    Args:
        user_id: User ID.
        memory_type: Type of memory (analysis, summary, timeline, comparison,
                     question_answer, insight, briefing, checklist).
        title: Descriptive title for the memory.
        content: Structured content of the analysis.
        query: Original query that prompted this analysis.
        document_ids: Document IDs referenced in this analysis.
        tags: Tags for categorization and search.
        parent_id: ID of a parent memory this builds on.
    """
    return save_memory(
        user_id=user_id,
        memory_type=memory_type,
        title=title,
        content=content,
        query=query,
        document_ids=document_ids,
        tags=tags,
        parent_id=parent_id,
    )


@mcp.tool()
def recall_analysis_memories(
    user_id: str,
    query: str | None = None,
    memory_type: str | None = None,
    tags: list[str] | None = None,
    document_ids: list[str] | None = None,
    pinned_only: bool = False,
    limit: int = 20,
) -> list[dict]:
    """Search for previously saved memories.

    Check this before starting analysis — you may have already done similar work.

    Args:
        user_id: User ID.
        query: Search text (matches title and content).
        memory_type: Filter by type.
        tags: Filter by tags (all must match).
        document_ids: Filter by referenced documents.
        pinned_only: Only return pinned memories.
        limit: Max results (default 20).
    """
    return recall_memories(
        user_id=user_id,
        query=query,
        memory_type=memory_type,
        tags=tags,
        document_ids=document_ids,
        pinned_only=pinned_only,
        limit=limit,
    )


@mcp.tool()
def get_memory_details(memory_id: str) -> dict | None:
    """Get full content of a specific memory by ID."""
    return get_memory(memory_id)


@mcp.tool()
def update_memory_record(
    memory_id: str,
    pinned: bool | None = None,
    tags: list[str] | None = None,
    superseded_by: str | None = None,
    title: str | None = None,
) -> dict | None:
    """Update a memory's metadata (pin, tag, supersede, rename)."""
    return update_memory(
        memory_id=memory_id,
        pinned=pinned,
        tags=tags,
        superseded_by=superseded_by,
        title=title,
    )


@mcp.tool()
def get_memory_statistics(user_id: str) -> dict:
    """Get aggregate stats about the user's memory store."""
    return memory_stats(user_id)


# ---------------------------------------------------------------------------
# Contract theory (opt-in, env-gated)
# ---------------------------------------------------------------------------

if _ct_settings.contract_theory_enabled:
    from vectorlex.contract_theory.mcp.tools import register_contract_theory_tools

    register_contract_theory_tools(mcp)
