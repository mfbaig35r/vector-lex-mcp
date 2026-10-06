"""Document CRUD and file record operations against Supabase PostgreSQL."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import date
from typing import Any

from .connection import db_cursor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# File record lookups (existing tables from file-ingestion package)
# ---------------------------------------------------------------------------


def get_file_record(file_id: str) -> dict | None:
    """Look up a file record from the files table."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, user_id, filename, sanitized_filename, storage_key,
                   processing_status, created_at
            FROM files
            WHERE id = %s
            """,
            [file_id],
        )
        row = cur.fetchone()
        if not row:
            return None
        return {
            "id": str(row[0]),
            "user_id": str(row[1]),
            "filename": row[2],
            "sanitized_filename": row[3],
            "storage_key": row[4],
            "processing_status": row[5],
            "created_at": row[6].isoformat() if row[6] else None,
        }


def update_file_processing_status(file_id: str, status: str) -> None:
    """Update files.processing_status."""
    with db_cursor() as cur:
        cur.execute(
            "UPDATE files SET processing_status = %s WHERE id = %s",
            [status, file_id],
        )


# ---------------------------------------------------------------------------
# Processing runs (existing table from file-ingestion package)
# ---------------------------------------------------------------------------


def create_processing_run(file_id: str) -> str:
    """Create a new file_processing_runs row. Returns run_id."""
    run_id = str(uuid.uuid4())
    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO file_processing_runs (id, file_id, processor_name, status, started_at)
            VALUES (%s, %s, %s, %s, NOW())
            """,
            [run_id, file_id, "vectorlex-pipeline", "running"],
        )
    return run_id


def complete_processing_run(
    run_id: str,
    status: str = "succeeded",
    error: str | None = None,
) -> None:
    """Mark a processing run as completed or failed."""
    with db_cursor() as cur:
        cur.execute(
            """
            UPDATE file_processing_runs
            SET status = %s, completed_at = NOW(), error_message = %s
            WHERE id = %s
            """,
            [status, error, run_id],
        )


# ---------------------------------------------------------------------------
# Document CRUD
# ---------------------------------------------------------------------------


def insert_document(
    file_id: str,
    user_id: str,
    source_filename: str,
    full_text: str,
    metadata: dict[str, Any],
    structured_content: dict[str, Any] | None = None,
) -> str:
    """Insert a new document row. Returns document_id."""
    doc_id = str(uuid.uuid4())
    attorneys = json.dumps(metadata.get("attorneys", []))
    filing_date_raw = metadata.get("filing_date")
    filing_date = None
    if filing_date_raw:
        if isinstance(filing_date_raw, str):
            try:
                filing_date = date.fromisoformat(filing_date_raw)
            except ValueError:
                pass
        elif isinstance(filing_date_raw, date):
            filing_date = filing_date_raw

    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (
                id, file_id, user_id, document_title, document_type,
                filing_party, case_number, court, judge, filing_date,
                is_transcript, attorneys, page_count, source_filename,
                full_text, structured_content
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s::jsonb, %s, %s,
                %s, %s::jsonb
            )
            """,
            [
                doc_id,
                file_id,
                user_id,
                metadata.get("document_title"),
                metadata.get("document_type", "unknown"),
                metadata.get("filing_party", "unknown"),
                metadata.get("case_number"),
                metadata.get("court"),
                metadata.get("judge"),
                filing_date,
                metadata.get("is_transcript", False),
                attorneys,
                metadata.get("page_count", 0),
                source_filename,
                full_text,
                json.dumps(structured_content) if structured_content else None,
            ],
        )
    return doc_id


def get_document(document_id: str) -> dict | None:
    """Get a document by ID, including full_text."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, file_id, user_id, document_title, document_type,
                   filing_party, case_number, court, judge, filing_date,
                   is_transcript, attorneys, page_count, source_filename,
                   structured_content, created_at, updated_at, full_text
            FROM documents
            WHERE id = %s
            """,
            [document_id],
        )
        row = cur.fetchone()
        if not row:
            return None
        d = _row_to_document_dict(row)
        d["full_text"] = row[17]
        return d


def list_documents(user_id: str, document_type: str | None = None) -> list[dict]:
    """List documents for a user, optionally filtered by type."""
    conditions = ["user_id = %s"]
    params: list[Any] = [user_id]

    if document_type:
        conditions.append("document_type = %s")
        params.append(document_type)

    where = " AND ".join(conditions)

    with db_cursor() as cur:
        cur.execute(
            f"""
            SELECT id, file_id, user_id, document_title, document_type,
                   filing_party, case_number, court, judge, filing_date,
                   is_transcript, attorneys, page_count, source_filename,
                   structured_content, created_at, updated_at
            FROM documents
            WHERE {where}
            ORDER BY created_at DESC
            """,
            params,
        )
        rows = cur.fetchall()
        return [_row_to_document_dict(row) for row in rows]


def get_document_by_file_id(file_id: str) -> dict | None:
    """Get a document by its file_id (from the files table)."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, file_id, user_id, document_title, document_type,
                   filing_party, case_number, court, judge, filing_date,
                   is_transcript, attorneys, page_count, source_filename,
                   structured_content, created_at, updated_at
            FROM documents
            WHERE file_id = %s
            """,
            [file_id],
        )
        row = cur.fetchone()
        if not row:
            return None
        return _row_to_document_dict(row)


def insert_validation(
    document_id: str,
    structuring_coverage: float,
    chunking_coverage: float,
    end_to_end_coverage: float,
    passed: bool,
    warnings: list[str],
    missing_segments: list[str],
) -> str:
    """Insert a validation record. Returns validation_id."""
    val_id = str(uuid.uuid4())
    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO document_validations (
                id, document_id, structuring_coverage, chunking_coverage,
                end_to_end_coverage, passed, warnings, missing_segments
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                val_id,
                document_id,
                structuring_coverage,
                chunking_coverage,
                end_to_end_coverage,
                passed,
                warnings,
                missing_segments,
            ],
        )
    return val_id


def list_pending_files(user_id: str) -> list[dict]:
    """List files with processing_status 'pending' or 'failed' for a user."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, filename, sanitized_filename, storage_key,
                   processing_status, created_at
            FROM files
            WHERE user_id = %s AND processing_status IN ('pending', 'failed')
            ORDER BY created_at ASC
            """,
            [user_id],
        )
        rows = cur.fetchall()
        return [
            {
                "file_id": str(r[0]),
                "filename": r[1],
                "sanitized_filename": r[2],
                "storage_key": r[3],
                "processing_status": r[4],
                "created_at": r[5].isoformat() if r[5] else None,
            }
            for r in rows
        ]


def get_processing_status(file_id: str) -> dict | None:
    """Get current processing status and latest processing run for a file."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, filename, processing_status, created_at
            FROM files
            WHERE id = %s
            """,
            [file_id],
        )
        file_row = cur.fetchone()
        if not file_row:
            return None

        result: dict[str, Any] = {
            "file_id": str(file_row[0]),
            "filename": file_row[1],
            "processing_status": file_row[2],
            "created_at": file_row[3].isoformat() if file_row[3] else None,
            "latest_run": None,
        }

        cur.execute(
            """
            SELECT id, processor_name, status, started_at, completed_at,
                   error_message
            FROM file_processing_runs
            WHERE file_id = %s
            ORDER BY started_at DESC
            LIMIT 1
            """,
            [file_id],
        )
        run_row = cur.fetchone()
        if run_row:
            result["latest_run"] = {
                "run_id": str(run_row[0]),
                "processor_name": run_row[1],
                "status": run_row[2],
                "started_at": run_row[3].isoformat() if run_row[3] else None,
                "completed_at": run_row[4].isoformat() if run_row[4] else None,
                "error_message": run_row[5],
            }

        return result


def list_all_files(user_id: str) -> list[dict]:
    """List all files for a user (all statuses), ordered by created_at DESC."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, filename, sanitized_filename, storage_key,
                   processing_status, created_at
            FROM files
            WHERE user_id = %s
            ORDER BY created_at DESC
            """,
            [user_id],
        )
        rows = cur.fetchall()
        return [
            {
                "file_id": str(r[0]),
                "filename": r[1],
                "sanitized_filename": r[2],
                "storage_key": r[3],
                "processing_status": r[4],
                "created_at": r[5].isoformat() if r[5] else None,
            }
            for r in rows
        ]


def get_validation(document_id: str) -> dict | None:
    """Get the latest validation record for a document."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, structuring_coverage, chunking_coverage,
                   end_to_end_coverage, passed, warnings, missing_segments,
                   created_at
            FROM document_validations
            WHERE document_id = %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            [document_id],
        )
        row = cur.fetchone()
        if not row:
            return None
        return {
            "id": str(row[0]),
            "document_id": str(row[1]),
            "structuring_coverage": row[2],
            "chunking_coverage": row[3],
            "end_to_end_coverage": row[4],
            "passed": row[5],
            "warnings": row[6] if row[6] else [],
            "missing_segments": row[7] if row[7] else [],
            "created_at": row[8].isoformat() if row[8] else None,
        }


def delete_document(document_id: str) -> bool:
    """Delete a document row. Returns True if deleted."""
    with db_cursor() as cur:
        cur.execute("DELETE FROM documents WHERE id = %s", [document_id])
        return cur.rowcount > 0


def get_aggregate_stats(user_id: str) -> dict:
    """Get aggregate counts for a user: files by status, documents, chunks."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*) AS total_files,
                COUNT(*) FILTER (WHERE processing_status = 'pending') AS pending,
                COUNT(*) FILTER (WHERE processing_status = 'failed') AS failed,
                COUNT(*) FILTER (WHERE processing_status = 'processed') AS processed
            FROM files
            WHERE user_id = %s
            """,
            [user_id],
        )
        row = cur.fetchone()
        stats: dict[str, Any] = {
            "total_files": row[0],
            "pending": row[1],
            "failed": row[2],
            "processed": row[3],
        }

        cur.execute(
            "SELECT COUNT(*) FROM documents WHERE user_id = %s",
            [user_id],
        )
        stats["documents"] = cur.fetchone()[0]

        cur.execute(
            "SELECT COUNT(*) FROM document_chunks WHERE user_id = %s",
            [user_id],
        )
        stats["chunks"] = cur.fetchone()[0]

        return stats


def get_processing_runs(file_id: str) -> list[dict]:
    """Get all processing runs for a file, ordered by started_at DESC."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, processor_name, status, started_at, completed_at,
                   error_message
            FROM file_processing_runs
            WHERE file_id = %s
            ORDER BY started_at DESC
            """,
            [file_id],
        )
        rows = cur.fetchall()
        return [
            {
                "run_id": str(r[0]),
                "processor_name": r[1],
                "status": r[2],
                "started_at": r[3].isoformat() if r[3] else None,
                "completed_at": r[4].isoformat() if r[4] else None,
                "error_message": r[5],
            }
            for r in rows
        ]


def _row_to_document_dict(row: tuple) -> dict:
    """Convert a document query row to a dict."""
    return {
        "id": str(row[0]),
        "file_id": str(row[1]),
        "user_id": str(row[2]),
        "document_title": row[3],
        "document_type": row[4],
        "filing_party": row[5],
        "case_number": row[6],
        "court": row[7],
        "judge": row[8],
        "filing_date": row[9].isoformat() if row[9] else None,
        "is_transcript": row[10],
        "attorneys": row[11] if row[11] else [],
        "page_count": row[12],
        "source_filename": row[13],
        "structured_content": row[14],
        "created_at": row[15].isoformat() if row[15] else None,
        "updated_at": row[16].isoformat() if row[16] else None,
    }
