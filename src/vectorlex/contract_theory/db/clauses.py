"""Clause CRUD against contract_theory.clauses."""

from __future__ import annotations

import logging
import uuid

from ...core.db.connection import db_cursor, db_transaction
from ..models.clauses import Clause

logger = logging.getLogger(__name__)


def insert_clauses(document_id: str, user_id: str, clauses: list[Clause]) -> list[Clause]:
    """Bulk insert clauses. Caller must pre-allocate UUIDs on Clause.id and set
    parent_clause_id to the parent's already-allocated UUID. Inserts in input
    order; parents must precede children.
    """
    if not clauses:
        return clauses

    with db_transaction() as cur:
        for clause in clauses:
            if not clause.id:
                clause.id = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO contract_theory.clauses (
                    id, document_id, user_id, parent_clause_id, clause_index,
                    clause_path, heading, text, clause_type_raw, clause_type_canonical,
                    enforceability, page_start, page_end, char_start, char_end,
                    source_chunk_ids, cross_references
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s
                )
                """,
                [
                    clause.id,
                    document_id,
                    user_id,
                    clause.parent_clause_id,
                    clause.clause_index,
                    clause.clause_path,
                    clause.heading,
                    clause.text,
                    clause.clause_type_raw,
                    clause.clause_type_canonical,
                    clause.enforceability,
                    clause.page_start,
                    clause.page_end,
                    clause.char_start,
                    clause.char_end,
                    clause.source_chunk_ids,
                    clause.cross_references,
                ],
            )

    logger.info(f"Inserted {len(clauses)} clauses for document {document_id}")
    return clauses


def get_clauses_for_document(document_id: str) -> list[dict]:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, user_id, parent_clause_id, clause_index,
                   clause_path, heading, text, clause_type_raw, clause_type_canonical,
                   enforceability, page_start, page_end, char_start, char_end,
                   source_chunk_ids, cross_references, created_at
            FROM contract_theory.clauses
            WHERE document_id = %s
            ORDER BY clause_index
            """,
            [document_id],
        )
        rows = cur.fetchall()
        return [_row_to_clause_dict(r) for r in rows]


def get_clause(clause_id: str) -> dict | None:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, user_id, parent_clause_id, clause_index,
                   clause_path, heading, text, clause_type_raw, clause_type_canonical,
                   enforceability, page_start, page_end, char_start, char_end,
                   source_chunk_ids, cross_references, created_at
            FROM contract_theory.clauses
            WHERE id = %s
            """,
            [clause_id],
        )
        r = cur.fetchone()
        return _row_to_clause_dict(r) if r else None


def get_clauses_by_canonical_type(
    user_id: str,
    clause_type_canonical: str,
    limit: int = 100,
) -> list[dict]:
    """Cross-document lookup. Used by benchmarking and comparison flows."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, user_id, parent_clause_id, clause_index,
                   clause_path, heading, text, clause_type_raw, clause_type_canonical,
                   enforceability, page_start, page_end, char_start, char_end,
                   source_chunk_ids, cross_references, created_at
            FROM contract_theory.clauses
            WHERE user_id = %s AND clause_type_canonical = %s
            ORDER BY created_at DESC
            LIMIT %s
            """,
            [user_id, clause_type_canonical, limit],
        )
        return [_row_to_clause_dict(r) for r in cur.fetchall()]


def delete_clauses_for_document(document_id: str) -> int:
    with db_cursor() as cur:
        cur.execute(
            "DELETE FROM contract_theory.clauses WHERE document_id = %s",
            [document_id],
        )
        return cur.rowcount


def _row_to_clause_dict(r: tuple) -> dict:
    return {
        "id": str(r[0]),
        "document_id": str(r[1]),
        "user_id": str(r[2]),
        "parent_clause_id": str(r[3]) if r[3] else None,
        "clause_index": r[4],
        "clause_path": r[5],
        "heading": r[6],
        "text": r[7],
        "clause_type_raw": r[8],
        "clause_type_canonical": r[9],
        "enforceability": r[10],
        "page_start": r[11],
        "page_end": r[12],
        "char_start": r[13],
        "char_end": r[14],
        "source_chunk_ids": [str(x) for x in r[15]] if r[15] else [],
        "cross_references": [str(x) for x in r[16]] if r[16] else [],
        "created_at": r[17].isoformat() if r[17] else None,
    }
