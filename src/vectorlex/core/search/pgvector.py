"""Cosine similarity search via pgvector <=> operator."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ..db.connection import db_cursor
from ..llm.client import embed_texts

logger = logging.getLogger(__name__)


def search(
    query: str,
    user_id: str,
    top_k: int = 10,
    document_type: str | None = None,
    filing_party: str | None = None,
    relevance: str | None = None,
    document_id: str | None = None,
) -> list[dict]:
    """Embed query and run cosine similarity search with metadata filters.

    Joins document_chunks with documents to include source metadata.
    user_id filter is always applied (multi-tenant isolation).
    """
    query_embedding = embed_texts([query])[0]
    query_vec = np.array(query_embedding, dtype=np.float32)

    conditions = ["c.user_id = %s"]
    params: list[Any] = [user_id]

    if document_type:
        conditions.append("d.document_type = %s")
        params.append(document_type)

    if filing_party:
        conditions.append("d.filing_party = %s")
        params.append(filing_party)

    if relevance:
        conditions.append("c.relevance = %s")
        params.append(relevance)

    if document_id:
        conditions.append("c.document_id = %s")
        params.append(document_id)

    where = " AND ".join(conditions)

    sql = f"""
        SELECT
            c.id,
            c.document_id,
            c.chunk_index,
            c.text,
            c.embedding <=> %s AS distance,
            d.source_filename,
            d.document_type,
            d.filing_party,
            d.filing_date,
            d.case_number,
            c.section_type,
            c.section_heading,
            c.page_start,
            c.page_end,
            c.speakers,
            c.topic,
            c.key_concepts,
            c.relevance
        FROM document_chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE {where}
        ORDER BY c.embedding <=> %s
        LIMIT %s
    """
    # Params in SQL text order: SELECT vec, WHERE filters, ORDER BY vec, LIMIT
    params_full = [query_vec, *params, query_vec, top_k]

    with db_cursor() as cur:
        cur.execute(sql, params_full)
        rows = cur.fetchall()

    results = []
    for row in rows:
        results.append(
            {
                "chunk_id": str(row[0]),
                "document_id": str(row[1]),
                "chunk_index": row[2],
                "text": row[3],
                "score": float(row[4]),
                "source_filename": row[5],
                "document_type": row[6],
                "filing_party": row[7],
                "filing_date": row[8].isoformat() if row[8] else None,
                "case_number": row[9],
                "section_type": row[10],
                "section_heading": row[11],
                "page_start": row[12],
                "page_end": row[13],
                "speakers": row[14],
                "topic": row[15],
                "key_concepts": row[16],
                "relevance": row[17],
            }
        )

    return results
