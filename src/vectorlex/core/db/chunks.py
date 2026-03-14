"""Chunk storage with pgvector embeddings."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .connection import db_cursor, db_transaction

logger = logging.getLogger(__name__)


def insert_chunks(
    document_id: str,
    user_id: str,
    chunks: list[dict[str, Any]],
) -> int:
    """Bulk insert chunks with embeddings. Returns count inserted.

    Each chunk dict should have: chunk_index, text, token_estimate,
    section_type, section_heading, page_start, page_end, speakers,
    topic, key_concepts, relevance, embedding (list[float] or None).
    """
    if not chunks:
        return 0

    with db_transaction() as cur:
        for chunk in chunks:
            embedding = chunk.get("embedding")
            embedding_val = np.array(embedding, dtype=np.float32) if embedding else None

            cur.execute(
                """
                INSERT INTO document_chunks (
                    document_id, user_id, chunk_index, text, token_estimate,
                    section_type, section_heading, page_start, page_end,
                    speakers, topic, key_concepts, relevance, embedding
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, %s
                )
                """,
                [
                    document_id,
                    user_id,
                    chunk["chunk_index"],
                    chunk["text"],
                    chunk.get("token_estimate"),
                    chunk.get("section_type"),
                    chunk.get("section_heading"),
                    chunk.get("page_start"),
                    chunk.get("page_end"),
                    chunk.get("speakers"),
                    chunk.get("topic"),
                    chunk.get("key_concepts"),
                    chunk.get("relevance"),
                    embedding_val,
                ],
            )

    logger.info(f"Inserted {len(chunks)} chunks for document {document_id}")
    return len(chunks)


def get_chunks_for_document(document_id: str) -> list[dict]:
    """Get all chunks for a document, ordered by chunk_index."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, chunk_index, text, token_estimate,
                   section_type, section_heading, page_start, page_end,
                   speakers, topic, key_concepts, relevance, created_at
            FROM document_chunks
            WHERE document_id = %s
            ORDER BY chunk_index
            """,
            [document_id],
        )
        rows = cur.fetchall()
        return [
            {
                "id": str(row[0]),
                "document_id": str(row[1]),
                "chunk_index": row[2],
                "text": row[3],
                "token_estimate": row[4],
                "section_type": row[5],
                "section_heading": row[6],
                "page_start": row[7],
                "page_end": row[8],
                "speakers": row[9],
                "topic": row[10],
                "key_concepts": row[11],
                "relevance": row[12],
                "created_at": row[13].isoformat() if row[13] else None,
            }
            for row in rows
        ]


def delete_chunks_for_document(document_id: str) -> int:
    """Delete all chunks for a document. Returns count deleted."""
    with db_cursor() as cur:
        cur.execute(
            "DELETE FROM document_chunks WHERE document_id = %s",
            [document_id],
        )
        return cur.rowcount
