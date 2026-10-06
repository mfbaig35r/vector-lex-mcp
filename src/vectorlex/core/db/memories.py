"""Memory CRUD and search log — ported from DuckDB to PostgreSQL."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from .connection import db_cursor

logger = logging.getLogger(__name__)


def save_memory(
    user_id: str,
    memory_type: str,
    title: str,
    content: dict[str, Any],
    query: str | None = None,
    document_ids: list[str] | None = None,
    tags: list[str] | None = None,
    parent_id: str | None = None,
) -> dict:
    """Insert a new memory. Returns {memory_id, created_at}."""
    memory_id = str(uuid.uuid4())
    doc_ids = document_ids or []
    tag_list = tags or []

    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO memories (id, user_id, memory_type, title, query, content,
                                  document_ids, tags, parent_id)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
            RETURNING created_at
            """,
            [
                memory_id,
                user_id,
                memory_type,
                title,
                query,
                json.dumps(content),
                doc_ids,
                tag_list,
                parent_id,
            ],
        )
        row = cur.fetchone()
    return {"memory_id": memory_id, "created_at": row[0].isoformat() if row else None}


def recall_memories(
    user_id: str,
    query: str | None = None,
    memory_type: str | None = None,
    tags: list[str] | None = None,
    document_ids: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    pinned_only: bool = False,
    limit: int = 20,
) -> list[dict]:
    """Search memories for a user. Returns summaries (not full content)."""
    conditions = ["user_id = %s"]
    params: list[Any] = [user_id]

    if query:
        conditions.append("(title ILIKE %s OR content::text ILIKE %s)")
        params.extend([f"%{query}%", f"%{query}%"])

    if memory_type:
        conditions.append("memory_type = %s")
        params.append(memory_type)

    if tags:
        for tag in tags:
            conditions.append("%s = ANY(tags)")
            params.append(tag)

    if document_ids:
        or_clauses = " OR ".join(["%s = ANY(document_ids)"] * len(document_ids))
        conditions.append(f"({or_clauses})")
        params.extend(document_ids)

    if date_from:
        conditions.append("created_at >= %s::timestamptz")
        params.append(date_from)

    if date_to:
        conditions.append("created_at <= %s::timestamptz")
        params.append(date_to)

    if pinned_only:
        conditions.append("pinned = true")

    where = "WHERE " + " AND ".join(conditions)

    with db_cursor() as cur:
        cur.execute(
            f"""
            SELECT id, memory_type, title, created_at, tags, document_ids,
                   pinned, parent_id, superseded_by, content
            FROM memories
            {where}
            ORDER BY created_at DESC
            LIMIT %s
            """,
            params + [limit],
        )
        rows = cur.fetchall()

    results = []
    for row in rows:
        content = row[9]
        if isinstance(content, str):
            preview = content[:200]
        elif isinstance(content, dict):
            preview = json.dumps(content)[:200]
        else:
            preview = str(content)[:200]

        results.append(
            {
                "memory_id": str(row[0]),
                "memory_type": row[1],
                "title": row[2],
                "created_at": row[3].isoformat() if row[3] else None,
                "tags": row[4] or [],
                "document_count": len(row[5]) if row[5] else 0,
                "pinned": row[6],
                "parent_id": str(row[7]) if row[7] else None,
                "superseded_by": str(row[8]) if row[8] else None,
                "preview": preview,
            }
        )
    return results


def get_memory(memory_id: str) -> dict | None:
    """Retrieve a single memory by ID with full content."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, user_id, memory_type, title, query, content,
                   document_ids, tags, parent_id, superseded_by, pinned, created_at
            FROM memories WHERE id = %s
            """,
            [memory_id],
        )
        row = cur.fetchone()

    if not row:
        return None

    content = row[5]
    if isinstance(content, str):
        content = json.loads(content)

    return {
        "id": str(row[0]),
        "user_id": str(row[1]),
        "memory_type": row[2],
        "title": row[3],
        "query": row[4],
        "content": content,
        "document_ids": [str(d) for d in row[6]] if row[6] else [],
        "tags": row[7] or [],
        "parent_id": str(row[8]) if row[8] else None,
        "superseded_by": str(row[9]) if row[9] else None,
        "pinned": row[10],
        "created_at": row[11].isoformat() if row[11] else None,
    }


def update_memory(
    memory_id: str,
    pinned: bool | None = None,
    tags: list[str] | None = None,
    superseded_by: str | None = None,
    title: str | None = None,
) -> dict | None:
    """Update fields on an existing memory. Returns updated memory."""
    sets = []
    params: list[Any] = []

    if pinned is not None:
        sets.append("pinned = %s")
        params.append(pinned)
    if tags is not None:
        sets.append("tags = %s")
        params.append(tags)
    if superseded_by is not None:
        sets.append("superseded_by = %s")
        params.append(superseded_by)
    if title is not None:
        sets.append("title = %s")
        params.append(title)

    if not sets:
        return get_memory(memory_id)

    params.append(memory_id)
    sql = f"UPDATE memories SET {', '.join(sets)} WHERE id = %s"
    with db_cursor() as cur:
        cur.execute(sql, params)

    return get_memory(memory_id)


def log_search(
    user_id: str,
    query_text: str,
    filters: dict | None = None,
    top_k: int | None = None,
    result_count: int | None = None,
    top_chunk_ids: list[str] | None = None,
    memory_id: str | None = None,
) -> str:
    """Log a search. Returns log ID."""
    log_id = str(uuid.uuid4())
    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO search_log (id, user_id, query_text, filters, top_k,
                                    result_count, top_chunk_ids, memory_id)
            VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s, %s)
            """,
            [
                log_id,
                user_id,
                query_text,
                json.dumps(filters) if filters else None,
                top_k,
                result_count,
                top_chunk_ids or [],
                memory_id,
            ],
        )
    return log_id


def memory_stats(user_id: str) -> dict:
    """Return aggregate stats about the user's memory store."""
    with db_cursor() as cur:
        cur.execute("SELECT count(*) FROM memories WHERE user_id = %s", [user_id])
        total = cur.fetchone()[0]

        cur.execute(
            "SELECT memory_type, count(*) FROM memories WHERE user_id = %s GROUP BY memory_type",
            [user_id],
        )
        by_type = {row[0]: row[1] for row in cur.fetchall()}

        cur.execute(
            "SELECT count(*) FROM memories WHERE user_id = %s AND pinned = true",
            [user_id],
        )
        pinned = cur.fetchone()[0]

        cur.execute(
            "SELECT count(*) FROM search_log WHERE user_id = %s",
            [user_id],
        )
        search_count = cur.fetchone()[0]

    return {
        "total_memories": total,
        "by_type": by_type,
        "pinned_count": pinned,
        "total_searches_logged": search_count,
    }
