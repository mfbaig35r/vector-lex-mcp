"""Executive findings CRUD against contract_theory.executive_findings."""

from __future__ import annotations

import json
import logging
import uuid

from ...core.db.connection import db_cursor
from ..models.executive import ExecutiveFindings

logger = logging.getLogger(__name__)


def upsert_executive_findings(user_id: str, ef: ExecutiveFindings) -> str:
    """Insert or replace the executive findings for a profile. Returns the id."""
    if not ef.profile_id:
        raise ValueError("ExecutiveFindings.profile_id is required to persist")
    if not ef.id:
        ef.id = str(uuid.uuid4())

    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO contract_theory.executive_findings (
                id, profile_id, document_id, user_id, headline, headline_source,
                working, push_back, key_facts, model
            ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s)
            ON CONFLICT (profile_id) DO UPDATE
              SET headline = EXCLUDED.headline,
                  headline_source = EXCLUDED.headline_source,
                  working = EXCLUDED.working,
                  push_back = EXCLUDED.push_back,
                  key_facts = EXCLUDED.key_facts,
                  model = EXCLUDED.model,
                  created_at = NOW()
            RETURNING id
            """,
            [
                ef.id,
                ef.profile_id,
                ef.document_id,
                user_id,
                ef.headline,
                ef.headline_source,
                json.dumps([b.model_dump() for b in ef.working]),
                json.dumps([b.model_dump() for b in ef.push_back]),
                json.dumps(ef.key_facts),
                ef.model,
            ],
        )
        row = cur.fetchone()
        if row:
            ef.id = str(row[0])

    logger.info(f"Upserted executive findings {ef.id} for document {ef.document_id}")
    return ef.id


def delete_executive_findings_for_document(document_id: str) -> int:
    with db_cursor() as cur:
        cur.execute(
            "DELETE FROM contract_theory.executive_findings WHERE document_id = %s",
            [document_id],
        )
        return cur.rowcount


def get_executive_findings(document_id: str) -> dict | None:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, profile_id, document_id, headline, headline_source,
                   working, push_back, key_facts, model, created_at
            FROM contract_theory.executive_findings
            WHERE document_id = %s
            """,
            [document_id],
        )
        r = cur.fetchone()
        if not r:
            return None
        return {
            "id": str(r[0]),
            "profile_id": str(r[1]),
            "document_id": str(r[2]),
            "headline": r[3],
            "headline_source": r[4],
            "working": r[5] or [],
            "push_back": r[6] or [],
            "key_facts": r[7] or {},
            "model": r[8],
            "created_at": r[9].isoformat() if r[9] else None,
        }
