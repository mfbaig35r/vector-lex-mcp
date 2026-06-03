"""Party CRUD against contract_theory.parties."""

from __future__ import annotations

import logging
import uuid

from ...core.db.connection import db_cursor, db_transaction
from ..models.parties import Party

logger = logging.getLogger(__name__)


def insert_parties(document_id: str, user_id: str, parties: list[Party]) -> list[Party]:
    """Insert parties for a document. Mutates each Party.id to the assigned UUID
    and returns the same list. Skips duplicates on (document_id, canonical_name).
    """
    if not parties:
        return parties

    with db_transaction() as cur:
        for party in parties:
            if not party.id:
                party.id = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO contract_theory.parties (
                    id, document_id, user_id, canonical_name, role,
                    surface_forms, is_counterparty
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id, canonical_name) DO UPDATE
                  SET surface_forms = EXCLUDED.surface_forms,
                      role = EXCLUDED.role,
                      is_counterparty = EXCLUDED.is_counterparty
                RETURNING id
                """,
                [
                    party.id,
                    document_id,
                    user_id,
                    party.canonical_name,
                    party.role,
                    party.surface_forms,
                    party.is_counterparty,
                ],
            )
            row = cur.fetchone()
            if row:
                party.id = str(row[0])

    logger.info(f"Inserted/updated {len(parties)} parties for document {document_id}")
    return parties


def get_parties_for_document(document_id: str) -> list[dict]:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, user_id, canonical_name, role,
                   surface_forms, is_counterparty, created_at
            FROM contract_theory.parties
            WHERE document_id = %s
            ORDER BY canonical_name
            """,
            [document_id],
        )
        rows = cur.fetchall()
        return [
            {
                "id": str(r[0]),
                "document_id": str(r[1]),
                "user_id": str(r[2]),
                "canonical_name": r[3],
                "role": r[4],
                "surface_forms": list(r[5]) if r[5] else [],
                "is_counterparty": r[6],
                "created_at": r[7].isoformat() if r[7] else None,
            }
            for r in rows
        ]


def get_party(party_id: str) -> dict | None:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, user_id, canonical_name, role,
                   surface_forms, is_counterparty, created_at
            FROM contract_theory.parties
            WHERE id = %s
            """,
            [party_id],
        )
        r = cur.fetchone()
        if not r:
            return None
        return {
            "id": str(r[0]),
            "document_id": str(r[1]),
            "user_id": str(r[2]),
            "canonical_name": r[3],
            "role": r[4],
            "surface_forms": list(r[5]) if r[5] else [],
            "is_counterparty": r[6],
            "created_at": r[7].isoformat() if r[7] else None,
        }


def delete_parties_for_document(document_id: str) -> int:
    with db_cursor() as cur:
        cur.execute(
            "DELETE FROM contract_theory.parties WHERE document_id = %s",
            [document_id],
        )
        return cur.rowcount
