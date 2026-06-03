"""Contract comparison CRUD against contract_theory.comparisons."""

from __future__ import annotations

import json
import logging
import uuid

from ...core.db.connection import db_cursor
from ..models.comparison import ContractComparison

logger = logging.getLogger(__name__)


def _canonical_order(doc_a: str, doc_b: str) -> tuple[str, str]:
    """Order doc UUIDs so (a, b) and (b, a) hit the same row."""
    if doc_a <= doc_b:
        return doc_a, doc_b
    return doc_b, doc_a


def upsert_comparison(user_id: str, comparison: ContractComparison) -> str:
    if not comparison.id:
        comparison.id = str(uuid.uuid4())

    doc_a, doc_b = _canonical_order(comparison.doc_a, comparison.doc_b)
    deltas_json = json.dumps([d.model_dump() for d in comparison.clause_deltas])
    party_deltas_json = json.dumps(comparison.party_deltas)
    risk_movement_json = json.dumps(comparison.risk_movement)

    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO contract_theory.comparisons (
                id, user_id, doc_a, doc_b, clause_deltas, party_deltas,
                risk_movement, overall_favorability_shift
            ) VALUES (%s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s)
            ON CONFLICT (doc_a, doc_b) DO UPDATE
              SET clause_deltas = EXCLUDED.clause_deltas,
                  party_deltas = EXCLUDED.party_deltas,
                  risk_movement = EXCLUDED.risk_movement,
                  overall_favorability_shift = EXCLUDED.overall_favorability_shift,
                  computed_at = NOW()
            RETURNING id
            """,
            [
                comparison.id,
                user_id,
                doc_a,
                doc_b,
                deltas_json,
                party_deltas_json,
                risk_movement_json,
                comparison.overall_favorability_shift,
            ],
        )
        row = cur.fetchone()
        if row:
            comparison.id = str(row[0])

    logger.info(f"Upserted comparison {comparison.id} for ({doc_a}, {doc_b})")
    return comparison.id


def get_comparison(doc_a: str, doc_b: str) -> dict | None:
    ca, cb = _canonical_order(doc_a, doc_b)
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, user_id, doc_a, doc_b, clause_deltas, party_deltas,
                   risk_movement, overall_favorability_shift, computed_at
            FROM contract_theory.comparisons
            WHERE doc_a = %s AND doc_b = %s
            """,
            [ca, cb],
        )
        r = cur.fetchone()
        if not r:
            return None
        return {
            "id": str(r[0]),
            "user_id": str(r[1]),
            "doc_a": str(r[2]),
            "doc_b": str(r[3]),
            "clause_deltas": r[4] if r[4] else [],
            "party_deltas": r[5] if r[5] else {},
            "risk_movement": r[6] if r[6] else {},
            "overall_favorability_shift": r[7],
            "computed_at": r[8].isoformat() if r[8] else None,
        }


def list_comparisons_for_user(user_id: str, limit: int = 100) -> list[dict]:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, user_id, doc_a, doc_b, overall_favorability_shift, computed_at
            FROM contract_theory.comparisons
            WHERE user_id = %s
            ORDER BY computed_at DESC
            LIMIT %s
            """,
            [user_id, limit],
        )
        return [
            {
                "id": str(r[0]),
                "user_id": str(r[1]),
                "doc_a": str(r[2]),
                "doc_b": str(r[3]),
                "overall_favorability_shift": r[4],
                "computed_at": r[5].isoformat() if r[5] else None,
            }
            for r in cur.fetchall()
        ]
