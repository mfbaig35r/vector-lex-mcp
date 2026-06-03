"""Attribution CRUD against contract_theory.attributions."""

from __future__ import annotations

import logging
import uuid

from ...core.db.connection import db_cursor, db_transaction
from ..models.attribution import ClauseAttribution

logger = logging.getLogger(__name__)


def insert_attributions(attributions: list[ClauseAttribution]) -> list[ClauseAttribution]:
    if not attributions:
        return attributions

    with db_transaction() as cur:
        for a in attributions:
            if not a.id:
                a.id = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO contract_theory.attributions (
                    id, clause_id, beneficiary_party_id, obligated_party_id,
                    risk_bearer_party_id, favored_party_id, favorability_delta,
                    rationale, source_span_start, source_span_end
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    a.id,
                    a.clause_id,
                    a.beneficiary_party_id,
                    a.obligated_party_id,
                    a.risk_bearer_party_id,
                    a.favored_party_id,
                    a.favorability_delta,
                    a.rationale,
                    a.source_span_start,
                    a.source_span_end,
                ],
            )

    logger.info(f"Inserted {len(attributions)} attributions")
    return attributions


def get_attributions_for_clause(clause_id: str) -> list[dict]:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, clause_id, beneficiary_party_id, obligated_party_id,
                   risk_bearer_party_id, favored_party_id, favorability_delta,
                   rationale, source_span_start, source_span_end, created_at
            FROM contract_theory.attributions
            WHERE clause_id = %s
            ORDER BY created_at
            """,
            [clause_id],
        )
        return [_row_to_attribution_dict(r) for r in cur.fetchall()]


def get_attributions_for_document(document_id: str) -> list[dict]:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT a.id, a.clause_id, a.beneficiary_party_id, a.obligated_party_id,
                   a.risk_bearer_party_id, a.favored_party_id, a.favorability_delta,
                   a.rationale, a.source_span_start, a.source_span_end, a.created_at
            FROM contract_theory.attributions a
            JOIN contract_theory.clauses c ON c.id = a.clause_id
            WHERE c.document_id = %s
            ORDER BY c.clause_index
            """,
            [document_id],
        )
        return [_row_to_attribution_dict(r) for r in cur.fetchall()]


def count_attributed_clauses(document_id: str) -> int:
    """Count distinct clauses with at least one attribution."""
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(DISTINCT a.clause_id)
            FROM contract_theory.attributions a
            JOIN contract_theory.clauses c ON c.id = a.clause_id
            WHERE c.document_id = %s
            """,
            [document_id],
        )
        row = cur.fetchone()
        return row[0] if row else 0


def _row_to_attribution_dict(r: tuple) -> dict:
    return {
        "id": str(r[0]),
        "clause_id": str(r[1]),
        "beneficiary_party_id": str(r[2]) if r[2] else None,
        "obligated_party_id": str(r[3]) if r[3] else None,
        "risk_bearer_party_id": str(r[4]) if r[4] else None,
        "favored_party_id": str(r[5]) if r[5] else None,
        "favorability_delta": r[6],
        "rationale": r[7],
        "source_span_start": r[8],
        "source_span_end": r[9],
        "created_at": r[10].isoformat() if r[10] else None,
    }
