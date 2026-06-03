"""Risk transfer and incentive mechanism CRUD (directional edges)."""

from __future__ import annotations

import logging
import uuid

from ...core.db.connection import db_cursor, db_transaction
from ..models.attribution import IncentiveMechanism, RiskTransfer

logger = logging.getLogger(__name__)


def insert_risk_transfers(transfers: list[RiskTransfer]) -> list[RiskTransfer]:
    if not transfers:
        return transfers

    with db_transaction() as cur:
        for t in transfers:
            if not t.id:
                t.id = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO contract_theory.risk_transfers (
                    id, clause_id, from_party_id, to_party_id, risk_type,
                    condition_event, magnitude, cap_value, cap_currency
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    t.id,
                    t.clause_id,
                    t.from_party_id,
                    t.to_party_id,
                    t.risk_type,
                    t.condition_event,
                    t.magnitude,
                    t.cap_value,
                    t.cap_currency,
                ],
            )

    logger.info(f"Inserted {len(transfers)} risk transfers")
    return transfers


def insert_incentive_mechanisms(
    mechanisms: list[IncentiveMechanism],
) -> list[IncentiveMechanism]:
    if not mechanisms:
        return mechanisms

    with db_transaction() as cur:
        for m in mechanisms:
            if not m.id:
                m.id = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO contract_theory.incentive_mechanisms (
                    id, clause_id, target_party_id, behavior, mechanism_type,
                    measurability, enforceability, magnitude
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    m.id,
                    m.clause_id,
                    m.target_party_id,
                    m.behavior,
                    m.mechanism_type,
                    m.measurability,
                    m.enforceability,
                    m.magnitude,
                ],
            )

    logger.info(f"Inserted {len(mechanisms)} incentive mechanisms")
    return mechanisms


def get_risk_transfers_for_document(document_id: str) -> list[dict]:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT r.id, r.clause_id, r.from_party_id, r.to_party_id, r.risk_type,
                   r.condition_event, r.magnitude, r.cap_value, r.cap_currency,
                   r.created_at
            FROM contract_theory.risk_transfers r
            JOIN contract_theory.clauses c ON c.id = r.clause_id
            WHERE c.document_id = %s
            ORDER BY c.clause_index
            """,
            [document_id],
        )
        return [
            {
                "id": str(r[0]),
                "clause_id": str(r[1]),
                "from_party_id": str(r[2]) if r[2] else None,
                "to_party_id": str(r[3]) if r[3] else None,
                "risk_type": r[4],
                "condition_event": r[5],
                "magnitude": r[6],
                "cap_value": float(r[7]) if r[7] is not None else None,
                "cap_currency": r[8],
                "created_at": r[9].isoformat() if r[9] else None,
            }
            for r in cur.fetchall()
        ]


def get_incentives_for_document(document_id: str) -> list[dict]:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT i.id, i.clause_id, i.target_party_id, i.behavior, i.mechanism_type,
                   i.measurability, i.enforceability, i.magnitude, i.created_at
            FROM contract_theory.incentive_mechanisms i
            JOIN contract_theory.clauses c ON c.id = i.clause_id
            WHERE c.document_id = %s
            ORDER BY c.clause_index
            """,
            [document_id],
        )
        return [
            {
                "id": str(r[0]),
                "clause_id": str(r[1]),
                "target_party_id": str(r[2]) if r[2] else None,
                "behavior": r[3],
                "mechanism_type": r[4],
                "measurability": r[5],
                "enforceability": r[6],
                "magnitude": r[7],
                "created_at": r[8].isoformat() if r[8] else None,
            }
            for r in cur.fetchall()
        ]
