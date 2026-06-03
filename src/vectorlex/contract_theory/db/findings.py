"""Theory finding CRUD against contract_theory.theory_findings."""

from __future__ import annotations

import logging
import uuid

from ...core.db.connection import db_cursor, db_transaction
from ..models.theory import TheoryFinding

logger = logging.getLogger(__name__)


def insert_theory_findings(
    document_id: str,
    user_id: str,
    findings: list[TheoryFinding],
) -> list[TheoryFinding]:
    if not findings:
        return findings

    with db_transaction() as cur:
        for f in findings:
            if not f.id:
                f.id = str(uuid.uuid4())
            cur.execute(
                """
                INSERT INTO contract_theory.theory_findings (
                    id, document_id, user_id, framework, finding_type,
                    severity, summary, rationale, source_clause_ids,
                    affected_party_id
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    f.id,
                    document_id,
                    user_id,
                    f.framework,
                    f.finding_type,
                    f.severity,
                    f.summary,
                    f.rationale,
                    f.source_clause_ids,
                    f.affected_party_id,
                ],
            )

    logger.info(f"Inserted {len(findings)} theory findings for document {document_id}")
    return findings


def delete_findings_for_document(document_id: str) -> int:
    with db_cursor() as cur:
        cur.execute(
            "DELETE FROM contract_theory.theory_findings WHERE document_id = %s",
            [document_id],
        )
        return cur.rowcount


def get_findings_for_document(
    document_id: str,
    framework: str | None = None,
    min_severity: str | None = None,
) -> list[dict]:
    """Get findings for a document, optionally filtered by framework or severity.

    min_severity uses the order: low < medium < high < critical.
    """
    severity_order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    min_rank = severity_order.get(min_severity, 0) if min_severity else 0

    conditions = ["document_id = %s"]
    params: list = [document_id]
    if framework:
        conditions.append("framework = %s")
        params.append(framework)

    where = " AND ".join(conditions)

    with db_cursor() as cur:
        cur.execute(
            f"""
            SELECT id, document_id, user_id, framework, finding_type,
                   severity, summary, rationale, source_clause_ids,
                   affected_party_id, created_at
            FROM contract_theory.theory_findings
            WHERE {where}
            ORDER BY created_at DESC
            """,
            params,
        )
        rows = cur.fetchall()

    findings = []
    for r in rows:
        sev = r[5]
        if severity_order.get(sev, 0) < min_rank:
            continue
        findings.append(
            {
                "id": str(r[0]),
                "document_id": str(r[1]),
                "user_id": str(r[2]),
                "framework": r[3],
                "finding_type": r[4],
                "severity": sev,
                "summary": r[6],
                "rationale": r[7],
                "source_clause_ids": [str(x) for x in r[8]] if r[8] else [],
                "affected_party_id": str(r[9]) if r[9] else None,
                "created_at": r[10].isoformat() if r[10] else None,
            }
        )
    return findings
