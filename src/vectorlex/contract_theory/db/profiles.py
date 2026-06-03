"""Contract profile + profile_validation CRUD."""

from __future__ import annotations

import json
import logging
import uuid

from ...core.db.connection import db_cursor, db_transaction
from ..models.scoring import ContractProfile, PartyAnalysis
from ..models.validation import ContractValidationReport

logger = logging.getLogger(__name__)


def upsert_profile(user_id: str, profile: ContractProfile) -> str:
    """Insert or update the profile for a document. Returns profile_id."""
    if not profile.id:
        profile.id = str(uuid.uuid4())

    party_analysis_json = json.dumps([pa.model_dump() for pa in profile.party_analysis])

    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO contract_theory.profiles (
                id, document_id, user_id, overall_balance_score,
                balance_confidence, document_intent,
                party_analysis, scoring_method, benchmark_corpus
            ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
            ON CONFLICT (document_id) DO UPDATE
              SET overall_balance_score = EXCLUDED.overall_balance_score,
                  balance_confidence = EXCLUDED.balance_confidence,
                  document_intent = EXCLUDED.document_intent,
                  party_analysis = EXCLUDED.party_analysis,
                  scoring_method = EXCLUDED.scoring_method,
                  benchmark_corpus = EXCLUDED.benchmark_corpus,
                  computed_at = NOW()
            RETURNING id
            """,
            [
                profile.id,
                profile.document_id,
                user_id,
                profile.overall_balance_score,
                profile.balance_confidence,
                profile.document_intent,
                party_analysis_json,
                profile.scoring_method,
                profile.benchmark_corpus,
            ],
        )
        row = cur.fetchone()
        if row:
            profile.id = str(row[0])

    logger.info(f"Upserted profile {profile.id} for document {profile.document_id}")
    return profile.id


def get_profile(document_id: str) -> dict | None:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, document_id, user_id, overall_balance_score,
                   balance_confidence, document_intent,
                   party_analysis, scoring_method, benchmark_corpus, computed_at
            FROM contract_theory.profiles
            WHERE document_id = %s
            """,
            [document_id],
        )
        r = cur.fetchone()
        if not r:
            return None
        party_analysis_raw = r[6] if r[6] else []
        return {
            "id": str(r[0]),
            "document_id": str(r[1]),
            "user_id": str(r[2]),
            "overall_balance_score": r[3],
            "balance_confidence": r[4],
            "document_intent": r[5],
            "party_analysis": party_analysis_raw,
            "scoring_method": r[7],
            "benchmark_corpus": r[8],
            "computed_at": r[9].isoformat() if r[9] else None,
        }


def insert_profile_validation(
    profile_id: str,
    report: ContractValidationReport,
) -> str:
    val_id = str(uuid.uuid4())
    with db_cursor() as cur:
        cur.execute(
            """
            INSERT INTO contract_theory.profile_validations (
                id, profile_id, attribution_coverage, party_normalization_coverage,
                scoring_evidence_coverage, passed, warnings, missing_clause_ids
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                val_id,
                profile_id,
                report.attribution_coverage,
                report.party_normalization_coverage,
                report.scoring_evidence_coverage,
                report.passed,
                report.warnings,
                report.missing_clause_ids,
            ],
        )
    return val_id


def get_latest_profile_validation(profile_id: str) -> dict | None:
    with db_cursor() as cur:
        cur.execute(
            """
            SELECT id, profile_id, attribution_coverage, party_normalization_coverage,
                   scoring_evidence_coverage, passed, warnings, missing_clause_ids,
                   created_at
            FROM contract_theory.profile_validations
            WHERE profile_id = %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            [profile_id],
        )
        r = cur.fetchone()
        if not r:
            return None
        return {
            "id": str(r[0]),
            "profile_id": str(r[1]),
            "attribution_coverage": r[2],
            "party_normalization_coverage": r[3],
            "scoring_evidence_coverage": r[4],
            "passed": r[5],
            "warnings": list(r[6]) if r[6] else [],
            "missing_clause_ids": [str(x) for x in r[7]] if r[7] else [],
            "created_at": r[8].isoformat() if r[8] else None,
        }
