"""Contract-theory pipeline orchestrator.

End-to-end entrypoint that runs every stage of the contract-theory analysis
against an already-ingested document and persists results to Supabase.

Stages (each with an on_progress emission):
  1. load         load the document, verify it has full_text
  2. reset        delete any prior contract_theory data for this document so
                  the run is idempotent
  3. segment      structure_contract + walk + classify; insert clauses
  4. parties      resolve canonical parties + surface forms; insert parties
  5. attribute    per-clause attribution; insert attributions
  6. profile      aggregate scoring; upsert profile
  7. findings     theory finding extraction; insert findings
  8. executive    buyer-facing headline + working / push-back bullets;
                  upsert executive_findings
  9. validate     compute coverage gates; insert profile_validation

Returns a summary dict on success, an error dict on failure.

This orchestrator is the entry point that adapters (MCP tool, FastAPI route)
should call. It is feature-flag gated by contract_theory_settings.contract_theory_enabled
on the caller side, not here, so tests and scripts can run it unconditionally.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from ...core.db.documents import get_document
from ..config import contract_theory_settings, derive_document_intent
from ..db.attributions import insert_attributions
from ..db.clauses import delete_clauses_for_document, insert_clauses
from ..db.executive import delete_executive_findings_for_document, upsert_executive_findings
from ..db.findings import delete_findings_for_document, insert_theory_findings
from ..db.parties import delete_parties_for_document, insert_parties
from ..db.profiles import insert_profile_validation, upsert_profile
from ..validation.checks import build_contract_validation_report
from .attribution import attribute_clauses
from .executive import extract_executive_findings
from .parties import resolve_parties
from .scoring import compute_contract_profile
from .segmentation import segment_contract
from .theory import extract_theory_findings

logger = logging.getLogger(__name__)


def analyze_contract(
    document_id: str,
    on_progress: Callable[[str, dict], None] | None = None,
) -> dict:
    """Run the full contract-theory analysis on a document and persist results.

    Returns a summary dict:
      {
        "document_id": str,
        "profile_id": str,
        "balance_score": float,
        "clause_count": int,
        "party_count": int,
        "attribution_count": int,
        "finding_count": int,
        "executive_headline_source": "generated" | "fallback" | None,
        "validation_passed": bool,
        "status": "succeeded",
        "duration_seconds": float,
      }

    On failure returns {"document_id", "status": "failed", "stage": <str>,
    "error": <str>, "duration_seconds": float}.
    """

    def _emit(stage: str, data: dict | None = None) -> None:
        if on_progress:
            on_progress(stage, data or {})

    t_start = time.monotonic()

    # --- 1. load ---
    _emit("load", {"document_id": document_id})
    doc = get_document(document_id)
    if not doc:
        return _failure("load", "Document not found", document_id, t_start)

    user_id = doc.get("user_id")
    if not user_id:
        return _failure("load", "Document has no user_id", document_id, t_start)

    full_text = doc.get("full_text") or ""
    if not full_text.strip():
        return _failure("load", "Document has empty full_text", document_id, t_start)

    document_type = doc.get("document_type") or "unknown"
    if document_type.lower() == "unknown":
        logger.warning("Document %s has document_type=unknown; running anyway", document_id)
    document_intent = derive_document_intent(document_type)
    logger.info(
        "document_type=%s -> document_intent=%s",
        document_type,
        document_intent,
    )

    # --- 2. reset (idempotency) ---
    _emit("reset", {"document_id": document_id})
    # Executive findings cite clause ids, and clauses are re-created with new
    # ids below, so a stale row must not survive a re-run.
    delete_executive_findings_for_document(document_id)
    deleted_findings = delete_findings_for_document(document_id)
    deleted_parties = delete_parties_for_document(document_id)
    deleted_clauses = delete_clauses_for_document(document_id)
    logger.info(
        "reset prior contract_theory data: clauses=%d, parties=%d, findings=%d",
        deleted_clauses,
        deleted_parties,
        deleted_findings,
    )

    # --- 3. segment ---
    _emit("segment", {"document_id": document_id})
    t = time.monotonic()
    try:
        tree = segment_contract(document_id)
    except Exception as exc:
        logger.exception("segmentation failed")
        return _failure("segment", str(exc), document_id, t_start)

    clauses = tree.clauses
    if not clauses:
        return _failure("segment", "no clauses extracted", document_id, t_start)

    insert_clauses(document_id, user_id, clauses)
    _emit(
        "segment_done",
        {"clauses": len(clauses), "duration": round(time.monotonic() - t, 2)},
    )

    # --- 4. parties ---
    _emit("parties", {"document_id": document_id})
    t = time.monotonic()
    try:
        party_resolution = resolve_parties(
            document_id=document_id,
            clauses=clauses,
            full_text=full_text,
        )
    except Exception as exc:
        logger.exception("party resolution failed")
        return _failure("parties", str(exc), document_id, t_start)

    parties = party_resolution.parties
    if not parties:
        return _failure(
            "parties",
            "no parties resolved; attribution cannot proceed",
            document_id,
            t_start,
        )

    insert_parties(document_id, user_id, parties)
    _emit(
        "parties_done",
        {
            "parties": len(parties),
            "canonical_names": [p.canonical_name for p in parties],
            "duration": round(time.monotonic() - t, 2),
        },
    )

    # --- 5. attribute ---
    _emit("attribute", {"document_id": document_id})
    t = time.monotonic()
    try:
        attributions = attribute_clauses(clauses, parties)
    except Exception as exc:
        logger.exception("attribution failed")
        return _failure("attribute", str(exc), document_id, t_start)

    if attributions:
        insert_attributions(attributions)
    _emit(
        "attribute_done",
        {
            "attributions": len(attributions),
            "with_favored_party": sum(1 for a in attributions if a.favored_party_id),
            "duration": round(time.monotonic() - t, 2),
        },
    )

    # --- 6. profile ---
    _emit("profile", {"document_id": document_id})
    t = time.monotonic()
    try:
        profile = compute_contract_profile(
            document_id=document_id,
            clauses=clauses,
            parties=parties,
            attributions=attributions,
            benchmark_corpus=contract_theory_settings.benchmark_corpus,
            document_intent=document_intent,
        )
        profile_id = upsert_profile(user_id, profile)
    except Exception as exc:
        logger.exception("profile scoring failed")
        return _failure("profile", str(exc), document_id, t_start)

    _emit(
        "profile_done",
        {
            "profile_id": profile_id,
            "balance_score": profile.overall_balance_score,
            "balance_confidence": profile.balance_confidence,
            "document_intent": profile.document_intent,
            "duration": round(time.monotonic() - t, 2),
        },
    )

    # --- 7. findings ---
    _emit("findings", {"document_id": document_id})
    t = time.monotonic()
    try:
        findings = extract_theory_findings(
            document_id=document_id,
            profile=profile,
            clauses=clauses,
            parties=parties,
            attributions=attributions,
            document_intent=document_intent,
        )
    except Exception:
        logger.exception("theory findings extraction failed; continuing without findings")
        findings = []

    if findings:
        insert_theory_findings(document_id, user_id, findings)
    _emit(
        "findings_done",
        {
            "findings": len(findings),
            "by_framework": _count_by(findings, "framework"),
            "by_severity": _count_by(findings, "severity"),
            "duration": round(time.monotonic() - t, 2),
        },
    )

    # --- 8. executive ---
    _emit("executive", {"document_id": document_id})
    t = time.monotonic()
    try:
        executive = extract_executive_findings(
            document_id=document_id,
            profile=profile,
            clauses=clauses,
            parties=parties,
            attributions=attributions,
            findings=findings,
            document_intent=document_intent,
        )
        if executive:
            upsert_executive_findings(user_id, executive)
    except Exception:
        logger.exception("executive findings failed; continuing without them")
        executive = None

    _emit(
        "executive_done",
        {
            "headline_source": executive.headline_source if executive else None,
            "working": len(executive.working) if executive else 0,
            "push_back": len(executive.push_back) if executive else 0,
            "duration": round(time.monotonic() - t, 2),
        },
    )

    # --- 9. validate ---
    _emit("validate", {"document_id": document_id})
    val_report = build_contract_validation_report(
        clauses=clauses,
        attributions=attributions,
        parties=parties,
        findings=findings,
    )
    insert_profile_validation(profile_id, val_report)
    _emit(
        "validate_done",
        {
            "passed": val_report.passed,
            "attribution_coverage": val_report.attribution_coverage,
            "party_normalization_coverage": val_report.party_normalization_coverage,
            "scoring_evidence_coverage": val_report.scoring_evidence_coverage,
            "asymmetry_recognition_coverage": val_report.asymmetry_recognition_coverage,
            "warning_count": len(val_report.warnings),
        },
    )

    summary = {
        "document_id": document_id,
        "profile_id": profile_id,
        "balance_score": profile.overall_balance_score,
        "balance_confidence": profile.balance_confidence,
        "document_intent": profile.document_intent,
        "clause_count": len(clauses),
        "party_count": len(parties),
        "attribution_count": len(attributions),
        "finding_count": len(findings),
        "executive_headline_source": executive.headline_source if executive else None,
        "validation_passed": val_report.passed,
        "status": "succeeded",
        "duration_seconds": round(time.monotonic() - t_start, 2),
    }
    _emit("complete", summary)
    return summary


def _failure(stage: str, error: str, document_id: str, t_start: float) -> dict:
    logger.error("analyze_contract failed at stage=%s: %s", stage, error)
    return {
        "document_id": document_id,
        "status": "failed",
        "stage": stage,
        "error": error,
        "duration_seconds": round(time.monotonic() - t_start, 2),
    }


def _count_by(items: list, attr: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        key = getattr(item, attr, None)
        if key is None:
            continue
        out[str(key)] = out.get(str(key), 0) + 1
    return out
