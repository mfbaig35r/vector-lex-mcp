"""FastAPI routes for contract-theory analysis.

Mounted onto the main vectorlex app via include_router(router) in
api/app.py, gated by contract_theory_settings.contract_theory_enabled.

The analyze endpoint runs in a background task because a real analysis
takes 3-8 minutes. Clients poll the GET endpoints to see results land.
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from ...api.deps import verify_processor_secret
from ..db.attributions import get_attributions_for_document
from ..db.clauses import get_clauses_for_document
from ..db.executive import get_executive_findings
from ..db.findings import get_findings_for_document
from ..db.parties import get_parties_for_document
from ..db.profiles import get_latest_profile_validation, get_profile
from ..pipeline.orchestrator import analyze_contract

router = APIRouter(prefix="/contracts", tags=["contract-theory"])


@router.post("/{document_id}/analyze")
async def analyze(
    document_id: str,
    background_tasks: BackgroundTasks,
    _secret: str = Depends(verify_processor_secret),
):
    """Trigger contract-theory analysis on a document.

    Runs asynchronously in a background task. Takes 3-8 minutes and costs
    roughly $5-15 in OpenAI calls. Poll the other /contracts/{document_id}/*
    endpoints to see results land.
    """
    background_tasks.add_task(analyze_contract, document_id)
    return {"status": "analyzing", "document_id": document_id}


@router.get("/{document_id}/profile")
def get_profile_route(document_id: str) -> dict:
    """Get the persisted ContractProfile for a document. 404 if not yet analyzed."""
    profile = get_profile(document_id)
    if not profile:
        raise HTTPException(
            status_code=404, detail="Profile not found; has analyze_contract been run?"
        )
    validation = get_latest_profile_validation(profile["id"])
    return {
        "profile": profile,
        "latest_validation": validation,
        "executive_findings": get_executive_findings(document_id),
    }


@router.get("/{document_id}/clauses")
def get_clauses_route(
    document_id: str,
    canonical_type: str | None = None,
    include_unclassified: bool = True,
) -> list[dict]:
    rows = get_clauses_for_document(document_id)
    if canonical_type:
        rows = [r for r in rows if r.get("clause_type_canonical") == canonical_type]
    if not include_unclassified:
        rows = [r for r in rows if r.get("clause_type_canonical")]
    return rows


@router.get("/{document_id}/parties")
def get_parties_route(document_id: str) -> list[dict]:
    return get_parties_for_document(document_id)


@router.get("/{document_id}/findings")
def get_findings_route(
    document_id: str,
    framework: str | None = None,
    min_severity: str | None = None,
) -> list[dict]:
    return get_findings_for_document(
        document_id=document_id,
        framework=framework,
        min_severity=min_severity,
    )


@router.get("/{document_id}/asymmetric_clauses")
def get_asymmetric_clauses_route(
    document_id: str,
    favorability_threshold: float = 0.6,
) -> list[dict]:
    attributions = get_attributions_for_document(document_id)
    clauses = {c["id"]: c for c in get_clauses_for_document(document_id)}
    parties = {p["id"]: p for p in get_parties_for_document(document_id)}

    out: list[dict] = []
    for a in attributions:
        delta = a.get("favorability_delta") or 0.0
        if delta < favorability_threshold:
            continue
        clause = clauses.get(a["clause_id"])
        if not clause:
            continue
        favored = parties.get(a.get("favored_party_id")) if a.get("favored_party_id") else None
        out.append(
            {
                "clause": clause,
                "attribution": a,
                "favored_party_canonical_name": favored["canonical_name"] if favored else None,
                "favored_party_role": favored["role"] if favored else None,
                "favorability_delta": delta,
            }
        )
    out.sort(key=lambda r: r["favorability_delta"], reverse=True)
    return out
