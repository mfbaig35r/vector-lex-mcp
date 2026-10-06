"""Contract theory finding extraction.

Applies five theoretical frameworks (incentive_alignment, moral_hazard,
adverse_selection, principal_agent, risk_transfer) to a contract that has
already been segmented, party-resolved, attributed, and profiled.

Design:
  - Single LLM call. The full attribution + profile context is small enough
    to send in one shot for a typical commercial contract.
  - Strict validation: every returned finding MUST have non-empty
    source_clause_ids referencing real clause_ids. Findings that fail this
    gate are dropped with a warning. This enforces the "no bare opinions"
    rule that the validation layer also checks.
  - Clause text is clamped to 400 chars per clause in the LLM payload to
    control input tokens. The classification, attribution, and rationale
    fields already carry the semantic signal the LLM needs.
"""

from __future__ import annotations

import json
import logging
import uuid

from ...core.config import settings as core_settings
from ...core.llm.client import get_client
from ...core.llm.json_repair import safe_parse
from ..models.attribution import ClauseAttribution
from ..models.clauses import Clause
from ..models.parties import Party
from ..models.scoring import ContractProfile
from ..models.theory import TheoryFinding
from ..prompts import THEORY_FINDINGS_PROMPT

logger = logging.getLogger(__name__)

_VALID_FRAMEWORKS = frozenset(
    {
        "incentive_alignment",
        "moral_hazard",
        "adverse_selection",
        "principal_agent",
        "risk_transfer",
    }
)
_VALID_SEVERITY = ("low", "medium", "high", "critical")
_CLAUSE_TEXT_LIMIT = 400


def extract_theory_findings(
    document_id: str,
    profile: ContractProfile,
    clauses: list[Clause],
    parties: list[Party],
    attributions: list[ClauseAttribution],
    document_intent: str = "primary_contract",
) -> list[TheoryFinding]:
    """Single LLM call. Returns at most ~12 TheoryFinding records. Each finding
    has non-empty source_clause_ids and a valid framework/severity.

    document_intent constrains which frameworks are in scope:
      primary_contract   all frameworks apply
      modification       findings must address what THIS document changes;
                         adverse_selection out of scope
      scoped_engagement  findings focus on this scope only
    """
    if not clauses or not attributions:
        return []

    payload = _build_payload(profile, clauses, parties, attributions, document_intent)
    valid_clause_ids = {c.id for c in clauses if c.id}
    valid_party_ids = {p.id for p in parties if p.id}

    try:
        raw_findings = _call_llm(payload)
    except Exception as exc:
        logger.warning("Theory findings extraction failed: %s", exc)
        return []

    out: list[TheoryFinding] = []
    for r in raw_findings:
        f = _build_finding(document_id, r, valid_clause_ids, valid_party_ids)
        if f is not None:
            out.append(f)

    logger.info(
        "extracted %d theory findings for %s (out of %d returned by LLM)",
        len(out),
        document_id,
        len(raw_findings),
    )
    return out


def _build_payload(
    profile: ContractProfile,
    clauses: list[Clause],
    parties: list[Party],
    attributions: list[ClauseAttribution],
    document_intent: str,
) -> dict:
    attr_by_clause = {a.clause_id: a for a in attributions if a.clause_id}
    return {
        "document_intent": document_intent,
        "parties": [
            {
                "party_id": p.id,
                "canonical_name": p.canonical_name,
                "role": p.role,
            }
            for p in parties
            if p.id
        ],
        "profile": {
            "overall_balance_score": profile.overall_balance_score,
            "balance_confidence": profile.balance_confidence,
            "party_analysis": [pa.model_dump() for pa in profile.party_analysis],
        },
        "clauses": [
            _clause_payload(c, attr_by_clause.get(c.id))  # type: ignore[arg-type]
            for c in clauses
            if c.id
        ],
    }


def _clause_payload(clause: Clause, attribution: ClauseAttribution | None) -> dict:
    text = (clause.text or "")[:_CLAUSE_TEXT_LIMIT]
    base = {
        "clause_id": clause.id,
        "clause_index": clause.clause_index,
        "heading": clause.heading,
        "clause_type_canonical": clause.clause_type_canonical,
        "enforceability": clause.enforceability,
        "text_excerpt": text,
    }
    if attribution:
        base.update(
            {
                "favored_party_id": attribution.favored_party_id,
                "favorability_delta": attribution.favorability_delta,
                "obligated_party_id": attribution.obligated_party_id,
                "risk_bearer_party_id": attribution.risk_bearer_party_id,
                "attribution_rationale": attribution.rationale,
            }
        )
        # text_excerpt is clamped, so a mirror-image obligation stated later
        # in the clause can be cut off (Annie's [33]). Carry the attribution
        # stage's verdict instead.
        if attribution.confirmed_mutual:
            base["reciprocal"] = True
    return base


def _call_llm(payload: dict) -> list[dict]:
    client = get_client()
    response = client.chat.completions.create(
        model=core_settings.openai_model,
        messages=[
            {"role": "system", "content": THEORY_FINDINGS_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
        response_format={"type": "json_object"},
        max_tokens=core_settings.max_tokens,
        temperature=0,
    )
    raw = response.choices[0].message.content or "{}"
    parsed = safe_parse(raw)
    findings = parsed.get("findings")
    if not isinstance(findings, list):
        logger.warning(
            "Theory findings response missing 'findings' array; keys=%s",
            list(parsed.keys()),
        )
        return []
    return findings


def _build_finding(
    document_id: str,
    raw: dict,
    valid_clause_ids: set[str | None],
    valid_party_ids: set[str | None],
) -> TheoryFinding | None:
    framework = (raw.get("framework") or "").strip().lower()
    if framework not in _VALID_FRAMEWORKS:
        logger.debug("dropping finding with unknown framework=%r", framework)
        return None

    finding_type = (raw.get("finding_type") or "").strip()
    if not finding_type:
        logger.debug("dropping finding with empty finding_type")
        return None

    summary = (raw.get("summary") or "").strip()
    if not summary:
        logger.debug("dropping finding with empty summary")
        return None

    severity = (raw.get("severity") or "medium").strip().lower()
    if severity not in _VALID_SEVERITY:
        severity = "medium"

    source_ids = raw.get("source_clause_ids") or []
    if not isinstance(source_ids, list):
        return None
    cleaned_source_ids = [s for s in source_ids if isinstance(s, str) and s in valid_clause_ids]
    if not cleaned_source_ids:
        # The strict "no bare opinions" gate. A finding without sourced clauses
        # is exactly the kind of LLM-opinion-in-math-clothing we want to keep
        # out of the system.
        logger.debug(
            "dropping finding %r/%r with no valid source_clause_ids",
            framework,
            finding_type,
        )
        return None

    affected = raw.get("affected_party_id")
    if affected is not None and affected not in valid_party_ids:
        affected = None

    rationale = raw.get("rationale")
    if isinstance(rationale, str):
        rationale = rationale.strip() or None
    else:
        rationale = None

    return TheoryFinding(
        id=str(uuid.uuid4()),
        document_id=document_id,
        framework=framework,
        finding_type=finding_type,
        severity=severity,
        summary=summary,
        rationale=rationale,
        source_clause_ids=cleaned_source_ids,
        affected_party_id=affected,
    )
