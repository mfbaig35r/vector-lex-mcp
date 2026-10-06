"""MCP tool registrations for contract-theory analysis.

These tools are mounted onto the main vectorlex FastMCP instance via
register_contract_theory_tools(mcp) in mcp/server.py, gated by
contract_theory_settings.contract_theory_enabled.
"""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from ..db.attributions import get_attributions_for_document
from ..db.clauses import get_clauses_for_document
from ..db.executive import get_executive_findings
from ..db.findings import get_findings_for_document
from ..db.parties import get_parties_for_document
from ..db.profiles import get_latest_profile_validation, get_profile
from ..pipeline.orchestrator import analyze_contract as _analyze_contract


def register_contract_theory_tools(mcp: FastMCP) -> None:
    """Mount contract-theory tools onto the given FastMCP instance."""

    @mcp.tool()
    def analyze_contract(document_id: str) -> dict:
        """Run the full contract-theory analysis on an already-ingested document.

        Stages: segment (clause tree + classification) -> resolve parties ->
        attribute clauses (beneficiary, obligated, risk_bearer, favored) ->
        compute profile (per-party favorability, risk_exposure, leverage) ->
        extract theory findings (moral hazard, incentive alignment, etc.) ->
        executive findings (headline + working / push-back bullets) ->
        validate coverage gates.

        Idempotent: deletes prior contract_theory data for this document
        before re-running. Persists clauses, parties, attributions, profile,
        and findings to Supabase.

        Cost: roughly $5-15 in OpenAI calls per contract depending on length.
        Takes 3-8 minutes for a typical commercial contract.

        Args:
            document_id: UUID of the document to analyze.

        Returns:
            Summary with profile_id, balance_score, counts per stage, and
            validation_passed flag.
        """
        return _analyze_contract(document_id)

    @mcp.tool()
    def get_contract_profile(document_id: str) -> dict | None:
        """Fetch the persisted ContractProfile for a document.

        Returns overall_balance_score plus per-party analysis
        (favorability, risk_exposure, obligation_count, right_count,
        leverage_score), the latest validation, and executive_findings: a
        buyer-facing headline with "working" and "push_back" bullets, each
        citing source_clause_ids (null if not yet generated). Returns null if
        analyze_contract has not been run on this document.
        """
        profile = get_profile(document_id)
        if not profile:
            return None
        validation = get_latest_profile_validation(profile["id"])
        return {
            "profile": profile,
            "latest_validation": validation,
            "executive_findings": get_executive_findings(document_id),
        }

    @mcp.tool()
    def get_contract_clauses(
        document_id: str,
        canonical_type: str | None = None,
        include_unclassified: bool = True,
    ) -> list[dict]:
        """Fetch clauses for an analyzed contract.

        Each clause includes heading, text, canonical type, enforceability,
        page and char offsets, and parent_clause_id for hierarchy.

        Args:
            document_id: UUID of the document.
            canonical_type: If set, only return clauses with this canonical
                type (e.g., "indemnification", "termination_for_cause").
            include_unclassified: If False, drop clauses with
                clause_type_canonical = null.
        """
        rows = get_clauses_for_document(document_id)
        if canonical_type:
            rows = [r for r in rows if r.get("clause_type_canonical") == canonical_type]
        if not include_unclassified:
            rows = [r for r in rows if r.get("clause_type_canonical")]
        return rows

    @mcp.tool()
    def get_contract_parties(document_id: str) -> list[dict]:
        """Fetch the resolved parties for a contract.

        Each party has canonical_name, role, surface_forms (every way the
        contract refers to them), and is_counterparty.
        """
        return get_parties_for_document(document_id)

    @mcp.tool()
    def get_theory_findings(
        document_id: str,
        framework: str | None = None,
        min_severity: str | None = None,
    ) -> list[dict]:
        """Fetch theory findings produced by analyze_contract.

        Each finding includes framework, finding_type, severity, summary,
        rationale, affected_party_id, and source_clause_ids that ground
        the finding in specific contract text.

        Args:
            document_id: UUID of the document.
            framework: Optional filter. One of "incentive_alignment",
                "moral_hazard", "adverse_selection", "principal_agent",
                "risk_transfer".
            min_severity: Optional. One of "low", "medium", "high", "critical".
                Findings below this severity are excluded.
        """
        return get_findings_for_document(
            document_id=document_id,
            framework=framework,
            min_severity=min_severity,
        )

    @mcp.tool()
    def find_asymmetric_clauses(
        document_id: str,
        favorability_threshold: float = 0.6,
    ) -> list[dict]:
        """Return clauses where one party is strongly favored.

        Useful for surfacing the most consequential asymmetries in a
        contract without scrolling the full clause list.

        Args:
            document_id: UUID of the document.
            favorability_threshold: Minimum favorability_delta. Defaults to
                0.6 ("clearly favorable" by the attribution scale).

        Returns:
            List of records, each combining the clause and its attribution:
              {clause: {...}, attribution: {...}, favored_party_id, delta}
        """
        attributions = get_attributions_for_document(document_id)
        clauses = {c["id"]: c for c in get_clauses_for_document(document_id)}
        parties = {p["id"]: p for p in get_parties_for_document(document_id)}

        out: list[dict[str, Any]] = []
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
