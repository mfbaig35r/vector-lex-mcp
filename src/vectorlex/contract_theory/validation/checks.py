"""Contract-theory pipeline validation gates.

Three coverage measures, each in [0, 1]:

  attribution_coverage         fraction of clauses with at least one attribution
  party_normalization_coverage fraction of parties that have a canonical name
                               and at least one surface_form recorded
  scoring_evidence_coverage    fraction of theory_findings whose source_clause_ids
                               is non-empty

The aggregate report passes when every coverage is at or above the matching
threshold in ContractTheorySettings.
"""

from __future__ import annotations

import logging

from ..config import contract_theory_settings
from ..models.attribution import ClauseAttribution
from ..models.clauses import Clause
from ..models.parties import Party
from ..models.theory import TheoryFinding
from ..models.validation import ContractValidationReport

logger = logging.getLogger(__name__)


def validate_attribution_coverage(
    clauses: list[Clause],
    attributions: list[ClauseAttribution],
) -> tuple[float, list[str]]:
    """Fraction of clauses with at least one attribution. Returns (coverage,
    missing_clause_ids).
    """
    if not clauses:
        return 1.0, []

    attributed_clause_ids = {a.clause_id for a in attributions if a.clause_id}
    missing: list[str] = []
    for c in clauses:
        if not c.id:
            continue
        if c.id not in attributed_clause_ids:
            missing.append(c.id)

    coverage = 1.0 - (len(missing) / len(clauses))
    return coverage, missing


def validate_party_normalization(parties: list[Party]) -> tuple[float, list[str]]:
    """Fraction of parties with a non-empty canonical_name and at least one
    surface_form. Returns (coverage, warnings).
    """
    if not parties:
        return 0.0, ["no parties resolved for document"]

    warnings: list[str] = []
    ok = 0
    for p in parties:
        if not p.canonical_name or not p.canonical_name.strip():
            warnings.append(f"party {p.id} has empty canonical_name")
            continue
        if not p.surface_forms:
            warnings.append(
                f"party {p.canonical_name} has no surface_forms; "
                "attribution coverage will be degraded"
            )
            continue
        ok += 1

    coverage = ok / len(parties)
    return coverage, warnings


def validate_scoring_evidence(
    findings: list[TheoryFinding],
) -> tuple[float, list[str]]:
    """Fraction of findings with non-empty source_clause_ids. Returns (coverage,
    warnings). Every score should decompose into clause-level evidence; an empty
    list is a bare opinion and is flagged.
    """
    if not findings:
        return 1.0, []

    warnings: list[str] = []
    ok = 0
    for f in findings:
        if f.source_clause_ids:
            ok += 1
        else:
            warnings.append(
                f"finding '{f.summary[:60]}' ({f.framework}/{f.finding_type}) "
                "has no source_clause_ids"
            )

    coverage = ok / len(findings)
    return coverage, warnings


def build_contract_validation_report(
    clauses: list[Clause],
    attributions: list[ClauseAttribution],
    parties: list[Party],
    findings: list[TheoryFinding],
) -> ContractValidationReport:
    """Run all three gates and assemble a single report. passed is True only if
    every coverage meets its configured threshold.
    """
    attr_cov, missing = validate_attribution_coverage(clauses, attributions)
    party_cov, party_warnings = validate_party_normalization(parties)
    score_cov, score_warnings = validate_scoring_evidence(findings)

    warnings: list[str] = []
    warnings.extend(party_warnings)
    warnings.extend(score_warnings)

    s = contract_theory_settings
    attr_ok = attr_cov >= s.attribution_coverage_threshold
    party_ok = party_cov >= s.party_normalization_threshold
    score_ok = score_cov >= s.scoring_evidence_threshold

    if not attr_ok:
        warnings.append(
            f"attribution coverage {attr_cov:.1%} below threshold "
            f"{s.attribution_coverage_threshold:.0%}"
        )
    if not party_ok:
        warnings.append(
            f"party normalization {party_cov:.1%} below threshold "
            f"{s.party_normalization_threshold:.0%}"
        )
    if not score_ok:
        warnings.append(
            f"scoring evidence {score_cov:.1%} below threshold "
            f"{s.scoring_evidence_threshold:.0%}"
        )

    return ContractValidationReport(
        attribution_coverage=attr_cov,
        party_normalization_coverage=party_cov,
        scoring_evidence_coverage=score_cov,
        missing_clause_ids=missing,
        warnings=warnings,
        passed=attr_ok and party_ok and score_ok,
    )
