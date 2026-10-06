"""Contract-theory pipeline validation gates.

Three coverage measures, each in [0, 1]:

  attribution_coverage         fraction of clauses with at least one attribution
  party_normalization_coverage fraction of parties that have a canonical name
                               and at least one surface_form recorded
  scoring_evidence_coverage    fraction of theory_findings whose source_clause_ids
                               is non-empty

The aggregate report passes when every coverage is at or above the matching
threshold in ContractTheorySettings.

A fourth measure warns but never fails the report:

  asymmetry_recognition_coverage  fraction of NEVER_NEUTRAL clauses that end
                                  attribution favoring a party or confirmed
                                  mutual by the re-check

Clauses whose second opinion favored a different party than the first pass
(direction_disputed) are also named in a warning, so a reviewer can read
them; they never fail the report.
"""

from __future__ import annotations

import logging

from ..config import NEVER_NEUTRAL_CLAUSE_TYPES, contract_theory_settings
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


def validate_asymmetry_recognition(
    clauses: list[Clause],
    attributions: list[ClauseAttribution],
) -> tuple[float, list[str]]:
    """Fraction of NEVER_NEUTRAL clauses (with text) that favor a party or were
    confirmed mutual. Returns (coverage, warnings), one warning per clause that
    is neither. 1.0 when the contract has no such clauses.
    """
    attr_by_clause = {a.clause_id: a for a in attributions}
    relevant = [
        c
        for c in clauses
        if c.clause_type_canonical in NEVER_NEUTRAL_CLAUSE_TYPES and (c.text or "").strip()
    ]
    if not relevant:
        return 1.0, []

    warnings: list[str] = []
    for c in relevant:
        a = attr_by_clause.get(c.id)  # type: ignore[arg-type]
        if a and (a.favored_party_id or a.confirmed_mutual):
            continue
        warnings.append(
            f"clause [{c.clause_index}] {c.clause_type_canonical} "
            f"{(c.heading or '')[:40]!r} is neutral after the asymmetry re-check"
        )

    coverage = 1.0 - len(warnings) / len(relevant)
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
    asym_cov, asym_warnings = validate_asymmetry_recognition(clauses, attributions)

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
            f"scoring evidence {score_cov:.1%} below threshold {s.scoring_evidence_threshold:.0%}"
        )
    attr_by_clause = {a.clause_id: a for a in attributions}
    for c in clauses:
        a = attr_by_clause.get(c.id)  # type: ignore[arg-type]
        if a and a.direction_disputed:
            warnings.append(
                f"clause [{c.clause_index}] {c.clause_type_canonical} "
                f"{(c.heading or '')[:40]!r}: direction disputed by the second opinion; "
                "first pass kept, review recommended"
            )
    # Warning only: a miss here skews scores but does not invalidate the run.
    if asym_cov < s.asymmetry_recognition_threshold:
        warnings.extend(asym_warnings)
        warnings.append(
            f"asymmetry recognition {asym_cov:.1%} below threshold "
            f"{s.asymmetry_recognition_threshold:.0%}"
        )

    return ContractValidationReport(
        attribution_coverage=attr_cov,
        party_normalization_coverage=party_cov,
        scoring_evidence_coverage=score_cov,
        asymmetry_recognition_coverage=asym_cov,
        missing_clause_ids=missing,
        warnings=warnings,
        passed=attr_ok and party_ok and score_ok,
    )
