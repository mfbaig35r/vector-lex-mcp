"""Tests for contract_theory.pipeline.scoring.

Verifies the v1.1 Bayesian smoothing and confidence math:
  - Small-sample contracts pull strongly toward balanced.
  - Large-sample contracts barely move.
  - Confidence rises with total observed favorability mass.
"""

from __future__ import annotations

import uuid

import pytest

from vectorlex.contract_theory.config import (
    CONTRACT_DOCUMENT_TYPES,
    DOCUMENT_INTENT_MAP,
    derive_document_intent,
)
from vectorlex.contract_theory.models.attribution import ClauseAttribution
from vectorlex.contract_theory.models.clauses import Clause
from vectorlex.contract_theory.models.parties import Party
from vectorlex.contract_theory.pipeline.scoring import compute_contract_profile


def _make_setup(deltas_per_party: dict[str, list[float]]):
    """Build a minimal clauses/parties/attributions setup.

    deltas_per_party: {party_name: [delta_1, delta_2, ...]}. Each delta produces
    one clause + one attribution favoring that party.
    """
    parties: dict[str, Party] = {}
    for name in deltas_per_party.keys():
        parties[name] = Party(
            id=str(uuid.uuid4()),
            document_id="doc-test",
            canonical_name=name,
            role=name.lower(),
            surface_forms=[name],
        )

    clauses: list[Clause] = []
    attributions: list[ClauseAttribution] = []
    idx = 0
    for name, deltas in deltas_per_party.items():
        party = parties[name]
        for delta in deltas:
            clause_id = str(uuid.uuid4())
            clauses.append(
                Clause(
                    id=clause_id,
                    document_id="doc-test",
                    clause_index=idx,
                    text=f"test clause {idx}",
                )
            )
            attributions.append(
                ClauseAttribution(
                    id=str(uuid.uuid4()),
                    clause_id=clause_id,
                    favored_party_id=party.id,
                    obligated_party_id=None,
                    favorability_delta=delta,
                )
            )
            idx += 1

    return clauses, list(parties.values()), attributions


def test_balance_pulls_to_neutral_on_small_sample():
    """The Annie's Amendment scenario: 2 clauses both favoring one party.

    Without smoothing this is balance=0.0. With smoothing it should pull
    meaningfully toward neutral.
    """
    clauses, parties, attributions = _make_setup(
        {"PartyA": [0.5, 0.5], "PartyB": []}
    )
    profile = compute_contract_profile("doc-test", clauses, parties, attributions)
    assert 0.6 <= profile.overall_balance_score <= 0.75, (
        f"expected smoothed balance ~0.667, got {profile.overall_balance_score}"
    )
    # The unobserved party (B with 0 mass) drives balance_confidence to 0.
    # This is correct: we have NO signal about how the contract treats B.
    assert profile.balance_confidence == 0.0, (
        f"expected zero confidence (B has no observed mass), got {profile.balance_confidence}"
    )


def test_balance_stable_on_large_sample():
    """The Annie's Manufacturing scenario: 31 attributed clauses, 23 favoring A
    (total delta ~13.75), 8 favoring B (total delta ~4.5).

    Smoothing should barely move the unsmoothed 0.494 balance.
    """
    a_deltas = [0.75] * 9 + [0.5] * 14  # 23 clauses, sum 13.75
    b_deltas = [0.75] * 2 + [0.5] * 6   # 8 clauses, sum 4.5
    clauses, parties, attributions = _make_setup(
        {"PartyA": a_deltas, "PartyB": b_deltas}
    )
    profile = compute_contract_profile("doc-test", clauses, parties, attributions)
    # Expected smoothed balance ~0.544 (vs unsmoothed 0.494). The unsmoothed
    # number comes out lower here than the v1.1 doc estimate because we
    # included the 'strong' delta=0.75 clauses, which the doc's quick math
    # treated as 0.5-each.
    assert 0.52 <= profile.overall_balance_score <= 0.62, (
        f"expected stable balance ~0.544, got {profile.overall_balance_score}"
    )
    # Both parties have substantial mass: A=13.75, B=4.5. Min is B at ~0.83.
    assert profile.balance_confidence > 0.80, (
        f"expected high confidence on large sample, got {profile.balance_confidence}"
    )


def test_balance_at_zero_signal_defaults_to_balanced():
    """With no favored_party assignments at all (all neutral), the profile
    should report perfectly balanced and confidence=0.
    """
    parties = [
        Party(
            id=str(uuid.uuid4()),
            document_id="doc-test",
            canonical_name="PartyA",
            role="customer",
            surface_forms=["PartyA"],
        ),
        Party(
            id=str(uuid.uuid4()),
            document_id="doc-test",
            canonical_name="PartyB",
            role="supplier",
            surface_forms=["PartyB"],
        ),
    ]
    clauses = [
        Clause(id=str(uuid.uuid4()), document_id="doc-test", clause_index=i, text="x")
        for i in range(3)
    ]
    attributions = [
        ClauseAttribution(
            id=str(uuid.uuid4()),
            clause_id=c.id,  # type: ignore[arg-type]
            favorability_delta=0.0,
        )
        for c in clauses
    ]
    profile = compute_contract_profile("doc-test", clauses, parties, attributions)
    assert profile.overall_balance_score == 1.0
    assert profile.balance_confidence == 0.0


def test_confidence_rises_with_observed_delta():
    """Sample with more observed mass per party should have higher confidence.

    Both setups give A and B observed mass; the bigger setup just gives more.
    Without observed mass on every party, balance_confidence stays pinned to
    zero (correctly) so a fair test must give each party something.
    """
    # 4 clauses, A=1.0 B=1.0 (total mass per party = 1.0)
    _, p_small, a_small = _make_setup(
        {"PartyA": [0.5, 0.5], "PartyB": [0.5, 0.5]}
    )
    c_small = [
        Clause(id=a.clause_id, document_id="doc-test", clause_index=i, text="x")
        for i, a in enumerate(a_small)
    ]
    small = compute_contract_profile("doc-test", c_small, p_small, a_small)

    # 20 clauses, A=5.0 B=5.0 (total mass per party = 5.0)
    _, p_big, a_big = _make_setup(
        {"PartyA": [0.5] * 10, "PartyB": [0.5] * 10}
    )
    c_big = [
        Clause(id=a.clause_id, document_id="doc-test", clause_index=i, text="x")
        for i, a in enumerate(a_big)
    ]
    big = compute_contract_profile("doc-test", c_big, p_big, a_big)

    assert big.balance_confidence > small.balance_confidence, (
        f"expected confidence to rise; got small={small.balance_confidence}, "
        f"big={big.balance_confidence}"
    )


def test_per_party_favorability_confidence_present():
    """Each PartyAnalysis should carry its own favorability_confidence."""
    clauses, parties, attributions = _make_setup(
        {"PartyA": [0.5, 0.5], "PartyB": []}
    )
    profile = compute_contract_profile("doc-test", clauses, parties, attributions)
    for pa in profile.party_analysis:
        assert 0.0 <= pa.favorability_confidence <= 1.0


def test_intent_mapping_covers_amendment_modifiers():
    """Amendment-like document types must resolve to 'modification' intent."""
    for t in ("amendment", "addendum", "renewal", "side_letter", "letter_agreement"):
        assert derive_document_intent(t) == "modification", t


def test_intent_mapping_defaults_safely_for_unknown():
    """Unknown types must default to 'primary_contract' so theory still runs."""
    assert derive_document_intent("totally_unknown_type") == "primary_contract"
    assert derive_document_intent(None) == "primary_contract"
    assert derive_document_intent("") == "primary_contract"


def test_intent_mapping_handles_case_and_whitespace():
    """The classifier emits free strings; mapping should be tolerant."""
    assert derive_document_intent("  Amendment  ") == "modification"
    assert derive_document_intent("MSA") == "primary_contract"


def test_intent_mapping_covers_known_contract_types():
    """Every entry in CONTRACT_DOCUMENT_TYPES must have an intent (even if
    default-safe). This catches the case where a new contract type is added
    to CONTRACT_DOCUMENT_TYPES without updating DOCUMENT_INTENT_MAP.
    """
    for t in CONTRACT_DOCUMENT_TYPES:
        intent = derive_document_intent(t)
        assert intent in {"primary_contract", "modification", "scoped_engagement"}
        # SOW is the only known scoped_engagement entry; everything else should
        # be primary_contract since CONTRACT_DOCUMENT_TYPES does not include
        # modification entries.
        if t in ("sow", "statement_of_work"):
            assert intent == "scoped_engagement"
        else:
            assert intent == "primary_contract", t
