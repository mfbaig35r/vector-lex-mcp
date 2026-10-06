"""Tests for the v1.2 Issue 2 asymmetry validator.

Structurally asymmetric clause types (indemnification, exclusivity, ...) are
almost never neutral, so a neutral attribution on one is re-checked with a
focused single-clause call. The re-check may confirm the clause is genuinely
mutual (a mutual assignment clause is common); that is recorded, not forced
into an asymmetry.

Fixture cases come from the 2026-10-05 Annie's Manufacturing run: clause 35
(termination, mutual except an immediate no-cure termination right for the
customer) and clause 36 (assignment, genuinely mutual).

The LLM is mocked throughout.
"""

from __future__ import annotations

import pytest

from vectorlex.contract_theory.config import (
    CANONICAL_CLAUSE_TYPES,
    NEVER_NEUTRAL_CLAUSE_TYPES,
)
from vectorlex.contract_theory.models.attribution import ClauseAttribution
from vectorlex.contract_theory.models.clauses import Clause
from vectorlex.contract_theory.models.parties import Party
from vectorlex.contract_theory.pipeline import attribution
from vectorlex.contract_theory.pipeline.attribution import (
    _identify_stragglers,
    attribute_clauses,
)
from vectorlex.contract_theory.validation.checks import (
    build_contract_validation_report,
    validate_asymmetry_recognition,
)

DOC = "doc-annies"
CUSTOMER = "party-annies"
MANUFACTURER = "party-little-lady"


def _parties() -> list[Party]:
    return [
        Party(id=CUSTOMER, document_id=DOC, canonical_name="Annie's", role="customer"),
        Party(id=MANUFACTURER, document_id=DOC, canonical_name="Little Lady", role="manufacturer"),
    ]


def _clause(idx: int, ctype: str | None, text: str = "clause text") -> Clause:
    return Clause(
        id=f"clause-{idx}",
        document_id=DOC,
        clause_index=idx,
        heading=f"{idx}. Heading",
        text=text,
        clause_type_canonical=ctype,
    )


def _neutral(clause: Clause) -> ClauseAttribution:
    return ClauseAttribution(clause_id=clause.id)


def _favored(clause: Clause, party: str = CUSTOMER) -> ClauseAttribution:
    return ClauseAttribution(clause_id=clause.id, favored_party_id=party, favorability_delta=0.5)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_never_neutral_types_are_canonical():
    assert NEVER_NEUTRAL_CLAUSE_TYPES <= set(CANONICAL_CLAUSE_TYPES)


# ---------------------------------------------------------------------------
# Straggler scan
# ---------------------------------------------------------------------------


def test_identify_stragglers_finds_neutral_indemnity():
    c = _clause(1, "indemnification", "Manufacturer shall indemnify Customer.")
    assert _identify_stragglers([c], [_neutral(c)]) == [c]


def test_identify_stragglers_ignores_neutral_pricing():
    c = _clause(1, "pricing")
    assert _identify_stragglers([c], [_neutral(c)]) == []


def test_identify_stragglers_ignores_attributed_and_empty():
    attributed = _clause(1, "indemnification")
    empty = _clause(2, "exclusivity", text="   ")
    assert _identify_stragglers([attributed, empty], [_favored(attributed), _neutral(empty)]) == []


# ---------------------------------------------------------------------------
# Re-prompt inside attribute_clauses
# ---------------------------------------------------------------------------


@pytest.fixture
def first_pass_all_neutral(monkeypatch):
    """First-pass batch call returns a neutral attribution for every clause."""

    def fake_batch(batch, parties):
        return [
            {"clause_index": c.clause_index, "favored_party_id": None, "favorability_delta": 0}
            for c in batch
        ]

    monkeypatch.setattr(attribution, "_attribute_batch", fake_batch)


def _reprompt(monkeypatch, responses: dict[int, dict | Exception]):
    calls: list[int] = []

    def fake_single(clause, parties):
        calls.append(clause.clause_index)
        r = responses[clause.clause_index]
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(attribution, "_reattribute_single", fake_single)
    return calls


def test_straggler_is_reprompted_and_replaced(monkeypatch, first_pass_all_neutral):
    termination = _clause(35, "termination_for_cause")
    calls = _reprompt(
        monkeypatch,
        {
            35: {
                "favored_party_id": CUSTOMER,
                "favorability_delta": 0.25,
                "obligated_party_id": MANUFACTURER,
                "mutual": False,
                "rationale": "Customer may terminate immediately for contamination.",
            }
        },
    )
    [a] = attribute_clauses([termination], _parties())
    assert calls == [35]
    assert a.favored_party_id == CUSTOMER
    assert a.favorability_delta == 0.25
    assert a.confirmed_mutual is False


def test_reprompt_may_confirm_a_mutual_clause(monkeypatch, first_pass_all_neutral):
    assignment = _clause(36, "assignment", "Neither Party may assign without consent.")
    _reprompt(
        monkeypatch,
        {
            36: {
                "favored_party_id": None,
                "favorability_delta": 0.0,
                "mutual": True,
                "rationale": "Assignment restrictions bind both parties equally.",
            }
        },
    )
    [a] = attribute_clauses([assignment], _parties())
    assert a.favored_party_id is None
    assert a.favorability_delta == 0.0
    assert a.confirmed_mutual is True
    assert a.rationale == "Assignment restrictions bind both parties equally."


def test_reprompt_null_without_mutual_flag_stays_unconfirmed(monkeypatch, first_pass_all_neutral):
    c = _clause(1, "exclusivity")
    _reprompt(monkeypatch, {1: {"favored_party_id": None, "favorability_delta": 0.0}})
    [a] = attribute_clauses([c], _parties())
    assert a.favored_party_id is None
    assert a.confirmed_mutual is False


def test_reprompt_failure_keeps_first_pass(monkeypatch, first_pass_all_neutral):
    c = _clause(1, "indemnification")
    _reprompt(monkeypatch, {1: RuntimeError("rate limited")})
    [a] = attribute_clauses([c], _parties())
    assert a.favored_party_id is None
    assert a.confirmed_mutual is False


def test_invented_party_id_in_reprompt_is_rejected(monkeypatch, first_pass_all_neutral):
    c = _clause(1, "indemnification")
    _reprompt(
        monkeypatch,
        {1: {"favored_party_id": "party-invented", "favorability_delta": 0.5, "mutual": False}},
    )
    [a] = attribute_clauses([c], _parties())
    assert a.favored_party_id is None
    assert a.favorability_delta == 0.0


def test_only_stragglers_are_reprompted(monkeypatch, first_pass_all_neutral):
    clauses = [_clause(1, "pricing"), _clause(2, "notice"), _clause(3, "indemnification")]
    calls = _reprompt(monkeypatch, {3: {"favored_party_id": CUSTOMER, "favorability_delta": 0.5}})
    out = attribute_clauses(clauses, _parties())
    assert calls == [3]
    assert len(out) == 3


# ---------------------------------------------------------------------------
# Validation gate
# ---------------------------------------------------------------------------


def test_asymmetry_recognition_counts_favored_and_confirmed_mutual():
    indemnity = _clause(1, "indemnification")
    assignment = _clause(2, "assignment")
    exclusivity = _clause(3, "exclusivity")
    pricing = _clause(4, "pricing")
    mutual = ClauseAttribution(clause_id=assignment.id, confirmed_mutual=True)
    coverage, warnings = validate_asymmetry_recognition(
        [indemnity, assignment, exclusivity, pricing],
        [_favored(indemnity), mutual, _neutral(exclusivity), _neutral(pricing)],
    )
    assert coverage == pytest.approx(2 / 3)
    assert len(warnings) == 1
    assert "exclusivity" in warnings[0]


def test_asymmetry_recognition_is_vacuous_without_never_neutral_clauses():
    c = _clause(1, "pricing")
    assert validate_asymmetry_recognition([c], [_neutral(c)]) == (1.0, [])


def test_report_warns_below_threshold_but_does_not_fail():
    clauses = [_clause(i, "indemnification") for i in range(1, 4)]
    attributions = [_favored(clauses[0]), _neutral(clauses[1]), _neutral(clauses[2])]
    parties = [p.model_copy(update={"surface_forms": [p.canonical_name]}) for p in _parties()]
    report = build_contract_validation_report(
        clauses=clauses, attributions=attributions, parties=parties, findings=[]
    )
    assert report.asymmetry_recognition_coverage == pytest.approx(1 / 3)
    assert report.passed is True
    assert any("asymmetry recognition" in w for w in report.warnings)
    # The two unrecognized clauses are named individually.
    assert sum("after the asymmetry re-check" in w for w in report.warnings) == 2
