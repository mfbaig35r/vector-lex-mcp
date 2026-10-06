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


def test_neutral_first_pass_is_kept_and_flagged_when_second_opinion_tilts(
    monkeypatch, first_pass_all_neutral
):
    # Option A (2026-10-05): only a "mutual" verdict changes an answer. On
    # Annie's [35] (genuinely mixed termination) the second opinion said
    # customer in 3 calls and manufacturer in 4, so a tilt from neutral is
    # flagged for review rather than applied.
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
    assert a.favored_party_id is None
    assert a.favorability_delta == 0.0
    assert a.confirmed_mutual is False
    assert a.direction_disputed is True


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


def test_only_never_neutral_clauses_are_verified(monkeypatch, first_pass_all_neutral):
    clauses = [_clause(1, "pricing"), _clause(2, "notice"), _clause(3, "indemnification")]
    calls = _reprompt(monkeypatch, {3: {"favored_party_id": CUSTOMER, "favorability_delta": 0.5}})
    out = attribute_clauses(clauses, _parties())
    assert calls == [3]
    assert len(out) == 3


# ---------------------------------------------------------------------------
# False asymmetry: the second opinion also runs on clauses the first pass
# attributed, and wins on direction.
# ---------------------------------------------------------------------------


@pytest.fixture
def first_pass_favoring_customer(monkeypatch):
    """First-pass batch call favors the customer at 0.75 for every clause."""

    def fake_batch(batch, parties):
        return [
            {
                "clause_index": c.clause_index,
                "favored_party_id": CUSTOMER,
                "favorability_delta": 0.75,
            }
            for c in batch
        ]

    monkeypatch.setattr(attribution, "_attribute_batch", fake_batch)


RECIPROCAL_INDEMNITY = (
    "Manufacturer shall indemnify, defend, and hold harmless Customer from any third-party "
    "claim arising out of Manufacturer's negligence. Customer shall indemnify, defend, and "
    "hold harmless Manufacturer from any third-party claim arising out of Customer's negligence."
)


def test_reciprocal_clause_read_as_one_sided_is_corrected(
    monkeypatch, first_pass_favoring_customer
):
    # Regression from the Annie's run: clause [33] is reciprocal, but the
    # first pass read it as favoring the customer at 0.75 (in June and again
    # on 2026-10-05), and a critical finding was built on it.
    indemnity = _clause(33, "indemnification", RECIPROCAL_INDEMNITY)
    calls = _reprompt(
        monkeypatch,
        {
            33: {
                "favored_party_id": None,
                "favorability_delta": 0.0,
                "mutual": True,
                "rationale": "Each party indemnifies the other for its own negligence.",
            }
        },
    )
    [a] = attribute_clauses([indemnity], _parties())
    assert calls == [33]
    assert a.favored_party_id is None
    assert a.favorability_delta == 0.0
    assert a.confirmed_mutual is True


def test_agreeing_direction_keeps_first_pass_magnitude(monkeypatch, first_pass_favoring_customer):
    c = _clause(1, "exclusivity")
    _reprompt(monkeypatch, {1: {"favored_party_id": CUSTOMER, "favorability_delta": 0.5}})
    [a] = attribute_clauses([c], _parties())
    assert a.favored_party_id == CUSTOMER
    assert a.favorability_delta == 0.75


def test_conflicting_direction_keeps_first_pass_and_flags_it(
    monkeypatch, first_pass_favoring_customer
):
    # On the Annie's run the second opinion flipped between parties across
    # calls on mixed clauses ([35], [59]), so a direction conflict is not
    # auto-resolved: it is kept and surfaced for review.
    c = _clause(1, "limitation_of_liability")
    _reprompt(monkeypatch, {1: {"favored_party_id": MANUFACTURER, "favorability_delta": 0.5}})
    [a] = attribute_clauses([c], _parties())
    assert a.favored_party_id == CUSTOMER
    assert a.favorability_delta == 0.75
    assert a.direction_disputed is True


def test_undecided_second_opinion_keeps_first_pass(monkeypatch, first_pass_favoring_customer):
    # Null without mutual=true is not a verdict.
    c = _clause(1, "insurance")
    _reprompt(monkeypatch, {1: {"favored_party_id": None, "favorability_delta": 0.0}})
    [a] = attribute_clauses([c], _parties())
    assert a.favored_party_id == CUSTOMER
    assert a.confirmed_mutual is False


def test_second_opinion_failure_keeps_first_pass(monkeypatch, first_pass_favoring_customer):
    c = _clause(1, "indemnification")
    _reprompt(monkeypatch, {1: RuntimeError("rate limited")})
    [a] = attribute_clauses([c], _parties())
    assert a.favored_party_id == CUSTOMER
    assert a.favorability_delta == 0.75


def test_every_never_neutral_clause_gets_a_second_opinion(
    monkeypatch, first_pass_favoring_customer
):
    clauses = [
        _clause(i, t)
        for i, t in enumerate(
            ["indemnification", "pricing", "insurance", "exclusivity", "notice"], start=1
        )
    ]
    calls = _reprompt(
        monkeypatch,
        {i: {"favored_party_id": CUSTOMER, "favorability_delta": 0.5} for i in (1, 3, 4)},
    )
    attribute_clauses(clauses, _parties())
    assert sorted(calls) == [1, 3, 4]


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


def test_report_names_disputed_clauses_without_failing():
    c = _clause(7, "exclusivity")
    disputed = ClauseAttribution(
        clause_id=c.id, favored_party_id=CUSTOMER, favorability_delta=0.75, direction_disputed=True
    )
    parties = [p.model_copy(update={"surface_forms": [p.canonical_name]}) for p in _parties()]
    report = build_contract_validation_report(
        clauses=[c], attributions=[disputed], parties=parties, findings=[]
    )
    assert report.passed is True
    assert any("[7]" in w and "disputed" in w for w in report.warnings)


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


# ---------------------------------------------------------------------------
# Theory payload carries the reciprocal verdict. The theory call sees only the
# first 400 chars of each clause; Annie's [33] reciprocal sentence starts
# after that, so without this flag the theory layer cannot know.
# ---------------------------------------------------------------------------


def test_theory_payload_marks_confirmed_mutual_clauses_reciprocal():
    from vectorlex.contract_theory.pipeline.theory import _clause_payload

    c = _clause(33, "indemnification", RECIPROCAL_INDEMNITY)
    mutual = ClauseAttribution(clause_id=c.id, confirmed_mutual=True)
    one_sided = _favored(c)
    assert _clause_payload(c, mutual)["reciprocal"] is True
    assert "reciprocal" not in _clause_payload(c, one_sided)
