"""Tests for contract_theory.pipeline.executive and its orchestrator wiring.

The fixture mirrors the Annie's Manufacturing profile (43 clauses, balance
0.598, Annie's 70% favorability, Little Lady 82% risk exposure, obligated in
21 clauses), whose hand-written executive read this stage replaces.

The LLM is mocked throughout; nothing here touches OpenAI or the database.
"""

from __future__ import annotations

import pytest

from vectorlex.contract_theory.models.attribution import ClauseAttribution
from vectorlex.contract_theory.models.clauses import Clause, ClauseTree
from vectorlex.contract_theory.models.parties import Party, PartyResolution
from vectorlex.contract_theory.models.scoring import ContractProfile, PartyAnalysis
from vectorlex.contract_theory.models.theory import TheoryFinding
from vectorlex.contract_theory.models.validation import ContractValidationReport
from vectorlex.contract_theory.pipeline import executive, orchestrator
from vectorlex.contract_theory.pipeline.executive import (
    build_key_facts,
    extract_executive_findings,
    fallback_headline,
)

DOC = "doc-annies"
CUSTOMER = "party-annies"
MANUFACTURER = "party-little-lady"
INDEMNITY = "clause-0"
REBATE = "clause-1"


def _parties() -> list[Party]:
    return [
        Party(
            id=CUSTOMER, document_id=DOC, canonical_name="Annie's Homegrown, Inc.", role="customer"
        ),
        Party(
            id=MANUFACTURER,
            document_id=DOC,
            canonical_name="Little Lady Foods, Inc.",
            role="manufacturer",
        ),
    ]


def _clauses() -> list[Clause]:
    clauses = [
        Clause(
            id=INDEMNITY,
            document_id=DOC,
            clause_index=0,
            heading="10. Indemnification",
            text="Manufacturer shall indemnify, defend, and hold harmless Customer "
            "up to $2,000,000 per occurrence.",
            clause_type_canonical="indemnification",
        ),
        Clause(
            id=REBATE,
            document_id=DOC,
            clause_index=1,
            heading="Volume Rebate",
            text="Manufacturer shall pay Customer a rebate of 3% on annual volume.",
            clause_type_canonical="pricing",
        ),
    ]
    clauses += [
        Clause(id=f"clause-{i}", document_id=DOC, clause_index=i, text=f"clause {i}")
        for i in range(2, 43)
    ]
    return clauses


def _attributions(clauses: list[Clause]) -> list[ClauseAttribution]:
    return [ClauseAttribution(clause_id=c.id, favored_party_id=CUSTOMER) for c in clauses]


def _profile(fav_customer: float = 0.701) -> ContractProfile:
    return ContractProfile(
        id="profile-1",
        document_id=DOC,
        overall_balance_score=0.598,
        balance_confidence=0.85,
        party_analysis=[
            PartyAnalysis(
                party_id=CUSTOMER,
                canonical_name="Annie's Homegrown, Inc.",
                favorability=fav_customer,
                risk_exposure=0.176,
                obligation_count=7,
                right_count=20,
            ),
            PartyAnalysis(
                party_id=MANUFACTURER,
                canonical_name="Little Lady Foods, Inc.",
                favorability=1 - fav_customer,
                risk_exposure=0.824,
                obligation_count=21,
                right_count=8,
            ),
        ],
    )


def _findings() -> list[TheoryFinding]:
    return [
        TheoryFinding(
            id="finding-indemnity",
            document_id=DOC,
            framework="risk_transfer",
            finding_type="manufacturer_indemnity_and_insurance_shifts_risk",
            severity="critical",
            summary="Manufacturer indemnity shifts third-party liability.",
            source_clause_ids=[INDEMNITY],
        )
    ]


GOOD_HEADLINE = (
    "Structurally favorable to Annie's Homegrown, Inc.: 70% of favorability flows to "
    "Annie's, and Little Lady Foods, Inc. is obligated in 21 of 43 clauses and bears "
    "82% of the allocated risk."
)


def _run(monkeypatch, llm_response=None, *, llm_error=None, **overrides):
    calls = []

    def fake_llm(payload):
        calls.append(payload)
        if llm_error:
            raise llm_error
        return llm_response

    monkeypatch.setattr(executive, "_call_llm", fake_llm)
    clauses = overrides.get("clauses", _clauses())
    result = extract_executive_findings(
        document_id=DOC,
        profile=overrides.get("profile", _profile()),
        clauses=clauses,
        parties=overrides.get("parties", _parties()),
        attributions=overrides.get("attributions", _attributions(clauses)),
        findings=_findings(),
    )
    return result, calls


def _bullet(text, clause_ids=(INDEMNITY,), finding_ids=()):
    return {
        "text": text,
        "source_clause_ids": list(clause_ids),
        "finding_ids": list(finding_ids),
    }


# ---------------------------------------------------------------------------
# Key facts
# ---------------------------------------------------------------------------


def test_key_facts_match_profile():
    facts = build_key_facts(_profile(), _clauses(), _parties())
    assert facts["clause_count"] == 43
    assert facts["balance_pct"] == 60
    assert facts["balance_confidence_pct"] == 85
    assert facts["favored_party"]["party_id"] == CUSTOMER
    by_id = {p["party_id"]: p for p in facts["parties"]}
    assert by_id[CUSTOMER]["favorability_pct"] == 70
    assert by_id[CUSTOMER]["role"] == "customer"
    assert by_id[MANUFACTURER]["risk_exposure_pct"] == 82
    assert by_id[MANUFACTURER]["obligation_count"] == 21
    assert facts["obligation_total"] == 28
    assert facts["right_total"] == 28


def test_near_even_favorability_has_no_favored_party():
    facts = build_key_facts(_profile(fav_customer=0.52), _clauses(), _parties())
    assert facts["favored_party"] is None
    assert fallback_headline(facts).startswith("Broadly balanced")


def test_fallback_headline_states_key_facts_and_passes_number_gate():
    facts = build_key_facts(_profile(), _clauses(), _parties())
    headline = fallback_headline(facts)
    assert "70%" in headline
    assert "21 of 43" in headline
    assert "82%" in headline
    assert executive._unsourced(headline, *executive._fact_numbers(facts)) == set()


# ---------------------------------------------------------------------------
# Extraction gates
# ---------------------------------------------------------------------------


def test_valid_output_passes_through(monkeypatch):
    result, calls = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "working": [_bullet("The annual volume rebate aligns both sides.", [REBATE])],
            "push_back": [
                _bullet(
                    "Manufacturer indemnity runs one way.",
                    finding_ids=["finding-indemnity", "finding-invented"],
                )
            ],
        },
    )
    assert len(calls) == 1
    assert result.headline == GOOD_HEADLINE
    assert result.headline_source == "generated"
    assert result.profile_id == "profile-1"
    assert [b.source_clause_ids for b in result.working] == [[REBATE]]
    assert result.push_back[0].finding_ids == ["finding-indemnity"]
    assert result.key_facts["balance_pct"] == 60


def test_payload_carries_key_facts_and_finding_ids(monkeypatch):
    _, calls = _run(monkeypatch, {"headline": GOOD_HEADLINE})
    payload = calls[0]
    assert payload["key_facts"]["clause_count"] == 43
    assert payload["findings"][0]["finding_id"] == "finding-indemnity"
    assert len(payload["clauses"]) == 43


def test_headline_with_unsourced_number_falls_back(monkeypatch):
    result, _ = _run(
        monkeypatch,
        {
            "headline": "Annie's is favored at 75% across 40 clauses.",
            "working": [],
            "push_back": [],
        },
    )
    assert result.headline_source == "fallback"
    assert result.headline == fallback_headline(result.key_facts)


def test_derived_total_colliding_with_a_percentage_falls_back(monkeypatch):
    # Regression from the first live run (2026-10-05): "34 of 45 total
    # obligations" passed because balance_pct happened to be 45 and the gate
    # was untyped. obligation_total is now a key fact, so here the true total
    # is 44 and the bare 45 can only collide with the percentage. A bare
    # number must match a count, not a percentage.
    profile = _profile()
    profile.overall_balance_score = 0.45
    profile.party_analysis[0].obligation_count = 10
    profile.party_analysis[1].obligation_count = 34
    headline = "Little Lady Foods, Inc. has 34 of 45 total obligations and bears 82% of the risk."
    result, _ = _run(monkeypatch, {"headline": headline}, profile=profile)
    assert result.key_facts["balance_pct"] == 45
    assert result.key_facts["obligation_total"] == 44
    assert result.headline_source == "fallback"


def test_percentage_must_match_a_percentage_fact(monkeypatch):
    # 21 is an obligation count, not a percentage.
    result, _ = _run(monkeypatch, {"headline": "Little Lady Foods, Inc. carries 21% of the risk."})
    assert result.headline_source == "fallback"


def test_clause_numbers_allowed_with_or_without_percent(monkeypatch):
    result, _ = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "working": [
                _bullet("The rebate is 3% of annual volume.", [REBATE]),
                _bullet("The rebate rate of 3 percent rewards volume.", [REBATE]),
            ],
        },
    )
    assert len(result.working) == 2


def test_empty_headline_falls_back(monkeypatch):
    result, _ = _run(monkeypatch, {"working": [], "push_back": []})
    assert result.headline_source == "fallback"


def test_bullet_without_valid_clause_ids_is_dropped(monkeypatch):
    result, _ = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "push_back": [
                _bullet("Cites an invented clause.", ["clause-invented"]),
                _bullet("Cites nothing.", []),
                _bullet("Cites the indemnity."),
            ],
        },
    )
    generated = [b.text for b in result.push_back if b.source == "generated"]
    assert generated == ["Cites the indemnity."]


def test_bullet_numbers_must_come_from_facts_or_cited_clauses(monkeypatch):
    result, _ = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "push_back": [
                # $2,000,000 and section 10 are in the cited indemnity clause.
                _bullet("Section 10 caps indemnity at $2,000,000 per occurrence."),
                # 82 is a key fact.
                _bullet("Little Lady bears 82% of the allocated risk."),
                # 3% is in the rebate clause, which this bullet does not cite.
                _bullet("The 3% rebate offsets the indemnity."),
                # 5,000,000 appears nowhere.
                _bullet("Exposure could reach $5,000,000."),
            ],
        },
    )
    generated = [b.text for b in result.push_back if b.source == "generated"]
    assert generated == [
        "Section 10 caps indemnity at $2,000,000 per occurrence.",
        "Little Lady bears 82% of the allocated risk.",
    ]


def test_working_bullet_may_not_cite_a_critical_finding(monkeypatch):
    # Regression from the first live run: the critical one-way indemnity
    # finding was presented as "working" on the grounds that the
    # manufacturer controls production. A critical finding is a concern by
    # definition, so it may only appear under push_back.
    text = "Manufacturer indemnity places risk on the party controlling production."
    result, _ = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "working": [_bullet(text, finding_ids=["finding-indemnity"])],
            "push_back": [_bullet(text, finding_ids=["finding-indemnity"])],
        },
    )
    assert result.working == []
    assert [b.finding_ids for b in result.push_back] == [["finding-indemnity"]]


def test_obligation_total_is_a_sourced_count(monkeypatch):
    # The model reaches for "N of M obligations"; M is computed in code.
    headline = "Little Lady Foods, Inc. holds 21 of 28 obligations and bears 82% of the risk."
    result, _ = _run(monkeypatch, {"headline": headline})
    assert result.headline_source == "generated"


def test_uncovered_critical_finding_is_added_to_push_back(monkeypatch):
    # Regression from the live replay: the model pasted finding ids into the
    # bullet text, the number gate dropped it, and the critical finding
    # vanished from the read. Coverage is guaranteed from the finding itself.
    result, _ = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "push_back": [_bullet(f"Point {c}.", [REBATE]) for c in "abc"],
        },
    )
    assert len(result.push_back) == 3
    first = result.push_back[0]
    assert first.source == "finding_summary"
    assert first.text == "Manufacturer indemnity shifts third-party liability."
    assert first.finding_ids == ["finding-indemnity"]
    assert first.source_clause_ids == [INDEMNITY]
    assert [b.text for b in result.push_back[1:]] == ["Point a.", "Point b."]


def test_covered_critical_finding_is_not_duplicated(monkeypatch):
    result, _ = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "push_back": [_bullet("One-way indemnity.", finding_ids=["finding-indemnity"])],
        },
    )
    assert [b.source for b in result.push_back] == ["generated"]


def test_working_bullet_may_not_cite_a_critical_findings_clauses(monkeypatch):
    # Regression from the live replay: the model kept the indemnity under
    # "working" by citing its clauses while leaving finding_ids empty.
    text = "Manufacturer carries product liability as the party controlling production."
    result, _ = _run(
        monkeypatch,
        {"headline": GOOD_HEADLINE, "working": [_bullet(text), _bullet("Rebate works.", [REBATE])]},
    )
    assert [b.text for b in result.working] == ["Rebate works."]


def test_ids_pasted_into_text_are_stripped_not_fatal(monkeypatch):
    # Regression from the live replay: every push_back bullet ended with
    # "(finding_id: <uuid>)" and the uuid digits failed the number gate.
    uuid_ = "a9f10673-b58a-4c7d-ac2f-eef67f0e37f5"
    result, _ = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "push_back": [
                _bullet(
                    f"One-way indemnity disadvantages Little Lady (finding_id: {uuid_}).",
                    finding_ids=["finding-indemnity"],
                ),
                _bullet(f"Rebate terms are thin {uuid_}.", [REBATE]),
            ],
        },
    )
    assert [b.text for b in result.push_back] == [
        "One-way indemnity disadvantages Little Lady.",
        "Rebate terms are thin.",
    ]


def test_bracketed_and_empty_id_labels_are_stripped(monkeypatch):
    # Regression from the 2026-10-05 replay: bullets ended "[Finding ID:]"
    # because only parenthesized ids were stripped.
    uuid_ = "a9f10673-b58a-4c7d-ac2f-eef67f0e37f5"
    result, _ = _run(
        monkeypatch,
        {
            "headline": GOOD_HEADLINE,
            "push_back": [
                _bullet(
                    f"One-way indemnity. [Finding ID: {uuid_}]",
                    finding_ids=["finding-indemnity"],
                ),
                _bullet("Forecasts are ambiguous. [Finding ID:]", [REBATE]),
                _bullet("Surcharges shift demand risk (finding_id: ).", [REBATE]),
            ],
        },
    )
    assert [b.text for b in result.push_back] == [
        "One-way indemnity.",
        "Forecasts are ambiguous.",
        "Surcharges shift demand risk.",
    ]


def test_bullets_capped_at_three(monkeypatch):
    result, _ = _run(
        monkeypatch,
        {"headline": GOOD_HEADLINE, "working": [_bullet(f"Point {c}.", [REBATE]) for c in "abcde"]},
    )
    assert len(result.working) == 3


def test_party_name_digits_do_not_trip_the_gate(monkeypatch):
    parties = _parties()
    parties[0].canonical_name = "3M Company"
    profile = _profile()
    profile.party_analysis[0].canonical_name = "3M Company"
    headline = "Structurally favorable to 3M Company: 70% of favorability flows to 3M Company."
    result, _ = _run(monkeypatch, {"headline": headline}, parties=parties, profile=profile)
    assert result.headline_source == "generated"


def test_llm_failure_returns_none(monkeypatch):
    result, _ = _run(monkeypatch, llm_error=RuntimeError("rate limited"))
    assert result is None


def test_no_attributions_skips_the_llm(monkeypatch):
    result, calls = _run(monkeypatch, {"headline": GOOD_HEADLINE}, attributions=[])
    assert result is None
    assert calls == []


# ---------------------------------------------------------------------------
# Orchestrator wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def pipeline(monkeypatch):
    """Stub every DB and LLM stage of analyze_contract; record call order."""
    events: list[tuple] = []
    clauses = _clauses()

    def record(name, ret=None):
        def fn(*args, **kwargs):
            events.append((name, args, kwargs))
            return ret

        return fn

    stubs = {
        "get_document": record(
            "get_document",
            {"user_id": "user-1", "full_text": "contract text", "document_type": "agreement"},
        ),
        "delete_executive_findings_for_document": record("delete_executive", 1),
        "delete_findings_for_document": record("delete_findings", 0),
        "delete_parties_for_document": record("delete_parties", 0),
        "delete_clauses_for_document": record("delete_clauses", 0),
        "segment_contract": record("segment", ClauseTree(document_id=DOC, clauses=clauses)),
        "insert_clauses": record("insert_clauses"),
        "resolve_parties": record(
            "resolve_parties", PartyResolution(document_id=DOC, parties=_parties())
        ),
        "insert_parties": record("insert_parties"),
        "attribute_clauses": record("attribute", _attributions(clauses)),
        "insert_attributions": record("insert_attributions"),
        "compute_contract_profile": record("profile", _profile()),
        "upsert_profile": record("upsert_profile", "profile-1"),
        "extract_theory_findings": record("theory", _findings()),
        "insert_theory_findings": record("insert_findings"),
        "upsert_executive_findings": record("upsert_executive", "exec-1"),
        "build_contract_validation_report": record(
            "validate", ContractValidationReport(passed=True)
        ),
        "insert_profile_validation": record("insert_validation"),
    }
    for name, fn in stubs.items():
        monkeypatch.setattr(orchestrator, name, fn)
    return events


def _names(events):
    return [e[0] for e in events]


def test_orchestrator_persists_executive_findings(monkeypatch, pipeline):
    monkeypatch.setattr(executive, "_call_llm", lambda payload: {"headline": GOOD_HEADLINE})
    summary = orchestrator.analyze_contract(DOC)

    assert summary["status"] == "succeeded"
    assert summary["executive_headline_source"] == "generated"
    names = _names(pipeline)
    # Stale executive findings are cleared in reset, before clauses get new ids.
    assert names.index("delete_executive") < names.index("segment")
    # Generated after theory findings, persisted before validation.
    assert names.index("theory") < names.index("upsert_executive") < names.index("validate")
    upsert = next(e for e in pipeline if e[0] == "upsert_executive")
    assert upsert[1][0] == "user-1"
    assert upsert[1][1].profile_id == "profile-1"


def test_orchestrator_survives_executive_failure(monkeypatch, pipeline):
    def boom(**kwargs):
        raise RuntimeError("executive stage exploded")

    monkeypatch.setattr(orchestrator, "extract_executive_findings", boom)
    summary = orchestrator.analyze_contract(DOC)

    assert summary["status"] == "succeeded"
    assert summary["executive_headline_source"] is None
    assert "upsert_executive" not in _names(pipeline)
    assert "insert_validation" in _names(pipeline)
