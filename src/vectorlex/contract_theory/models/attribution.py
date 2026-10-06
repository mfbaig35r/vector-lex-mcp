from __future__ import annotations

from pydantic import BaseModel


class ClauseAttribution(BaseModel):
    id: str | None = None
    clause_id: str
    beneficiary_party_id: str | None = None
    obligated_party_id: str | None = None
    risk_bearer_party_id: str | None = None
    favored_party_id: str | None = None
    favorability_delta: float = 0.0
    rationale: str | None = None
    source_span_start: int | None = None
    source_span_end: int | None = None
    # Set when the asymmetry re-check concluded the clause is genuinely mutual.
    # In-memory only (read by the validation gate in the same run); not a
    # column on contract_theory.attributions.
    confirmed_mutual: bool = False
    # Set when the second opinion favored a different party than the first
    # pass. The first pass is kept; validation surfaces it for review.
    # In-memory only, like confirmed_mutual.
    direction_disputed: bool = False


class RiskTransfer(BaseModel):
    id: str | None = None
    clause_id: str
    from_party_id: str | None = None
    to_party_id: str | None = None
    risk_type: str
    condition_event: str | None = None
    magnitude: str = "unknown"
    cap_value: float | None = None
    cap_currency: str | None = None


class IncentiveMechanism(BaseModel):
    id: str | None = None
    clause_id: str
    target_party_id: str | None = None
    behavior: str
    mechanism_type: str
    measurability: str = "unknown"
    enforceability: str = "unknown"
    magnitude: str | None = None
