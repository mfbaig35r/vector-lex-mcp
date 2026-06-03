from __future__ import annotations

from pydantic import BaseModel, Field


class ClauseDelta(BaseModel):
    clause_type_canonical: str
    doc_a_clause_id: str | None = None
    doc_b_clause_id: str | None = None
    doc_a_text: str | None = None
    doc_b_text: str | None = None
    favorability_shift: float = 0.0
    risk_movement: str | None = None
    summary: str | None = None


class ContractComparison(BaseModel):
    id: str | None = None
    doc_a: str
    doc_b: str
    clause_deltas: list[ClauseDelta] = Field(default_factory=list)
    party_deltas: dict[str, float] = Field(default_factory=dict)
    risk_movement: dict[str, str] = Field(default_factory=dict)
    overall_favorability_shift: float = 0.0
