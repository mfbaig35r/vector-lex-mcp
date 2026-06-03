from __future__ import annotations

from pydantic import BaseModel, Field


class PartyAnalysis(BaseModel):
    party_id: str
    canonical_name: str
    favorability: float = 0.5
    favorability_confidence: float = 0.0
    risk_exposure: float = 0.0
    obligation_count: int = 0
    right_count: int = 0
    leverage_score: float = 0.5
    benchmark_percentile: float | None = None


class ContractProfile(BaseModel):
    id: str | None = None
    document_id: str
    overall_balance_score: float = 0.5
    balance_confidence: float = 0.0
    document_intent: str = "primary_contract"
    party_analysis: list[PartyAnalysis] = Field(default_factory=list)
    scoring_method: str = "distributional"
    benchmark_corpus: str | None = None
