from __future__ import annotations

from pydantic import BaseModel, Field


class ContractValidationReport(BaseModel):
    attribution_coverage: float = 0.0
    party_normalization_coverage: float = 0.0
    scoring_evidence_coverage: float = 0.0
    # Reported in the run summary; not a column on profile_validations (the
    # gate only ever warns, and the warning text is persisted).
    asymmetry_recognition_coverage: float = 1.0
    missing_clause_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    passed: bool = False
