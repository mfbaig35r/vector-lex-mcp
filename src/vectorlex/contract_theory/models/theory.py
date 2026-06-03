from __future__ import annotations

from pydantic import BaseModel, Field


class TheoryFinding(BaseModel):
    id: str | None = None
    document_id: str
    framework: str
    finding_type: str
    severity: str = "medium"
    summary: str
    rationale: str | None = None
    source_clause_ids: list[str] = Field(default_factory=list)
    affected_party_id: str | None = None
