from __future__ import annotations

from pydantic import BaseModel, Field


class ExecutiveBullet(BaseModel):
    text: str
    source_clause_ids: list[str] = Field(default_factory=list)
    finding_ids: list[str] = Field(default_factory=list)
    # 'generated' (written by the executive LLM call) or 'finding_summary'
    # (a critical finding's own summary, added when the LLM left it out).
    source: str = "generated"


class ExecutiveFindings(BaseModel):
    id: str | None = None
    document_id: str
    profile_id: str | None = None
    headline: str
    headline_source: str = "generated"
    working: list[ExecutiveBullet] = Field(default_factory=list)
    push_back: list[ExecutiveBullet] = Field(default_factory=list)
    key_facts: dict = Field(default_factory=dict)
    model: str | None = None
