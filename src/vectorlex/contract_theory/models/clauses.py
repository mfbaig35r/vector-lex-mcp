from __future__ import annotations

from pydantic import BaseModel, Field


class Clause(BaseModel):
    id: str | None = None
    document_id: str
    parent_clause_id: str | None = None
    clause_index: int
    clause_path: str | None = None
    heading: str | None = None
    text: str
    clause_type_raw: str | None = None
    clause_type_canonical: str | None = None
    enforceability: str = "unknown"
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    source_chunk_ids: list[str] = Field(default_factory=list)
    cross_references: list[str] = Field(default_factory=list)


class ClauseTree(BaseModel):
    document_id: str
    clauses: list[Clause] = Field(default_factory=list)
    root_clause_ids: list[str] = Field(default_factory=list)

    @property
    def clause_count(self) -> int:
        return len(self.clauses)
