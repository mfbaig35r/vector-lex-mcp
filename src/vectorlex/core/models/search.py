from __future__ import annotations

from pydantic import BaseModel


class SearchRequest(BaseModel):
    query: str
    user_id: str
    top_k: int = 10
    document_type: str | None = None
    filing_party: str | None = None
    relevance: str | None = None
    document_id: str | None = None


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    score: float
    source_filename: str
    document_type: str | None = None
    filing_party: str | None = None
    filing_date: str | None = None
    case_number: str | None = None
    section_type: str | None = None
    section_heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    speakers: list[str] | None = None
    topic: str | None = None
    key_concepts: list[str] | None = None
    relevance: str | None = None
